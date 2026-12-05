"""Framework-agnostic driver for one time-boxed, auto-resuming training run.

The model-specific work is injected, so the whole control flow (planning, deadline,
LR, data order, checkpoint, resume) can be tested without a GPU:

    train_step(step, lr, sample_indices) -> loss (float)
    save_model(dir)                       writes model/optimizer/RNG files into dir
    load_model(dir)                       restores them
"""

from __future__ import annotations

import math
import time
from typing import Callable

from .ckpt import CheckpointStore, config_hash
from .shuffle import ShuffledStream
from .timebox import Budget, Plan, lr_at, progress


def run_training(
    *,
    plan: Plan,
    store: CheckpointStore,
    cfg: dict,
    train_step: Callable[[int, float, list[int]], float],
    save_model: Callable,
    load_model: Callable,
    n_samples: int,
    samples_per_step: int,
    peak_lr: float,
    seed: int = 0,
    schedule: str = "cosine",
    warmup_frac: float = 0.02,
    min_ratio: float = 0.1,
    clock: Callable[[], float] = time.monotonic,
    hard_stop_at: float | None = None,
    max_steps_this_run: int | None = None,
    log: Callable[[dict], None] | None = None,
) -> dict:
    """Run (or resume) training. Returns the final state dict.

    hard_stop_at is an absolute clock() time (the per-process limit): reaching it
    ends training even if the cumulative budget has not expired, which protects
    the 1-hour rule when a crash and restart eat real time.
    """
    chash = config_hash({**cfg, "plan": plan.to_dict(), "seed": seed, "peak_lr": peak_lr})
    latest = store.latest()
    if latest is not None:
        state = store.load_state(latest)
        if state["config_hash"] != chash:
            raise RuntimeError(
                f"checkpoint {latest.name} belongs to a different configuration; "
                "refusing to resume (delete it or fix the config)"
            )
        load_model(latest)
    else:
        state = {"step": 0, "position": 0, "tokens_seen": 0, "elapsed_s": 0.0,
                 "config_hash": chash, "resumed": 0}
    if latest is not None:
        state["resumed"] = state.get("resumed", 0) + 1

    budget = Budget(plan.budget_s, plan.ckpt_every_s, clock, elapsed_s=state["elapsed_s"])
    budget.start()
    if log:
        log({"event": "start", "plan": plan.to_dict(), "step": state["step"],
             "resumed": state["resumed"], "elapsed_s": budget.elapsed()})
    stream = ShuffledStream(n_samples, seed)

    def save() -> None:
        tmp = store.begin(state["step"])
        save_model(tmp)
        state["elapsed_s"] = budget.elapsed()
        store.commit(tmp, state["step"], state)
        budget.mark_checkpoint()
        if log:
            log({"event": "checkpoint", "step": state["step"], "elapsed_s": state["elapsed_s"]})

    first_step = state["step"]
    while state["step"] < plan.steps and not budget.expired():
        if hard_stop_at is not None and clock() >= hard_stop_at:
            break
        if max_steps_this_run is not None and state["step"] - first_step >= max_steps_this_run:
            break
        p = progress(state["step"] + 1, plan.steps, budget.elapsed(), plan.budget_s)
        lr = lr_at(p, peak_lr, warmup_frac, min_ratio, schedule)
        pos = state["position"]
        idx = [stream.index(pos + k) for k in range(samples_per_step)]
        loss = train_step(state["step"], lr, idx)
        if not math.isfinite(loss):
            raise FloatingPointError(f"non-finite loss at step {state['step']}")
        state["step"] += 1
        state["position"] = pos + samples_per_step
        state["tokens_seen"] += plan.tokens_per_step
        if log:
            log({"step": state["step"], "lr": lr, "loss": loss, "progress": p,
                 "elapsed_s": budget.elapsed()})
        if budget.checkpoint_due():
            save()
    state["finished"] = state["step"] >= plan.steps
    save()
    if log:
        log({"event": "end", "finished": state["finished"], "step": state["step"],
             "tokens_seen": state["tokens_seen"], "elapsed_s": state["elapsed_s"]})
    return state
