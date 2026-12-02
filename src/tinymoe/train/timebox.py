"""Step planning, progress-tied LR schedule, and the cumulative time budget.

Rules this module implements:
  * steps are computed from MEASURED throughput for a ~50 minute budget;
  * the LR schedule follows progress = max(step/planned_steps, elapsed/budget), so
    it always finishes decaying whichever limit is reached first;
  * elapsed training time is cumulative across resumes (stored in checkpoints).
"""

from __future__ import annotations

import math
import time
from dataclasses import asdict, dataclass
from typing import Callable


@dataclass(frozen=True)
class Plan:
    steps: int
    tokens_per_step: int
    tokens_total: int
    budget_s: float
    ckpt_every_s: float
    n_ckpts: int
    margin: float
    tok_per_s: float

    def to_dict(self) -> dict:
        return asdict(self)


def plan_steps(
    tok_per_s: float,
    tokens_per_step: int,
    budget_s: float = 3000.0,
    ckpt_every_s: float = 300.0,
    ckpt_write_s: float = 3.0,
    eval_s: float = 0.0,
    margin: float = 0.92,
) -> Plan:
    """steps = floor(margin * tok_per_s * (budget - checkpoint writes - evals) / tokens_per_step)."""
    for name, v in (("tok_per_s", tok_per_s), ("tokens_per_step", tokens_per_step),
                    ("budget_s", budget_s), ("ckpt_every_s", ckpt_every_s)):
        if v <= 0:
            raise ValueError(f"{name} must be positive, got {v}")
    if not 0 < margin <= 1:
        raise ValueError("margin must be in (0, 1]")
    n_ckpts = int(budget_s // ckpt_every_s)
    usable = budget_s - n_ckpts * ckpt_write_s - eval_s
    if usable <= 0:
        raise ValueError("budget is smaller than checkpoint and eval overhead")
    steps = math.floor(margin * tok_per_s * usable / tokens_per_step)
    if steps < 1:
        raise ValueError("budget too small for even one step at this throughput")
    return Plan(steps, int(tokens_per_step), steps * int(tokens_per_step), budget_s,
                ckpt_every_s, n_ckpts, margin, tok_per_s)


def train_budget(
    process_limit_s: float = 3420.0,
    startup_s: float = 0.0,
    reserve_s: float = 240.0,
    target_s: float = 3000.0,
) -> float:
    """Training seconds available inside a hard per-process limit (default 57 min):
    the target, shrunk if startup was slow, always leaving `reserve_s` for the final
    checkpoint and evaluation."""
    avail = process_limit_s - startup_s - reserve_s
    if avail <= 0:
        raise ValueError("no time left for training after startup and reserve")
    return min(target_s, avail)


def progress(steps_done: float, total_steps: int, elapsed_s: float, budget_s: float) -> float:
    """Fraction of the run completed, by whichever limit is closer. Not clamped."""
    return max(steps_done / total_steps, elapsed_s / budget_s)


def lr_at(
    p: float,
    peak: float,
    warmup_frac: float = 0.02,
    min_ratio: float = 0.1,
    schedule: str = "cosine",
    decay_frac: float = 0.2,
) -> float:
    """LR at progress p in [0, 1]. Linear warmup, then cosine decay to min_ratio*peak,
    or ('wsd') constant followed by a linear decay over the last decay_frac."""
    p = min(max(p, 0.0), 1.0)
    if warmup_frac > 0 and p < warmup_frac:
        return peak * p / warmup_frac
    if schedule == "cosine":
        q = (p - warmup_frac) / (1.0 - warmup_frac) if warmup_frac < 1 else 1.0
        return peak * (min_ratio + (1 - min_ratio) * 0.5 * (1 + math.cos(math.pi * q)))
    if schedule == "wsd":
        start = 1.0 - decay_frac
        if p <= start:
            return peak
        return peak * (1 - (1 - min_ratio) * (p - start) / decay_frac)
    raise ValueError(f"unknown schedule {schedule!r}")


class Budget:
    """Cumulative training-time budget with an injectable clock (for tests)."""

    def __init__(
        self,
        budget_s: float,
        ckpt_every_s: float = 300.0,
        clock: Callable[[], float] = time.monotonic,
        elapsed_s: float = 0.0,
    ):
        self.budget_s = budget_s
        self.ckpt_every_s = ckpt_every_s
        self.clock = clock
        self._base = elapsed_s
        self._t0: float | None = None
        self._last_ckpt = elapsed_s

    def start(self) -> None:
        self._t0 = self.clock()

    def elapsed(self) -> float:
        return self._base + (0.0 if self._t0 is None else self.clock() - self._t0)

    def remaining(self) -> float:
        return self.budget_s - self.elapsed()

    def expired(self) -> bool:
        return self.elapsed() >= self.budget_s

    def checkpoint_due(self) -> bool:
        return self.elapsed() - self._last_ckpt >= self.ckpt_every_s

    def mark_checkpoint(self) -> None:
        self._last_ckpt = self.elapsed()
