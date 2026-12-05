"""Train a trunk under the one-hour rule:  python -m tinymoe.lm.train --out runs\\trunk48 ...

1. measure tokens/s on this machine (also finds a micro-batch that fits in VRAM),
2. plan the number of steps for a ~50 minute budget (saved to plan.json, reused on resume),
3. train with a progress-tied LR schedule, a checkpoint every ~5 minutes and automatic
   resume (re-run the same command), stopping at the wall-clock deadline.
Needs PyTorch. Logs go to <out>/train.jsonl in the format the web UI's Training tab reads."""
from __future__ import annotations

import argparse
import json
import math
import time
from pathlib import Path

import numpy as np
import torch

from tinymoe.train.ckpt import CheckpointStore
from tinymoe.train.logging import JsonlLog
from tinymoe.train.loop import run_training
from tinymoe.train.timebox import Plan, plan_steps, train_budget

from .config import PRESETS, ModelConfig, param_count
from .data import Windows
from .model import GPT, optimizer_groups


class Trainer:
    def __init__(self, cfg: ModelConfig, device: str, micro: int, accum: int, wd: float, seed: int):
        self.cfg, self.device, self.micro, self.accum = cfg, device, micro, accum
        torch.manual_seed(seed)
        self.model = GPT(cfg).to(device)
        self.opt = torch.optim.AdamW(optimizer_groups(self.model, wd), lr=1e-3, betas=(0.9, 0.95), eps=1e-8,
                                     fused=device.startswith("cuda"))
        self.autocast = torch.autocast(device_type="cuda", dtype=torch.bfloat16) if device.startswith("cuda") \
            else torch.autocast(device_type="cpu", enabled=False)
        self.windows: Windows | None = None

    def step(self, lr: float, indices: list[int]) -> float:
        for g in self.opt.param_groups:
            g["lr"] = lr
        self.model.train()
        total = 0.0
        chunks = [indices[i * self.micro:(i + 1) * self.micro] for i in range(self.accum)]
        for ch in chunks:
            x, y = self.windows.batch(ch)
            x = torch.from_numpy(x).to(self.device, non_blocking=True)
            y = torch.from_numpy(y).to(self.device, non_blocking=True)
            with self.autocast:
                _, loss = self.model(x, y)
            (loss / self.accum).backward()
            total += float(loss.detach())
        torch.nn.utils.clip_grad_norm_(self.model.parameters(), 1.0)
        self.opt.step()
        self.opt.zero_grad(set_to_none=True)
        return total / self.accum

    @torch.no_grad()
    def evaluate(self, val: Windows, n_windows: int = 128, batch: int = 16) -> float:
        self.model.eval()
        idx = list(range(min(n_windows, len(val))))
        losses = []
        for i in range(0, len(idx), batch):
            x, y = val.batch(idx[i:i + batch])
            x = torch.from_numpy(x).to(self.device)
            y = torch.from_numpy(y).to(self.device)
            with self.autocast:
                _, loss = self.model(x, y)
            losses.append(float(loss))
        return sum(losses) / len(losses)

    def save(self, d: Path) -> None:
        torch.save(self.model.state_dict(), d / "model.pt")
        torch.save(self.opt.state_dict(), d / "optim.pt")
        rng = {"cpu": torch.get_rng_state()}
        if self.device.startswith("cuda"):
            rng["cuda"] = torch.cuda.get_rng_state()
        torch.save(rng, d / "rng.pt")

    def load(self, d: Path) -> None:
        self.model.load_state_dict(torch.load(d / "model.pt", map_location=self.device, weights_only=True))
        self.opt.load_state_dict(torch.load(d / "optim.pt", map_location=self.device, weights_only=True))
        rng = torch.load(d / "rng.pt", weights_only=True)
        torch.set_rng_state(rng["cpu"])
        if "cuda" in rng:
            torch.cuda.set_rng_state(rng["cuda"].cpu())


def _try_micro(cfg, device, train, micro, tokens_per_step, wd, steps):
    accum = max(1, tokens_per_step // (micro * cfg.ctx))
    t = Trainer(cfg, device, micro, accum, wd, seed=0)
    t.windows = train
    idx = list(range(micro * accum))
    try:
        for _ in range(2):                             # warm-up
            t.step(1e-4, idx)
        if device.startswith("cuda"):
            torch.cuda.synchronize()
            torch.cuda.reset_peak_memory_stats()
        t0 = time.perf_counter()
        for _ in range(steps):
            t.step(1e-4, idx)
        if device.startswith("cuda"):
            torch.cuda.synchronize()
        dt = time.perf_counter() - t0
        peak = torch.cuda.max_memory_allocated() / 2**30 if device.startswith("cuda") else 0.0
        return {"micro": micro, "accum": accum, "tokens_per_step": micro * accum * cfg.ctx,
                "tok_per_s": steps * micro * accum * cfg.ctx / dt, "peak_vram_gb": peak, "seconds": dt}
    finally:
        del t
        if device.startswith("cuda"):
            torch.cuda.empty_cache()


def measure(cfg, device, train: Windows, micro: int, tokens_per_step: int, wd: float, steps: int = 4,
            vram_fraction: float = 0.75):
    """Try micro-batch sizes and keep the FASTEST that stays well inside free VRAM. Near the
    limit Windows starts spilling to system memory and speed collapses (3,000 instead of 80,000
    tokens/s was seen at 8.5 of 8.9 GB), so a batch that merely fits is not good enough."""
    limit = vram_fraction * torch.cuda.mem_get_info()[0] / 2**30 if device.startswith("cuda") else float("inf")
    results, tried = [], []
    for mb in sorted({micro, 32, 24, 16, 12, 8, 4, 2, 1}, reverse=True):
        if mb > micro:
            continue
        try:
            r = _try_micro(cfg, device, train, mb, tokens_per_step, wd, steps)
        except torch.cuda.OutOfMemoryError:
            tried.append((mb, "out of memory"))
            continue
        tried.append((mb, f"{r['tok_per_s']:.0f} tok/s, {r['peak_vram_gb']:.1f} GB"))
        if r["peak_vram_gb"] <= limit:
            results.append(r)
    if not results:
        raise RuntimeError(f"no micro-batch fits within {limit:.1f} GB of VRAM: {tried}")
    best = max(results, key=lambda r: (r["tok_per_s"], r["micro"]))
    best["tried"] = [f"micro-batch {mb}: {msg}" for mb, msg in tried]
    return best


def main(argv=None) -> int:
    return _run(argv)


def _run(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--data", required=True, help="train .bin from tinymoe.lm.prepare")
    ap.add_argument("--val", required=True, help="validation .bin")
    ap.add_argument("--out", required=True, help="run folder (checkpoints, logs, plan)")
    ap.add_argument("--preset", default="48m", choices=sorted(PRESETS))
    ap.add_argument("--ctx", type=int, help="override the preset context length")
    ap.add_argument("--micro-batch", type=int, default=32)
    ap.add_argument("--tokens-per-step", type=int, default=65536)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--wd", type=float, default=0.1)
    ap.add_argument("--budget-s", type=float, default=3000.0, help="training seconds (default 50 min)")
    ap.add_argument("--process-limit-s", type=float, default=3420.0, help="hard limit for this process (57 min)")
    ap.add_argument("--ckpt-every-s", type=float, default=300.0)
    ap.add_argument("--reserve-s", type=float, default=240.0, help="seconds kept free at the end for the last checkpoint and evaluation")
    ap.add_argument("--stop-margin-s", type=float, default=120.0, help="stop this long before the process limit")
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--max-steps-this-run", type=int, help="stop this process after N steps (used to test resume)")
    ap.add_argument("--bench-only", action="store_true", help="measure throughput, print the plan, stop")
    ap.add_argument("--fresh", action="store_true", help="ignore an existing plan (measure again)")
    a = ap.parse_args(argv)

    t_start = time.monotonic()
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    cfg = PRESETS[a.preset]
    if a.ctx:
        cfg = ModelConfig(**{**cfg.to_dict(), "ctx": a.ctx})
    train, val = Windows(a.data, cfg.ctx), Windows(a.val, cfg.ctx)
    try:
        return _train(a, cfg, train, val, out, t_start)
    finally:
        train.close()
        val.close()


def _train(a, cfg, train, val, out, t_start) -> int:
    log = JsonlLog(out / "train.jsonl")
    print(f"{a.preset}: {param_count(cfg) / 1e6:.1f}M parameters, ctx {cfg.ctx}, "
          f"{len(train)} train windows ({len(train) * cfg.ctx / 1e6:.1f}M tokens), device {a.device}", flush=True)

    plan_file = out / "plan.json"
    if plan_file.exists() and not a.fresh and not a.bench_only:
        saved = json.loads(plan_file.read_text(encoding="utf-8"))
        plan, micro, accum = Plan(**saved["plan"]), saved["micro"], saved["accum"]
        print(f"resuming with the saved plan: {plan.steps} steps", flush=True)
    else:
        print("measuring throughput ...", flush=True)
        m = measure(cfg, a.device, train, a.micro_batch, a.tokens_per_step, a.wd)
        startup = time.monotonic() - t_start
        budget = train_budget(a.process_limit_s, startup, a.reserve_s, a.budget_s)
        plan = plan_steps(m["tok_per_s"], m["tokens_per_step"], budget, a.ckpt_every_s,
                          ckpt_write_s=min(4.0, 0.2 * a.ckpt_every_s), eval_s=min(30.0, 0.05 * budget))
        micro, accum = m["micro"], m["accum"]
        for line in m["tried"]:
            print("  tried " + line, flush=True)
        print(f"  {m['tok_per_s']:.0f} tokens/s, micro-batch {micro} x accum {accum}, peak VRAM {m['peak_vram_gb']:.1f} GB\n"
              f"  plan: {plan.steps} steps x {plan.tokens_per_step} tokens = {plan.tokens_total / 1e6:.0f}M tokens "
              f"in {plan.budget_s / 60:.0f} min", flush=True)
        (out / "bench.json").write_text(json.dumps(m, indent=2), encoding="utf-8")
        if a.bench_only:
            return 0
        plan_file.write_text(json.dumps({"plan": plan.to_dict(), "micro": micro, "accum": accum}, indent=2), encoding="utf-8")
    if plan.tokens_total > 40 * param_count(cfg):
        print("note: more than 40 tokens per parameter; extra tokens help less than a bigger model would", flush=True)

    tr = Trainer(cfg, a.device, micro, accum, a.wd, a.seed)
    tr.windows = train
    last_eval = {"v": None}

    def save_model(d: Path) -> None:
        tr.save(d)
        v = tr.evaluate(val)
        last_eval["v"] = v
        log({"event": "eval", "val_loss": v, "val_ppl": math.exp(min(v, 20))})

    store = CheckpointStore(out / "ckpt", keep=2)
    state = run_training(
        plan=plan, store=store, cfg={"model": cfg.to_dict(), "micro": micro, "accum": accum, "wd": a.wd},
        train_step=lambda step, lr, idx: tr.step(lr, idx), save_model=save_model, load_model=tr.load,
        n_samples=len(train), samples_per_step=micro * accum, peak_lr=a.lr, seed=a.seed,
        hard_stop_at=t_start + a.process_limit_s - a.stop_margin_s,
        max_steps_this_run=a.max_steps_this_run, log=log)
    print(f"stopped at step {state['step']}/{plan.steps}, {state['tokens_seen'] / 1e6:.0f}M tokens, "
          f"val loss {last_eval['v']}; finished={state['finished']}", flush=True)
    if state["finished"]:
        torch.save({"cfg": cfg.to_dict(), "state": {k: v.to(torch.bfloat16) for k, v in tr.model.state_dict().items()}},
                   out / "final_bf16.pt")
        print(f"saved {out / 'final_bf16.pt'}", flush=True)
    else:
        print("not finished: run the same command again to resume.", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
