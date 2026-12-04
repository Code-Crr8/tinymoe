"""Run a real model on benchmark items and score it (standard library only).

    python -m tinymoe.bench run   --items X.jsonl --out preds.jsonl --backend ollama --model NAME
    python -m tinymoe.bench suite --model NAME [--scale small|full] [--only memory reasoning ...]

`run` reads any items file the generators write (memory, reasoning, translation, Next.js,
tool-calling steps) or a grammar eval file, sends each prompt to a local model server with
greedy decoding, and writes predictions the scorers read: {"id", "output", "n_tokens",
"hit_cap"}. It resumes: ids already in the output file are skipped. `suite` generates the
same fixed items for every model (fixed seeds, so runs are paired), runs them, scores them
and writes the score files the web UI loads.

Backends: `ollama` (POST /api/generate) and `openai` (any server with /v1/completions:
llama.cpp server, LM Studio, vLLM). Both are plain HTTP to your own machine.
"""
from __future__ import annotations

import json
import sys
import time
import urllib.error
import urllib.request
from dataclasses import dataclass
from pathlib import Path

from tinymoe.data.grammar import PROMPT as GRAMMAR_PROMPT


import threading

STOP = threading.Event()  # set by the local helper to stop a run between items


class RunError(RuntimeError):
    pass


@dataclass
class Gen:
    text: str
    n_tokens: int
    hit_cap: bool


# ---------------------------------------------------------------- backends

def _post(url: str, payload: dict, timeout: float, headers: dict | None = None,
          retries: int = 3) -> dict:
    data = json.dumps(payload).encode("utf-8")
    hdr = {"Content-Type": "application/json"}
    hdr.update(headers or {})
    last: Exception | None = None
    for attempt in range(retries):
        try:
            req = urllib.request.Request(url, data=data, headers=hdr, method="POST")
            with urllib.request.urlopen(req, timeout=timeout) as r:
                return json.loads(r.read().decode("utf-8"))
        except (urllib.error.URLError, TimeoutError, ConnectionError, json.JSONDecodeError) as e:
            last = e
            time.sleep(min(2 ** attempt, 8))
    raise RunError(f"{url} failed after {retries} tries: {last}")


class OllamaBackend:
    def __init__(self, model: str, host: str = "http://localhost:11434", raw: bool = True,
                 num_ctx: int = 4096, timeout: float = 600):
        self.model, self.host, self.raw, self.num_ctx, self.timeout = model, host.rstrip("/"), raw, num_ctx, timeout

    def generate(self, prompt: str, max_tokens: int, stop: list[str]) -> Gen:
        opts = {"temperature": 0, "seed": 0, "num_predict": max_tokens, "num_ctx": self.num_ctx}
        if stop:
            opts["stop"] = stop
        r = _post(f"{self.host}/api/generate",
                  {"model": self.model, "prompt": prompt, "raw": self.raw, "stream": False,
                   "options": opts}, self.timeout)
        if "error" in r:
            raise RunError(f"ollama: {r['error']}")
        n = int(r.get("eval_count", 0)) or len((r.get("response") or "").split())
        return Gen(r.get("response") or "", n, r.get("done_reason") == "length")


class OpenAIBackend:
    def __init__(self, model: str, host: str = "http://localhost:8080", api_key: str | None = None,
                 timeout: float = 600):
        host = host.rstrip("/")
        if host.endswith("/v1"):  # accept "http://host:8080/v1" as well as "http://host:8080"
            host = host[:-3]
        self.model, self.host, self.timeout = model, host, timeout
        self.headers = {"Authorization": f"Bearer {api_key}"} if api_key else {}

    def generate(self, prompt: str, max_tokens: int, stop: list[str]) -> Gen:
        body = {"model": self.model, "prompt": prompt, "max_tokens": max_tokens, "temperature": 0}
        if stop:
            body["stop"] = stop
        r = _post(f"{self.host}/v1/completions", body, self.timeout, self.headers)
        try:
            ch = r["choices"][0]
        except (KeyError, IndexError):
            raise RunError(f"unexpected reply: {str(r)[:200]}")
        text = ch.get("text") or ""
        n = int((r.get("usage") or {}).get("completion_tokens", 0)) or len(text.split())
        return Gen(text, n, ch.get("finish_reason") == "length")


def make_backend(name: str, model: str, host: str | None, raw: bool, num_ctx: int, api_key: str | None = None):
    if name == "ollama":
        return OllamaBackend(model, host or "http://localhost:11434", raw=raw, num_ctx=num_ctx)
    if name == "openai":
        import os
        key = api_key or os.environ.get("TINYMOE_API_KEY") or os.environ.get("OPENAI_API_KEY")
        return OpenAIBackend(model, host or "http://localhost:8080", api_key=key)
    raise RunError(f"unknown backend {name!r}")


# ---------------------------------------------------------------- items

def read_items(path: str | Path) -> list[dict]:
    out = []
    with open(path, encoding="utf-8") as f:
        for n, line in enumerate(f, 1):
            line = line.strip()
            if line:
                try:
                    out.append(json.loads(line))
                except json.JSONDecodeError as e:
                    raise RunError(f"{path}:{n}: invalid JSON ({e})")
    return out


def prompt_of(item: dict) -> str:
    if "prompt" in item:
        return item["prompt"]
    if "input" in item:  # a grammar eval file: build the training-format prompt
        return GRAMMAR_PROMPT.format(input=item["input"])
    raise RunError(f"item {item.get('id')!r} has neither 'prompt' nor 'input'")


def profile(item: dict) -> tuple[int, list[str]]:
    """Default (max_tokens, stop) for an item, by the benchmark it comes from."""
    if "expected_path" in item:                      # Next.js: a whole file
        return 1500, []
    if "needles" in item:                            # memory: a short value
        return 24, ["\n"]
    if "family" in item and "k" in item:             # reasoning
        return (256, []) if item.get("format") == "cot" else (32, ["\n"])
    if "lang" in item and "direction" in item:       # translation
        return 64, ["\n"]
    if "step_kind" in item:                          # tool calling
        return 80, ["\n"]
    return 128, ["\n"]                               # grammar and anything else


def sample(items: list[dict], limit: int | None) -> list[dict]:
    """Evenly spaced subset, so a quick run still covers every cell."""
    if not limit or limit >= len(items):
        return items
    step = len(items) / limit
    return [items[int(i * step)] for i in range(limit)]


# ---------------------------------------------------------------- run

def run_items(items: list[dict], out_path: str | Path, backend, *, max_tokens: int | None = None,
              stop: list[str] | None = None, limit: int | None = None, quiet: bool = False) -> int:
    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    done: set[str] = set()
    if out_path.exists():
        for r in read_items(out_path):
            done.add(r["id"])
    todo = [it for it in sample(items, limit) if it["id"] not in done]
    t0 = time.time()
    n_new = 0
    with open(out_path, "a", encoding="utf-8", newline="\n") as f:
        for i, it in enumerate(todo, 1):
            if STOP.is_set():
                raise RunError("stopped by user (finished items are kept; retry resumes)")
            mt, st = profile(it)
            g = backend.generate(prompt_of(it), max_tokens or mt, stop if stop is not None else st)
            f.write(json.dumps({"id": it["id"], "output": g.text, "n_tokens": g.n_tokens,
                                "hit_cap": g.hit_cap}, ensure_ascii=False) + "\n")
            f.flush()
            n_new += 1
            if not quiet and (i % 10 == 0 or i == len(todo)):
                el = time.time() - t0
                eta = el / i * (len(todo) - i)
                print(f"  {i}/{len(todo)} done, {el:0.0f}s elapsed, about {eta:0.0f}s left", flush=True)
    return n_new


# ---------------------------------------------------------------- suite

SCALES = {
    "small": {"memory": ["--n", "1"], "reasoning": ["--n", "2"], "toolcall": ["--n", "2"],
              "nextjs": ["--n", "1"], "translate": ["--n", "2"]},
    "full": {k: [] for k in ("memory", "reasoning", "toolcall", "nextjs", "translate")},
}
ORDER = ["translate", "reasoning", "memory", "toolcall", "nextjs"]


def _slug(s: str) -> str:
    return "".join(c if c.isalnum() or c in "-_." else "-" for c in s).strip("-") or "model"


def _headline(name: str, s: dict) -> tuple[str, dict]:
    if name == "translate":
        return "exact match", s["exact"]
    if name == "nextjs":
        return "pass rate", s["pass"]
    return "accuracy", s["overall"]


def summarize(out_dir: str | Path) -> list[dict]:
    """Headline number of every score file in a results folder."""
    rows = []
    for name in ORDER:
        f = Path(out_dir) / f"{name}.score.json"
        try:  # the file may be mid-write or briefly locked while a run is going
            label, m = _headline(name, json.loads(f.read_text(encoding="utf-8")))
        except (OSError, ValueError, KeyError):
            continue
        rows.append({"name": name, "label": label, "rate": m["rate"], "lo": m["ci"][0],
                     "hi": m["ci"][1], "n": m["n"]})
    return rows


def suite(a) -> int:
    from tinymoe.bench import cli

    run_id = a.run_id or _slug(a.model)
    data_dir = Path(a.data_dir) / a.scale
    out_dir = Path(a.out_dir) / run_id
    data_dir.mkdir(parents=True, exist_ok=True)
    out_dir.mkdir(parents=True, exist_ok=True)
    names = [n for n in ORDER if n in (a.only or ORDER)]
    backend = make_backend(a.backend, a.model, a.host, not a.chat, a.num_ctx, getattr(a, "api_key", None))
    rows = []
    for name in names:
        items_path = data_dir / f"{name}.jsonl"
        run_path = items_path
        if not items_path.exists():
            extra = SCALES[a.scale][name]
            if name == "toolcall":
                run_path = data_dir / "toolcall.steps.jsonl"
                cli.main(["toolcall-gen", "--out", str(items_path), "--steps-out", str(run_path), *extra])
            else:
                cli.main([f"{name}-gen", "--out", str(items_path), *extra])
        elif name == "toolcall":
            run_path = data_dir / "toolcall.steps.jsonl"
        items = read_items(run_path)
        pred = out_dir / f"{name}.pred.jsonl"
        print(f"[{name}] {len(items)} items -> {pred}", flush=True)
        run_items(items, pred, backend, max_tokens=a.max_tokens,
                  stop=[] if a.no_stop else (a.stop or None), limit=a.limit)
        score = out_dir / f"{name}.score.json"
        argv = [f"{name}-score", "--pred", str(pred), "--run-id", run_id, "--out-json", str(score)]
        argv += ["--steps", str(run_path)] if name == "toolcall" else ["--items", str(items_path)]
        if a.limit:
            argv.append("--allow-missing")
        cli.main(argv)
        if score.exists():
            label, m = _headline(name, json.loads(score.read_text(encoding="utf-8")))
            rows.append((name, label, m))
    print(f"\nResults for {run_id} (95% intervals) - score files are in {out_dir}")
    for name, label, m in rows:
        lo, hi = m["ci"]
        print(f"  {name:<10} {label:<11} {m['rate'] * 100:5.1f}%   [{lo * 100:4.1f}, {hi * 100:4.1f}]   n={m['n']}")
    print(f"Load the *.score.json files in the matching tab of ui/index.html.")
    return 0


def add_parsers(sub) -> None:
    def common(p):
        p.add_argument("--backend", choices=["ollama", "openai"], default="ollama")
        p.add_argument("--model", required=True, help="model name as the server knows it")
        p.add_argument("--host", help="server address (default: localhost, port by backend)")
        p.add_argument("--chat", action="store_true",
                       help="ollama only: let the server apply the model's chat template (instruct models); default is raw text")
        p.add_argument("--num-ctx", type=int, default=4096, help="ollama context window")
        p.add_argument("--max-tokens", type=int, help="override the per-benchmark default")
        p.add_argument("--stop", nargs="*", help="override the stop strings")
        p.add_argument("--no-stop", action="store_true", help="do not stop at a newline")
        p.add_argument("--limit", type=int, help="run an evenly spaced subset of N items per benchmark")

    p = sub.add_parser("run", help="run a model server on an items file and write predictions")
    p.add_argument("--items", required=True)
    p.add_argument("--out", required=True)
    common(p)
    p.set_defaults(fn=cmd_run)
    p = sub.add_parser("suite", help="generate items, run a model, score everything, write score files")
    common(p)
    p.add_argument("--scale", choices=["small", "full"], default="small")
    p.add_argument("--only", nargs="+", choices=ORDER)
    p.add_argument("--run-id", help="default: the model name")
    p.add_argument("--data-dir", default="data/bench")
    p.add_argument("--out-dir", default="results")
    p.set_defaults(fn=suite)


def cmd_run(a) -> int:
    backend = make_backend(a.backend, a.model, a.host, not a.chat, a.num_ctx)
    items = read_items(a.items)
    n = run_items(items, a.out, backend, max_tokens=a.max_tokens,
                  stop=[] if a.no_stop else (a.stop or None), limit=a.limit)
    print(f"wrote {n} new predictions to {a.out}")
    return 0
