"""Eval data: JSONL IO, validation, deterministic split, test lock, leakage check.

Record format (one JSON object per line):
    {"id": "e001", "input": "She go home.", "gold": "She goes home.",
     "category": "agreement"}            # category is optional
A record is "already correct" when normalize(input) == normalize(gold).
"""

from __future__ import annotations

import hashlib
import json
import re
from datetime import datetime, timezone
from pathlib import Path
from typing import Iterable, Iterator

from .stats import ci_halfwidth
from .text import normalize

REQUIRED = ("id", "input", "gold")
_SENT = re.compile(r"(?<=[.!?])\s+")


def load_jsonl(path: str | Path) -> list[dict]:
    out = []
    with open(path, encoding="utf-8") as f:
        for lineno, line in enumerate(f, 1):
            line = line.strip()
            if not line:
                continue
            try:
                out.append(json.loads(line))
            except json.JSONDecodeError as e:
                raise ValueError(f"{path}:{lineno}: invalid JSON ({e})") from e
    return out


def write_jsonl(path: str | Path, rows: Iterable[dict]) -> None:
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")


def is_correct(rec: dict) -> bool:
    return normalize(rec["input"]) == normalize(rec["gold"])


def validate(records: list[dict]) -> tuple[list[str], dict]:
    """Return (problems, summary). Any problem should block scoring."""
    problems: list[str] = []
    seen_ids: set[str] = set()
    seen_inputs: dict[str, str] = {}
    for i, r in enumerate(records):
        for key in REQUIRED:
            if key not in r or not isinstance(r[key], str) or not r[key].strip():
                problems.append(f"record {i}: missing or empty '{key}'")
        if any(k not in r for k in REQUIRED):
            continue
        if r["id"] in seen_ids:
            problems.append(f"duplicate id: {r['id']}")
        seen_ids.add(r["id"])
        key = normalize(r["input"]).lower()
        if key in seen_inputs:
            problems.append(f"duplicate input: {r['id']} repeats {seen_inputs[key]}")
        seen_inputs[key] = r["id"]
        if "category" in r and not isinstance(r["category"], str):
            problems.append(f"{r['id']}: category must be a string")
    good = [r for r in records if all(k in r for k in REQUIRED)]
    n_correct = sum(is_correct(r) for r in good)
    n_error = len(good) - n_correct
    summary = {
        "n": len(records),
        "n_error": n_error,
        "n_correct": n_correct,
        "ci_halfwidth_exact_match": ci_halfwidth(n_error),
        "ci_halfwidth_over_correction": ci_halfwidth(n_correct),
    }
    return problems, summary


def stable_hash(text: str, seed: int) -> int:
    return int(hashlib.sha256(f"{seed}:{text}".encode()).hexdigest()[:16], 16)


def split_records(
    records: list[dict], dev_frac: float = 0.3, seed: int = 0
) -> tuple[list[dict], list[dict]]:
    """Deterministic dev/test split, stratified by correct/incorrect.
    Records sharing the same gold sentence always land in the same split."""
    groups: dict[str, list[dict]] = {}
    for r in records:
        groups.setdefault(normalize(r["gold"]).lower(), []).append(r)
    by_class: dict[bool, list] = {True: [], False: []}
    for key, rs in groups.items():
        cls = all(is_correct(r) for r in rs)
        by_class[cls].append((stable_hash(key, seed), key, rs))
    dev: list[dict] = []
    test: list[dict] = []
    for items in by_class.values():
        items.sort(key=lambda t: (t[0], t[1]))
        target = round(sum(len(rs) for _, _, rs in items) * dev_frac)
        got = 0
        for _, _, rs in items:
            if got < target:
                dev.extend(rs)
                got += len(rs)
            else:
                test.extend(rs)
    dev.sort(key=lambda r: r["id"])
    test.sort(key=lambda r: r["id"])
    return dev, test


def sha256_file(path: str | Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def _lock_path(path: str | Path) -> Path:
    return Path(str(path) + ".lock.json")


def _usage_path(path: str | Path) -> Path:
    return Path(str(path) + ".usage.jsonl")


def lock_file(path: str | Path) -> dict:
    manifest = {
        "file": Path(path).name,
        "sha256": sha256_file(path),
        "n": len(load_jsonl(path)),
        "locked_at": datetime.now(timezone.utc).isoformat(),
    }
    _lock_path(path).write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    return manifest


def verify_lock(path: str | Path) -> dict:
    lp = _lock_path(path)
    if not lp.exists():
        raise PermissionError(f"{path} is not locked; run the 'lock' command first")
    manifest = json.loads(lp.read_text(encoding="utf-8"))
    if manifest["sha256"] != sha256_file(path):
        raise PermissionError(f"{path} changed after it was locked")
    return manifest


def log_test_use(path: str | Path, run_id: str) -> int:
    """Append a usage record and return how many times the test set was scored."""
    up = _usage_path(path)
    with open(up, "a", encoding="utf-8") as f:
        f.write(
            json.dumps({"run_id": run_id, "at": datetime.now(timezone.utc).isoformat()})
            + "\n"
        )
    return sum(1 for _ in open(up, encoding="utf-8"))


def overlap_check(
    records: list[dict], corpus_lines: Iterable[str], n: int = 13
) -> list[str]:
    """Return ids of records whose input or gold appears in the corpus.
    Sentences shorter than n words match as whole sentences; longer ones match
    on any shared n-word window. Case-insensitive, whitespace-normalized."""
    exact: dict[str, set[str]] = {}
    grams: dict[tuple, set[str]] = {}
    for r in records:
        for field in ("input", "gold"):
            s = normalize(r[field]).lower()
            w = s.split()
            if len(w) < n:
                exact.setdefault(s, set()).add(r["id"])
            else:
                for i in range(len(w) - n + 1):
                    grams.setdefault(tuple(w[i : i + n]), set()).add(r["id"])
    hits: set[str] = set()
    for line in corpus_lines:
        for sent in _SENT.split(line):
            s = normalize(sent).lower()
            if not s:
                continue
            if s in exact:
                hits |= exact[s]
            w = s.split()
            if len(w) >= n:
                for i in range(len(w) - n + 1):
                    g = tuple(w[i : i + n])
                    if g in grams:
                        hits |= grams[g]
    return sorted(hits)


def iter_corpus_lines(paths: list[str]) -> Iterator[str]:
    for p in paths:
        with open(p, encoding="utf-8", errors="replace") as f:
            for line in f:
                yield line
