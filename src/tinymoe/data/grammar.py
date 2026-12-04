"""Build grammar-correction training/validation data from clean sentences.

train.jsonl rows: {"id","input","gold","types"}  (types is [] for identity pairs)
val.jsonl   rows: {"id","input","gold","category","types"}  (benchmark format)

Validation sentences are chosen by hash, so a sentence is either in train (with all
its variants) or in val, never both. The private real evaluation set is only used
as a blocklist: matching sentences are dropped, and its content never steers the
error rules.
"""

from __future__ import annotations

import json
import random
from collections import Counter
from pathlib import Path
from typing import Iterable, Iterator

from tinymoe.bench.data import load_jsonl, stable_hash
from tinymoe.bench.text import normalize

from .errors import DEFAULT_WEIGHTS, compile_rules, corrupt

PROMPT = "### Incorrect:\n{input}\n### Corrected:\n"
_QUOTES = str.maketrans({"’": "'", "‘": "'", "“": '"', "”": '"',
                         "–": "-", "—": "-", " ": " "})


def make_prompt(text: str) -> str:
    return PROMPT.format(input=text)


def make_example(inp: str, gold: str) -> tuple[str, str]:
    """(prompt, target). Loss is computed on the target only; the trainer adds EOS."""
    return make_prompt(inp), gold


def clean_sentence(line: str, min_words: int = 4, max_words: int = 30) -> str | None:
    s = normalize(line.translate(_QUOTES))
    if not s or not s.isascii() or "###" in s:
        return None
    n = len(s.split())
    if n < min_words or n > max_words:
        return None
    if not s[0].isupper() or s[-1] not in ".?!" or s.isupper():
        return None
    return s


def clean_sentences(lines: Iterable[str], **kw) -> Iterator[str]:
    seen: set[int] = set()
    for line in lines:
        s = clean_sentence(line, **kw)
        if s is None:
            continue
        h = stable_hash(s.lower(), 0)
        if h in seen:
            continue
        seen.add(h)
        yield s


def _vocab(sentences: list[str]) -> set[str]:
    words: set[str] = set()
    for s in sentences:
        for w in s.lower().replace("?", " ").replace(".", " ").replace("!", " ").replace(",", " ").split():
            words.add(w)
    return words


def _eval_blocklist(path: str | None) -> set[str]:
    if not path:
        return set()
    block = set()
    for r in load_jsonl(path):
        block.add(normalize(r["input"]).lower())
        block.add(normalize(r["gold"]).lower())
    return block


def make_variants(
    sentence: str,
    seed: int,
    variants: int,
    identity_frac: float,
    n_error_probs: tuple[float, ...],
    weights: dict[str, float],
    known_words: set[str] | None,
    rules: list[dict] | None,
) -> list[tuple[str, list[str]]]:
    """Up to `variants` distinct corrupted inputs, plus one identity pair (input equals
    gold) with probability p chosen so identity pairs make up ~identity_frac of all
    examples. Identity pairs cannot repeat for one sentence, so with many variants the
    share falls toward 1 / (variants + 1) (a nominal ceiling: it is slightly exceeded
    when some sentences yield fewer distinct corruptions). Deterministic per sentence: output does not depend on
    corpus order."""
    rng = random.Random(stable_hash(sentence, seed))
    out: list[tuple[str, list[str]]] = []
    seen: set[str] = set()
    for _ in range(variants):
        n = rng.choices(range(1, len(n_error_probs) + 1), weights=n_error_probs)[0]
        res = corrupt(sentence, rng, n, weights, known_words, rules)
        if res is None or res[0] in seen:
            continue
        seen.add(res[0])
        out.append(res)
    if identity_frac > 0:
        p_identity = min(1.0, identity_frac * variants / (1.0 - identity_frac))
        if rng.random() < p_identity:
            out.append((sentence, []))
    rng.shuffle(out)
    return out


def build(
    clean_paths: list[str],
    out_dir: str,
    seed: int = 0,
    val_frac: float = 0.02,
    variants: int = 3,
    identity_frac: float = 0.22,
    n_error_probs: tuple[float, ...] = (0.6, 0.3, 0.1),
    exclude_eval: str | None = None,
    rules_path: str | None = None,
    min_words: int = 4,
    max_words: int = 30,
) -> dict:
    def lines():
        for p in clean_paths:
            with open(p, encoding="utf-8", errors="replace") as f:
                yield from f

    block = _eval_blocklist(exclude_eval)
    sents = [
        s for s in clean_sentences(lines(), min_words=min_words, max_words=max_words)
        if s.lower() not in block
    ]
    known = _vocab(sents)
    rules = compile_rules(json.loads(Path(rules_path).read_text(encoding="utf-8"))) if rules_path else None
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)

    type_counts: Counter = Counter()
    n_train = n_val = n_identity = skipped = 0
    with open(out / "train.jsonl", "w", encoding="utf-8") as ft, open(
        out / "val.jsonl", "w", encoding="utf-8"
    ) as fv:
        for k, s in enumerate(sents):
            is_val = (stable_hash(s.lower(), seed + 7919) % 1_000_000) < val_frac * 1_000_000
            vs = make_variants(s, seed, variants, identity_frac, n_error_probs,
                               DEFAULT_WEIGHTS, known, rules)
            if not vs:
                skipped += 1
                continue
            for j, (inp, types) in enumerate(vs):
                row = {"id": f"{'v' if is_val else 't'}{k:08d}_{j}", "input": inp,
                       "gold": s, "types": types}
                if is_val:
                    row["category"] = types[0] if types else "correct"
                    fv.write(json.dumps(row, ensure_ascii=False) + "\n")
                    n_val += 1
                else:
                    ft.write(json.dumps(row, ensure_ascii=False) + "\n")
                    n_train += 1
                if not types:
                    n_identity += 1
                type_counts.update(types)
    total_tags = sum(type_counts.values()) or 1
    target_total = sum(DEFAULT_WEIGHTS.values())
    stats = {
        "error_type_share": {k: round(v / total_tags, 4) for k, v in sorted(type_counts.items())},
        "error_type_target": {k: round(w / target_total, 4) for k, w in DEFAULT_WEIGHTS.items()},
        "identity_share_nominal_ceiling": 1.0 / (variants + 1),
        "sentences": len(sents),
        "skipped_no_applicable_error": skipped,
        "train_pairs": n_train,
        "val_pairs": n_val,
        "identity_share": n_identity / max(n_train + n_val, 1),
        "error_type_counts": dict(type_counts),
        "seed": seed,
    }
    (out / "stats.json").write_text(json.dumps(stats, indent=2) + "\n", encoding="utf-8", newline="\n")
    return stats


def sample_for_review(path: str, n: int, seed: int = 0) -> list[dict]:
    rows = load_jsonl(path)
    rng = random.Random(seed)
    return rng.sample(rows, min(n, len(rows)))
