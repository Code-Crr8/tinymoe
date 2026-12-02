"""Scoring: exact match, over-correction, loops, tokens per answer, refinement.

Prediction format (one JSON object per line, matched to records by id):
    {"id": "e001", "output": "She goes home.", "n_tokens": 7, "hit_cap": false}
Optional multi-round refinement (round 1 first):
    {"id": "e001", "rounds": [{"output": "...", "n_tokens": 7, "hit_cap": false}, ...]}
`n_tokens` is the number of generated tokens up to and including the stop token.
If it is missing, whitespace words are counted and the summary says so.
"""

from __future__ import annotations

from typing import Any

from .data import is_correct
from .stats import percentile, wilson
from .text import has_repetition_loop, levenshtein, normalize, similarity, word_count


def _rounds(pred: dict) -> list[dict]:
    if pred.get("rounds"):
        return list(pred["rounds"])
    return [{k: pred[k] for k in ("output", "n_tokens", "hit_cap") if k in pred}]


def _rate(k: int, n: int) -> dict:
    if n == 0:
        return {"k": 0, "n": 0, "rate": None, "ci": None}
    lo, hi = wilson(k, n)
    return {"k": k, "n": n, "rate": k / n, "ci": [lo, hi]}


def _judge(rec: dict, output: str, hit_cap: bool) -> dict:
    out = normalize(output)
    gold = normalize(rec["gold"])
    inp = normalize(rec["input"])
    loop = bool(hit_cap) or has_repetition_loop(out)
    correct_input = is_correct(rec)
    return {
        "exact": int(out == gold and not loop),
        "over": int(correct_input and (out != inp or loop)),
        "loop": int(loop),
        "dist": levenshtein(out, gold),
        "sim": similarity(out, gold),
    }


def score(
    records: list[dict],
    preds: dict[str, dict],
    max_rounds: int = 3,
    allow_missing: bool = False,
) -> dict[str, Any]:
    rows: list[dict] = []
    missing: list[str] = []
    tokens_reported = True
    any_rounds = False
    round_acc: dict[int, dict[str, list]] = {
        r: {"err_exact": [], "over": [], "tok": []} for r in range(1, max_rounds + 1)
    }
    cycles = non_conv = rounds_items = 0

    for rec in records:
        pred = preds.get(rec["id"])
        if pred is None:
            missing.append(rec["id"])
            continue
        rounds = _rounds(pred)
        if "output" not in rounds[0]:
            raise ValueError(f"prediction {rec['id']} has no 'output'")
        first = rounds[0]
        verdict = _judge(rec, first["output"], first.get("hit_cap", False))
        if "n_tokens" in first:
            tokens = int(first["n_tokens"])
        else:
            tokens = word_count(first["output"])
            tokens_reported = False
        row = {
            "id": rec["id"],
            "category": rec.get("category"),
            "correct_input": int(is_correct(rec)),
            "tokens": tokens,
            **verdict,
        }
        rows.append(row)

        if len(rounds) > 1:
            any_rounds = True
            rounds_items += 1
            outs = [normalize(r["output"]) for r in rounds]
            if len(rounds) >= max_rounds and outs[-1] != outs[-2]:
                non_conv += 1
            if any(
                outs[j] == outs[i] and outs[j] != outs[j - 1]
                for j in range(2, len(outs))
                for i in range(j - 1)
            ):
                cycles += 1
        for r in range(1, max_rounds + 1):
            use = rounds[: min(r, len(rounds))]
            last = use[-1]
            v = _judge(rec, last["output"], last.get("hit_cap", False))
            tok = sum(int(x.get("n_tokens", word_count(x["output"]))) for x in use)
            if row["correct_input"]:
                round_acc[r]["over"].append(v["over"])
            else:
                round_acc[r]["err_exact"].append(v["exact"])
            round_acc[r]["tok"].append(tok)

    if missing and not allow_missing:
        raise ValueError(
            f"{len(missing)} records have no prediction, e.g. {missing[:5]}"
        )

    err = [r for r in rows if not r["correct_input"]]
    cor = [r for r in rows if r["correct_input"]]
    toks = [r["tokens"] for r in rows]
    by_cat: dict[str, dict] = {}
    for r in err:
        c = r["category"] or "uncategorized"
        d = by_cat.setdefault(c, {"n": 0, "k": 0})
        d["n"] += 1
        d["k"] += r["exact"]
    for d in by_cat.values():
        d["rate"] = d["k"] / d["n"]

    summary: dict[str, Any] = {
        "n": len(rows),
        "n_error": len(err),
        "n_correct": len(cor),
        "n_missing": len(missing),
        "exact_match_errors": _rate(sum(r["exact"] for r in err), len(err)),
        "exact_match_all": _rate(sum(r["exact"] for r in rows), len(rows)),
        "over_correction": _rate(sum(r["over"] for r in cor), len(cor)),
        "loop_rate": _rate(sum(r["loop"] for r in rows), len(rows)),
        "tokens": {
            "mean": sum(toks) / len(toks) if toks else None,
            "p95": percentile(toks, 95) if toks else None,
            "source": "reported" if tokens_reported else "words (fallback)",
        },
        "char_distance_mean": (
            sum(r["dist"] for r in rows) / len(rows) if rows else None
        ),
        "similarity_mean": sum(r["sim"] for r in rows) / len(rows) if rows else None,
        "by_category": by_cat,
        "rows": rows,
    }
    if any_rounds:
        summary["rounds"] = {
            str(r): {
                "exact_match_errors": _rate(
                    sum(round_acc[r]["err_exact"]), len(round_acc[r]["err_exact"])
                ),
                "over_correction": _rate(
                    sum(round_acc[r]["over"]), len(round_acc[r]["over"])
                ),
                "tokens_mean": (
                    sum(round_acc[r]["tok"]) / len(round_acc[r]["tok"])
                    if round_acc[r]["tok"]
                    else None
                ),
            }
            for r in range(1, max_rounds + 1)
        }
        summary["refinement"] = {
            "items": rounds_items,
            "cycle_rate": _rate(cycles, rounds_items),
            "non_converged_rate": _rate(non_conv, rounds_items),
        }
    return summary
