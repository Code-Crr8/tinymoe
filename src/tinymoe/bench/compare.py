"""Pre-registered comparison of two scored runs (A = candidate, B = reference).

Rule, fixed before any real run:
  1. Metric 1: exact match on inputs that contain an error (higher is better).
  2. Metric 2: over-correction rate on already-correct inputs (lower is better).
  3. Each metric is judged by a paired bootstrap CI of (A - B). A difference is
     "real" only if that CI excludes 0; otherwise it is inconclusive.
  4. Verdict: A_better / A_worse / mixed / inconclusive. Inconclusive means the
     next tie-break (perplexity, synthetic validation, or your call) decides.
  5. loop_defect is raised if A loops clearly more often than B.
"""

from __future__ import annotations

from typing import Any

from .stats import paired_bootstrap_diff


def _aligned(a: dict, b: dict, key: str, correct_input: int):
    ra = {r["id"]: r for r in a["rows"] if r["correct_input"] == correct_input}
    rb = {r["id"]: r for r in b["rows"] if r["correct_input"] == correct_input}
    if set(ra) != set(rb):
        raise ValueError("runs cover different records; compare on the same data")
    ids = sorted(ra)
    return [ra[i][key] for i in ids], [rb[i][key] for i in ids]


def _judge(diff: tuple[float, float, float], higher_is_better: bool) -> int:
    d, lo, hi = diff
    if lo > 0:
        return 1 if higher_is_better else -1
    if hi < 0:
        return -1 if higher_is_better else 1
    return 0


def compare(a: dict, b: dict, n_boot: int = 2000, seed: int = 0) -> dict[str, Any]:
    ea, eb = _aligned(a, b, "exact", 0)
    oa, ob = _aligned(a, b, "over", 1)
    la = [r["loop"] for r in sorted(a["rows"], key=lambda r: r["id"])]
    lb = [r["loop"] for r in sorted(b["rows"], key=lambda r: r["id"])]

    em = paired_bootstrap_diff(ea, eb, n_boot, seed) if ea else (0.0, 0.0, 0.0)
    oc = paired_bootstrap_diff(oa, ob, n_boot, seed) if oa else (0.0, 0.0, 0.0)
    lp = paired_bootstrap_diff(la, lb, n_boot, seed) if la else (0.0, 0.0, 0.0)

    em_j = _judge(em, True) if ea else 0
    oc_j = _judge(oc, False) if oa else 0
    if em_j == 1 and oc_j >= 0:
        verdict = "A_better"
    elif em_j == -1 and oc_j <= 0:
        verdict = "A_worse"
    elif em_j == 0 and oc_j == 1:
        verdict = "A_better"
    elif em_j == 0 and oc_j == -1:
        verdict = "A_worse"
    elif em_j != 0 and oc_j != 0:
        verdict = "mixed"
    else:
        verdict = "inconclusive"
    return {
        "verdict": verdict,
        "exact_match_errors_diff": {"diff": em[0], "ci": [em[1], em[2]], "judged": em_j},
        "over_correction_diff": {"diff": oc[0], "ci": [oc[1], oc[2]], "judged": oc_j},
        "loop_rate_diff": {"diff": lp[0], "ci": [lp[1], lp[2]]},
        "loop_defect": lp[1] > 0,
        "n_error": len(ea),
        "n_correct": len(oa),
    }
