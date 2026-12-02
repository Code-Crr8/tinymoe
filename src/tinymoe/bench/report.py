"""Human-readable output and the running results matrix."""

from __future__ import annotations

import csv
from datetime import datetime, timezone
from pathlib import Path


def _fmt(rate: dict | None) -> str:
    if not rate or rate.get("rate") is None:
        return "n/a"
    lo, hi = rate["ci"]
    return f"{rate['rate']*100:.1f}% [{lo*100:.1f}, {hi*100:.1f}] (n={rate['n']})"


def to_markdown(summary: dict, title: str = "Benchmark result") -> str:
    lines = [f"## {title}", ""]
    meta = summary.get("meta", {})
    if meta:
        lines.append(
            f"run `{meta.get('run_id')}` on `{meta.get('split')}` "
            f"(sha256 {str(meta.get('data_sha256'))[:12]})"
        )
        lines.append("")
    lines += [
        "| metric | value |",
        "|---|---|",
        f"| exact match (inputs with errors) | {_fmt(summary['exact_match_errors'])} |",
        f"| exact match (all inputs) | {_fmt(summary['exact_match_all'])} |",
        f"| over-correction (already-correct inputs) | {_fmt(summary['over_correction'])} |",
        f"| loop / no-stop rate | {_fmt(summary['loop_rate'])} |",
        f"| generated tokens per answer | mean {summary['tokens']['mean']:.1f}, "
        f"p95 {summary['tokens']['p95']:.0f} ({summary['tokens']['source']}) |"
        if summary["n"]
        else "| generated tokens per answer | n/a |",
        f"| mean char edit distance to gold | {summary['char_distance_mean']:.2f} |"
        if summary["n"]
        else "| mean char edit distance to gold | n/a |",
    ]
    if summary["by_category"]:
        lines += ["", "| category | exact match | n |", "|---|---|---|"]
        for c, d in sorted(summary["by_category"].items()):
            lines.append(f"| {c} | {d['rate']*100:.1f}% | {d['n']} |")
    if "rounds" in summary:
        lines += [
            "",
            "| rounds | exact match (errors) | over-correction | tokens (cumulative) |",
            "|---|---|---|---|",
        ]
        for r, d in summary["rounds"].items():
            tm = d["tokens_mean"]
            lines.append(
                f"| {r} | {_fmt(d['exact_match_errors'])} | {_fmt(d['over_correction'])} | "
                f"{'n/a' if tm is None else f'{tm:.1f}'} |"
            )
        ref = summary["refinement"]
        lines.append(
            f"\ncycle rate {_fmt(ref['cycle_rate'])}, "
            f"non-converged {_fmt(ref['non_converged_rate'])}"
        )
    return "\n".join(lines) + "\n"


def append_matrix(path: str | Path, summary: dict) -> None:
    """Append one row per headline metric to the results matrix CSV."""
    meta = summary.get("meta", {})
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    new = not p.exists()
    with open(p, "a", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        if new:
            w.writerow(["time_utc", "run_id", "split", "metric", "value", "ci_lo", "ci_hi", "n"])
        now = datetime.now(timezone.utc).isoformat(timespec="seconds")
        for name in ("exact_match_errors", "exact_match_all", "over_correction", "loop_rate"):
            d = summary[name]
            if d["rate"] is None:
                continue
            w.writerow(
                [now, meta.get("run_id"), meta.get("split"), name,
                 f"{d['rate']:.4f}", f"{d['ci'][0]:.4f}", f"{d['ci'][1]:.4f}", d["n"]]
            )


def memory_markdown(s: dict, title: str = "Memory benchmark") -> str:
    meta = s.get("meta", {})
    lines = [f"## {title}", ""]
    if meta:
        lines += [f"run `{meta.get('run_id')}` (items sha256 {str(meta.get('items_sha256'))[:12]})", ""]
    lines += ["| metric | value |", "|---|---|", f"| overall recall (needles present) | {_fmt(s['overall'])} |"]
    for k, v in s["by_kind"].items():
        lines.append(f"| {k} | {_fmt(v)} |")
    if s.get("all_found"):
        lines.append(f"| multi: all needles of a set found | {_fmt(s['all_found'])} |")
    eff = s.get("effective_length")
    if eff:
        v = eff["value"]
        lines.append(f"| effective length (>= {eff['threshold']*100:.0f}% on single needles) | "
                     f"{'none' if v is None else str(v) + ' words'} |")
    mg = s.get("middle_gap")
    if mg:
        lines.append(f"| edges (<=10%, >=90%) vs middle (30-70%) | {mg['edges']['rate']*100:.0f}% vs "
                     f"{mg['middle']['rate']*100:.0f}% (gap {mg['gap']*100:+.0f} pts) |")
    if s.get("control_guess_rate"):
        lines.append(f"| control: answered with no needle present | {_fmt(s['control_guess_rate'])} |")
    for kind in ("single", "multi"):
        g = s.get(f"grid_{kind}")
        if g:
            lines += ["", f"{kind}: recall by length (rows, words) and depth (columns, %)", "",
                      "| length | " + " | ".join(str(d) for d in g["depths"]) + " |",
                      "|---|" + "---|" * len(g["depths"])]
            for L in g["lengths"]:
                cells = []
                for d in g["depths"]:
                    c = g["cells"].get(f"{L}|{d}")
                    cells.append("-" if not c or c["rate"] is None else f"{c['rate']*100:.0f}")
                lines.append(f"| {L} | " + " | ".join(cells) + " |")
    return "\n".join(lines) + "\n"


def reasoning_markdown(s: dict, title: str = "Reasoning benchmark") -> str:
    meta = s.get("meta", {})
    lines = [f"## {title}", ""]
    if meta:
        lines += [f"run `{meta.get('run_id')}` (items sha256 {str(meta.get('items_sha256'))[:12]})", ""]
    ac = s.get("above_chance")
    t = s["tokens"]
    lines += ["| metric | value |", "|---|---|", f"| accuracy | {_fmt(s['overall'])} |",
              f"| chance level (mean over items) | {s['chance']*100:.0f}% |",
              f"| accuracy above chance | {'n/a' if ac is None else f'{ac*100:.0f}%'} |"]
    for fam, v in s["by_family"].items():
        lines.append(f"| {fam} | {_fmt(v)} |")
    dr = s["depth_reached"]
    lines.append(f"| depth reached (accuracy >= {dr['threshold']*100:.0f}% at every step count up to it) | "
                 + ", ".join(f"{f}: {'none' if k is None else k}" for f, k in dr["by_family"].items()) + " |")
    lines.append(f"| generated tokens per answer | mean {t['mean']:.1f}, p95 {t['p95']:.0f} ({t['source']}) |")
    if t["per_correct"] is not None:
        lines.append(f"| tokens per correct answer | {t['per_correct']:.1f} |")
    lines.append(f"| hit the token cap | {_fmt(s['loop_rate'])} |")
    if s["step_recall"]["mean"] is not None:
        lines.append(f"| intermediate steps found in the output | {s['step_recall']['mean']*100:.0f}% (n={s['step_recall']['n']}) |")
    fams = list(s["by_family"])
    ks = sorted({int(k) for k in s["by_k"]})
    lines += ["", "accuracy by family (rows) and steps k (columns)", "",
              "| family | " + " | ".join(str(k) for k in ks) + " |", "|---|" + "---|" * len(ks)]
    for f in fams:
        cells = []
        for k in ks:
            c = s["grid"].get(f"{f}|{k}")
            cells.append("-" if not c or c["rate"] is None else f"{c['rate']*100:.0f}")
        lines.append(f"| {f} | " + " | ".join(cells) + " |")
    return "\n".join(lines) + "\n"


def toolcall_markdown(s: dict, title: str = "Tool-calling benchmark") -> str:
    meta = s.get("meta", {})
    lines = [f"## {title}", ""]
    if meta:
        lines += [f"run `{meta.get('run_id')}` (steps sha256 {str(meta.get('steps_sha256'))[:12]})", ""]
    t = s["tokens"]
    lines += ["| metric | value |", "|---|---|", f"| step accuracy | {_fmt(s['overall'])} |",
              f"| right tool on the first call (routing) | {_fmt(s['routing'])} |",
              f"| right arguments, given the right tool | {_fmt(s['args_given_tool'])} |",
              f"| final answer, given the results | {_fmt(s['answer_step'])} |"]
    if s.get("abstain_recall"):
        lines.append(f"| says NONE when no tool fits | {_fmt(s['abstain_recall'])} |")
    lines.append(f"| says NONE when a tool does fit | {_fmt(s['false_abstain'])} |")
    if s.get("hallucinated_tool"):
        lines.append(f"| calls a tool that is not in the catalog | {_fmt(s['hallucinated_tool'])} |")
    lines.append(f"| unreadable output | {_fmt(s['invalid'])} |")
    lines.append(f"| episodes with every step right | {_fmt(s['episodes_complete'])} |")
    lines.append(f"| generated tokens per step | mean {t['mean']:.1f}, p95 {t['p95']:.0f} ({t['source']}) |")
    for k, v in s["by_kind"].items():
        lines.append(f"| step accuracy, {k} | {_fmt(v)} |")
    sizes = sorted(s["routing_by_n_tools"], key=int)
    lines += ["", "routing (right tool first) by catalog size", "",
              "| tools in catalog | " + " | ".join(sizes) + " |", "|---|" + "---|" * len(sizes),
              "| routing | " + " | ".join(f"{s['routing_by_n_tools'][k]['rate']*100:.0f}%" for k in sizes) + " |"]
    return "\n".join(lines) + "\n"


def toolcall_online_markdown(s: dict, title: str = "Tool calling, online") -> str:
    lines = [f"## {title}", "", "| metric | value |", "|---|---|", f"| task success | {_fmt(s['success'])} |"]
    for k, v in s["by_kind"].items():
        lines.append(f"| success, {k} | {_fmt(v)} |")
    for k, v in s["by_n_tools"].items():
        lines.append(f"| success, {k} tools in catalog | {_fmt(v)} |")
    if s["extra_calls_per_episode"] is not None:
        lines.append(f"| extra calls per episode | {s['extra_calls_per_episode']:.2f} |")
    lines.append(f"| unreadable calls per episode | {s['invalid_per_episode']:.2f} |")
    lines.append(f"| calls to a missing tool per episode | {s['hallucinated_per_episode']:.2f} |")
    lines.append(f"| ran out of calls | {_fmt(s['hit_call_limit'])} |")
    return "\n".join(lines) + "\n"


def nextjs_markdown(s: dict, title: str = "Next.js benchmark") -> str:
    meta = s.get("meta", {})
    lines = [f"## {title}", ""]
    if meta:
        lines += [f"run `{meta.get('run_id')}` (items sha256 {str(meta.get('items_sha256'))[:12]})", ""]
    lines += ["| metric | value |", "|---|---|", f"| all checks pass (pass@1) | {_fmt(s['pass'])} |",
              f"| static checks pass | {_fmt(s['static_pass'])} |"]
    if s.get("render_pass"):
        lines.append(f"| render checks pass | {_fmt(s['render_pass'])} |")
    lines += [f"| mean share of checks passed | {s['mean_fraction']*100:.0f}% |",
              f"| output in the requested file format | {_fmt(s['format_ok'])} |",
              f"| syntax looks sound | {_fmt(s['syntax_ok'])} |", f"| wrapped code in markdown fences | {_fmt(s['fences'])} |"]
    for k, v in s["by_kind"].items():
        lines.append(f"| pass@1, {k} | {_fmt(v)} |")
    lines += ["", "checks passed by family", "", "| family | passed |", "|---|---|"]
    for f, v in s["by_family"].items():
        lines.append(f"| {f} | {_fmt(v)} |")
    return "\n".join(lines) + "\n"


def translation_markdown(s: dict, title: str = "Translation benchmark") -> str:
    meta = s.get("meta", {})
    lines = [f"## {title}", ""]
    if meta:
        lines += [f"run `{meta.get('run_id')}` (items sha256 {str(meta.get('items_sha256'))[:12]})", ""]
    c = s["chrf"]
    lines += ["| metric | value |", "|---|---|", f"| exact match | {_fmt(s['exact'])} |",
              f"| exact match ignoring accents | {_fmt(s['exact_noaccent'])} |",
              f"| chrF (0-100) | {c['mean']:.1f} [{c['ci'][0]:.1f}, {c['ci'][1]:.1f}] |",
              f"| word error rate | {s['wer']*100:.0f}% |", f"| output is in the target language | {_fmt(s['in_target_lang'])} |",
              f"| output just copies the source | {_fmt(s['copied'])} |", f"| hit the token cap or repeats itself | {_fmt(s['loop'])} |",
              f"| output length / reference length | {s['len_ratio']:.2f} |"]
    for title_, key in (("by language", "by_lang"), ("by direction (to = English to X, from = X to English)", "by_direction"),
                        ("by category", "by_category"), ("by grammar phenomenon", "by_phenomenon")):
        lines += ["", title_, "", "| | exact match | chrF |", "|---|---|---|"]
        for k, v in s[key].items():
            lines.append(f"| {k} | {_fmt(v['exact'])} | {v['chrf']:.1f} |")
    return "\n".join(lines) + "\n"
