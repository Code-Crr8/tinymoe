"""Command line: python -m tinymoe.bench <command> ...

validate  check an eval file and print how precise it can be
split     deterministic dev/test split of one file
lock      freeze a file's hash (used for the test set)
score     score predictions; the test split needs a lock and --final
compare   pre-registered A-vs-B verdict from two score files
overlap   leakage check of an eval file against training text
baseline  write identity or oracle predictions (floor / ceiling)
memory-gen / memory-baseline / memory-score / memory-compare
          needle-in-a-haystack memory benchmark (see docs/BENCHMARK.md)
reasoning-gen / reasoning-baseline / reasoning-score / reasoning-compare
          multi-step reasoning benchmark (see docs/BENCHMARK.md)
toolcall-gen / toolcall-baseline / toolcall-score / toolcall-compare / toolcall-run
          tool-calling benchmark (see docs/BENCHMARK.md)
nextjs-gen / nextjs-baseline / nextjs-render / nextjs-score / nextjs-compare
          Next.js frontend benchmark (see docs/BENCHMARK.md)
translate-gen / translate-baseline / translate-score / translate-compare
          translation benchmark, English <-> French/Spanish/Dutch/German (see docs/BENCHMARK.md)
"""

from __future__ import annotations

import argparse
import json
import sys
from datetime import datetime, timezone
from pathlib import Path

from . import data as D
from .compare import compare
from .metrics import score
from .report import append_matrix, to_markdown


def _load_preds(path: str) -> dict[str, dict]:
    preds: dict[str, dict] = {}
    for p in D.load_jsonl(path):
        if "id" not in p:
            raise ValueError("every prediction needs an 'id'")
        if p["id"] in preds:
            raise ValueError(f"duplicate prediction id {p['id']}")
        preds[p["id"]] = p
    return preds


def cmd_validate(a) -> int:
    records = D.load_jsonl(a.data)
    problems, s = D.validate(records)
    print(
        f"{s['n']} records: {s['n_error']} with errors, {s['n_correct']} already correct"
    )
    print(
        f"95% half-width of one rate: exact match +/-{s['ci_halfwidth_exact_match']*100:.1f} pts, "
        f"over-correction +/-{s['ci_halfwidth_over_correction']*100:.1f} pts"
    )
    if s["n_correct"] == 0:
        problems.append("no already-correct sentences: over-correction cannot be measured")
    for p in problems:
        print("PROBLEM:", p)
    return 1 if problems else 0


def cmd_split(a) -> int:
    records = D.load_jsonl(a.data)
    problems, _ = D.validate(records)
    if problems:
        print("\n".join(problems))
        return 1
    dev, test = D.split_records(records, a.dev_frac, a.seed)
    out = Path(a.out_dir)
    D.write_jsonl(out / "dev.jsonl", dev)
    D.write_jsonl(out / "test.jsonl", test)
    print(f"dev: {len(dev)}  test: {len(test)}  -> {out}")
    print("Next: lock the test file with: lock --file", out / "test.jsonl")
    return 0


def cmd_lock(a) -> int:
    m = D.lock_file(a.file)
    print(f"locked {m['file']} (n={m['n']}, sha256 {m['sha256'][:16]}...)")
    return 0


def cmd_score(a) -> int:
    records = D.load_jsonl(a.data)
    problems, _ = D.validate(records)
    if problems:
        print("\n".join(problems))
        return 1
    run_id = a.run_id or datetime.now(timezone.utc).strftime("run-%Y%m%d-%H%M%S")
    if a.split == "test":
        D.verify_lock(a.data)
        if not a.final:
            print("The test split needs --final. Tune on dev; use test once per decision.")
            return 2
        uses = D.log_test_use(a.data, run_id)
        print(f"note: this is test-set use #{uses}")
    summary = score(
        records, _load_preds(a.pred), max_rounds=a.max_rounds, allow_missing=a.allow_missing
    )
    summary["meta"] = {
        "run_id": run_id,
        "split": a.split,
        "data_sha256": D.sha256_file(a.data),
        "created": datetime.now(timezone.utc).isoformat(),
    }
    print(to_markdown(summary, title=f"{run_id} ({a.split})"))
    if a.out_json:
        Path(a.out_json).parent.mkdir(parents=True, exist_ok=True)
        Path(a.out_json).write_text(json.dumps(summary, ensure_ascii=False) + "\n", encoding="utf-8", newline="\n")
    if a.matrix_csv:
        append_matrix(a.matrix_csv, summary)
    return 0


def cmd_compare(a) -> int:
    sa = json.loads(Path(a.a).read_text(encoding="utf-8"))
    sb = json.loads(Path(a.b).read_text(encoding="utf-8"))
    if sa["meta"]["data_sha256"] != sb["meta"]["data_sha256"]:
        print("The two runs were scored on different files.")
        return 1
    res = compare(sa, sb, n_boot=a.n_boot, seed=a.seed)
    em, oc = res["exact_match_errors_diff"], res["over_correction_diff"]
    print(f"verdict (A vs B): {res['verdict']}")
    print(
        f"exact match on errors: A-B = {em['diff']*100:+.1f} pts, "
        f"95% CI [{em['ci'][0]*100:+.1f}, {em['ci'][1]*100:+.1f}]"
    )
    print(
        f"over-correction:       A-B = {oc['diff']*100:+.1f} pts, "
        f"95% CI [{oc['ci'][0]*100:+.1f}, {oc['ci'][1]*100:+.1f}]"
    )
    if res["loop_defect"]:
        print("loop_defect: A loops clearly more often than B")
    if res["verdict"] in ("inconclusive", "mixed"):
        print("Tie-break: perplexity and synthetic validation, or your call.")
    if a.out_json:
        Path(a.out_json).write_text(json.dumps(res, indent=2) + "\n", encoding="utf-8", newline="\n")
    return 0


def cmd_overlap(a) -> int:
    records = D.load_jsonl(a.data)
    hits = D.overlap_check(records, D.iter_corpus_lines(a.corpus), n=a.n)
    print(f"{len(hits)} of {len(records)} records overlap the corpus")
    for h in hits[:50]:
        print("  ", h)
    return 1 if hits else 0


def cmd_baseline(a) -> int:
    records = D.load_jsonl(a.data)
    key = "input" if a.kind == "identity" else "gold"
    rows = [
        {"id": r["id"], "output": r[key], "n_tokens": len(r[key].split()) + 1, "hit_cap": False}
        for r in records
    ]
    D.write_jsonl(a.out, rows)
    print(f"wrote {len(rows)} {a.kind} predictions to {a.out}")
    return 0


def cmd_memory_gen(a) -> int:
    from . import memory as M

    filler = None
    if a.filler:
        with open(a.filler, encoding="utf-8", errors="replace") as f:
            filler = [l.strip() for l in f if l.strip()]
    multi = [tuple(int(x) for x in t.split(",")) for t in a.multi_depths]
    items = M.generate(lengths=a.lengths, depths=a.depths, n=a.n, kinds=a.kinds, multi_depths=multi,
                       chain_depths=a.chain_depths, fmt=a.format, seed=a.seed, filler_lines=filler)
    D.write_jsonl(a.out, items)
    from collections import Counter
    print(f"wrote {len(items)} items to {a.out}: {dict(Counter(i['kind'] for i in items))}")
    return 0


def cmd_memory_baseline(a) -> int:
    from . import memory as M

    items = D.load_jsonl(a.items)
    D.write_jsonl(a.out, M.baseline_preds(items, a.kind))
    print(f"wrote {len(items)} {a.kind} predictions to {a.out}")
    return 0


def cmd_memory_score(a) -> int:
    from . import memory as M
    from .report import memory_markdown

    items = D.load_jsonl(a.items)
    s = M.score_memory(items, _load_preds(a.pred), allow_missing=a.allow_missing, threshold=a.threshold)
    run_id = a.run_id or datetime.now(timezone.utc).strftime("mem-%Y%m%d-%H%M%S")
    s["meta"] = {"run_id": run_id, "items_sha256": D.sha256_file(a.items),
                 "created": datetime.now(timezone.utc).isoformat()}
    print(memory_markdown(s, title=run_id))
    if a.out_json:
        Path(a.out_json).parent.mkdir(parents=True, exist_ok=True)
        Path(a.out_json).write_text(json.dumps(s, ensure_ascii=False) + "\n", encoding="utf-8", newline="\n")
    return 0


def cmd_memory_compare(a) -> int:
    from . import memory as M

    sa, sb = json.loads(Path(a.a).read_text(encoding="utf-8")), json.loads(Path(a.b).read_text(encoding="utf-8"))
    if sa["meta"]["items_sha256"] != sb["meta"]["items_sha256"]:
        print("The two runs were scored on different item files.")
        return 1
    r = M.compare_memory(sa, sb, n_boot=a.n_boot, seed=a.seed)
    print(f"verdict (A vs B): {r['verdict']}")
    print(f"recall A-B = {r['diff']*100:+.1f} pts, 95% CI [{r['ci'][0]*100:+.1f}, {r['ci'][1]*100:+.1f}] over {r['n']} items")
    return 0


def cmd_reasoning_gen(a) -> int:
    from collections import Counter

    from . import reasoning as R

    items = R.generate(families=a.families, ks=a.steps, distractors=a.distractors, n=a.n, fmt=a.format, seed=a.seed)
    D.write_jsonl(a.out, items)
    print(f"wrote {len(items)} items to {a.out}: {dict(Counter(i['family'] for i in items))}")
    return 0


def cmd_reasoning_baseline(a) -> int:
    from . import reasoning as R

    items = D.load_jsonl(a.items)
    D.write_jsonl(a.out, R.baseline_preds(items, a.kind))
    print(f"wrote {len(items)} {a.kind} predictions to {a.out}")
    return 0


def cmd_reasoning_score(a) -> int:
    from . import reasoning as R
    from .report import reasoning_markdown

    items = D.load_jsonl(a.items)
    s = R.score_reasoning(items, _load_preds(a.pred), allow_missing=a.allow_missing, threshold=a.threshold)
    run_id = a.run_id or datetime.now(timezone.utc).strftime("reason-%Y%m%d-%H%M%S")
    s["meta"] = {"run_id": run_id, "items_sha256": D.sha256_file(a.items),
                 "created": datetime.now(timezone.utc).isoformat()}
    print(reasoning_markdown(s, title=run_id))
    if a.out_json:
        Path(a.out_json).parent.mkdir(parents=True, exist_ok=True)
        Path(a.out_json).write_text(json.dumps(s, ensure_ascii=False) + "\n", encoding="utf-8", newline="\n")
    return 0


def cmd_reasoning_compare(a) -> int:
    from . import reasoning as R

    sa, sb = json.loads(Path(a.a).read_text(encoding="utf-8")), json.loads(Path(a.b).read_text(encoding="utf-8"))
    if sa["meta"]["items_sha256"] != sb["meta"]["items_sha256"]:
        print("The two runs were scored on different item files.")
        return 1
    r = R.compare_reasoning(sa, sb, n_boot=a.n_boot, seed=a.seed)
    print(f"verdict (A vs B): {r['verdict']}")
    print(f"accuracy A-B = {r['diff']*100:+.1f} pts, 95% CI [{r['ci'][0]*100:+.1f}, {r['ci'][1]*100:+.1f}] over {r['n']} items")
    return 0


def cmd_toolcall_gen(a) -> int:
    from collections import Counter

    from . import toolcall as T

    eps = T.generate(kinds=a.kinds, sizes=a.sizes, renames=a.renames, n=a.n, seed=a.seed)
    D.write_jsonl(a.out, eps)
    steps_out = a.steps_out or str(a.out).replace(".jsonl", "") + ".steps.jsonl"
    steps = T.make_steps(eps)
    D.write_jsonl(steps_out, steps)
    print(f"wrote {len(eps)} episodes to {a.out} {dict(Counter(e['kind'] for e in eps))}")
    print(f"wrote {len(steps)} steps to {steps_out}")
    return 0


def cmd_toolcall_baseline(a) -> int:
    from . import toolcall as T

    steps = D.load_jsonl(a.steps)
    D.write_jsonl(a.out, T.baseline_preds(steps, a.kind))
    print(f"wrote {len(steps)} {a.kind} predictions to {a.out}")
    return 0


def cmd_toolcall_score(a) -> int:
    from . import toolcall as T
    from .report import toolcall_markdown

    steps = D.load_jsonl(a.steps)
    s = T.score_agent(steps, _load_preds(a.pred), allow_missing=a.allow_missing)
    run_id = a.run_id or datetime.now(timezone.utc).strftime("tools-%Y%m%d-%H%M%S")
    s["meta"] = {"run_id": run_id, "steps_sha256": D.sha256_file(a.steps),
                 "created": datetime.now(timezone.utc).isoformat()}
    print(toolcall_markdown(s, title=run_id))
    if a.out_json:
        Path(a.out_json).parent.mkdir(parents=True, exist_ok=True)
        Path(a.out_json).write_text(json.dumps(s, ensure_ascii=False) + "\n", encoding="utf-8", newline="\n")
    return 0


def cmd_toolcall_compare(a) -> int:
    from . import toolcall as T

    sa, sb = json.loads(Path(a.a).read_text(encoding="utf-8")), json.loads(Path(a.b).read_text(encoding="utf-8"))
    if sa["meta"]["steps_sha256"] != sb["meta"]["steps_sha256"]:
        print("The two runs were scored on different step files.")
        return 1
    r = T.compare_agent(sa, sb, n_boot=a.n_boot, seed=a.seed)
    print(f"verdict (A vs B): {r['verdict']}")
    print(f"step accuracy A-B = {r['diff']*100:+.1f} pts, 95% CI [{r['ci'][0]*100:+.1f}, {r['ci'][1]*100:+.1f}] over {r['n']} steps")
    return 0


def cmd_toolcall_run(a) -> int:
    from . import toolcall as T
    from .report import toolcall_online_markdown

    eps = D.load_jsonl(a.episodes)
    results = [T.run_episode(e, T.make_agent(a.agent, e)) for e in eps]
    s = T.summarize_online(results)
    print(toolcall_online_markdown(s, title=a.run_id or f"online: {a.agent}"))
    if a.out_json:
        Path(a.out_json).write_text(json.dumps({"summary": s, "episodes": results}) + "\n", encoding="utf-8", newline="\n")
    return 0


def cmd_nextjs_gen(a) -> int:
    from collections import Counter

    from . import nextjs as X

    items = X.generate(kinds=a.kinds, extras=a.extras, n=a.n, seed=a.seed)
    D.write_jsonl(a.out, items)
    print(f"wrote {len(items)} items to {a.out} {dict(Counter(i['kind'] for i in items))}")
    return 0


def cmd_nextjs_baseline(a) -> int:
    from . import nextjs as X

    items = D.load_jsonl(a.items)
    D.write_jsonl(a.out, X.baseline_preds(items, a.kind))
    print(f"wrote {len(items)} {a.kind} predictions to {a.out}")
    return 0


def cmd_nextjs_render(a) -> int:
    from . import nextjs as X

    items = D.load_jsonl(a.items)
    res = X.run_render(items, _load_preds(a.pred))
    D.write_jsonl(a.out, res.values())
    ok = sum(1 for r in res.values() if r.get("ok"))
    print(f"rendered {len(res)} items, {ok} without error -> {a.out}")
    return 0


def cmd_nextjs_score(a) -> int:
    from . import nextjs as X
    from .report import nextjs_markdown

    items = D.load_jsonl(a.items)
    render = {r["id"]: r for r in D.load_jsonl(a.render)} if a.render else None
    s = X.score_nextjs(items, _load_preds(a.pred), render=render, allow_missing=a.allow_missing)
    run_id = a.run_id or datetime.now(timezone.utc).strftime("next-%Y%m%d-%H%M%S")
    s["meta"] = {"run_id": run_id, "items_sha256": D.sha256_file(a.items), "created": datetime.now(timezone.utc).isoformat()}
    print(nextjs_markdown(s, title=run_id))
    if a.out_json:
        Path(a.out_json).parent.mkdir(parents=True, exist_ok=True)
        Path(a.out_json).write_text(json.dumps(s, ensure_ascii=False) + "\n", encoding="utf-8", newline="\n")
    return 0


def cmd_nextjs_compare(a) -> int:
    from . import nextjs as X

    sa, sb = json.loads(Path(a.a).read_text(encoding="utf-8")), json.loads(Path(a.b).read_text(encoding="utf-8"))
    if sa["meta"]["items_sha256"] != sb["meta"]["items_sha256"]:
        print("The two runs were scored on different item files.")
        return 1
    r = X.compare_nextjs(sa, sb, n_boot=a.n_boot, seed=a.seed)
    print(f"verdict (A vs B): {r['verdict']}")
    print(f"pass@1 A-B = {r['diff']*100:+.1f} pts, 95% CI [{r['ci'][0]*100:+.1f}, {r['ci'][1]*100:+.1f}] over {r['n']} items")
    return 0


def cmd_translate_gen(a) -> int:
    from collections import Counter

    from . import translate as X

    items = X.generate(langs=a.langs, directions=a.directions, categories=a.categories, n=a.n, seed=a.seed, shots=a.shots)
    D.write_jsonl(a.out, items)
    print(f"wrote {len(items)} items to {a.out} {dict(Counter(i['lang'] for i in items))}")
    return 0


def cmd_translate_baseline(a) -> int:
    from . import translate as X

    items = D.load_jsonl(a.items)
    D.write_jsonl(a.out, X.baseline_preds(items, a.kind))
    print(f"wrote {len(items)} {a.kind} predictions to {a.out}")
    return 0


def cmd_translate_score(a) -> int:
    from . import translate as X
    from .report import translation_markdown

    items = D.load_jsonl(a.items)
    s = X.score_translation(items, _load_preds(a.pred), allow_missing=a.allow_missing)
    run_id = a.run_id or datetime.now(timezone.utc).strftime("translate-%Y%m%d-%H%M%S")
    s["meta"] = {"run_id": run_id, "items_sha256": D.sha256_file(a.items), "created": datetime.now(timezone.utc).isoformat()}
    print(translation_markdown(s, title=run_id))
    if a.out_json:
        Path(a.out_json).parent.mkdir(parents=True, exist_ok=True)
        Path(a.out_json).write_text(json.dumps(s, ensure_ascii=False) + "\n", encoding="utf-8", newline="\n")
    return 0


def cmd_translate_compare(a) -> int:
    from . import translate as X

    sa, sb = json.loads(Path(a.a).read_text(encoding="utf-8")), json.loads(Path(a.b).read_text(encoding="utf-8"))
    if sa["meta"]["items_sha256"] != sb["meta"]["items_sha256"]:
        print("The two runs were scored on different item files.")
        return 1
    r = X.compare_translation(sa, sb, n_boot=a.n_boot, seed=a.seed)
    print(f"verdict (A vs B): {r['verdict']}")
    print(f"exact match A-B = {r['exact_diff']*100:+.1f} pts, 95% CI [{r['exact_ci'][0]*100:+.1f}, {r['exact_ci'][1]*100:+.1f}] over {r['n']} items")
    print(f"chrF A-B = {r['chrf_diff']:+.1f}, 95% CI [{r['chrf_ci'][0]:+.1f}, {r['chrf_ci'][1]:+.1f}]")
    return 0


def main(argv: list[str] | None = None) -> int:
    for stream in (sys.stdout, sys.stderr):  # Windows consoles default to a legacy code page
        try:
            stream.reconfigure(encoding="utf-8", errors="replace")
        except (AttributeError, ValueError):
            pass
    ap = argparse.ArgumentParser(prog="tinymoe.bench", description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    from tinymoe.bench import run as _run
    _run.add_parsers(sub)
    from tinymoe.bench import serve as _serve
    _serve.add_parser(sub)

    p = sub.add_parser("validate"); p.add_argument("--data", required=True); p.set_defaults(fn=cmd_validate)
    p = sub.add_parser("split")
    p.add_argument("--data", required=True); p.add_argument("--out-dir", required=True)
    p.add_argument("--dev-frac", type=float, default=0.3); p.add_argument("--seed", type=int, default=0)
    p.set_defaults(fn=cmd_split)
    p = sub.add_parser("lock"); p.add_argument("--file", required=True); p.set_defaults(fn=cmd_lock)
    p = sub.add_parser("score")
    p.add_argument("--data", required=True); p.add_argument("--pred", required=True)
    p.add_argument("--split", choices=["dev", "test", "synthetic"], required=True)
    p.add_argument("--final", action="store_true", help="required for the test split")
    p.add_argument("--run-id"); p.add_argument("--out-json"); p.add_argument("--matrix-csv")
    p.add_argument("--max-rounds", type=int, default=3)
    p.add_argument("--allow-missing", action="store_true")
    p.set_defaults(fn=cmd_score)
    p = sub.add_parser("compare")
    p.add_argument("--a", required=True); p.add_argument("--b", required=True)
    p.add_argument("--n-boot", type=int, default=2000); p.add_argument("--seed", type=int, default=0)
    p.add_argument("--out-json"); p.set_defaults(fn=cmd_compare)
    p = sub.add_parser("overlap")
    p.add_argument("--data", required=True); p.add_argument("--corpus", nargs="+", required=True)
    p.add_argument("--n", type=int, default=13); p.set_defaults(fn=cmd_overlap)
    p = sub.add_parser("baseline")
    p.add_argument("--data", required=True); p.add_argument("--kind", choices=["identity", "oracle"], required=True)
    p.add_argument("--out", required=True); p.set_defaults(fn=cmd_baseline)

    p = sub.add_parser("memory-gen", help="generate needle-in-a-haystack items (depths in percent)")
    p.add_argument("--out", required=True)
    p.add_argument("--lengths", nargs="+", type=int, default=[100, 200, 300], help="haystack length in words")
    p.add_argument("--depths", nargs="+", type=int, default=list(range(0, 101, 10)))
    p.add_argument("--n", type=int, default=5, help="items per cell")
    p.add_argument("--kinds", nargs="+", default=["single", "multi", "chain", "control"],
                   choices=["single", "multi", "chain", "control"])
    p.add_argument("--multi-depths", nargs="+", default=["10,50,90"], help='e.g. "10,50,90" "20,40,60,80"')
    p.add_argument("--chain-depths", nargs="+", type=int, default=[0, 25, 50, 75, 100])
    p.add_argument("--format", choices=["completion", "qa"], default="completion")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--filler", help="text file, one sentence per line; default is a built-in generator")
    p.set_defaults(fn=cmd_memory_gen)
    p = sub.add_parser("memory-baseline", help="diagnostic predictions (oracle, empty, first/last needle)")
    p.add_argument("--items", required=True)
    p.add_argument("--kind", choices=["oracle", "empty", "last-needle", "first-needle"], required=True)
    p.add_argument("--out", required=True)
    p.set_defaults(fn=cmd_memory_baseline)
    p = sub.add_parser("memory-score", help="score predictions on memory items")
    p.add_argument("--items", required=True)
    p.add_argument("--pred", required=True)
    p.add_argument("--run-id")
    p.add_argument("--out-json")
    p.add_argument("--threshold", type=float, default=0.9)
    p.add_argument("--allow-missing", action="store_true")
    p.set_defaults(fn=cmd_memory_score)
    p = sub.add_parser("memory-compare", help="paired verdict between two memory score files")
    p.add_argument("--a", required=True)
    p.add_argument("--b", required=True)
    p.add_argument("--n-boot", type=int, default=2000)
    p.add_argument("--seed", type=int, default=0)
    p.set_defaults(fn=cmd_memory_compare)

    p = sub.add_parser("reasoning-gen", help="generate multi-step reasoning items (difficulty = steps)")
    p.add_argument("--out", required=True)
    p.add_argument("--families", nargs="+", default=["totals", "vars", "order", "rules"],
                   choices=["totals", "vars", "order", "rules"])
    p.add_argument("--steps", nargs="+", type=int, default=[1, 2, 3, 4, 5, 6])
    p.add_argument("--distractors", nargs="+", type=int, default=[0, 2])
    p.add_argument("--n", type=int, default=10, help="items per family, step count and distractor setting")
    p.add_argument("--format", choices=["direct", "cot"], default="direct")
    p.add_argument("--seed", type=int, default=0)
    p.set_defaults(fn=cmd_reasoning_gen)
    p = sub.add_parser("reasoning-baseline", help="diagnostic predictions (oracle, empty, shortcut)")
    p.add_argument("--items", required=True)
    p.add_argument("--kind", choices=["oracle", "empty", "shortcut"], required=True)
    p.add_argument("--out", required=True)
    p.set_defaults(fn=cmd_reasoning_baseline)
    p = sub.add_parser("reasoning-score", help="score predictions on reasoning items")
    p.add_argument("--items", required=True)
    p.add_argument("--pred", required=True)
    p.add_argument("--run-id")
    p.add_argument("--out-json")
    p.add_argument("--threshold", type=float, default=0.8)
    p.add_argument("--allow-missing", action="store_true")
    p.set_defaults(fn=cmd_reasoning_score)
    p = sub.add_parser("reasoning-compare", help="paired verdict between two reasoning score files")
    p.add_argument("--a", required=True)
    p.add_argument("--b", required=True)
    p.add_argument("--n-boot", type=int, default=2000)
    p.add_argument("--seed", type=int, default=0)
    p.set_defaults(fn=cmd_reasoning_compare)

    p = sub.add_parser("toolcall-gen", help="generate tool-calling episodes and their per-turn steps")
    p.add_argument("--out", required=True, help="episodes JSONL (the steps file is written next to it)")
    p.add_argument("--steps-out")
    p.add_argument("--kinds", nargs="+", default=["single", "chain2", "chain3", "none"],
                   choices=["single", "chain2", "chain3", "none"])
    p.add_argument("--sizes", nargs="+", type=int, default=[3, 6, 10, 14], help="tools in the catalog")
    p.add_argument("--renames", nargs="+", type=int, default=[0, 1], help="1 replaces tool names with tool_123 ids")
    p.add_argument("--n", type=int, default=5)
    p.add_argument("--seed", type=int, default=0)
    p.set_defaults(fn=cmd_toolcall_gen)
    p = sub.add_parser("toolcall-baseline", help="diagnostic step predictions (oracle, empty, always-none, first-tool)")
    p.add_argument("--steps", required=True)
    p.add_argument("--kind", choices=["oracle", "empty", "always-none", "first-tool"], required=True)
    p.add_argument("--out", required=True)
    p.set_defaults(fn=cmd_toolcall_baseline)
    p = sub.add_parser("toolcall-score", help="score step predictions (teacher forced)")
    p.add_argument("--steps", required=True)
    p.add_argument("--pred", required=True)
    p.add_argument("--run-id")
    p.add_argument("--out-json")
    p.add_argument("--allow-missing", action="store_true")
    p.set_defaults(fn=cmd_toolcall_score)
    p = sub.add_parser("toolcall-compare", help="paired verdict between two tool-calling score files")
    p.add_argument("--a", required=True)
    p.add_argument("--b", required=True)
    p.add_argument("--n-boot", type=int, default=2000)
    p.add_argument("--seed", type=int, default=0)
    p.set_defaults(fn=cmd_toolcall_compare)
    p = sub.add_parser("toolcall-run", help="run a baseline agent online: its calls are executed and fed back")
    p.add_argument("--episodes", required=True)
    p.add_argument("--agent", choices=["oracle", "keyword", "none"], required=True)
    p.add_argument("--run-id")
    p.add_argument("--out-json")
    p.set_defaults(fn=cmd_toolcall_run)

    p = sub.add_parser("nextjs-gen", help="generate Next.js frontend tasks with reference solutions")
    p.add_argument("--out", required=True)
    p.add_argument("--kinds", nargs="+", default=["static-page", "client-counter", "dynamic-route", "route-handler", "layout-metadata", "server-fetch", "error-boundary", "nav-active", "use-existing"])
    p.add_argument("--extras", nargs="+", type=int, default=[0, 1, 2, 3], help="extra requirements on page-like tasks")
    p.add_argument("--n", type=int, default=3)
    p.add_argument("--seed", type=int, default=0)
    p.set_defaults(fn=cmd_nextjs_gen)
    p = sub.add_parser("nextjs-baseline", help="diagnostic outputs (oracle, empty, minimal, legacy)")
    p.add_argument("--items", required=True)
    p.add_argument("--kind", choices=["oracle", "empty", "minimal", "legacy"], required=True)
    p.add_argument("--out", required=True)
    p.set_defaults(fn=cmd_nextjs_baseline)
    p = sub.add_parser("nextjs-render", help="render tier: bundle and render predictions with Node (needs npm install in tools/nextrender)")
    p.add_argument("--items", required=True)
    p.add_argument("--pred", required=True)
    p.add_argument("--out", required=True)
    p.set_defaults(fn=cmd_nextjs_render)
    p = sub.add_parser("nextjs-score", help="score predictions: static checks, plus render checks with --render")
    p.add_argument("--items", required=True)
    p.add_argument("--pred", required=True)
    p.add_argument("--render", help="results file from nextjs-render")
    p.add_argument("--run-id")
    p.add_argument("--out-json")
    p.add_argument("--allow-missing", action="store_true")
    p.set_defaults(fn=cmd_nextjs_score)
    p = sub.add_parser("nextjs-compare", help="paired verdict between two Next.js score files")
    p.add_argument("--a", required=True)
    p.add_argument("--b", required=True)
    p.add_argument("--n-boot", type=int, default=2000)
    p.add_argument("--seed", type=int, default=0)
    p.set_defaults(fn=cmd_nextjs_compare)

    p = sub.add_parser("translate-gen", help="generate English <-> French/Spanish/Dutch/German items from rule tables")
    p.add_argument("--out", required=True)
    p.add_argument("--langs", nargs="+", default=["fr", "es", "nl", "de"], choices=["fr", "es", "nl", "de"])
    p.add_argument("--directions", nargs="+", default=["to", "from"], choices=["to", "from"], help="to = English to X, from = X to English")
    p.add_argument("--categories", nargs="+", default=["word", "phrase", "sentence", "date"], choices=["word", "phrase", "sentence", "date"])
    p.add_argument("--n", type=int, default=4, help="items per language, direction and subtype")
    p.add_argument("--shots", type=int, default=0, help="worked examples placed in each prompt")
    p.add_argument("--seed", type=int, default=0)
    p.set_defaults(fn=cmd_translate_gen)
    p = sub.add_parser("translate-baseline", help="diagnostic outputs (oracle, empty, copy, word-for-word)")
    p.add_argument("--items", required=True)
    p.add_argument("--kind", choices=["oracle", "empty", "copy", "word-for-word"], required=True)
    p.add_argument("--out", required=True)
    p.set_defaults(fn=cmd_translate_baseline)
    p = sub.add_parser("translate-score", help="score translations: exact match, chrF, language fidelity, per phenomenon")
    p.add_argument("--items", required=True)
    p.add_argument("--pred", required=True)
    p.add_argument("--run-id")
    p.add_argument("--out-json")
    p.add_argument("--allow-missing", action="store_true")
    p.set_defaults(fn=cmd_translate_score)
    p = sub.add_parser("translate-compare", help="paired verdict between two translation score files")
    p.add_argument("--a", required=True)
    p.add_argument("--b", required=True)
    p.add_argument("--n-boot", type=int, default=2000)
    p.add_argument("--seed", type=int, default=0)
    p.set_defaults(fn=cmd_translate_compare)

    args = ap.parse_args(argv)
    try:
        return args.fn(args)
    except (ValueError, PermissionError, FileNotFoundError, RuntimeError) as e:
        print(f"error: {e}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
