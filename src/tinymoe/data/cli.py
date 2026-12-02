"""python -m tinymoe.data <build|inspect> ..."""

from __future__ import annotations

import argparse
import json
import sys

from . import grammar as G


def cmd_build(a) -> int:
    stats = G.build(
        a.clean, a.out_dir, seed=a.seed, val_frac=a.val_frac, variants=a.variants,
        identity_frac=a.identity_frac, exclude_eval=a.exclude_eval, rules_path=a.rules,
    )
    print(json.dumps(stats, indent=2))
    return 0


def cmd_inspect(a) -> int:
    for r in G.sample_for_review(a.data, a.n, a.seed):
        tag = ",".join(r.get("types", [])) or "identity"
        print(f"[{tag}]\n  in:   {r['input']}\n  gold: {r['gold']}")
    return 0


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(prog="tinymoe.data")
    sub = ap.add_subparsers(dest="cmd", required=True)
    p = sub.add_parser("build", help="build train/val JSONL from clean sentences (one per line)")
    p.add_argument("--clean", nargs="+", required=True)
    p.add_argument("--out-dir", required=True)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--val-frac", type=float, default=0.02)
    p.add_argument("--variants", type=int, default=3,
                   help="corrupted examples per clean sentence (identity pairs are extra; "
                        "with many variants their share falls toward 1/(variants+1))")
    p.add_argument("--identity-frac", type=float, default=0.22)
    p.add_argument("--exclude-eval", help="private eval JSONL, used only as a blocklist")
    p.add_argument("--rules", help="JSON list of extra regex rules")
    p.set_defaults(fn=cmd_build)
    p = sub.add_parser("inspect", help="print random pairs for human review")
    p.add_argument("--data", required=True)
    p.add_argument("--n", type=int, default=100)
    p.add_argument("--seed", type=int, default=0)
    p.set_defaults(fn=cmd_inspect)
    args = ap.parse_args(argv)
    try:
        return args.fn(args)
    except (ValueError, FileNotFoundError) as e:
        print(f"error: {e}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
