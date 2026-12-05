"""Train a tokenizer and encode text:  python -m tinymoe.lm.prepare --text a.txt b.txt --out data\\trunk
Writes tokenizer.json, train.bin, val.bin (the last --val-frac of documents)."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

from .data import prepare
from .tokenizer import train_tokenizer


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--text", nargs="+", required=True, help="training text files")
    ap.add_argument("--val-text", nargs="*", default=[], help="separate validation text files")
    ap.add_argument("--out", required=True)
    ap.add_argument("--vocab", type=int, default=8192)
    ap.add_argument("--tok-mb", type=int, default=300, help="megabytes of text to train the tokenizer on")
    ap.add_argument("--max-docs", type=int, help="encode only this many documents (quick tests)")
    a = ap.parse_args(argv)
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    tok_path = out / "tokenizer.json"
    if not tok_path.exists():
        print("training the tokenizer ...", flush=True)
        train_tokenizer(a.text, tok_path, a.vocab, a.tok_mb)
    print("encoding train text ...", flush=True)
    m = prepare(a.text, tok_path, out / "train.bin", a.max_docs)
    print(f"  {m['tokens'] / 1e6:.1f}M tokens from {m['docs']} documents", flush=True)
    if a.val_text:
        print("encoding validation text ...", flush=True)
        mv = prepare(a.val_text, tok_path, out / "val.bin", a.max_docs)
        print(f"  {mv['tokens'] / 1e6:.2f}M tokens", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
