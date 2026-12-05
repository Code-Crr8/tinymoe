"""Turn text into a flat file of token ids (uint16) and sample training windows from it.
Windows are non-overlapping blocks of ctx+1 tokens, so index i is always the same text:
that is what makes data order exactly resumable."""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np

from .tokenizer import EOS, iter_documents, load_tokenizer


def prepare(text_paths, tokenizer_path, out_bin, max_docs: int | None = None, batch_docs: int = 2000) -> dict:
    """Encode documents (each followed by <eos>) into out_bin. Returns the metadata also written to .json."""
    tok = load_tokenizer(tokenizer_path)
    eos = tok.token_to_id(EOS)
    out_bin = Path(out_bin)
    out_bin.parent.mkdir(parents=True, exist_ok=True)
    n_tokens = n_docs = 0
    batch: list[str] = []

    def flush(f):
        nonlocal n_tokens
        for enc in tok.encode_batch(batch):
            ids = np.asarray(enc.ids + [eos], dtype=np.uint16)
            f.write(ids.tobytes())
            n_tokens += len(ids)
        batch.clear()

    with open(out_bin, "wb") as f:
        for doc in iter_documents(text_paths):
            batch.append(doc)
            n_docs += 1
            if len(batch) >= batch_docs:
                flush(f)
            if max_docs and n_docs >= max_docs:
                break
        if batch:
            flush(f)
    meta = {"tokens": n_tokens, "docs": n_docs, "vocab": tok.get_vocab_size(), "tokenizer": str(tokenizer_path),
            "sources": [str(p) for p in text_paths]}
    out_bin.with_suffix(".json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
    return meta


class Windows:
    """Fixed windows of ctx+1 tokens over a memory-mapped token file."""

    def __init__(self, bin_path, ctx: int):
        self.tokens = np.memmap(bin_path, dtype=np.uint16, mode="r")
        self.ctx = ctx
        self.n = (len(self.tokens) - 1) // ctx
        if self.n < 1:
            raise ValueError(f"{bin_path} holds fewer than ctx+1={ctx + 1} tokens")

    def __len__(self) -> int:
        return self.n

    def close(self) -> None:
        """Release the file (Windows will not delete or replace a file that is still mapped)."""
        mm = getattr(self.tokens, "_mmap", None)
        self.tokens = None
        if mm is not None:
            mm.close()

    def batch(self, indices):
        """(x, y) int64 arrays of shape (len(indices), ctx)."""
        rows = np.stack([self.tokens[i * self.ctx: i * self.ctx + self.ctx + 1] for i in indices]).astype(np.int64)
        return rows[:, :-1], rows[:, 1:]
