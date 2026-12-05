"""Byte-level BPE tokenizer (the `tokenizers` package). Trained on the text you give it,
so an English-plus-Dutch mix gets Dutch words as single tokens. Special tokens: <pad>=0, <eos>=1."""
from __future__ import annotations

from pathlib import Path
from typing import Iterable

PAD, EOS = "<pad>", "<eos>"
STORY_BREAK = "<|endoftext|>"   # TinyStories separates stories with this marker


def iter_documents(paths: Iterable[str | Path], max_bytes: int | None = None):
    """Yield documents from text files. A line containing only the story-break marker ends
    a document; files without markers are split on blank lines."""
    seen = 0
    for p in paths:
        buf: list[str] = []
        with open(p, encoding="utf-8", errors="replace", newline="") as f:
            for line in f:
                s = line.rstrip("\r\n")
                if s.strip() == STORY_BREAK:
                    doc = "\n".join(buf).strip()
                    buf = []
                    if doc:
                        seen += len(doc)
                        yield doc
                elif not s.strip() and len(buf) > 40:      # long file without markers
                    doc = "\n".join(buf).strip()
                    buf = []
                    seen += len(doc)
                    yield doc
                else:
                    buf.append(s)
                if max_bytes and seen >= max_bytes:
                    return
        doc = "\n".join(buf).strip()
        if doc:
            seen += len(doc)
            yield doc


def train_tokenizer(paths, out_path, vocab: int = 8192, max_mb: int = 300):
    from tokenizers import Tokenizer, decoders, models, pre_tokenizers, trainers

    tok = Tokenizer(models.BPE())
    tok.pre_tokenizer = pre_tokenizers.ByteLevel(add_prefix_space=False)
    tok.decoder = decoders.ByteLevel()
    trainer = trainers.BpeTrainer(vocab_size=vocab, special_tokens=[PAD, EOS], show_progress=True,
                                  initial_alphabet=pre_tokenizers.ByteLevel.alphabet())
    tok.train_from_iterator(iter_documents(paths, max_mb * 1_000_000), trainer=trainer)
    Path(out_path).parent.mkdir(parents=True, exist_ok=True)
    tok.save(str(out_path))
    return tok


def load_tokenizer(path):
    from tokenizers import Tokenizer
    return Tokenizer.from_file(str(path))
