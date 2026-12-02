"""Text helpers: normalization, edit distance, repetition-loop detection."""

from __future__ import annotations

import re
import unicodedata
from collections import Counter

_WS = re.compile(r"\s+")


def normalize(s: str) -> str:
    """Unicode NFC plus whitespace collapse. Case and punctuation are kept:
    they are part of a correct answer."""
    return _WS.sub(" ", unicodedata.normalize("NFC", s)).strip()


def levenshtein(a: str, b: str) -> int:
    if a == b:
        return 0
    if not a:
        return len(b)
    if not b:
        return len(a)
    if len(a) < len(b):
        a, b = b, a
    prev = list(range(len(b) + 1))
    for i, ca in enumerate(a, 1):
        cur = [i]
        for j, cb in enumerate(b, 1):
            cur.append(min(prev[j] + 1, cur[j - 1] + 1, prev[j - 1] + (ca != cb)))
        prev = cur
    return prev[-1]


def similarity(a: str, b: str) -> float:
    """1 - normalized edit distance, in [0, 1]."""
    m = max(len(a), len(b))
    return 1.0 if m == 0 else 1.0 - levenshtein(a, b) / m


def word_count(s: str) -> int:
    return len(s.split())


def has_repetition_loop(text: str, n: int = 4, times: int = 3, run: int = 5) -> bool:
    """True if any word n-gram occurs `times`+ times, or one word repeats
    `run`+ times in a row. Case-insensitive."""
    w = text.lower().split()
    r = 1
    for i in range(1, len(w)):
        r = r + 1 if w[i] == w[i - 1] else 1
        if r >= run:
            return True
    if len(w) >= n:
        counts = Counter(tuple(w[i : i + n]) for i in range(len(w) - n + 1))
        if max(counts.values()) >= times:
            return True
    return False
