"""Stateless, resumable data order.

A Feistel-network permutation maps a position in the stream to a sample index.
Nothing but the integer position has to be checkpointed: after a resume the
sequence continues exactly where it stopped, with no sample skipped or repeated
inside an epoch. Cycle-walking makes it a bijection on exactly [0, n).
"""

from __future__ import annotations

_M64 = (1 << 64) - 1


def _mix(x: int) -> int:
    x &= _M64
    x = ((x ^ (x >> 30)) * 0xBF58476D1CE4E5B9) & _M64
    x = ((x ^ (x >> 27)) * 0x94D049BB133111EB) & _M64
    return x ^ (x >> 31)


class Permutation:
    def __init__(self, n: int, seed: int, rounds: int = 4):
        if n < 1:
            raise ValueError("n must be >= 1")
        self.n = n
        bits = max(2, (n - 1).bit_length())
        if bits % 2:
            bits += 1
        self.half = bits // 2
        self.mask = (1 << self.half) - 1
        self.rounds = rounds
        self.key = _mix(seed + 0x9E3779B97F4A7C15)

    def _f(self, x: int, r: int) -> int:
        return _mix(x + self.key + r * 0x9E3779B97F4A7C15) & self.mask

    def _feistel(self, v: int) -> int:
        left, right = v >> self.half, v & self.mask
        for r in range(self.rounds):
            left, right = right, left ^ self._f(right, r)
        return (left << self.half) | right

    def __call__(self, i: int) -> int:
        if not 0 <= i < self.n:
            raise IndexError(i)
        v = self._feistel(i)
        while v >= self.n:
            v = self._feistel(v)
        return v


class ShuffledStream:
    """index(position): sample index at an absolute stream position. Each epoch
    (position // n) uses its own permutation."""

    def __init__(self, n: int, seed: int):
        self.n, self.seed = n, seed
        self._epoch = -1
        self._perm: Permutation | None = None

    def index(self, position: int) -> int:
        epoch, i = divmod(position, self.n)
        if epoch != self._epoch:
            self._perm = Permutation(self.n, self.seed * 1_000_003 + epoch)
            self._epoch = epoch
        return self._perm(i)  # type: ignore[misc]
