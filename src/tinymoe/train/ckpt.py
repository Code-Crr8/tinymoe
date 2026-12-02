"""Atomic checkpoint directories, latest-valid lookup, pruning, config hash.

A checkpoint is a directory step_XXXXXXXX/ containing the caller's files (model,
optimizer, RNG ...), state.json, and a COMPLETE marker written last. The directory
is built under a temporary name and renamed into place, so a crash can never leave
something that looks valid but is half written.
"""

from __future__ import annotations

import hashlib
import json
import os
import shutil
from pathlib import Path


def config_hash(cfg: dict) -> str:
    return hashlib.sha256(json.dumps(cfg, sort_keys=True, default=str).encode()).hexdigest()[:16]


def _fsync_dir(path: Path) -> None:
    try:
        fd = os.open(path, os.O_RDONLY)
        try:
            os.fsync(fd)
        finally:
            os.close(fd)
    except OSError:  # not supported on every platform
        pass


def atomic_write_text(path: Path, text: str) -> None:
    tmp = path.with_name(path.name + ".tmp")
    with open(tmp, "w", encoding="utf-8") as f:
        f.write(text)
        f.flush()
        os.fsync(f.fileno())
    os.replace(tmp, path)


class CheckpointStore:
    def __init__(self, root: str | Path, keep: int = 2):
        self.root = Path(root)
        self.keep = keep
        self.root.mkdir(parents=True, exist_ok=True)

    @staticmethod
    def _name(step: int) -> str:
        return f"step_{step:08d}"

    def begin(self, step: int) -> Path:
        tmp = self.root / f".tmp_{self._name(step)}"
        if tmp.exists():
            shutil.rmtree(tmp)
        tmp.mkdir(parents=True)
        return tmp

    def commit(self, tmp: Path, step: int, state: dict) -> Path:
        atomic_write_text(tmp / "state.json", json.dumps(state, indent=2, default=str))
        atomic_write_text(tmp / "COMPLETE", "ok\n")
        _fsync_dir(tmp)
        final = self.root / self._name(step)
        if final.exists():
            shutil.rmtree(final)
        os.replace(tmp, final)
        _fsync_dir(self.root)
        self.prune()
        return final

    def complete(self) -> list[Path]:
        out = [p for p in self.root.glob("step_*") if (p / "COMPLETE").exists()]
        return sorted(out, key=lambda p: int(p.name.split("_")[1]))

    def latest(self) -> Path | None:
        c = self.complete()
        return c[-1] if c else None

    @staticmethod
    def load_state(path: Path) -> dict:
        return json.loads((Path(path) / "state.json").read_text(encoding="utf-8"))

    def prune(self) -> None:
        for p in self.root.glob(".tmp_step_*"):
            shutil.rmtree(p, ignore_errors=True)
        for p in self.complete()[: -self.keep]:
            shutil.rmtree(p, ignore_errors=True)
        for p in self.root.glob("step_*"):  # incomplete leftovers
            if not (p / "COMPLETE").exists():
                shutil.rmtree(p, ignore_errors=True)
