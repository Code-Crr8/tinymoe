"""One JSON object per line, flushed on every write, so a live run can be watched
and a crashed run still has its history. Read by the web UI (ui/index.html)."""

from __future__ import annotations

import json
import time
from pathlib import Path


class JsonlLog:
    def __init__(self, path: str | Path):
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)

    def __call__(self, row: dict) -> None:
        row = {"t": round(time.time(), 3), **row}
        with open(self.path, "a", encoding="utf-8") as f:
            f.write(json.dumps(row) + "\n")
            f.flush()
