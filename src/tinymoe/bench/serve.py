"""Local helper behind the Run tab of ui/index.html (standard library only).

    python -m tinymoe.bench serve [--port 8765]

Serves the page from the repository and runs the benchmark suite when the page asks. It
listens on 127.0.0.1 only, so other computers cannot reach it. The API key you type in the
page is kept in memory for the run, sent only to the model server you named, and is never
written to disk. One run at a time.
"""
from __future__ import annotations

import io
import json
import re
import threading
import time
import urllib.error
import urllib.request
import webbrowser
from contextlib import redirect_stdout
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from types import SimpleNamespace
from urllib.parse import parse_qs, urlparse

from tinymoe.bench import run as R

ROOT = Path(__file__).resolve().parents[3]
NAME = re.compile(r"^[A-Za-z0-9._-]{1,80}$")


class LogBuffer(io.TextIOBase):
    def __init__(self):
        self.parts: list[str] = []
        self.lock = threading.Lock()

    def write(self, s):
        with self.lock:
            self.parts.append(s)
            if len(self.parts) > 4000:
                self.parts = ["".join(self.parts)[-20000:]]
        return len(s)

    def tail(self, n=8000) -> str:
        with self.lock:
            return "".join(self.parts)[-n:]


class Job:
    def __init__(self, root: Path):
        self.root = root
        self.lock = threading.Lock()
        self.status = "idle"      # idle | running | done | error | stopped
        self.params: dict = {}
        self.log = LogBuffer()
        self.error = ""
        self.started = 0.0
        self.ended = 0.0
        self.thread: threading.Thread | None = None

    def snapshot(self) -> dict:
        out_dir = self.root / "results" / self.params.get("run_id", "")
        results = R.summarize(out_dir) if self.params.get("run_id") and out_dir.exists() else []
        return {"status": self.status, "params": {k: v for k, v in self.params.items() if k != "api_key"},
                "log": self.log.tail(), "error": self.error, "results": results,
                "seconds": round((self.ended or time.time()) - self.started) if self.started else 0}

    def start(self, p: dict) -> str | None:
        with self.lock:
            if self.status == "running":
                return "a run is already in progress"
            run_id = str(p.get("run_id") or "").strip()
            if not NAME.match(run_id):
                return "run name: use letters, digits, dot, dash or underscore"
            model = str(p.get("model") or "").strip()
            host = str(p.get("host") or "").strip()
            if not model or not host.startswith(("http://", "https://")):
                return "fill in the server address (http://...) and the model name"
            only = [n for n in (p.get("only") or []) if n in R.ORDER] or None
            limit = int(p.get("limit") or 0) or None
            scale = p.get("scale") if p.get("scale") in ("small", "full") else "small"
            fresh = bool(p.get("fresh"))
            self.params = {"run_id": run_id, "model": model, "host": host, "scale": scale,
                           "limit": limit or 0, "only": only or list(R.ORDER), "fresh": fresh,
                           "api_key": (p.get("api_key") or "").strip() or None,
                           "chat": bool(p.get("chat"))}
            self.log = LogBuffer()
            self.error, self.status = "", "running"
            self.started, self.ended = time.time(), 0.0
            R.STOP.clear()
            self.thread = threading.Thread(target=self._work, daemon=True)
            self.thread.start()
        return None

    def _work(self):
        p = self.params
        out_dir = self.root / "results" / p["run_id"]
        try:
            if p["fresh"] and out_dir.exists():  # only this run's own prediction and score files
                for f in list(out_dir.glob("*.pred.jsonl")) + list(out_dir.glob("*.score.json")):
                    _unlink(f)
            a = SimpleNamespace(
                backend="openai", model=p["model"], host=p["host"], chat=False, num_ctx=4096,
                max_tokens=None, stop=None, no_stop=False, limit=p["limit"] or None,
                scale=p["scale"], only=p["only"], run_id=p["run_id"], data_dir=str(self.root / "data" / "bench"),
                out_dir=str(self.root / "results"), api_key=p["api_key"])
            with redirect_stdout(self.log):
                R.suite(a)
            self.status = "done"
        except R.RunError as e:
            self.error = str(e)
            self.status = "stopped" if R.STOP.is_set() else "error"
        except Exception as e:  # keep the helper alive whatever the run does
            self.error = f"{type(e).__name__}: {e}"
            self.status = "error"
        finally:
            self.params["api_key"] = None  # drop the key from memory
            self.ended = time.time()

    def stop(self):
        R.STOP.set()


def _unlink(f: Path, tries: int = 50) -> None:
    """Delete a file; on Windows it can be briefly open elsewhere (status poll, antivirus)."""
    for i in range(tries):
        try:
            f.unlink(missing_ok=True)
            return
        except PermissionError:
            if i == tries - 1:
                raise
            time.sleep(0.1)


def list_models(host: str, key: str | None) -> dict:
    url = host.rstrip("/")
    url = url[:-3] if url.endswith("/v1") else url
    req = urllib.request.Request(url + "/v1/models", headers={"Authorization": f"Bearer {key}"} if key else {})
    try:
        with urllib.request.urlopen(req, timeout=15) as r:
            data = json.loads(r.read().decode("utf-8"))
        return {"models": [m.get("id") for m in data.get("data", [])]}
    except urllib.error.HTTPError as e:
        return {"error": f"the server answered {e.code}" + (" (it needs an API key)" if e.code == 401 else "")}
    except (urllib.error.URLError, TimeoutError, ValueError) as e:
        return {"error": f"cannot reach {host}: {getattr(e, 'reason', e)}"}


def make_handler(job: Job, port: int):
    page = ROOT / "ui" / "index.html"
    allowed = {f"localhost:{port}", f"127.0.0.1:{port}"}

    class H(BaseHTTPRequestHandler):
        def log_message(self, *a):
            pass

        def _send(self, code, body: bytes, ctype="application/json; charset=utf-8"):
            self.send_response(code)
            self.send_header("Content-Type", ctype)
            self.send_header("Content-Length", str(len(body)))
            self.send_header("Cache-Control", "no-store")
            self.end_headers()
            self.wfile.write(body)

        def _json(self, obj, code=200):
            self._send(code, json.dumps(obj, ensure_ascii=False).encode("utf-8"))

        def _guard(self) -> bool:  # same-origin only: blocks other sites and DNS rebinding
            if self.headers.get("Host", "") not in allowed:
                self._json({"error": "bad host"}, 403)
                return False
            origin = self.headers.get("Origin")
            if origin and origin.replace("http://", "") not in allowed:
                self._json({"error": "bad origin"}, 403)
                return False
            return True

        def do_GET(self):
            if not self._guard():
                return
            u = urlparse(self.path)
            q = {k: v[0] for k, v in parse_qs(u.query).items()}
            if u.path in ("/", "/index.html"):
                self._send(200, page.read_bytes(), "text/html; charset=utf-8")
            elif u.path == "/api/status":
                self._json(job.snapshot())
            elif u.path == "/api/runs":
                d = ROOT / "results"
                runs = sorted(x.name for x in d.iterdir() if x.is_dir()) if d.exists() else []
                self._json({"runs": [{"id": r, "results": R.summarize(d / r)} for r in runs]})
            elif u.path == "/api/file":
                run, name = q.get("run", ""), q.get("name", "")
                f = ROOT / "results" / run / f"{name}.score.json"
                if NAME.match(run) and name in R.ORDER and f.is_file():
                    self._send(200, f.read_bytes())
                else:
                    self._json({"error": "not found"}, 404)
            else:
                self._json({"error": "not found"}, 404)

        def do_POST(self):
            if not self._guard():
                return
            n = int(self.headers.get("Content-Length") or 0)
            try:
                body = json.loads(self.rfile.read(n) or b"{}")
            except json.JSONDecodeError:
                return self._json({"error": "bad json"}, 400)
            path = urlparse(self.path).path
            if path == "/api/run":
                err = job.start(body)
                self._json({"error": err} if err else {"ok": True}, 409 if err else 200)
            elif path == "/api/stop":
                job.stop()
                self._json({"ok": True})
            elif path == "/api/models":
                self._json(list_models(str(body.get("host") or ""), (body.get("api_key") or "").strip() or None))
            else:
                self._json({"error": "not found"}, 404)

    return H


def serve(port: int = 8765, open_browser: bool = True) -> int:
    job = Job(ROOT)
    srv = ThreadingHTTPServer(("127.0.0.1", port), make_handler(job, port))
    url = f"http://localhost:{port}/#run"
    print(f"tinymoe lab at {url}  (Ctrl+C to quit)", flush=True)
    if open_browser:
        threading.Timer(0.8, lambda: webbrowser.open(url)).start()
    try:
        srv.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        R.STOP.set()
        srv.server_close()
    return 0


def add_parser(sub) -> None:
    p = sub.add_parser("serve", help="local helper: serves the UI and runs benchmarks from its Run tab")
    p.add_argument("--port", type=int, default=8765)
    p.add_argument("--no-browser", action="store_true")
    p.set_defaults(fn=lambda a: serve(a.port, not a.no_browser))
