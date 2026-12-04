"""The local helper behind the Run tab: start, status, stop, retry, key handling, guards."""
import json
import tempfile
import threading
import time
import unittest
import urllib.error
import urllib.request
from http.server import ThreadingHTTPServer
from pathlib import Path

from tinymoe.bench import run as R, serve as S
from test_run import Fake, oracle_answers


def call(base, path, body=None, headers=None):
    req = urllib.request.Request(base + path, data=None if body is None else json.dumps(body).encode(),
                                 headers={"Content-Type": "application/json", **(headers or {})})
    try:
        with urllib.request.urlopen(req, timeout=30) as r:
            return r.status, json.loads(r.read().decode("utf-8"))
    except urllib.error.HTTPError as e:
        return e.code, json.loads(e.read().decode("utf-8"))


class ServeTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.tmpdir = tempfile.TemporaryDirectory()
        cls.root = Path(cls.tmpdir.name)
        (cls.root / "ui").mkdir()
        (cls.root / "ui" / "index.html").write_text("<title>Tinymoe Lab</title>", encoding="utf-8")
        gen = cls.root / "gen"
        gen.mkdir()
        cls.answers = oracle_answers(gen)
        cls.job = S.Job(cls.root)
        S.ROOT = cls.root
        cls.srv = ThreadingHTTPServer(("127.0.0.1", 0), S.make_handler(cls.job, 0))
        port = cls.srv.server_port
        cls.srv.RequestHandlerClass = S.make_handler(cls.job, port)
        threading.Thread(target=cls.srv.serve_forever, daemon=True).start()
        cls.base = f"http://127.0.0.1:{port}"

    @classmethod
    def tearDownClass(cls):
        cls.srv.shutdown()
        cls.srv.server_close()
        cls.tmpdir.cleanup()

    def wait(self, states, timeout=180):
        end = time.time() + timeout
        while time.time() < end:
            st = call(self.base, "/api/status")[1]
            if st["status"] in states:
                return st
            time.sleep(0.1)
        self.fail(f"timed out waiting for {states}; last status: {json.dumps(st)[:600]}")

    def params(self, host, **kw):
        p = {"host": host + "/v1", "model": "m", "run_id": "t1", "scale": "small", "limit": 0,
             "only": ["translate", "reasoning"]}
        p.update(kw)
        return p

    def test_01_page_is_served_and_guards_hold(self):
        with urllib.request.urlopen(self.base + "/") as r:
            self.assertIn(b"Tinymoe Lab", r.read())
        self.assertEqual(call(self.base, "/api/status", headers={"Host": "evil.example"})[0], 403)
        self.assertEqual(call(self.base, "/api/stop", {}, headers={"Origin": "http://evil.example"})[0], 403)
        self.assertEqual(call(self.base, "/api/file?run=..%2f..&name=translate")[0], 404)
        self.assertEqual(call(self.base, "/api/file?run=nope&name=translate")[0], 404)

    def test_02_run_scores_and_serves_files(self):
        fake = Fake(self.answers)
        self.addCleanup(fake.close)
        self.assertEqual(call(self.base, "/api/run", self.params(fake.host))[0], 200)
        st = self.wait({"done", "error"})
        self.assertEqual(st["status"], "done", st.get("error"))
        heads = {r["name"]: r["rate"] for r in st["results"]}
        self.assertEqual(heads, {"translate": 1.0, "reasoning": 1.0})
        code, score = call(self.base, "/api/file?run=t1&name=translate")
        self.assertEqual((code, score["exact"]["rate"]), (200, 1.0))
        self.assertIn("t1", [r["id"] for r in call(self.base, "/api/runs")[1]["runs"]])

    def test_03_retry_resumes_and_fresh_starts_over(self):
        fake = Fake(self.answers)
        self.addCleanup(fake.close)
        call(self.base, "/api/run", self.params(fake.host, run_id="t2", only=["translate"]))
        self.wait({"done"})
        n1 = len(fake.calls)
        call(self.base, "/api/run", self.params(fake.host, run_id="t2", only=["translate"]))
        self.wait({"done"})
        self.assertEqual(len(fake.calls), n1, "retry must not ask again for finished items")
        call(self.base, "/api/run", self.params(fake.host, run_id="t2", only=["translate"], fresh=True))
        self.wait({"done"})
        self.assertEqual(len(fake.calls), 2 * n1)

    def test_04_api_key_is_sent_but_never_stored_or_reported(self):
        seen = []
        fake = Fake(self.answers)
        self.addCleanup(fake.close)
        orig = R._post

        def spy(url, payload, timeout, headers=None, retries=3):
            seen.append((headers or {}).get("Authorization"))
            return orig(url, payload, timeout, headers, retries)

        R._post = spy
        self.addCleanup(setattr, R, "_post", orig)
        call(self.base, "/api/run", self.params(fake.host, run_id="t3", only=["translate"], api_key="sk-secret-123"))
        st = self.wait({"done"})
        self.assertEqual(set(seen), {"Bearer sk-secret-123"})
        self.assertNotIn("sk-secret-123", json.dumps(st))
        self.assertIsNone(self.job.params["api_key"])
        for f in self.root.rglob("*"):
            if f.is_file() and f.suffix in (".json", ".jsonl", ".txt"):
                self.assertNotIn("sk-secret-123", f.read_text(encoding="utf-8"))

    def test_05_stop_keeps_finished_items(self):
        fake = Fake(self.answers)
        self.addCleanup(fake.close)
        orig = R.OpenAIBackend.generate

        def slow(self_, *a, **k):
            time.sleep(0.05)
            return orig(self_, *a, **k)

        R.OpenAIBackend.generate = slow
        self.addCleanup(setattr, R.OpenAIBackend, "generate", orig)
        call(self.base, "/api/run", self.params(fake.host, run_id="t4", only=["translate"]))
        time.sleep(0.4)
        self.assertEqual(call(self.base, "/api/run", self.params(fake.host, run_id="t5"))[0], 409)
        call(self.base, "/api/stop", {})
        st = self.wait({"stopped", "error", "done"})
        self.assertEqual(st["status"], "stopped")
        kept = (self.root / "results" / "t4" / "translate.pred.jsonl").read_text(encoding="utf-8").count("\n")
        self.assertTrue(0 < kept < 192, kept)

    def test_06_bad_input_and_server_errors_are_reported(self):
        self.assertEqual(call(self.base, "/api/run", {"host": "x", "model": "m", "run_id": "ok"})[0], 409)
        self.assertEqual(call(self.base, "/api/run", self.params("http://127.0.0.1:1", run_id="../x"))[0], 409)
        fake = Fake({}, fail=True)
        self.addCleanup(fake.close)
        from unittest import mock
        with mock.patch.object(R.time, "sleep"):
            call(self.base, "/api/run", self.params(fake.host, run_id="t6", only=["translate"]))
            st = self.wait({"error", "done"})
        self.assertEqual(st["status"], "error")
        self.assertIn("failed", st["error"])
        code, j = call(self.base, "/api/models", {"host": "http://127.0.0.1:1"})
        self.assertIn("error", j)


if __name__ == "__main__":
    unittest.main()
