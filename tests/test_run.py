"""The model runner talks to a local server over HTTP. These tests start a fake one that
answers every prompt with the oracle answer, so a full suite run must score 100%."""
import io
import json
import tempfile
import threading
import unittest
from contextlib import redirect_stdout
from http.server import BaseHTTPRequestHandler, HTTPServer
from pathlib import Path
from unittest import mock

from tinymoe.bench import cli, run as R


class Fake:
    """Serves Ollama's /api/generate and the OpenAI-style /v1/completions."""

    def __init__(self, answers: dict, done_reason="stop", fail=False):
        self.answers, self.calls, self.fail, self.done_reason = answers, [], fail, done_reason
        outer = self

        class H(BaseHTTPRequestHandler):
            def log_message(self, *a):
                pass

            def do_POST(self):
                body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
                outer.calls.append((self.path, body))
                if outer.fail:
                    self.send_response(500)
                    self.end_headers()
                    return
                text = outer.answers.get(body["prompt"], "")
                if self.path == "/api/generate":
                    out = {"response": text, "eval_count": 7, "done_reason": outer.done_reason}
                else:
                    out = {"choices": [{"text": text, "finish_reason": outer.done_reason}],
                           "usage": {"completion_tokens": 7}}
                data = json.dumps(out).encode()
                self.send_response(200)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(data)))
                self.end_headers()
                self.wfile.write(data)

        self.srv = HTTPServer(("127.0.0.1", 0), H)
        self.host = f"http://127.0.0.1:{self.srv.server_port}"
        threading.Thread(target=self.srv.serve_forever, daemon=True).start()

    def close(self):
        self.srv.shutdown()
        self.srv.server_close()


def quiet(argv):
    with redirect_stdout(io.StringIO()):
        return cli.main(argv)


def oracle_answers(tmp: Path) -> dict:
    """Generate every benchmark's items small, and map each prompt to its oracle output."""
    ans = {}
    sc = R.SCALES["small"]
    gens = {n: ([f"{n}-gen", *sc[n]], f"{n}-baseline", "items") for n in ("memory", "reasoning", "translate", "nextjs")}
    for name, (gen, base, key) in gens.items():
        items = tmp / f"{name}.jsonl"
        quiet(gen + ["--out", str(items)])
        pred = tmp / f"{name}.oracle.jsonl"
        quiet([base, "--items", str(items), "--kind", "oracle", "--out", str(pred)])
        out = {r["id"]: r["output"] for r in R.read_items(pred)}
        for it in R.read_items(items):
            ans[it["prompt"]] = out[it["id"]]
    items, steps = tmp / "toolcall.jsonl", tmp / "toolcall.steps.jsonl"
    quiet(["toolcall-gen", *sc["toolcall"], "--out", str(items), "--steps-out", str(steps)])
    pred = tmp / "toolcall.oracle.jsonl"
    quiet(["toolcall-baseline", "--steps", str(steps), "--kind", "oracle", "--out", str(pred)])
    out = {r["id"]: r["output"] for r in R.read_items(pred)}
    for it in R.read_items(steps):
        ans[it["prompt"]] = out[it["id"]]
    return ans


class RunnerTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.tmpdir = tempfile.TemporaryDirectory()
        cls.tmp = Path(cls.tmpdir.name)
        cls.answers = oracle_answers(cls.tmp / "gen") if (cls.tmp / "gen").mkdir() is None else {}

    @classmethod
    def tearDownClass(cls):
        cls.tmpdir.cleanup()

    def test_suite_with_oracle_server_scores_perfectly(self):
        for backend in ("ollama", "openai"):
            fake = Fake(self.answers)
            self.addCleanup(fake.close)
            out = self.tmp / f"suite-{backend}"
            buf = io.StringIO()
            with redirect_stdout(buf):
                rc = cli.main(["suite", "--model", "m", "--backend", backend, "--host", fake.host,
                               "--scale", "small", "--data-dir", str(out / "data"),
                               "--out-dir", str(out / "results")])
            self.assertEqual(rc, 0, buf.getvalue())
            for name in ("translate", "toolcall", "reasoning", "memory", "nextjs"):
                s = json.loads((out / "results" / "m" / f"{name}.score.json").read_text(encoding="utf-8"))
                head = s["exact"] if name == "translate" else s["pass"] if name == "nextjs" else s["overall"]
                self.assertEqual(head["rate"], 1.0, f"{backend} {name}")
            self.assertIn("Results for m", buf.getvalue())
            path = "/api/generate" if backend == "ollama" else "/v1/completions"
            self.assertTrue(all(c[0] == path for c in fake.calls))

    def test_request_options_and_token_accounting(self):
        fake = Fake({}, done_reason="length")
        self.addCleanup(fake.close)
        items = [{"id": "a", "prompt": "Translate English to French.\nEnglish: boy\nFrench:",
                  "lang": "fr", "direction": "to"}]
        out = self.tmp / "opts.jsonl"
        R.run_items(items, out, R.OllamaBackend("m", fake.host, raw=True, num_ctx=2048), quiet=True)
        body = fake.calls[0][1]
        self.assertTrue(body["raw"])
        self.assertEqual(body["options"]["temperature"], 0)
        self.assertEqual(body["options"]["num_ctx"], 2048)
        self.assertEqual(body["options"]["stop"], ["\n"])
        row = R.read_items(out)[0]
        self.assertEqual((row["n_tokens"], row["hit_cap"]), (7, True))

    def test_resume_skips_finished_items(self):
        fake = Fake({"p1": "x", "p2": "y", "p3": "z"})
        self.addCleanup(fake.close)
        items = [{"id": f"i{k}", "prompt": f"p{k}"} for k in (1, 2, 3)]
        out = self.tmp / "resume.jsonl"
        out.write_text(json.dumps({"id": "i1", "output": "x", "n_tokens": 1, "hit_cap": False}) + "\n", encoding="utf-8")
        n = R.run_items(items, out, R.OpenAIBackend("m", fake.host), quiet=True)
        self.assertEqual(n, 2)
        self.assertEqual([r["id"] for r in R.read_items(out)], ["i1", "i2", "i3"])
        self.assertEqual(len(fake.calls), 2)

    def test_server_failure_is_a_clean_error_and_keeps_progress(self):
        fake = Fake({}, fail=True)
        self.addCleanup(fake.close)
        out = self.tmp / "fail.jsonl"
        with mock.patch.object(R.time, "sleep"):
            with self.assertRaises(R.RunError):
                R.run_items([{"id": "a", "prompt": "p"}], out, R.OllamaBackend("m", fake.host), quiet=True)
            buf = io.StringIO()
            with redirect_stdout(buf):
                rc = cli.main(["run", "--items", str(self.tmp / "gen" / "translate.jsonl"), "--out",
                               str(self.tmp / "fail2.jsonl"), "--model", "m", "--host", fake.host])
            self.assertEqual(rc, 1)

    def test_openai_host_may_include_the_v1_suffix(self):
        fake = Fake({"p": "ok"})
        self.addCleanup(fake.close)
        for suffix in ("", "/", "/v1", "/v1/"):
            b = R.OpenAIBackend("m", fake.host + suffix)
            self.assertEqual(b.generate("p", 8, []).text, "ok")
        self.assertTrue(all(c[0] == "/v1/completions" for c in fake.calls))

    def test_limit_takes_an_evenly_spaced_subset(self):
        items = [{"id": str(i)} for i in range(100)]
        got = [i["id"] for i in R.sample(items, 10)]
        self.assertEqual(got, [str(i * 10) for i in range(10)])
        self.assertEqual(len(R.sample(items, None)), 100)

    def test_grammar_items_get_the_training_prompt_and_a_newline_stop(self):
        it = {"id": "g1", "input": "She go home.", "gold": "She goes home."}
        self.assertEqual(R.prompt_of(it), "### Incorrect:\nShe go home.\n### Corrected:\n")
        self.assertEqual(R.profile(it), (128, ["\n"]))

    def test_profiles_by_benchmark(self):
        self.assertEqual(R.profile({"expected_path": "x"})[1], [])
        self.assertEqual(R.profile({"needles": [], "id": "m"})[0], 24)
        self.assertEqual(R.profile({"family": "totals", "k": 1, "format": "cot"}), (256, []))
        self.assertEqual(R.profile({"family": "totals", "k": 1, "format": "direct"}), (32, ["\n"]))


if __name__ == "__main__":
    unittest.main()
