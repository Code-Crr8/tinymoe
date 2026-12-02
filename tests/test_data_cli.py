import contextlib
import io
import json
import shutil
import tempfile
import unittest
from pathlib import Path

from tinymoe.bench import data as D
from tinymoe.bench.cli import main

FIXTURE = Path(__file__).parent / "fixtures" / "mini.jsonl"


def run_cli(*argv):
    out, err = io.StringIO(), io.StringIO()
    with contextlib.redirect_stdout(out), contextlib.redirect_stderr(err):
        code = main(list(argv))
    return code, out.getvalue(), err.getvalue()


class DataTests(unittest.TestCase):
    def setUp(self):
        self.records = D.load_jsonl(FIXTURE)
        self.tmp = Path(tempfile.mkdtemp())
        self.addCleanup(shutil.rmtree, self.tmp, ignore_errors=True)

    def test_validate_catches_problems(self):
        bad = [
            {"id": "a", "input": "x y", "gold": "x y z"},
            {"id": "a", "input": "q", "gold": "q"},  # duplicate id
            {"id": "b", "input": "", "gold": "q"},  # empty input
            {"id": "c", "input": "x  y", "gold": "x y"},  # duplicate input (normalized)
        ]
        problems, _ = D.validate(bad)
        text = "\n".join(problems)
        self.assertIn("duplicate id", text)
        self.assertIn("empty", text)
        self.assertIn("duplicate input", text)

    def test_validate_summary(self):
        problems, s = D.validate(self.records)
        self.assertEqual(problems, [])
        self.assertEqual((s["n_error"], s["n_correct"]), (12, 12))

    def test_split_is_deterministic_stratified_and_disjoint(self):
        d1, t1 = D.split_records(self.records, 0.5, seed=1)
        d2, t2 = D.split_records(self.records, 0.5, seed=1)
        self.assertEqual([r["id"] for r in d1], [r["id"] for r in d2])
        self.assertEqual(len(d1) + len(t1), 24)
        self.assertFalse({r["id"] for r in d1} & {r["id"] for r in t1})
        self.assertEqual(sum(D.is_correct(r) for r in d1), 6)
        self.assertEqual(sum(not D.is_correct(r) for r in d1), 6)
        d3, _ = D.split_records(self.records, 0.5, seed=2)
        self.assertNotEqual([r["id"] for r in d1], [r["id"] for r in d3])

    def test_same_gold_never_straddles_the_split(self):
        recs = list(self.records) + [
            {"id": "x1", "input": "She go home.", "gold": "She goes home."},
            {"id": "x2", "input": "She goes hom.", "gold": "She goes home."},
        ]
        for seed in range(5):
            dev, test = D.split_records(recs, 0.5, seed)
            in_dev = {r["id"] for r in dev}
            self.assertEqual("x1" in in_dev, "x2" in in_dev)

    def test_lock_detects_tampering(self):
        p = self.tmp / "test.jsonl"
        D.write_jsonl(p, self.records)
        with self.assertRaises(PermissionError):
            D.verify_lock(p)
        D.lock_file(p)
        D.verify_lock(p)
        with open(p, "a") as f:
            f.write(json.dumps({"id": "z", "input": "a", "gold": "a"}) + "\n")
        with self.assertRaises(PermissionError):
            D.verify_lock(p)

    def test_overlap_check_flags_exact_and_long_matches(self):
        recs = [
            {"id": "s", "input": "The cat sat on the mat.", "gold": "The cat sat on the mat."},
            {"id": "n", "input": "Nothing here is shared at all.", "gold": "Nothing here is shared at all."},
            {"id": "l", "input": "one two three four five six seven eight nine ten eleven twelve thirteen fourteen",
             "gold": "one two three four five six seven eight nine ten eleven twelve thirteen fourteen"},
        ]
        corpus = [
            "Intro text. the  cat sat on the mat. More text follows.",
            "prefix words one two three four five six seven eight nine ten eleven twelve thirteen suffix",
        ]
        self.assertEqual(D.overlap_check(recs, corpus, n=13), ["l", "s"])


class CliEndToEnd(unittest.TestCase):
    def setUp(self):
        self.tmp = Path(tempfile.mkdtemp())
        self.addCleanup(shutil.rmtree, self.tmp, ignore_errors=True)
        self.all = self.tmp / "all.jsonl"
        shutil.copy(FIXTURE, self.all)

    def test_full_flow_with_test_lock(self):
        self.assertEqual(run_cli("validate", "--data", str(self.all))[0], 0)
        code, _, _ = run_cli("split", "--data", str(self.all), "--out-dir", str(self.tmp), "--dev-frac", "0.5")
        self.assertEqual(code, 0)
        dev, test = self.tmp / "dev.jsonl", self.tmp / "test.jsonl"

        # test split refuses before lock, and after lock without --final
        run_cli("baseline", "--data", str(test), "--kind", "oracle", "--out", str(self.tmp / "p.jsonl"))
        code, _, err = run_cli("score", "--data", str(test), "--pred", str(self.tmp / "p.jsonl"), "--split", "test", "--final")
        self.assertEqual(code, 1)
        self.assertIn("not locked", err)
        run_cli("lock", "--file", str(test))
        code, out, _ = run_cli("score", "--data", str(test), "--pred", str(self.tmp / "p.jsonl"), "--split", "test")
        self.assertEqual(code, 2)
        self.assertIn("--final", out)

        # dev scoring + paired comparison of oracle vs identity
        for kind in ("oracle", "identity"):
            run_cli("baseline", "--data", str(dev), "--kind", kind, "--out", str(self.tmp / f"{kind}.jsonl"))
            code, out, _ = run_cli(
                "score", "--data", str(dev), "--pred", str(self.tmp / f"{kind}.jsonl"),
                "--split", "dev", "--run-id", kind, "--out-json", str(self.tmp / f"{kind}.json"),
                "--matrix-csv", str(self.tmp / "matrix.csv"))
            self.assertEqual(code, 0)
            self.assertIn("exact match (inputs with errors)", out)
        code, out, _ = run_cli("compare", "--a", str(self.tmp / "oracle.json"), "--b", str(self.tmp / "identity.json"))
        self.assertEqual(code, 0)
        self.assertIn("verdict (A vs B):", out)
        self.assertTrue((self.tmp / "matrix.csv").read_text().count("\n") >= 5)

        # locked test scores once with --final and logs usage
        code, out, _ = run_cli("score", "--data", str(test), "--pred", str(self.tmp / "p.jsonl"), "--split", "test", "--final", "--run-id", "final")
        self.assertEqual(code, 0)
        self.assertIn("test-set use #1", out)

    def test_compare_rejects_runs_on_different_files(self):
        dev = self.tmp / "dev.jsonl"
        D.write_jsonl(dev, D.load_jsonl(self.all)[:12])
        other = self.tmp / "other.jsonl"
        D.write_jsonl(other, D.load_jsonl(self.all)[12:])
        for name, f in (("a", dev), ("b", other)):
            run_cli("baseline", "--data", str(f), "--kind", "oracle", "--out", str(self.tmp / f"{name}.p"))
            run_cli("score", "--data", str(f), "--pred", str(self.tmp / f"{name}.p"), "--split", "dev",
                    "--out-json", str(self.tmp / f"{name}.json"))
        code, out, _ = run_cli("compare", "--a", str(self.tmp / "a.json"), "--b", str(self.tmp / "b.json"))
        self.assertEqual(code, 1)

    def test_overlap_command_exit_code(self):
        corpus = self.tmp / "corpus.txt"
        corpus.write_text("Filler. The cat sat on the mat. Done.\n")
        code, out, _ = run_cli("overlap", "--data", str(self.all), "--corpus", str(corpus))
        self.assertEqual(code, 1)
        self.assertIn("t13", out)


if __name__ == "__main__":
    unittest.main()
