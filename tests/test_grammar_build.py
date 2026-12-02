import contextlib
import io
import json
import shutil
import tempfile
import unittest
from collections import Counter
from pathlib import Path

from tinymoe.bench import data as D
from tinymoe.bench.cli import main as bench_main
from tinymoe.data import grammar as G
from tinymoe.data.cli import main as data_main

CLEAN = Path(__file__).parent / "fixtures" / "clean_demo.txt"


class CleanTests(unittest.TestCase):
    def test_filters(self):
        self.assertEqual(G.clean_sentence("  She   doesn’t  like   it  today.  "),
                         "She doesn't like it today.")
        self.assertIsNone(G.clean_sentence("too short."))
        self.assertIsNone(G.clean_sentence("lowercase start of a sentence here."))
        self.assertIsNone(G.clean_sentence("No final punctuation here at all"))
        self.assertIsNone(G.clean_sentence("Café au lait is a drink people like."))
        self.assertIsNone(G.clean_sentence("This has ### the delimiter inside it."))
        self.assertIsNone(G.clean_sentence("word " * 40 + "end."))

    def test_dedupe_ignores_case(self):
        out = list(G.clean_sentences(["She goes home now.", "SHE GOES HOME NOW.", "She goes home now."]))
        self.assertEqual(out, ["She goes home now."])

    def test_prompt_format(self):
        p, t = G.make_example("She go home.", "She goes home.")
        self.assertEqual(p, "### Incorrect:\nShe go home.\n### Corrected:\n")
        self.assertEqual(t, "She goes home.")


class BuildTests(unittest.TestCase):
    def setUp(self):
        self.tmp = Path(tempfile.mkdtemp())
        self.addCleanup(shutil.rmtree, self.tmp, ignore_errors=True)

    def build(self, name="out", **kw):
        return G.build([str(CLEAN)], str(self.tmp / name), **kw)

    def rows(self, name, f):
        return D.load_jsonl(self.tmp / name / f)

    def test_structure_and_counts(self):
        s = self.build(variants=20, val_frac=0.15, seed=1)
        train, val = self.rows("out", "train.jsonl"), self.rows("out", "val.jsonl")
        self.assertEqual(s["train_pairs"], len(train))
        self.assertEqual(s["val_pairs"], len(val))
        self.assertGreater(len(train), 200)
        self.assertGreater(len(val), 0)
        for r in train + val:
            if r["types"]:
                self.assertNotEqual(r["input"], r["gold"])
            else:
                self.assertEqual(r["input"], r["gold"])

    def test_all_error_types_show_up(self):
        s = self.build(variants=40, val_frac=0.0, seed=3)
        missing = set(G.DEFAULT_WEIGHTS) - set(s["error_type_counts"])
        self.assertEqual(missing, set())

    def test_stats_report_type_shares_against_targets(self):
        s = self.build(variants=20, val_frac=0.0, seed=3)
        self.assertAlmostEqual(sum(s["error_type_share"].values()), 1.0, places=1)
        self.assertAlmostEqual(sum(s["error_type_target"].values()), 1.0, places=1)
        self.assertEqual(set(s["error_type_target"]), set(G.DEFAULT_WEIGHTS))

    def test_identity_share_close_to_target(self):
        for seed in (3, 4):
            s = self.build(f"o{seed}", variants=3, val_frac=0.0, seed=seed, identity_frac=0.22)
            self.assertAlmostEqual(s["identity_share"], 0.22, delta=0.08)

    def test_at_most_one_identity_pair_per_sentence(self):
        s = self.build(variants=40, val_frac=0.0, seed=3, identity_frac=0.22)
        ids = Counter(r["gold"] for r in self.rows("out", "train.jsonl") if not r["types"])
        self.assertLessEqual(max(ids.values()), 1)
        self.assertLess(s["identity_share"], 0.08)  # far below target: documented limit
        self.assertAlmostEqual(s["identity_share_nominal_ceiling"], 1 / 41)

    def test_identity_can_be_switched_off(self):
        s = self.build(variants=3, val_frac=0.0, seed=3, identity_frac=0.0)
        self.assertEqual(s["identity_share"], 0.0)

    def test_val_sentences_never_appear_in_train(self):
        self.build(variants=20, val_frac=0.25, seed=2)
        train_gold = {r["gold"] for r in self.rows("out", "train.jsonl")}
        val_gold = {r["gold"] for r in self.rows("out", "val.jsonl")}
        self.assertTrue(val_gold)
        self.assertFalse(train_gold & val_gold)

    def test_val_is_in_benchmark_format_and_scores(self):
        self.build(variants=10, val_frac=0.3, seed=2)
        val = self.tmp / "out" / "val.jsonl"
        problems, summary = D.validate(D.load_jsonl(val))
        self.assertEqual(problems, [])
        self.assertGreater(summary["n_error"], 0)
        self.assertGreater(summary["n_correct"], 0)
        pred = self.tmp / "oracle.jsonl"
        with contextlib.redirect_stdout(io.StringIO()):
            self.assertEqual(bench_main(["baseline", "--data", str(val), "--kind", "oracle", "--out", str(pred)]), 0)
            self.assertEqual(bench_main(["score", "--data", str(val), "--pred", str(pred), "--split", "synthetic"]), 0)

    def test_deterministic_and_order_independent(self):
        self.build("a", variants=8, seed=4)
        self.build("b", variants=8, seed=4)
        self.assertEqual((self.tmp / "a" / "train.jsonl").read_text(), (self.tmp / "b" / "train.jsonl").read_text())
        # same seed, different corpus order: each sentence gets identical variants
        rev = self.tmp / "rev.txt"
        rev.write_text("".join(reversed(CLEAN.read_text().splitlines(keepends=True))))
        G.build([str(rev)], str(self.tmp / "c"), variants=8, seed=4)
        key = lambda rows: sorted((r["gold"], r["input"]) for r in rows)
        self.assertEqual(key(self.rows("a", "train.jsonl") + self.rows("a", "val.jsonl")),
                         key(self.rows("c", "train.jsonl") + self.rows("c", "val.jsonl")))

    def test_exclude_eval_blocklist(self):
        evalf = self.tmp / "eval.jsonl"
        D.write_jsonl(evalf, [{"id": "e1", "input": "She go to school every day.",
                               "gold": "She goes to school every day."}])
        self.build(variants=10, val_frac=0.2, seed=2, exclude_eval=str(evalf))
        golds = {r["gold"] for r in self.rows("out", "train.jsonl") + self.rows("out", "val.jsonl")}
        self.assertNotIn("She goes to school every day.", golds)
        self.assertIn("He has a new bike.", golds)

    def test_rules_file(self):
        rules = self.tmp / "rules.json"
        rules.write_text(json.dumps([{"category": "demo", "pattern": r"\bbeautiful\b",
                                      "replace": "beautifull", "weight": 5}]))
        s = self.build(variants=30, val_frac=0.0, seed=2, rules_path=str(rules))
        self.assertGreater(s["error_type_counts"].get("demo", 0), 0)

    def test_cli_build_and_inspect(self):
        out = io.StringIO()
        with contextlib.redirect_stdout(out):
            self.assertEqual(data_main(["build", "--clean", str(CLEAN), "--out-dir", str(self.tmp / "cli"),
                                        "--variants", "5"]), 0)
            self.assertEqual(data_main(["inspect", "--data", str(self.tmp / "cli" / "train.jsonl"), "--n", "5"]), 0)
        text = out.getvalue()
        self.assertIn("identity_share", text)
        self.assertIn("gold:", text)


if __name__ == "__main__":
    unittest.main()
