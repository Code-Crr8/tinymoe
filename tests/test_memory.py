import contextlib
import io
import json
import re
import shutil
import tempfile
import unittest
from pathlib import Path

from tinymoe.bench import data as D
from tinymoe.bench import memory as M
from tinymoe.bench.cli import main as bench_main

KW = dict(lengths=(100, 200), depths=(0, 25, 50, 75, 100), n=2, chain_depths=(0, 50, 100))


def preds_for(items, kind):
    return {p["id"]: p for p in M.baseline_preds(items, kind)}


class GenerateTests(unittest.TestCase):
    def setUp(self):
        self.items = M.generate(**KW)

    def test_counts_per_kind(self):
        c = {}
        for it in self.items:
            c[it["kind"]] = c.get(it["kind"], 0) + 1
        self.assertEqual(c, {"single": 20, "multi": 12, "chain": 36, "control": 4})
        self.assertEqual(len({it["id"] for it in self.items}), len(self.items))

    def test_deterministic_and_seeded(self):
        self.assertEqual(M.generate(**KW), self.items)
        self.assertNotEqual([i["prompt"] for i in M.generate(seed=1, **KW)], [i["prompt"] for i in self.items])

    def test_filler_vocabulary_has_no_needle_words(self):
        words = set()
        for pool in (M._SUBJ, M._VERB, M._PLACE, M._WHEN):
            for phrase in pool:
                words |= set(re.findall(r"[a-z']+", phrase.lower()))
        self.assertFalse(words & M.NEEDLE_WORDS, words & M.NEEDLE_WORDS)

    def test_needle_words_appear_only_in_needles_and_the_stem(self):
        for it in self.items:
            text = it["prompt"]
            for n in it["needles"]:
                text = text.replace(n["text"], " ")
            text = text.replace(it["stem"], " ")
            leaked = set(re.findall(r"[a-z']+", text.lower())) & M.NEEDLE_WORDS
            self.assertFalse(leaked, (it["id"], leaked))

    def test_length_and_depth_placement(self):
        for it in self.items:
            self.assertGreaterEqual(it["n_words"], it["length"])
            self.assertLess(it["n_words"], it["length"] + 45)
            if it["kind"] == "single":
                n = it["needles"][0]
                self.assertEqual(it["prompt"].count(n["text"]), 1)
                self.assertLessEqual(abs(n["actual_depth"] - it["depth"]), 14, it["id"])
                if it["depth"] == 0:
                    self.assertEqual(n["actual_depth"], 0.0)
                if it["depth"] == 100:
                    self.assertGreater(n["actual_depth"], 85)

    def test_control_has_no_needle_and_the_answer_is_not_in_the_text(self):
        ctrl = [i for i in self.items if i["kind"] == "control"]
        self.assertEqual(len(ctrl), 4)
        for it in ctrl:
            self.assertEqual(it["needles"], [])
            self.assertNotIn(it["answer"].lower(), it["prompt"].lower())

    def test_multi_sets_share_one_haystack_and_ask_each_needle(self):
        sets = {}
        for it in self.items:
            if it["kind"] == "multi":
                sets.setdefault(it["set_id"], []).append(it)
        self.assertEqual(len(sets), 4)
        for group in sets.values():
            self.assertEqual(len(group), 3)
            bodies = {g["prompt"][: -len(g["stem"])] for g in group}
            self.assertEqual(len(bodies), 1)
            self.assertEqual(sorted(g["depth"] for g in group), [10, 50, 90])
            self.assertEqual(len({g["answer"] for g in group}), 3)
            for g in group:
                self.assertEqual(len(g["needles"]), 3)
                self.assertTrue(any(n["value"] == g["answer"] and n["depth"] == g["depth"] for n in g["needles"]))

    def test_chain_links_key_to_target_and_has_a_decoy(self):
        for it in (i for i in self.items if i["kind"] == "chain"):
            by = {n["role"]: n for n in it["needles"]}
            self.assertEqual(set(by), {"key", "target", "decoy"})
            owner = by["key"]["value"]
            self.assertIn(owner, by["target"]["text"].lower())
            self.assertNotIn(owner, by["decoy"]["text"].lower())
            self.assertEqual(it["answer"], by["target"]["value"])
            self.assertNotEqual(by["target"]["value"], by["decoy"]["value"])
            self.assertEqual((it["depth"], it["depth2"]), (by["key"]["depth"], by["target"]["depth"]))
            color_obj = re.search(r"key to the (\w+ \w+) belongs", by["key"]["text"]).group(1)
            self.assertIn(color_obj, it["question"])

    def test_qa_format(self):
        it = M.generate(lengths=(100,), depths=(50,), n=1, kinds=("single",), fmt="qa")[0]
        self.assertTrue(it["prompt"].startswith("### Context:\n"))
        self.assertTrue(it["prompt"].endswith("### Question:\n" + it["question"] + "\n### Answer:\n"))

    def test_validation_and_custom_filler(self):
        with self.assertRaises(ValueError):
            M.generate(fmt="chat")
        with self.assertRaises(ValueError):
            M.generate(kinds=("single", "nope"))
        with self.assertRaises(ValueError):  # every line uses a needle word
            M.generate(lengths=(50,), depths=(0,), n=1, kinds=("single",), filler_lines=["Mira likes the red box a lot today."])
        line = "The weather stayed calm over the wide valley all week."
        it = M.generate(lengths=(60,), depths=(50,), n=1, kinds=("single",), filler_lines=[line, "Bad line with red box inside it today."])[0]
        self.assertIn(line, it["prompt"])
        self.assertNotIn("Bad line", it["prompt"])


class ScoreTests(unittest.TestCase):
    def setUp(self):
        self.items = M.generate(**KW)

    def test_extract_answer(self):
        self.assertEqual(M.extract_answer(" 4821."), "4821")
        self.assertEqual(M.extract_answer("Plum, I think"), "plum")
        self.assertEqual(M.extract_answer("\n\nParis\n"), "paris")
        self.assertEqual(M.extract_answer(""), "")
        self.assertEqual(M.extract_answer("---"), "")

    def test_oracle_is_the_ceiling(self):
        s = M.score_memory(self.items, preds_for(self.items, "oracle"))
        self.assertEqual(s["overall"]["rate"], 1.0)
        self.assertEqual(s["all_found"]["rate"], 1.0)
        self.assertEqual(s["effective_length"]["value"], 200)
        self.assertTrue(all(c["rate"] == 1.0 for c in s["grid_single"]["cells"].values()))
        self.assertEqual(s["middle_gap"]["gap"], 0.0)
        self.assertEqual(s["control_guess_rate"]["rate"], 0.0)  # nothing to find without a needle

    def test_empty_is_the_floor(self):
        s = M.score_memory(self.items, preds_for(self.items, "empty"))
        self.assertEqual(s["overall"]["rate"], 0.0)
        self.assertIsNone(s["effective_length"]["value"])
        self.assertEqual(s["control_guess_rate"]["rate"], 0.0)

    def test_last_needle_diagnostic_exposes_multi_needle_failures(self):
        s = M.score_memory(self.items, preds_for(self.items, "last-needle"))
        self.assertEqual(s["by_kind"]["single"]["rate"], 1.0)
        self.assertLess(s["by_kind"]["multi"]["rate"], 0.5)
        self.assertEqual(s["all_found"]["rate"], 0.0)
        # the 90% needle is the last one in every set, so only it can be right
        self.assertEqual(s["grid_multi"]["cells"]["100|90"]["rate"], 1.0)
        self.assertEqual(s["grid_multi"]["cells"]["100|10"]["rate"], 0.0)

    def test_chain_grid_has_every_depth_pair(self):
        s = M.score_memory(self.items, preds_for(self.items, "oracle"))
        g = s["grid_chain"]
        self.assertEqual(g["depths_a"], [0, 50, 100])
        self.assertEqual(g["depths_b"], [0, 50, 100])
        self.assertEqual(len(g["cells"]), 2 * 3 * 3)

    def test_missing_predictions(self):
        preds = preds_for(self.items, "oracle")
        preds.pop(self.items[0]["id"])
        with self.assertRaises(ValueError):
            M.score_memory(self.items, preds)
        self.assertEqual(M.score_memory(self.items, preds, allow_missing=True)["n_missing"], 1)

    def test_partial_model_effective_length_stops_at_first_failure(self):
        # right for 100-word items, wrong for 200-word items
        preds = {}
        for it in self.items:
            preds[it["id"]] = {"id": it["id"], "output": it["answer"] if it["length"] == 100 else "x"}
        s = M.score_memory(self.items, preds)
        self.assertEqual(s["effective_length"]["value"], 100)
        self.assertEqual(s["by_length"]["100"]["rate"], 1.0)
        self.assertEqual(s["by_length"]["200"]["rate"], 0.0)

    def test_compare(self):
        a = M.score_memory(self.items, preds_for(self.items, "oracle"))
        b = M.score_memory(self.items, preds_for(self.items, "empty"))
        self.assertEqual(M.compare_memory(a, b)["verdict"], "A_better")
        self.assertEqual(M.compare_memory(b, a)["verdict"], "A_worse")
        self.assertEqual(M.compare_memory(a, a)["verdict"], "inconclusive")
        other = M.score_memory(M.generate(seed=9, **KW), preds_for(M.generate(seed=9, **KW), "oracle"))
        with self.assertRaises(ValueError):
            M.compare_memory(a, other)


class MemoryCliTests(unittest.TestCase):
    def setUp(self):
        self.tmp = Path(tempfile.mkdtemp())
        self.addCleanup(shutil.rmtree, self.tmp, ignore_errors=True)

    def run_cli(self, *argv):
        out = io.StringIO()
        with contextlib.redirect_stdout(out):
            code = bench_main(list(argv))
        return code, out.getvalue()

    def test_end_to_end(self):
        items = self.tmp / "items.jsonl"
        code, out = self.run_cli("memory-gen", "--out", str(items), "--lengths", "100", "--depths", "0", "50", "100",
                                 "--n", "2", "--chain-depths", "0", "100", "--multi-depths", "10,50,90", "30,70")
        self.assertEqual(code, 0)
        self.assertIn("single", out)
        for kind in ("oracle", "empty"):
            self.assertEqual(self.run_cli("memory-baseline", "--items", str(items), "--kind", kind,
                                          "--out", str(self.tmp / f"{kind}.jsonl"))[0], 0)
            code, out = self.run_cli("memory-score", "--items", str(items), "--pred", str(self.tmp / f"{kind}.jsonl"),
                                     "--run-id", kind, "--out-json", str(self.tmp / f"{kind}.json"))
            self.assertEqual(code, 0)
            self.assertIn("overall recall", out)
        code, out = self.run_cli("memory-compare", "--a", str(self.tmp / "oracle.json"), "--b", str(self.tmp / "empty.json"))
        self.assertEqual(code, 0)
        self.assertIn("A_better", out)
        j = json.loads((self.tmp / "oracle.json").read_text())
        self.assertEqual(j["meta"]["items_sha256"], D.sha256_file(items))
        self.assertTrue({"rows", "grid_single", "grid_multi", "grid_chain", "by_depth"} <= set(j))

    def test_compare_rejects_different_item_files(self):
        for name, seed in (("a", "0"), ("b", "1")):
            items = self.tmp / f"{name}.jsonl"
            self.run_cli("memory-gen", "--out", str(items), "--lengths", "100", "--depths", "50", "--n", "1",
                         "--kinds", "single", "--seed", seed)
            self.run_cli("memory-baseline", "--items", str(items), "--kind", "oracle", "--out", str(self.tmp / f"{name}.p"))
            self.run_cli("memory-score", "--items", str(items), "--pred", str(self.tmp / f"{name}.p"),
                         "--out-json", str(self.tmp / f"{name}.json"))
        code, out = self.run_cli("memory-compare", "--a", str(self.tmp / "a.json"), "--b", str(self.tmp / "b.json"))
        self.assertEqual(code, 1)
        self.assertIn("different item files", out)


if __name__ == "__main__":
    unittest.main()
