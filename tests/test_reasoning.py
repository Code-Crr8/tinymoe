import contextlib
import io
import json
import re
import shutil
import tempfile
import unittest
from pathlib import Path

from tinymoe.bench import data as D
from tinymoe.bench import reasoning as R
from tinymoe.bench.cli import main as bench_main

KW = dict(ks=(1, 2, 3), distractors=(0, 2), n=4)


def preds_for(items, kind):
    return {p["id"]: p for p in R.baseline_preds(items, kind)}


class SolverTests(unittest.TestCase):
    """Hand-checked problems: the solver is independent of the generators."""

    def test_totals(self):
        self.assertEqual(R.solve("Ann has 5 apples. Ann finds 3 more. Bob has 9 apples. Ann gives away 2.",
                                 "How many apples does Ann have now?"), "6")

    def test_vars(self):
        self.assertEqual(R.solve("a = 4. b = a + 3. c = b - 2.", "What is c?"), "5")
        self.assertEqual(R.solve("a = 4. z = 9. b = a + 1. c = b + a.", "What is c?"), "9")

    def test_order(self):
        text = "Bob is taller than Cy. Ann is taller than Bob. Cy is older than Dee."
        self.assertEqual(R.solve(text, "Who is the tallest?"), "ann")
        self.assertEqual(R.solve(text, "Who is the shortest?"), "cy")
        self.assertEqual(R.solve(text, "Who is the oldest?"), "cy")

    def test_rules(self):
        base = "If the lamp is on, then the room is bright. If the room is bright, then the cat wakes up. "
        self.assertEqual(R.solve(base + "The lamp is on.", "Is it true that the cat wakes up?"), "yes")
        self.assertEqual(R.solve(base + "The dog barks.", "Is it true that the cat wakes up?"), "no")
        self.assertEqual(R.solve("If the door opens, then the bell rings. The bell rings.",
                                 "Is it true that the door opens?"), "no")  # rules do not run backwards

    def test_unknown_question(self):
        with self.assertRaises(ValueError):
            R.solve("x", "Why?")


class GenerateTests(unittest.TestCase):
    def setUp(self):
        self.items = R.generate(**KW)

    def test_counts_ids_and_determinism(self):
        self.assertEqual(len(self.items), 4 * 3 * 2 * 4)
        self.assertEqual(len({i["id"] for i in self.items}), len(self.items))
        self.assertEqual(R.generate(**KW), self.items)
        self.assertNotEqual([i["problem"] for i in R.generate(seed=1, **KW)], [i["problem"] for i in self.items])

    def test_every_answer_matches_the_independent_solver_at_scale(self):
        big = R.generate(ks=(1, 2, 3, 4, 5, 6, 7), distractors=(0, 1, 2, 3), n=25, seed=5)
        self.assertEqual(len(big), 4 * 7 * 4 * 25)  # generate() itself raises on any disagreement
        for it in big[::37]:
            self.assertEqual(R.solve(it["problem"], it["question"]), it["answer"])

    def test_gold_steps_end_with_the_answer(self):
        for it in self.items:
            last = it["cot"].splitlines()[-1]
            self.assertEqual(last.lower(), f"answer: {it['answer']}".lower())

    def test_steps_equal_k(self):
        for it in R.generate(ks=(1, 2, 4), distractors=(0, 2), n=6, seed=2):
            lines = it["cot"].splitlines()
            if it["family"] == "totals":
                self.assertEqual(len(lines), 1 + it["k"] + 1)  # start, k operations, answer
            if it["family"] == "vars":
                self.assertEqual(len(lines), 1 + it["k"] + 1)
            if it["family"] == "rules" and it["answer"] == "yes":
                self.assertEqual(sum(" means " in l for l in lines), it["k"])
            if it["family"] == "order":
                self.assertEqual(it["problem"].count(" than "), it["k"] + (2 if it["distractors"] else 0))

    def test_distractors_add_text_without_changing_the_step_count(self):
        items = {i["id"]: i for i in R.generate(ks=(3,), distractors=(0, 2), n=8, seed=4)}
        pairs = [(items[f"{f}-k3-d0-{i}"], items[f"{f}-k3-d2-{i}"]) for f in R.FAMILIES for i in range(8)]
        longer = sum(b["n_words"] > a["n_words"] for a, b in pairs)
        self.assertGreater(longer, 0.85 * len(pairs))
        for _, b in pairs:
            self.assertEqual(b["k"], 3)  # difficulty is the relevant chain, not the extra text

    def test_numbers_stay_small_and_non_negative(self):
        for it in R.generate(families=("totals", "vars"), ks=(1, 3, 6), distractors=(0, 2), n=30, seed=8):
            for v in re.findall(r"= (-?\d+)", it["cot"]) + re.findall(r"Start: (\d+)", it["cot"]):
                self.assertTrue(0 <= int(v) <= 99, (it["id"], v))

    def test_yes_no_and_top_bottom_are_balanced(self):
        rules = R.generate(families=("rules",), ks=(2, 3), distractors=(0, 2), n=100, seed=3)
        yes = sum(i["answer"] == "yes" for i in rules) / len(rules)
        self.assertTrue(0.4 < yes < 0.6, yes)
        order = R.generate(families=("order",), ks=(3,), distractors=(0,), n=200, seed=3)
        top = sum(i["question"].endswith(("tallest?", "oldest?", "fastest?", "heaviest?")) for i in order) / len(order)
        self.assertTrue(0.4 < top < 0.6, top)

    def test_shortcuts_stay_near_chance_beyond_one_step(self):
        items = [i for i in R.generate(ks=(2, 3, 4, 5), distractors=(0, 2), n=40, seed=6)]
        s = R.score_reasoning(items, preds_for(items, "shortcut"))
        for fam in ("totals", "vars", "order"):
            self.assertLess(s["by_family"][fam]["rate"], 0.25, fam)
        self.assertTrue(0.38 < s["by_family"]["rules"]["rate"] < 0.62)

    def test_prompt_formats(self):
        d = R.generate(families=("vars",), ks=(2,), distractors=(0,), n=1, fmt="direct")[0]
        c = R.generate(families=("vars",), ks=(2,), distractors=(0,), n=1, fmt="cot")[0]
        self.assertTrue(d["prompt"].endswith("\nAnswer:"))
        self.assertTrue(c["prompt"].endswith("Work it out step by step.\n"))
        self.assertEqual(d["problem"], c["problem"])

    def test_validation(self):
        with self.assertRaises(ValueError):
            R.generate(fmt="chat")
        with self.assertRaises(ValueError):
            R.generate(families=("maths",))
        with self.assertRaises(ValueError):
            R.generate(families=("order",), ks=(15,), distractors=(2,), n=1)
        with self.assertRaises(ValueError):
            R.generate(families=("rules",), ks=(15,), distractors=(0,), n=1)


class ScoreTests(unittest.TestCase):
    def setUp(self):
        self.items = R.generate(**KW)

    def test_extract_final(self):
        self.assertEqual(R.extract_final("Answer: 14"), "14")
        self.assertEqual(R.extract_final("so ... Answer: Yes."), "yes")
        self.assertEqual(R.extract_final("Answer: 3\nwait\nAnswer: 5"), "5")
        self.assertEqual(R.extract_final(" 14 apples"), "14")
        self.assertEqual(R.extract_final("-3 left"), "-3")
        self.assertEqual(R.extract_final(""), "")

    def test_oracle_empty_and_chance(self):
        s = R.score_reasoning(self.items, preds_for(self.items, "oracle"))
        self.assertEqual(s["overall"]["rate"], 1.0)
        self.assertEqual(s["above_chance"], 1.0)
        self.assertEqual(s["step_recall"]["mean"], 1.0)
        self.assertEqual(set(s["depth_reached"]["by_family"].values()), {3})
        e = R.score_reasoning(self.items, preds_for(self.items, "empty"))
        self.assertEqual(e["overall"]["rate"], 0.0)
        self.assertLess(e["above_chance"], 0)
        self.assertEqual(set(e["depth_reached"]["by_family"].values()), {None})

    def test_numeric_answers_compare_as_numbers(self):
        it = next(i for i in self.items if i["family"] == "totals")
        out = f"Answer: {int(it['answer']):03d}"
        s = R.score_reasoning([it], {it["id"]: {"id": it["id"], "output": out}})
        self.assertEqual(s["overall"]["rate"], 1.0)

    def test_token_cap_forces_a_wrong_answer_and_tokens_are_reported(self):
        preds = {i["id"]: {"id": i["id"], "output": i["cot"], "n_tokens": 40, "hit_cap": True} for i in self.items}
        s = R.score_reasoning(self.items, preds)
        self.assertEqual(s["overall"]["rate"], 0.0)
        self.assertEqual(s["loop_rate"]["rate"], 1.0)
        self.assertEqual(s["tokens"]["mean"], 40)
        self.assertEqual(s["tokens"]["source"], "reported")
        self.assertIsNone(s["tokens"]["per_correct"])

    def test_tokens_per_correct_and_fallback(self):
        s = R.score_reasoning(self.items, preds_for(self.items, "oracle"))
        self.assertEqual(s["tokens"]["source"], "words (fallback)")
        self.assertAlmostEqual(s["tokens"]["per_correct"], s["tokens"]["mean"])

    def test_direct_answers_have_no_step_recall(self):
        preds = {i["id"]: {"id": i["id"], "output": f"Answer: {i['answer']}"} for i in self.items}
        s = R.score_reasoning(self.items, preds)
        self.assertEqual(s["overall"]["rate"], 1.0)
        self.assertIsNone(s["step_recall"]["mean"])

    def test_depth_reached_stops_at_the_first_failing_step_count(self):
        preds = {i["id"]: {"id": i["id"], "output": f"Answer: {i['answer']}" if i["k"] <= 2 else "Answer: zzz"} for i in self.items}
        s = R.score_reasoning(self.items, preds)
        self.assertEqual(set(s["depth_reached"]["by_family"].values()), {2})
        self.assertEqual(s["by_k"]["1"]["rate"], 1.0)
        self.assertEqual(s["by_k"]["3"]["rate"], 0.0)

    def test_missing_predictions(self):
        preds = preds_for(self.items, "oracle")
        preds.pop(self.items[0]["id"])
        with self.assertRaises(ValueError):
            R.score_reasoning(self.items, preds)
        self.assertEqual(R.score_reasoning(self.items, preds, allow_missing=True)["n_missing"], 1)

    def test_compare(self):
        a = R.score_reasoning(self.items, preds_for(self.items, "oracle"))
        b = R.score_reasoning(self.items, preds_for(self.items, "empty"))
        self.assertEqual(R.compare_reasoning(a, b)["verdict"], "A_better")
        self.assertEqual(R.compare_reasoning(b, a)["verdict"], "A_worse")
        self.assertEqual(R.compare_reasoning(a, a)["verdict"], "inconclusive")
        other = R.generate(seed=9, **KW)
        c = R.score_reasoning(other, preds_for(other, "oracle"))
        with self.assertRaises(ValueError):
            R.compare_reasoning(a, c)


class ReasoningCliTests(unittest.TestCase):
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
        code, out = self.run_cli("reasoning-gen", "--out", str(items), "--steps", "1", "2", "--n", "3",
                                 "--distractors", "0", "--families", "totals", "rules")
        self.assertEqual(code, 0)
        self.assertIn("totals", out)
        for kind in ("oracle", "shortcut"):
            self.assertEqual(self.run_cli("reasoning-baseline", "--items", str(items), "--kind", kind,
                                          "--out", str(self.tmp / f"{kind}.jsonl"))[0], 0)
            code, out = self.run_cli("reasoning-score", "--items", str(items), "--pred", str(self.tmp / f"{kind}.jsonl"),
                                     "--run-id", kind, "--out-json", str(self.tmp / f"{kind}.json"))
            self.assertEqual(code, 0)
            self.assertIn("accuracy above chance", out)
        code, out = self.run_cli("reasoning-compare", "--a", str(self.tmp / "oracle.json"), "--b", str(self.tmp / "shortcut.json"))
        self.assertEqual(code, 0)
        self.assertIn("A_better", out)
        j = json.loads((self.tmp / "oracle.json").read_text())
        self.assertEqual(j["meta"]["items_sha256"], D.sha256_file(items))
        self.assertTrue({"rows", "grid", "by_k", "depth_reached", "tokens", "above_chance"} <= set(j))

    def test_compare_rejects_different_item_files(self):
        for name, seed in (("a", "0"), ("b", "1")):
            items = self.tmp / f"{name}.jsonl"
            self.run_cli("reasoning-gen", "--out", str(items), "--steps", "1", "--n", "2", "--distractors", "0", "--seed", seed)
            self.run_cli("reasoning-baseline", "--items", str(items), "--kind", "oracle", "--out", str(self.tmp / f"{name}.p"))
            self.run_cli("reasoning-score", "--items", str(items), "--pred", str(self.tmp / f"{name}.p"),
                         "--out-json", str(self.tmp / f"{name}.json"))
        code, out = self.run_cli("reasoning-compare", "--a", str(self.tmp / "a.json"), "--b", str(self.tmp / "b.json"))
        self.assertEqual(code, 1)
        self.assertIn("different item files", out)


if __name__ == "__main__":
    unittest.main()
