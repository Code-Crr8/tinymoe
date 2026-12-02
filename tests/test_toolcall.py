import contextlib
import io
import json
import re
import shutil
import tempfile
import unittest
from pathlib import Path

from tinymoe.bench import data as D
from tinymoe.bench import toolcall as T
from tinymoe.bench.cli import main as bench_main

KW = dict(sizes=(3, 6), renames=(0, 1), n=3)


def preds_for(steps, kind):
    return {p["id"]: p for p in T.baseline_preds(steps, kind)}


class ExecuteTests(unittest.TestCase):
    """Hand-checked outputs: the simulator is what defines every gold answer."""

    def run_tool(self, name, state=None, **a):
        return T.execute(name, {k: str(v) for k, v in a.items()}, {} if state is None else state)

    def test_arithmetic(self):
        self.assertEqual(self.run_tool("add_numbers", a=12, b=30), "42")
        self.assertEqual(self.run_tool("multiply", a=7, b=8), "56")
        self.assertEqual(self.run_tool("percent_of", percent=25, value=80), "20")
        self.assertTrue(self.run_tool("percent_of", percent=25, value=7).startswith("Error"))

    def test_convert(self):
        self.assertEqual(self.run_tool("convert", value=3, **{"from": "km", "to": "m"}), "3000")
        self.assertEqual(self.run_tool("convert", value=3000, **{"from": "m", "to": "km"}), "3")
        self.assertTrue(self.run_tool("convert", value=5, **{"from": "m", "to": "km"}).startswith("Error"))
        self.assertTrue(self.run_tool("convert", value=5, **{"from": "km", "to": "kg"}).startswith("Error"))
        self.assertEqual(self.run_tool("convert", value=2, **{"from": "w", "to": "d"}), "14")

    def test_dates(self):
        self.assertEqual(self.run_tool("add_days", date="2024-02-27", days=3), "2024-03-01")  # leap year
        self.assertEqual(self.run_tool("days_between", start="2024-01-01", end="2024-03-01"), "60")
        self.assertEqual(self.run_tool("days_between", start="2024-03-01", end="2024-01-01"), "60")
        self.assertEqual(self.run_tool("weekday", date="2024-03-05"), "Tuesday")
        self.assertTrue(self.run_tool("weekday", date="2024-13-45").startswith("Error"))

    def test_text_and_lookup(self):
        self.assertEqual(self.run_tool("count_words", text="one two  three"), "3")
        self.assertEqual(self.run_tool("reverse_text", text="abc def"), "fed cba")
        self.assertEqual(self.run_tool("capital_of", country="Peru"), "Lima")
        self.assertTrue(self.run_tool("capital_of", country="Atlantis").startswith("Error"))
        self.assertEqual(self.run_tool("sort_numbers", numbers="3 1 2", order="asc"), "1 2 3")
        self.assertEqual(self.run_tool("sort_numbers", numbers="3 1 2", order="desc"), "3 2 1")
        self.assertTrue(self.run_tool("sort_numbers", numbers="3 1 2", order="up").startswith("Error"))
        self.assertEqual(self.run_tool("max_of", numbers="4 19 7"), "19")

    def test_store_keeps_state_within_an_episode_only(self):
        st = {}
        self.assertEqual(self.run_tool("store_set", st, key="door_code", value="plum42"), "ok")
        self.assertEqual(self.run_tool("store_get", st, key="door_code"), "plum42")
        self.assertTrue(self.run_tool("store_get", {}, key="door_code").startswith("Error"))

    def test_unknown_tool_and_missing_arguments(self):
        self.assertTrue(self.run_tool("teleport", where="moon").startswith("Error"))
        self.assertTrue(self.run_tool("add_numbers", a=1).startswith("Error"))


class SyntaxTests(unittest.TestCase):
    def test_parse_calls(self):
        kind, (name, args) = T.parse_output("convert(value=42, from=km, to=m)")
        self.assertEqual((kind, name, args), ("call", "convert", {"value": "42", "from": "km", "to": "m"}))
        kind, (name, args) = T.parse_output("Call: count_words(text='a, b c')")
        self.assertEqual(args, {"text": "a, b c"})  # a comma inside quotes does not split
        kind, (name, args) = T.parse_output("add_numbers(007, 5)", lambda n: ["a", "b"])
        self.assertEqual(args, {"a": "7", "b": "5"})  # positional arguments use the declared order

    def test_parse_other_outputs(self):
        self.assertEqual(T.parse_output("NONE"), ("none", None))
        self.assertEqual(T.parse_output("none()")[0], "none")
        self.assertEqual(T.parse_output("Answer: Tuesday.\nextra")[0:2], ("answer", "Tuesday."))
        self.assertEqual(T.parse_output("")[0], "invalid")
        self.assertEqual(T.parse_output("I would use the calculator")[0], "invalid")
        self.assertEqual(T.parse_output("\n\nweekday(date=2024-03-05)")[0], "call")  # leading blank lines

    def test_format_round_trip_with_awkward_values(self):
        params = ["text", "n"]
        for text in ("plain", "two words", "has, comma", "it's here", 'say "hi" now'):
            line = T.fmt_call("t", params, {"text": text, "n": "3"})
            kind, (name, args) = T.parse_output(line)
            self.assertEqual(args, {"text": text, "n": "3"}, line)

    def test_answer_normalisation(self):
        self.assertEqual(T.norm_answer("0042."), "42")
        self.assertEqual(T.norm_answer("Thursday"), "thursday")


class GenerateTests(unittest.TestCase):
    def setUp(self):
        self.eps = T.generate(**KW)

    def test_counts_ids_determinism(self):
        self.assertEqual(len(self.eps), 4 * 2 * 2 * 3)
        self.assertEqual(len({e["id"] for e in self.eps}), len(self.eps))
        self.assertEqual(T.generate(**KW), self.eps)
        self.assertNotEqual([e["task"] for e in T.generate(seed=1, **KW)], [e["task"] for e in self.eps])

    def test_every_episode_replays_to_its_recorded_answer(self):
        for e in T.generate(sizes=(3, 6, 10, 14), renames=(0, 1), n=40, seed=7):
            T.verify_episode(e)  # generate() already did; this is the explicit check
            if not e["none"]:
                state = {}
                last = None
                for g in e["gold"]:
                    last = T.execute(g["base"], g["args"], state)
                self.assertEqual(last, e["answer"])

    def test_catalog_contents(self):
        for e in self.eps:
            names = [c["name"] for c in e["catalog"]]
            self.assertEqual(len(set(names)), len(names))
            needed = {g["base"] for g in e["gold"]}
            self.assertEqual(len(e["catalog"]), max(e["n_tools"], len(needed)))
            self.assertTrue(needed <= {c["base"] for c in e["catalog"]})
            for g in e["gold"]:
                self.assertIn(g["tool"], names)
            if e["rename"]:
                self.assertTrue(all(re.fullmatch(r"tool_\d{3}", n) for n in names), names)
            else:
                self.assertEqual(names, [c["base"] for c in e["catalog"]])

    def test_none_episodes_have_no_gold_calls(self):
        nones = [e for e in self.eps if e["kind"] == "none"]
        self.assertTrue(nones)
        for e in nones:
            self.assertEqual((e["gold"], e["answer"], e["none"]), ([], "NONE", True))

    def test_chains_really_depend_on_earlier_results(self):
        for e in T.generate(kinds=("chain2", "chain3"), sizes=(6,), renames=(0,), n=60, seed=2):
            self.assertEqual(len(e["gold"]), 2 if e["kind"] == "chain2" else 3)
            # The final call always needs earlier output (or the key stored earlier). Middle
            # calls may be independent, as in two separate unit conversions before an addition.
            j = len(e["gold"]) - 1
            earlier_results = {g["result"] for g in e["gold"][:j]}
            values = set(e["gold"][j]["args"].values())
            shares_store_key = e["gold"][j]["base"] == "store_get"
            self.assertTrue(values & earlier_results or shares_store_key, (e["task"], e["gold"][j]))

    def test_single_never_needs_state(self):
        for e in T.generate(kinds=("single",), sizes=(3,), renames=(0,), n=200, seed=4):
            self.assertNotEqual(e["gold"][0]["base"], "store_get")

    def test_validation(self):
        with self.assertRaises(ValueError):
            T.generate(kinds=("single", "nope"))


class StepTests(unittest.TestCase):
    def setUp(self):
        self.eps = T.generate(**KW)
        self.steps = T.make_steps(self.eps)

    def test_step_count_and_prompt_shape(self):
        want = sum(1 if e["none"] else len(e["gold"]) + 1 for e in self.eps)
        self.assertEqual(len(self.steps), want)
        for st in self.steps:
            self.assertTrue(st["prompt"].endswith("\nNext:"))
            self.assertEqual(st["prompt"].count("\nCall: "), st["step"])
            self.assertEqual(st["prompt"].count("\nResult: "), st["step"])

    def test_targets(self):
        ep = {e["id"]: e for e in self.eps}
        for st in self.steps:
            e = ep[st["episode"]]
            if st["step_kind"] == "none":
                self.assertEqual(st["target"], "NONE")
            elif st["step_kind"] == "answer":
                self.assertEqual(st["target"], f"Answer: {e['answer']}")
            else:
                kind, (name, args) = T.parse_output(st["target"])
                self.assertEqual(name, st["gold_tool"])
                self.assertEqual(args, {k: T.norm_value(v) for k, v in st["gold_args"].items()})

    def test_history_in_the_prompt_is_the_gold_history(self):
        ep = {e["id"]: e for e in self.eps}
        chain = next(s for s in self.steps if s["kind"] == "chain3" and s["step"] == 2)
        results = re.findall(r"^Result: (.*)$", chain["prompt"], re.M)
        self.assertEqual(results, [g["result"] for g in ep[chain["episode"]]["gold"][:2]])


class ScoreTests(unittest.TestCase):
    def setUp(self):
        self.eps = T.generate(**KW)
        self.steps = T.make_steps(self.eps)

    def with_output(self, step, output):
        return T.score_agent([step], {step["id"]: {"id": step["id"], "output": output}})["rows"][0]

    def first_call_step(self, base):
        pool = T.make_steps(T.generate(kinds=("single",), sizes=(6,), renames=(0,), n=80, seed=1))
        return next(s for s in pool if s["step_kind"] == "call" and s["gold_tool"] == base and s["step"] == 0)

    def test_oracle_empty_always_none_first_tool(self):
        o = T.score_agent(self.steps, preds_for(self.steps, "oracle"))
        self.assertEqual(o["overall"]["rate"], 1.0)
        self.assertEqual(o["routing"]["rate"], 1.0)
        self.assertEqual(o["episodes_complete"]["rate"], 1.0)
        self.assertEqual(o["false_abstain"]["rate"], 0.0)
        e = T.score_agent(self.steps, preds_for(self.steps, "empty"))
        self.assertEqual(e["overall"]["rate"], 0.0)
        self.assertEqual(e["invalid"]["rate"], 1.0)
        n = T.score_agent(self.steps, preds_for(self.steps, "always-none"))
        self.assertEqual(n["abstain_recall"]["rate"], 1.0)
        self.assertEqual(n["false_abstain"]["rate"], 1.0)
        f = T.score_agent(self.steps, preds_for(self.steps, "first-tool"))
        self.assertLess(f["routing"]["rate"], 0.5)

    def test_positional_arguments_and_order_are_accepted(self):
        st = self.first_call_step("convert")
        a = st["gold_args"]
        self.assertTrue(self.with_output(st, f"convert({a['value']}, {a['from']}, {a['to']})")["correct"])
        self.assertTrue(self.with_output(st, f"convert(to={a['to']}, value={a['value']}, from={a['from']})")["correct"])

    def test_wrong_argument_keeps_the_right_tool(self):
        st = self.first_call_step("add_numbers")
        a = st["gold_args"]
        row = self.with_output(st, f"{st['gold_tool']}(a={int(a['a']) + 1}, b={a['b']})")
        self.assertEqual((row["tool_ok"], row["args_ok"], row["correct"]), (True, False, False))

    def test_wrong_tool_and_made_up_tool(self):
        st = self.first_call_step("add_numbers")
        wrong = next(n for n in st["catalog"] if n != st["gold_tool"])
        self.assertEqual(self.with_output(st, f"{wrong}(a=1, b=2)")["tool_ok"], False)
        row = self.with_output(st, "teleport(where=moon)")
        self.assertTrue(row["hallucinated"])
        self.assertFalse(row["correct"])

    def test_answer_step_tolerates_case_period_and_leading_zeros(self):
        st = next(s for s in self.steps if s["step_kind"] == "answer" and s["target"].endswith("day"))
        word = st["target"].split(": ")[1]
        self.assertTrue(self.with_output(st, f"Answer: {word.lower()}.")["correct"])
        num = next(s for s in self.steps if s["step_kind"] == "answer" and re.fullmatch(r"Answer: \d+", s["target"]))
        self.assertTrue(self.with_output(num, "Answer: 00" + num["target"].split(": ")[1])["correct"])
        self.assertFalse(self.with_output(num, "Answer: 999999")["correct"])

    def test_a_call_where_an_answer_is_due_is_wrong(self):
        st = next(s for s in self.steps if s["step_kind"] == "answer")
        self.assertFalse(self.with_output(st, f"{st['catalog'][0]}()")["correct"])

    def test_abstaining_when_a_tool_fits_is_flagged(self):
        st = self.first_call_step("weekday")
        row = self.with_output(st, "NONE")
        self.assertTrue(row["false_abstain"])
        self.assertFalse(row["correct"])

    def test_missing_steps_make_an_episode_incomplete(self):
        preds = preds_for(self.steps, "oracle")
        victim = next(s for s in self.steps if s["step_kind"] == "answer")
        preds.pop(victim["id"])
        with self.assertRaises(ValueError):
            T.score_agent(self.steps, preds)
        s = T.score_agent(self.steps, preds, allow_missing=True)
        self.assertEqual(s["n_missing"], 1)
        self.assertEqual(s["episodes_complete"]["k"], s["episodes_complete"]["n"] - 1)

    def test_breakdowns_exist(self):
        s = T.score_agent(self.steps, preds_for(self.steps, "oracle"))
        self.assertEqual(set(s["by_kind"]), {"single", "chain2", "chain3", "none"})
        self.assertEqual(set(s["by_n_tools"]), {"3", "6"})
        self.assertEqual(set(s["routing_by_n_tools"]), {"3", "6"})
        self.assertEqual(set(s["by_rename"]), {"0", "1"})
        self.assertIn("chain2|6", s["grid"])

    def test_compare(self):
        a = T.score_agent(self.steps, preds_for(self.steps, "oracle"))
        b = T.score_agent(self.steps, preds_for(self.steps, "empty"))
        self.assertEqual(T.compare_agent(a, b)["verdict"], "A_better")
        self.assertEqual(T.compare_agent(a, a)["verdict"], "inconclusive")
        other = T.make_steps(T.generate(seed=9, **KW))
        c = T.score_agent(other, preds_for(other, "oracle"))
        with self.assertRaises(ValueError):
            T.compare_agent(a, c)


class OnlineTests(unittest.TestCase):
    def setUp(self):
        self.eps = T.generate(sizes=(3, 6, 10), renames=(0, 1), n=6, seed=5)

    def run_all(self, factory):
        return T.summarize_online([T.run_episode(e, factory(e)) for e in self.eps])

    def test_oracle_succeeds_everywhere(self):
        s = self.run_all(lambda e: T.make_agent("oracle", e))
        self.assertEqual(s["success"]["rate"], 1.0)
        self.assertEqual(s["extra_calls_per_episode"], 0.0)
        self.assertEqual(s["invalid_per_episode"], 0.0)

    def test_always_none_only_wins_the_none_episodes(self):
        s = self.run_all(lambda e: T.make_agent("none", e))
        self.assertEqual(s["by_kind"]["none"]["rate"], 1.0)
        self.assertEqual(s["by_kind"]["single"]["rate"], 0.0)
        self.assertAlmostEqual(s["success"]["rate"], 0.25)

    def test_keyword_baseline_is_weak_on_chains(self):
        s = self.run_all(lambda e: T.make_agent("keyword", e))
        self.assertLess(s["by_kind"]["chain3"]["rate"], 0.2)
        self.assertLess(s["by_kind"]["chain2"]["rate"], 0.3)
        self.assertLess(s["success"]["rate"], 0.6)

    def test_garbage_and_unknown_tools_are_counted(self):
        e = next(x for x in self.eps if x["kind"] == "single")
        r = T.run_episode(e, lambda p: "I am not sure", max_calls=3)
        self.assertEqual((r["success"], r["ended"], r["invalid"]), (False, "limit", 4))
        r = T.run_episode(e, lambda p: "teleport(where=moon)", max_calls=2)
        self.assertEqual((r["success"], r["hallucinated"]), (False, 3))

    def test_extra_calls_are_counted(self):
        e = next(x for x in self.eps if x["kind"] == "single")
        agent = T.make_agent("oracle", e)
        first = T.fmt_call(e["gold"][0]["tool"], [c for c in e["catalog"] if c["name"] == e["gold"][0]["tool"]][0]["params"], e["gold"][0]["args"])
        script = iter([first, first, f"Answer: {e['answer']}"])
        r = T.run_episode(e, lambda p: next(script))
        self.assertTrue(r["success"])
        self.assertEqual(r["calls"], 2)
        self.assertEqual(T.summarize_online([r])["extra_calls_per_episode"], 1.0)

    def test_answering_when_nothing_should_be_done_fails(self):
        e = next(x for x in self.eps if x["none"])
        self.assertFalse(T.run_episode(e, lambda p: "Answer: 42")["success"])


class ToolcallCliTests(unittest.TestCase):
    def setUp(self):
        self.tmp = Path(tempfile.mkdtemp())
        self.addCleanup(shutil.rmtree, self.tmp, ignore_errors=True)

    def run_cli(self, *argv):
        out = io.StringIO()
        with contextlib.redirect_stdout(out):
            code = bench_main(list(argv))
        return code, out.getvalue()

    def test_end_to_end(self):
        ep = self.tmp / "ep.jsonl"
        code, out = self.run_cli("toolcall-gen", "--out", str(ep), "--sizes", "3", "6", "--n", "2")
        self.assertEqual(code, 0)
        steps = self.tmp / "ep.steps.jsonl"
        self.assertTrue(steps.exists())
        for kind in ("oracle", "always-none"):
            self.assertEqual(self.run_cli("toolcall-baseline", "--steps", str(steps), "--kind", kind,
                                          "--out", str(self.tmp / f"{kind}.jsonl"))[0], 0)
            code, out = self.run_cli("toolcall-score", "--steps", str(steps), "--pred", str(self.tmp / f"{kind}.jsonl"),
                                     "--run-id", kind, "--out-json", str(self.tmp / f"{kind}.json"))
            self.assertEqual(code, 0)
            self.assertIn("routing", out)
        code, out = self.run_cli("toolcall-compare", "--a", str(self.tmp / "oracle.json"), "--b", str(self.tmp / "always-none.json"))
        self.assertEqual((code, "A_better" in out), (0, True))
        j = json.loads((self.tmp / "oracle.json").read_text())
        self.assertEqual(j["meta"]["steps_sha256"], D.sha256_file(steps))
        self.assertTrue({"rows", "routing", "args_given_tool", "by_n_tools", "grid", "episodes_complete"} <= set(j))
        code, out = self.run_cli("toolcall-run", "--episodes", str(ep), "--agent", "oracle")
        self.assertEqual(code, 0)
        self.assertIn("100.0%", out)

    def test_compare_rejects_different_step_files(self):
        for name, seed in (("a", "0"), ("b", "1")):
            ep = self.tmp / f"{name}.jsonl"
            self.run_cli("toolcall-gen", "--out", str(ep), "--sizes", "3", "--n", "1", "--seed", seed)
            steps = self.tmp / f"{name}.steps.jsonl"
            self.run_cli("toolcall-baseline", "--steps", str(steps), "--kind", "oracle", "--out", str(self.tmp / f"{name}.p"))
            self.run_cli("toolcall-score", "--steps", str(steps), "--pred", str(self.tmp / f"{name}.p"),
                         "--out-json", str(self.tmp / f"{name}.json"))
        code, out = self.run_cli("toolcall-compare", "--a", str(self.tmp / "a.json"), "--b", str(self.tmp / "b.json"))
        self.assertEqual(code, 1)
        self.assertIn("different step files", out)


if __name__ == "__main__":
    unittest.main()
