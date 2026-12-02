"""The web UI (ui/index.html) reads files written by the Python tools. These tests
keep its embedded demo data and the fields it relies on in sync with them."""
import json
import re
import unittest
from pathlib import Path

UI = Path(__file__).resolve().parents[1] / "ui" / "index.html"


def embedded(name: str):
    text = UI.read_text(encoding="utf-8")
    m = re.search(rf"const {name} = (.*?);\n", text, re.S)
    assert m, f"{name} not found in ui/index.html"
    return json.loads(m.group(1))


class UiContractTests(unittest.TestCase):
    def test_no_unfilled_placeholders(self):
        text = UI.read_text(encoding="utf-8")
        self.assertNotRegex(text, r"__[A-Z]+__")
        self.assertIn("<title>Tinymoe Lab</title>", text[:8192])

    def test_page_script_has_valid_javascript_syntax(self):
        import shutil, subprocess, tempfile
        node = shutil.which("node")
        if not node:
            self.skipTest("node is not installed")
        m = re.search(r"<script>\n(.*)</script>", UI.read_text(encoding="utf-8"), re.S)
        self.assertIsNotNone(m)
        with tempfile.TemporaryDirectory() as d:
            f = Path(d) / "page.js"
            f.write_text(m.group(1), encoding="utf-8")
            r = subprocess.run([node, "--check", str(f)], capture_output=True, text=True)
        self.assertEqual(r.returncode, 0, r.stderr)

    def test_demo_review_matches_generator_output_shape(self):
        items = embedded("DEMO_REVIEW")
        self.assertGreaterEqual(len(items), 20)
        for it in items:
            self.assertTrue({"id", "input", "gold", "types"} <= set(it))
            self.assertEqual(bool(it["types"]), it["input"] != it["gold"], it)
        self.assertEqual(len({it["id"] for it in items}), len(items))

    def test_demo_runs_are_real_scorer_output(self):
        from tinymoe.bench.metrics import score  # noqa: F401  (same module the CLI uses)
        runs = embedded("DEMO_RUNS")
        self.assertEqual(len(runs), 3)
        need = {"exact_match_errors", "over_correction", "loop_rate", "rows", "meta",
                "n_error", "n_correct", "by_category", "tokens"}
        shas = set()
        for r in runs:
            self.assertTrue(need <= set(r), need - set(r))
            shas.add(r["meta"]["data_sha256"])
            for row in r["rows"]:
                self.assertTrue({"id", "correct_input", "exact", "over", "loop"} <= set(row))
        self.assertEqual(len(shas), 1)  # same file, so the UI can compare them pair by pair

    def test_demo_run_numbers_are_the_known_baselines(self):
        by = {r["meta"]["run_id"]: r for r in embedded("DEMO_RUNS")}
        ident, oracle, change = by["identity (floor)"], by["oracle (ceiling)"], by["always-change"]
        self.assertEqual(ident["exact_match_errors"]["rate"], 0.0)
        self.assertEqual(ident["over_correction"]["rate"], 0.0)
        self.assertEqual(oracle["exact_match_errors"]["rate"], 1.0)
        self.assertEqual(change["over_correction"]["rate"], 1.0)

    def test_demo_memory_runs_are_real_scorer_output(self):
        runs = embedded("DEMO_MEM")
        self.assertEqual(len(runs), 3)
        need = {"overall", "by_kind", "rows", "meta", "n", "middle_gap", "effective_length",
                "all_found", "control_guess_rate", "by_depth", "grid_single", "grid_multi", "grid_chain"}
        row_need = {"id", "fp", "kind", "length", "depth", "depth2", "correct", "pred", "answer",
                    "question", "needles"}
        for r in runs:
            self.assertTrue(need <= set(r), need - set(r))
            self.assertTrue(row_need <= set(r["rows"][0]), row_need - set(r["rows"][0]))
        self.assertEqual(len({r["meta"]["items_sha256"] for r in runs}), 1)
        by = {r["meta"]["run_id"]: r for r in runs}
        self.assertEqual(by["oracle (ceiling)"]["overall"]["rate"], 1.0)
        self.assertEqual(by["empty (floor)"]["overall"]["rate"], 0.0)
        diag = by["last-needle (diagnostic)"]
        self.assertEqual(diag["by_kind"]["single"]["rate"], 1.0)
        self.assertLess(diag["by_kind"]["multi"]["rate"], 0.5)
        # same items across runs: fingerprints agree id by id
        fps = [{r["id"]: r["fp"] for r in run["rows"]} for run in runs]
        self.assertEqual(fps[0], fps[1])
        self.assertEqual(fps[0], fps[2])

    def test_demo_reasoning_runs_are_real_scorer_output(self):
        runs, table = embedded("DEMO_REASON"), embedded("DEMO_REASON_ITEMS")
        self.assertEqual(len(runs), 3)
        need = {"overall", "chance", "above_chance", "by_family", "by_k", "grid", "depth_reached",
                "tokens", "loop_rate", "step_recall", "rows", "meta", "n"}
        row_need = {"id", "fp", "family", "k", "distractors", "correct", "pred", "answer", "tokens", "chance"}
        for r in runs:
            self.assertTrue(need <= set(r), need - set(r))
            self.assertTrue(row_need <= set(r["rows"][0]), row_need - set(r["rows"][0]))
            self.assertTrue(all(row["id"] in table for row in r["rows"]))  # text is looked up by id
        self.assertEqual(len({r["meta"]["items_sha256"] for r in runs}), 1)
        by = {r["meta"]["run_id"]: r for r in runs}
        self.assertEqual(by["oracle (ceiling)"]["overall"]["rate"], 1.0)
        self.assertEqual(by["empty (floor)"]["overall"]["rate"], 0.0)
        self.assertLess(by["shortcut (diagnostic)"]["overall"]["rate"], 0.35)
        from tinymoe.bench.reasoning import solve
        for item in list(table.values())[::7]:  # the embedded problems still solve to their gold answers
            self.assertEqual(solve(item["problem"], item["question"]), item["cot"].splitlines()[-1].split(": ")[1].lower())

    def test_demo_tool_calling_runs_are_real_scorer_output(self):
        runs, prompts = embedded("DEMO_TOOLS"), embedded("DEMO_TOOLS_ITEMS")
        self.assertEqual(len(runs), 3)
        need = {"overall", "routing", "routing_by_n_tools", "args_given_tool", "answer_step", "abstain_recall",
                "false_abstain", "hallucinated_tool", "invalid", "episodes_complete", "by_kind", "by_n_tools",
                "tokens", "rows", "meta", "n"}
        row_need = {"id", "fp", "episode", "kind", "n_tools", "rename", "step", "step_kind", "target", "pred",
                    "correct", "tool_ok", "args_ok", "hallucinated", "false_abstain", "valid"}
        for r in runs:
            self.assertTrue(need <= set(r), need - set(r))
            self.assertTrue(row_need <= set(r["rows"][0]), row_need - set(r["rows"][0]))
            self.assertTrue(all(row["id"] in prompts for row in r["rows"]))  # prompts are looked up by id
        self.assertEqual(len({r["meta"]["steps_sha256"] for r in runs}), 1)
        by = {r["meta"]["run_id"]: r for r in runs}
        self.assertEqual(by["oracle (ceiling)"]["overall"]["rate"], 1.0)
        self.assertEqual(by["always-NONE (floor)"]["routing"]["rate"], 0.0)
        kw = by["keyword heuristic"]
        self.assertTrue(0.0 < kw["overall"]["rate"] < 0.7)
        self.assertTrue(all(p.endswith("Next:") and "You can use these tools:" in p for p in prompts.values()))

    def test_demo_nextjs_runs_are_real_scorer_output(self):
        runs = embedded("DEMO_NEXT")
        self.assertEqual(len(runs), 4)
        need = {"pass", "static_pass", "render_pass", "mean_fraction", "format_ok", "syntax_ok", "by_kind",
                "by_family", "by_extras", "rows", "meta", "n", "has_render"}
        row_need = {"id", "fp", "kind", "extras", "n_checks", "n_pass", "pass", "static_pass", "spec", "output", "checks"}
        for r in runs:
            self.assertTrue(need <= set(r), need - set(r))
            self.assertTrue(row_need <= set(r["rows"][0]), row_need - set(r["rows"][0]))
            self.assertTrue({"id", "family", "desc", "passed"} <= set(r["rows"][0]["checks"][0]))
        self.assertEqual(len({r["meta"]["items_sha256"] for r in runs}), 1)
        by = {r["meta"]["run_id"]: r for r in runs}
        ref = by["reference solutions (ceiling)"]
        self.assertEqual((ref["pass"]["rate"], ref["static_pass"]["rate"], ref["render_pass"]["rate"]), (1.0, 1.0, 1.0))
        self.assertEqual(by["empty (floor)"]["pass"]["rate"], 0.0)
        self.assertEqual(by["minimal page, ignores details"]["pass"]["rate"], 0.0)
        self.assertTrue(0.0 < by["legacy Pages-Router habits"]["pass"]["rate"] < 0.5)
        # a ceiling run's outputs are the reference solutions
        for row in ref["rows"]:
            self.assertTrue(row["output"].startswith("// file: "))

    def test_demo_translation_runs_are_real_scorer_output(self):
        runs = embedded("DEMO_TRANSLATE")
        self.assertEqual(len(runs), 4)
        need = {"exact", "exact_noaccent", "chrf", "wer", "in_target_lang", "copied", "by_lang", "by_direction",
                "by_category", "by_phenomenon", "grid", "rows", "meta", "n"}
        row_need = {"id", "fp", "lang", "direction", "category", "subtype", "phenomena", "exact", "exact_noaccent",
                    "chrf", "source", "reference", "pred"}
        for r in runs:
            self.assertTrue(need <= set(r), need - set(r))
            self.assertTrue(row_need <= set(r["rows"][0]), row_need - set(r["rows"][0]))
        self.assertEqual(len({r["meta"]["items_sha256"] for r in runs}), 1)
        by = {r["meta"]["run_id"]: r for r in runs}
        ref = by["reference translations (ceiling)"]
        self.assertEqual((ref["exact"]["rate"], ref["in_target_lang"]["rate"]), (1.0, 1.0))
        self.assertEqual(by["empty (floor)"]["exact"]["rate"], 0.0)
        self.assertTrue(0.2 < by["word for word, no grammar"]["exact"]["rate"] < 0.9)
        self.assertGreater(by["copies the source"]["copied"]["rate"], 0.9)
        # the embedded references are exactly what the generator produces from the same seed
        from tinymoe.bench.translate import generate
        want = {i["id"]: i["reference"] for i in generate(n=1, seed=21)}
        self.assertEqual({row["id"]: row["reference"] for row in ref["rows"]}, want)

    def test_plan_board_matches_roadmap_doc_and_is_wired(self):
        text = UI.read_text(encoding="utf-8")
        doc = (UI.parent.parent / "docs" / "ROADMAP.md").read_text(encoding="utf-8")
        board = embedded("BOARD")
        ids = [c[0] for c in board]
        self.assertEqual(len(ids), len(set(ids)), "duplicate card ids")
        cols = {"later", "ready", "doing", "you", "done"}
        for c in board:
            self.assertEqual(len(c), 5)
            self.assertIn(c[1], cols)
            self.assertIn(c[3], doc, f"card missing from docs/ROADMAP.md: {c[3]}")
        self.assertIn('data-tab="plan"', text)
        self.assertIn('id="view-plan"', text)
        self.assertRegex(text, r'const TABS = \[[^\]]*"plan"')
        # every marker the flow figures reference exists in the same page
        for ref in set(re.findall(r'marker-end="url\(#([^)]+)\)"', text)):
            self.assertIn(f'id="{ref}"', text, f"missing marker {ref}")

    def test_roadmap_shows_the_users_machine(self):
        text = UI.read_text(encoding="utf-8")
        for needle in ("RTX 3080 10 GB", "Ryzen 7 3700X", "32 GB", "Windows"):
            self.assertIn(needle, text)
        self.assertIn("## Machine", (UI.parent.parent / "docs" / "PLAN.md").read_text(encoding="utf-8"))

    def test_training_log_fields_the_ui_reads(self):
        rows = embedded("DEMO_LOG")
        start = [r for r in rows if r.get("event") == "start"]
        self.assertEqual(len(start), 1)
        self.assertTrue({"steps", "tokens_per_step", "budget_s", "tok_per_s"} <= set(start[0]["plan"]))
        steps = [r for r in rows if "event" not in r]
        self.assertTrue(steps and {"step", "lr", "loss", "progress", "elapsed_s"} <= set(steps[0]))
        self.assertEqual(rows[-1]["event"], "end")

    def test_real_log_writer_emits_the_same_fields(self):
        import tempfile, shutil
        from tinymoe.train import timebox as T
        from tinymoe.train.ckpt import CheckpointStore
        from tinymoe.train.logging import JsonlLog
        from tinymoe.train.loop import run_training

        class Clock:
            t = 0.0
            def __call__(self): return self.t

        c, tmp = Clock(), Path(tempfile.mkdtemp())
        self.addCleanup(shutil.rmtree, tmp, ignore_errors=True)
        plan = T.plan_steps(2000, 1000, budget_s=60, ckpt_every_s=30, ckpt_write_s=1.0)

        def step(i, lr, idx):
            c.t += 0.5
            return 1.0

        run_training(plan=plan, store=CheckpointStore(tmp / "ck"), cfg={"x": 1}, train_step=step,
                     save_model=lambda d: (d / "m").write_text("x"), load_model=lambda d: None,
                     n_samples=100, samples_per_step=2, peak_lr=1e-3, clock=c, log=JsonlLog(tmp / "l.jsonl"))
        rows = [json.loads(l) for l in (tmp / "l.jsonl").read_text().splitlines()]
        ui_rows = embedded("DEMO_LOG")
        real_start = next(r for r in rows if r.get("event") == "start")
        ui_start = next(r for r in ui_rows if r.get("event") == "start")
        self.assertEqual(set(real_start["plan"]), set(ui_start["plan"]))
        real_step = next(r for r in rows if "event" not in r)
        ui_step = next(r for r in ui_rows if "event" not in r)
        self.assertTrue(set(ui_step) <= set(real_step))


if __name__ == "__main__":
    unittest.main()
