import unittest
from pathlib import Path

from tinymoe.bench.compare import compare
from tinymoe.bench.data import load_jsonl
from tinymoe.bench.metrics import score

FIXTURE = Path(__file__).parent / "fixtures" / "mini.jsonl"


def preds_from(records, fn):
    out = {}
    for r in records:
        o, n, cap = fn(r)
        out[r["id"]] = {"id": r["id"], "output": o, "n_tokens": n, "hit_cap": cap}
    return out


class MetricsTests(unittest.TestCase):
    def setUp(self):
        self.records = load_jsonl(FIXTURE)

    def test_fixture_shape(self):
        s = score(self.records, preds_from(self.records, lambda r: (r["input"], 8, False)))
        self.assertEqual((s["n_error"], s["n_correct"]), (12, 12))

    def test_identity_baseline_is_the_floor(self):
        s = score(self.records, preds_from(self.records, lambda r: (r["input"], 8, False)))
        self.assertEqual(s["exact_match_errors"]["rate"], 0.0)
        self.assertEqual(s["over_correction"]["rate"], 0.0)
        self.assertEqual(s["exact_match_all"]["rate"], 0.5)

    def test_oracle_is_the_ceiling(self):
        s = score(self.records, preds_from(self.records, lambda r: (r["gold"], 8, False)))
        self.assertEqual(s["exact_match_errors"]["rate"], 1.0)
        self.assertEqual(s["over_correction"]["rate"], 0.0)
        self.assertEqual(s["char_distance_mean"], 0.0)

    def test_always_change_is_fully_over_correcting(self):
        s = score(self.records, preds_from(self.records, lambda r: (r["gold"] + " !", 9, False)))
        self.assertEqual(s["over_correction"]["rate"], 1.0)
        self.assertEqual(s["exact_match_errors"]["rate"], 0.0)

    def test_loops_count_as_wrong_and_are_reported(self):
        def looping(r):
            return (r["gold"], 40, True)  # right text, but never stopped

        s = score(self.records, preds_from(self.records, looping))
        self.assertEqual(s["loop_rate"]["rate"], 1.0)
        self.assertEqual(s["exact_match_errors"]["rate"], 0.0)
        self.assertEqual(s["over_correction"]["rate"], 1.0)
        self.assertEqual(s["tokens"]["mean"], 40)

    def test_repetition_without_cap_is_a_loop(self):
        s = score(self.records, preds_from(self.records, lambda r: ("go go go go go go", 6, False)))
        self.assertEqual(s["loop_rate"]["rate"], 1.0)

    def test_missing_prediction_is_an_error_unless_allowed(self):
        preds = preds_from(self.records, lambda r: (r["gold"], 8, False))
        preds.pop("t01")
        with self.assertRaises(ValueError):
            score(self.records, preds)
        self.assertEqual(score(self.records, preds, allow_missing=True)["n_missing"], 1)

    def test_token_fallback_is_flagged(self):
        preds = {r["id"]: {"id": r["id"], "output": r["gold"]} for r in self.records}
        self.assertEqual(score(self.records, preds)["tokens"]["source"], "words (fallback)")

    def test_by_category(self):
        def fix_agreement_only(r):
            ok = r.get("category") == "agreement"
            return (r["gold"] if ok else r["input"], 8, False)

        s = score(self.records, preds_from(self.records, fix_agreement_only))
        self.assertEqual(s["by_category"]["agreement"]["rate"], 1.0)
        self.assertEqual(s["by_category"]["article"]["rate"], 0.0)

    def test_refinement_rounds_cycles_and_tokens(self):
        recs = [r for r in self.records if r["id"] in ("t01", "t13")]
        preds = {
            # error input: round 1 wrong, round 2 right, round 3 stays right
            "t01": {"id": "t01", "rounds": [
                {"output": "She goes to school every day!", "n_tokens": 8},
                {"output": "She goes to school every day.", "n_tokens": 8},
                {"output": "She goes to school every day.", "n_tokens": 8}]},
            # correct input: oscillates A -> B -> A
            "t13": {"id": "t13", "rounds": [
                {"output": "The cat sat on a mat.", "n_tokens": 8},
                {"output": "The cat sat on the mat.", "n_tokens": 8},
                {"output": "The cat sat on a mat.", "n_tokens": 8}]},
        }
        s = score(recs, preds)
        self.assertEqual(s["rounds"]["1"]["exact_match_errors"]["rate"], 0.0)
        self.assertEqual(s["rounds"]["2"]["exact_match_errors"]["rate"], 1.0)
        self.assertEqual(s["rounds"]["1"]["over_correction"]["rate"], 1.0)
        self.assertEqual(s["rounds"]["2"]["over_correction"]["rate"], 0.0)
        self.assertEqual(s["rounds"]["3"]["tokens_mean"], 24.0)
        self.assertEqual(s["refinement"]["cycle_rate"]["k"], 1)


class CompareTests(unittest.TestCase):
    def setUp(self):
        self.records = load_jsonl(FIXTURE)
        # Duplicate the fixture ids to get enough pairs for a clear bootstrap.
        self.big = []
        for k in range(10):
            for r in self.records:
                c = dict(r)
                c["id"] = f"{r['id']}_{k}"
                c["input"] = r["input"] + f" ({k})" if r["input"] != r["gold"] else r["input"] + f" ({k})"
                c["gold"] = r["gold"] + f" ({k})"
                self.big.append(c)

    def run_for(self, fn):
        return score(self.big, preds_from(self.big, fn))

    def test_oracle_beats_identity(self):
        a = self.run_for(lambda r: (r["gold"], 8, False))
        b = self.run_for(lambda r: (r["input"], 8, False))
        self.assertEqual(compare(a, b)["verdict"], "A_better")
        self.assertEqual(compare(b, a)["verdict"], "A_worse")

    def test_same_run_is_inconclusive(self):
        a = self.run_for(lambda r: (r["gold"], 8, False))
        self.assertEqual(compare(a, a)["verdict"], "inconclusive")

    def test_mixed_when_better_fixes_but_worse_overcorrects(self):
        def aggressive(r):  # fixes errors, but rewrites correct sentences
            if r["input"] == r["gold"]:
                return (r["gold"] + " !", 9, False)
            return (r["gold"], 8, False)

        a = self.run_for(aggressive)
        b = self.run_for(lambda r: (r["input"], 8, False))
        self.assertEqual(compare(a, b)["verdict"], "mixed")

    def test_loop_defect_flag(self):
        a = self.run_for(lambda r: (r["gold"], 40, True))
        b = self.run_for(lambda r: (r["gold"], 8, False))
        self.assertTrue(compare(a, b)["loop_defect"])

    def test_different_records_are_rejected(self):
        a = self.run_for(lambda r: (r["gold"], 8, False))
        b = score(self.records, preds_from(self.records, lambda r: (r["gold"], 8, False)))
        with self.assertRaises(ValueError):
            compare(a, b)


if __name__ == "__main__":
    unittest.main()
