import unittest

from tinymoe.bench import stats
from tinymoe.bench.text import has_repetition_loop, levenshtein, normalize, similarity


class TextTests(unittest.TestCase):
    def test_normalize_collapses_whitespace_but_keeps_case_and_punctuation(self):
        self.assertEqual(normalize("  She   goes\nhome. "), "She goes home.")
        self.assertNotEqual(normalize("she goes home."), normalize("She goes home."))

    def test_levenshtein(self):
        self.assertEqual(levenshtein("kitten", "sitting"), 3)
        self.assertEqual(levenshtein("", "abc"), 3)
        self.assertEqual(levenshtein("same", "same"), 0)
        self.assertAlmostEqual(similarity("abcd", "abcd"), 1.0)
        self.assertAlmostEqual(similarity("abcd", "abce"), 0.75)

    def test_repetition_loop(self):
        self.assertTrue(has_repetition_loop("the the the the the"))
        self.assertTrue(has_repetition_loop("go to the shop go to the shop go to the shop"))
        self.assertFalse(has_repetition_loop("She goes to school every day."))
        self.assertFalse(has_repetition_loop("very very good"))


class StatsTests(unittest.TestCase):
    def test_wilson_contains_point_estimate_and_widens_for_small_n(self):
        lo, hi = stats.wilson(30, 100)
        self.assertLess(lo, 0.3)
        self.assertGreater(hi, 0.3)
        lo2, hi2 = stats.wilson(3, 10)
        self.assertGreater(hi2 - lo2, hi - lo)
        self.assertEqual(stats.wilson(0, 0), (0.0, 1.0))

    def test_bootstrap_is_deterministic_per_seed(self):
        vals = [0, 1, 1, 0, 1, 1, 1, 0, 0, 1]
        self.assertEqual(stats.bootstrap_ci(vals, seed=3), stats.bootstrap_ci(vals, seed=3))
        m, lo, hi = stats.bootstrap_ci(vals, seed=3)
        self.assertAlmostEqual(m, 0.6)
        self.assertLessEqual(lo, m)
        self.assertGreaterEqual(hi, m)

    def test_paired_diff_of_identical_runs_includes_zero(self):
        vals = [0, 1] * 20
        d, lo, hi = stats.paired_bootstrap_diff(vals, vals)
        self.assertEqual((d, lo, hi), (0.0, 0.0, 0.0))

    def test_paired_diff_detects_clear_gap(self):
        a = [1] * 40
        b = [0] * 40
        d, lo, hi = stats.paired_bootstrap_diff(a, b)
        self.assertEqual(d, 1.0)
        self.assertGreater(lo, 0)

    def test_percentile_and_halfwidth(self):
        self.assertEqual(stats.percentile(list(range(1, 101)), 95), 95.0)
        self.assertAlmostEqual(stats.ci_halfwidth(300), 0.0566, places=3)


if __name__ == "__main__":
    unittest.main()
