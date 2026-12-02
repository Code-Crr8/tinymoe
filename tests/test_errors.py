import random
import unittest

from tinymoe.data import errors as E


def outputs(sentence, type_name, n=60, **kw):
    """All distinct corruptions of `sentence` using only one error type."""
    res = set()
    for seed in range(n):
        r = E.corrupt(sentence, random.Random(seed), 1, weights={type_name: 1.0}, **kw)
        if r:
            res.add(r[0])
    return res


class TokenizeTests(unittest.TestCase):
    def test_roundtrip(self):
        for s in ["She goes to school.", "It's a day, isn't it?", "Where is he?", "A  b"]:
            self.assertEqual(E.detok(E.tokenize(s)), s)

    def test_match_case(self):
        self.assertEqual(E.match_case("The", "a"), "A")
        self.assertEqual(E.match_case("THE", "a"), "A")
        self.assertEqual(E.match_case("the", "A"), "A")


class ErrorTypeTests(unittest.TestCase):
    def test_agreement(self):
        self.assertEqual(outputs("She goes to school.", "agreement"), {"She go to school."})
        self.assertEqual(outputs("They play football.", "agreement"), {"They plays football."})
        self.assertEqual(outputs("He is tall.", "agreement"), {"He are tall."})
        self.assertEqual(outputs("She doesn't like it.", "agreement"), {"She don't like it."})

    def test_tense(self):
        self.assertEqual(outputs("Yesterday we went to the park.", "tense"),
                         {"Yesterday we go to the park."})
        self.assertEqual(outputs("He has gone home.", "tense"), {"He has went home."})
        # No past marker and a plural subject: "They went" -> "They go" would be valid English.
        self.assertEqual(outputs("They went home.", "tense"), set())

    def test_article(self):
        self.assertEqual(outputs("I saw an elephant today.", "article"),
                         {"I saw elephant today.", "I saw a elephant today."})
        self.assertEqual(outputs("I saw a cat today.", "article"),
                         {"I saw cat today.", "I saw an cat today."})
        self.assertIn("She is best student.", outputs("She is the best student.", "article"))
        # "an hour" is correct English and must not be "fixed" into an error pair
        self.assertNotIn("I waited a hour.", outputs("I waited an hour.", "article"))

    def test_preposition(self):
        self.assertEqual(outputs("I am interested in music.", "preposition"),
                         {"I am interested on music.", "I am interested at music."})
        self.assertEqual(outputs("We discussed the plan.", "preposition"),
                         {"We discussed about the plan."})
        self.assertEqual(outputs("We met on Friday.", "preposition"),
                         {"We met in Friday.", "We met at Friday."})

    def test_typo_changes_exactly_one_word_by_a_small_edit(self):
        from tinymoe.bench.text import levenshtein
        s = "The weather is nice today."
        outs = outputs(s, "typo", n=80)
        self.assertGreater(len(outs), 3)
        for o in outs:
            a, b = s.split(), o.split()
            self.assertEqual(len(a), len(b))
            diff = [(x, y) for x, y in zip(a, b) if x != y]
            self.assertEqual(len(diff), 1)
            self.assertLessEqual(levenshtein(*diff[0]), 2)
            self.assertEqual(diff[0][0][0], diff[0][1][0])  # first letter untouched

    def test_typo_avoids_known_words(self):
        known = {"the", "weather", "is", "nice", "today", "whether", "wether"}
        for o in outputs("The weather is nice today.", "typo", n=80, known_words=known):
            for w in o.lower().replace(".", "").split():
                if w not in {"the", "weather", "is", "nice", "today"}:
                    self.assertNotIn(w, known)

    def test_word_order(self):
        self.assertEqual(outputs("Where is he?", "word_order"), {"Where he is?"})
        self.assertEqual(outputs("I like this song very much.", "word_order"),
                         {"I like very much this song."})
        self.assertEqual(outputs("She often goes to school.", "word_order"),
                         {"She goes often to school."})
        self.assertEqual(outputs("I bought a red car.", "word_order"), {"I bought a car red."})

    def test_countable(self):
        self.assertEqual(outputs("She gave me a lot of information.", "countable"),
                         {"She gave me a lot of informations."})
        self.assertEqual(outputs("Two brothers live here.", "countable"),
                         {"Two brother live here."})
        self.assertEqual(outputs("Many people came.", "countable"), {"Many peoples came."})
        self.assertEqual(outputs("She has much information.", "countable"),
                         {"She has many information.", "She has much informations."})

    def test_confusable(self):
        self.assertEqual(outputs("He is taller than his brother.", "confusable"),
                         {"He is taller then his brother."})
        self.assertEqual(outputs("They're going home.", "confusable"),
                         {"Their going home.", "There going home."})
        self.assertEqual(outputs("It's late.", "confusable"), {"Its late."})

    def test_duplication_and_omission(self):
        outs = outputs("We went to the park.", "duplication")
        self.assertIn("We went to to the park.", outs)
        for o in outs:
            toks = o.split()
            self.assertEqual(len(toks), 6)
        self.assertEqual(outputs("She is happy today.", "omission"), {"She happy today."})
        self.assertEqual(outputs("I want to go home.", "omission"), {"I want go home."})

    def test_extra_rules(self):
        rules = E.compile_rules([{"category": "demo", "pattern": r"\bvery\b", "replace": "much"}])
        res = E.corrupt("It is very big and very old.", random.Random(1), 1,
                        weights={}, rules=rules)
        self.assertIsNotNone(res)
        self.assertEqual(res[1], ["demo"])
        self.assertIn(res[0], {"It is much big and very old.", "It is very big and much old."})
        with self.assertRaises(ValueError):
            E.compile_rules([{"category": "x"}])


class TypoProtectionTests(unittest.TestCase):
    def test_typos_never_land_on_a_word_another_error_already_changed(self):
        from tinymoe.bench.text import levenshtein
        orig = {"he", "has", "gone", "home", "now"}
        for seed in range(200):
            r = E.corrupt("He has gone home now.", random.Random(seed), 2,
                          weights={"tense": 1.0, "typo": 1.0})
            if not r:
                continue
            for w in r[0].lower().replace(".", "").split():
                if w not in orig and w != "went":
                    self.assertGreater(levenshtein(w, "went"), 1, (r, seed))


class CorruptTests(unittest.TestCase):
    def test_deterministic_for_a_seed(self):
        s = "She often goes to the market on Saturdays."
        a = E.corrupt(s, random.Random(5), 2)
        b = E.corrupt(s, random.Random(5), 2)
        self.assertEqual(a, b)

    def test_nothing_applicable_returns_none(self):
        self.assertIsNone(E.corrupt("Oh no.", random.Random(0), 1))  # no word of 4+ letters

    def test_multiple_errors_prefer_distinct_types(self):
        s = "She often goes to the market on Saturdays and I am interested in music."
        distinct = 0
        for seed in range(30):
            r = E.corrupt(s, random.Random(seed), 2)
            self.assertIsNotNone(r)
            self.assertNotEqual(r[0], s)
            distinct += len(set(r[1])) == len(r[1])
        self.assertGreaterEqual(distinct, 25)

    def test_corruption_never_equals_gold_and_keeps_sentence_shape(self):
        with open(__file__.replace("test_errors.py", "fixtures/clean_demo.txt")) as f:
            sents = [l.strip() for l in f if l.strip()]
        for s in sents:
            for seed in range(5):
                r = E.corrupt(s, random.Random(seed), 2)
                if r is None:
                    continue
                self.assertNotEqual(r[0], s)
                self.assertTrue(r[0].strip())
                self.assertNotIn("  ", r[0])
                self.assertEqual(r[0][-1], s[-1])


if __name__ == "__main__":
    unittest.main()
