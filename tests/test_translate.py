import contextlib
import io
import json
import re
import shutil
import tempfile
import unittest
from pathlib import Path

from tinymoe.bench import data as D
from tinymoe.bench import translate as T
from tinymoe.bench.cli import main as bench_main


def np(lang, noun, det, number, adj=None, role="subj"):
    return T.np_text(lang, noun, det, number, adj, role)


def S(noun="cat", det="def", number="sg", adj=None):
    return {"noun": noun, "det": det, "number": number, "adj": adj}


def spec(kind, subj, obj=None, verb="see", adv=0, adj_pred="red"):
    return {"kind": kind, "subj": subj, "obj": obj, "verb": verb, "adv": adv, "adj_pred": adj_pred}


def sent(lang, *a, **k):
    return T.sentence_text(lang, spec(*a, **k))


class GrammarTables(unittest.TestCase):
    """Literal expected strings, written separately from the generator."""

    def test_english(self):
        self.assertEqual(np("en", "cat", "def", "sg", "red"), "the red cat")
        self.assertEqual(np("en", "house", "indef", "sg", "big"), "a big house")
        self.assertEqual(np("en", "girl", "def", "pl", "small"), "the small girls")
        self.assertEqual(sent("en", "neg", S(), S("book"))[0], "The cat does not see the book.")
        self.assertEqual(sent("en", "neg", S(number="pl"), S("book"))[0], "The cats do not see the book.")
        self.assertEqual(sent("en", "svo", S(number="pl"), S("book", "indef"), verb="have")[0], "The cats have a book.")
        self.assertEqual(sent("en", "svo", S(), S("book", "indef"), verb="have")[0], "The cat has a book.")
        self.assertEqual(sent("en", "front", S(), S("book", "indef"))[0], "Today the cat sees a book.")

    def test_french(self):
        self.assertEqual(np("fr", "cat", "def", "sg", "red"), "le chat rouge")
        self.assertEqual(np("fr", "house", "def", "sg", "big"), "la grande maison")  # grand/petit stand before the noun
        self.assertEqual(np("fr", "boy", "def", "pl", "small"), "les petits garçons")
        self.assertEqual(np("fr", "horse", "def", "pl", "black"), "les chevaux noirs")  # irregular plural
        self.assertEqual(np("fr", "car", "indef", "sg", "white"), "une voiture blanche")  # blanc -> blanche
        self.assertEqual(np("fr", "table", "def", "pl", "green"), "les tables vertes")
        self.assertEqual(sent("fr", "neg", S(), S("book"))[0], "Le chat ne voit pas le livre.")
        self.assertEqual(sent("fr", "neg", S(), S("book"), verb="have")[0], "Le chat n'a pas le livre.")
        self.assertEqual(sent("fr", "neg", S(number="pl"), S("book"), verb="have")[0], "Les chats n'ont pas le livre.")
        self.assertEqual(sent("fr", "neg", S(), S("book"), verb="open")[0], "Le chat n'ouvre pas le livre.")
        self.assertEqual(sent("fr", "neg", S(), S("book"), verb="buy")[0], "Le chat n'achète pas le livre.")
        self.assertEqual(sent("fr", "copula", S("car", number="pl"))[0], "Les voitures sont rouges.")
        self.assertEqual(sent("fr", "copula", S("car"), adj_pred="red")[0], "La voiture est rouge.")
        self.assertEqual(sent("fr", "copula", S("house"), adj_pred="big")[0], "La maison est grande.")
        self.assertEqual(sent("fr", "front", S(), S("book", "indef"))[0], "Aujourd'hui le chat voit un livre.")
        self.assertEqual(sent("fr", "front", S(), S("book", "indef"), adv=1)[0], "Maintenant le chat voit un livre.")

    def test_spanish(self):
        self.assertEqual(np("es", "horse", "def", "pl", "green"), "los caballos verdes")
        self.assertEqual(np("es", "house", "indef", "sg", "big"), "una casa grande")
        self.assertEqual(np("es", "table", "def", "pl", "blue"), "las mesas azules")  # azul has no gender
        self.assertEqual(np("es", "boy", "def", "sg", "small"), "el chico pequeño")
        self.assertEqual(np("es", "boy", "def", "pl", "small"), "los chicos pequeños")
        self.assertEqual(sent("es", "neg", S(), S("book"))[0], "El gato no ve el libro.")
        self.assertEqual(sent("es", "neg", S(number="pl"), S("book"))[0], "Los gatos no ven el libro.")
        self.assertEqual(sent("es", "copula", S("boy", number="pl"), adj_pred="small")[0], "Los chicos son pequeños.")
        self.assertEqual(sent("es", "copula", S("house"), adj_pred="white")[0], "La casa es blanca.")
        self.assertEqual(sent("es", "front", S("girl"), S("house", "indef"), verb="have", adv=1)[0], "Ahora la chica tiene una casa.")
        self.assertEqual(sent("es", "front", S(), S("book", "indef"))[0], "Hoy el gato ve un libro.")

    def test_dutch(self):
        self.assertEqual(np("nl", "car", "indef", "sg", "red"), "een rode auto")  # de-word: inflected
        self.assertEqual(np("nl", "house", "indef", "sg", "red"), "een rood huis")  # het-word: bare
        self.assertEqual(np("nl", "house", "def", "sg", "red"), "het rode huis")
        self.assertEqual(np("nl", "house", "def", "pl", "red"), "de rode huizen")
        self.assertEqual(np("nl", "girl", "indef", "sg", "small"), "een klein meisje")
        self.assertEqual(np("nl", "girl", "def", "sg", "small"), "het kleine meisje")
        self.assertEqual(np("nl", "street", "def", "pl", "big"), "de grote straten")
        self.assertEqual(np("nl", "bed", "indef", "sg", "big"), "een groot bed")
        self.assertEqual(np("nl", "boy", "def", "sg", "white"), "de witte jongen")  # wit -> witte
        self.assertEqual(sent("nl", "neg", S(), S("book"))[0], "De kat ziet het boek niet.")
        self.assertEqual(sent("nl", "neg", S(number="pl"), S("book"))[0], "De katten zien het boek niet.")
        self.assertEqual(sent("nl", "front", S(), S("book", "indef"))[0], "Vandaag ziet de kat een boek.")  # verb second
        self.assertEqual(sent("nl", "front", S("boy"), S("house", "indef"), verb="have", adv=1)[0], "Nu heeft de jongen een huis.")
        self.assertEqual(sent("nl", "copula", S("car", number="pl"), adj_pred="fast")[0], "De auto's zijn snel.")
        self.assertEqual(sent("nl", "copula", S("house"), adj_pred="big")[0], "Het huis is groot.")  # no ending after is
        self.assertEqual(sent("nl", "svo", S("dog"), S("book", "indef"), verb="find")[0], "De hond vindt een boek.")

    def test_german_cases_and_adjective_endings(self):
        self.assertEqual(np("de", "dog", "def", "sg", "red", "subj"), "der rote Hund")
        self.assertEqual(np("de", "dog", "def", "sg", "red", "obj"), "den roten Hund")  # masculine accusative
        self.assertEqual(np("de", "dog", "indef", "sg", "red", "subj"), "ein roter Hund")
        self.assertEqual(np("de", "dog", "indef", "sg", "red", "obj"), "einen roten Hund")
        self.assertEqual(np("de", "cat", "indef", "sg", "red", "subj"), "eine rote Katze")
        self.assertEqual(np("de", "cat", "indef", "sg", "red", "obj"), "eine rote Katze")
        self.assertEqual(np("de", "house", "indef", "sg", "red", "subj"), "ein rotes Haus")
        self.assertEqual(np("de", "house", "def", "sg", "red", "obj"), "das rote Haus")
        self.assertEqual(np("de", "house", "def", "pl", "red"), "die roten Häuser")
        self.assertEqual(np("de", "street", "def", "sg", "small", "obj"), "die kleine Straße")
        self.assertEqual(np("de", "table", "def", "sg", "big", "subj"), "der große Tisch")
        self.assertEqual(np("de", "table", "def", "sg", "big", "obj"), "den großen Tisch")
        self.assertEqual(np("de", "window", "indef", "sg", "green", "subj"), "ein grünes Fenster")
        self.assertEqual(np("de", "girl", "def", "sg"), "das Mädchen")
        self.assertEqual(np("de", "bed", "def", "sg", "white"), "das weiße Bett")
        self.assertEqual(sent("de", "neg", S(), S("table"))[0], "Die Katze sieht den Tisch nicht.")
        self.assertEqual(sent("de", "neg", S(number="pl"), S("table"))[0], "Die Katzen sehen den Tisch nicht.")
        self.assertEqual(sent("de", "front", S(), S("table", "indef"))[0], "Heute sieht die Katze einen Tisch.")
        self.assertEqual(sent("de", "front", S("horse"), S("house", "indef"), adv=1, verb="take")[0], "Jetzt nimmt das Pferd ein Haus.")
        self.assertEqual(sent("de", "copula", S("house", number="pl"), adj_pred="big")[0], "Die Häuser sind groß.")
        self.assertEqual(sent("de", "copula", S("horse"), adj_pred="fast")[0], "Das Pferd ist schnell.")
        self.assertEqual(sent("de", "svo", S("dog"), S("book", "indef"), verb="read")[0], "Der Hund liest ein Buch.")

    def test_phenomenon_tags(self):
        self.assertEqual(sent("fr", "neg", S(), S("book"), verb="have")[1], ["elision", "negation"])
        self.assertEqual(sent("fr", "neg", S(), S("book"))[1], ["negation"])
        self.assertEqual(sent("es", "neg", S(), S("book"))[1], ["negation"])
        self.assertEqual(sent("nl", "front", S(), S("book", "indef"))[1], ["v2"])
        self.assertEqual(sent("fr", "front", S(), S("book", "indef"))[1], [])  # no inversion in French
        self.assertIn("case", sent("de", "svo", S(), S("table", "indef"))[1])
        self.assertNotIn("case", sent("de", "svo", S(), S("book", "indef"))[1])  # neuter: same form in both cases
        self.assertEqual(sent("fr", "copula", S("car"), adj_pred="red")[1], ["adj_agreement", "copula"])
        self.assertEqual(T.np_tags("fr", "cat", "def", "sg", "big", "subj"), ["adj_agreement"])  # before the noun, as in English
        self.assertEqual(T.np_tags("fr", "cat", "def", "sg", "red", "subj"), ["adj_agreement", "adj_order"])
        self.assertEqual(T.np_tags("es", "cat", "def", "pl", "red", "subj"), ["plural", "adj_agreement", "adj_order"])
        self.assertEqual(T.np_tags("nl", "cat", "def", "sg", "red", "subj"), ["adj_inflection"])

    def test_vocabulary_shape(self):
        for lang in ("en", "fr", "es", "nl", "de"):
            self.assertEqual(len(T.NUMBERS[lang]), 20)
            self.assertEqual(len(T.DAYS[lang]), 7)
            self.assertEqual(len(T.MONTHS[lang]), 12)
        self.assertEqual(T.NUMBERS["fr"][16], "dix-sept")
        self.assertEqual(T.NUMBERS["de"][0], "eins")
        self.assertEqual(T.DAYS["es"][2], "miércoles")
        self.assertEqual(T.MONTHS["de"][2], "März")
        for noun, n in T.NOUNS.items():
            for lang in ("fr", "es"):  # Dutch and German have no elision; French and Spanish do
                self.assertTrue(n[lang][0][0].lower() not in "aeiouh", (noun, lang))  # no l'arbre, no el agua
        self.assertEqual(len(T.NOUNS), len(set(T.NOUNS)))


class GenerateTests(unittest.TestCase):
    def setUp(self):
        self.items = T.generate(n=2, seed=1)

    def test_counts_ids_determinism(self):
        self.assertEqual(len(self.items), 4 * 2 * 12 * 2)  # languages x directions x subtypes x n
        self.assertEqual(len({i["id"] for i in self.items}), len(self.items))
        self.assertEqual(T.generate(n=2, seed=1), self.items)
        self.assertNotEqual([i["source"] for i in T.generate(n=2, seed=2)], [i["source"] for i in self.items])

    def test_directions_and_prompts(self):
        for it in self.items:
            self.assertEqual((it["input"], it["gold"], it["types"]), (it["source"], it["reference"], it["phenomena"]))
            name = T.LANG_NAME[it["lang"]]
            if it["direction"] == "to":
                self.assertTrue(T.in_language(it["reference"], it["lang"]), it)
                self.assertEqual(it["prompt"], f"Translate English to {name}.\nEnglish: {it['source']}\n{name}:")
            else:
                self.assertTrue(T.in_language(it["reference"], "en"), it)
                self.assertEqual(it["prompt"], f"Translate {name} to English.\n{name}: {it['source']}\nEnglish:")

    def test_few_shot_examples_are_distinct_and_in_the_same_direction(self):
        items = T.generate(n=3, seed=3, shots=3)
        for it in items:
            self.assertEqual(it["prompt"].count("\n\n"), 3)  # three worked examples before the item
            self.assertEqual(it["prompt"].count(f": {it['source']}\n"), 1)  # the item itself is not an example
        self.assertEqual(T.generate(n=2, seed=1, shots=0)[0]["prompt"].count("\n\n"), 0)

    def test_dates(self):
        pat = {"fr": r"\d{1,2} \w+ 20\d\d", "es": r"\d{1,2} de \w+ de 20\d\d", "nl": r"\d{1,2} \w+ 20\d\d", "de": r"\d{1,2}\. \w+ 20\d\d"}
        for it in self.items:
            if it["category"] == "date" and it["direction"] == "to":
                self.assertRegex(it["reference"], pat[it["lang"]])
                self.assertRegex(it["source"], r"^\d{1,2} [A-Z][a-z]+ 20\d\d$")
                day = int(it["source"].split()[0])
                self.assertTrue(2 <= day <= 28)  # day 1 is skipped: French says "1er"
                month = it["source"].split()[1]
                idx = T.MONTHS["en"].index(month)
                self.assertIn(T.MONTHS[it["lang"]][idx], it["reference"])

    def test_words_come_from_the_tables(self):
        for it in self.items:
            if it["category"] == "word" and it["direction"] == "to" and it["subtype"] == "number":
                self.assertEqual(T.NUMBERS[it["lang"]][T.NUMBERS["en"].index(it["source"])], it["reference"])

    def test_validation(self):
        with self.assertRaises(ValueError):
            T.generate(langs=("fr", "it"))
        with self.assertRaises(ValueError):
            T.generate(categories=("word", "poem"))


class MetricTests(unittest.TestCase):
    def test_chrf(self):
        self.assertEqual(T.chrf("La table est blanche.", "La table est blanche."), 100.0)
        self.assertEqual(T.chrf("", "abc"), 0.0)
        self.assertEqual(T.chrf("", ""), 100.0)
        near, far = T.chrf("Le chat rouges", "Le chat rouge"), T.chrf("Le chien", "Le chat rouge")
        self.assertTrue(100 > near > far > 0)
        self.assertEqual(T.chrf("a b c", "abc"), 100.0)  # whitespace is ignored
        # recall counts more than precision (beta = 2): a short hypothesis loses more than a long one
        self.assertLess(T.chrf("le chat", "le chat rouge"), T.chrf("le chat rouge et noir", "le chat rouge"))

    def test_wer_and_text_helpers(self):
        self.assertAlmostEqual(T.wer("le chat rouge", "le chat noir"), 1 / 3)
        self.assertEqual(T.wer("", "a b"), 1.0)
        self.assertEqual(T.wer("a b c", "a b c"), 0.0)
        self.assertEqual(T.strip_accents("Fenêtre Straße Mädchen"), "Fenetre Strasse Madchen")
        self.assertEqual(T.first_line("\n\n  hello world\nsecond"), "hello world")

    def test_language_detection(self):
        self.assertEqual(T.detect_language("Le chat voit un livre."), "fr")
        self.assertEqual(T.detect_language("El gato ve un libro."), "es")
        self.assertEqual(T.detect_language("De kat ziet een boek."), "nl")
        self.assertEqual(T.detect_language("Die Katze sieht ein Buch."), "de")
        self.assertEqual(T.detect_language("The cat sees a book."), "en")
        self.assertEqual(T.detect_language("zzz qqq"), "unknown")
        self.assertTrue(T.in_language("table", "fr") and T.in_language("table", "en"))  # a tie counts
        self.assertFalse(T.in_language("The cat sees a book.", "fr"))
        self.assertFalse(T.in_language("zzz", "fr"))


class ScoreTests(unittest.TestCase):
    def setUp(self):
        self.items = T.generate(n=3, seed=4)

    def preds(self, kind):
        return {p["id"]: p for p in T.baseline_preds(self.items, kind)}

    def test_baselines(self):
        o = T.score_translation(self.items, self.preds("oracle"))
        self.assertEqual((o["exact"]["rate"], o["chrf"]["mean"], o["wer"], o["in_target_lang"]["rate"]), (1.0, 100.0, 0.0, 1.0))
        e = T.score_translation(self.items, self.preds("empty"))
        self.assertEqual((e["exact"]["rate"], e["chrf"]["mean"]), (0.0, 0.0))
        c = T.score_translation(self.items, self.preds("copy"))
        self.assertGreater(c["copied"]["rate"], 0.9)
        self.assertLess(c["in_target_lang"]["rate"], 0.2)
        w = T.score_translation(self.items, self.preds("word-for-word"))
        self.assertTrue(0.3 < w["exact"]["rate"] < 0.8)
        self.assertTrue(0.5 < w["chrf"]["mean"] < 95)
        for ph in ("adj_order", "negation", "v2"):  # word-for-word never reorders or adds ne...pas / no
            self.assertEqual(w["by_phenomenon"][ph]["exact"]["rate"], 0.0, ph)
        self.assertLess(w["by_category"]["phrase"]["exact"]["rate"], w["by_category"]["word"]["exact"]["rate"])

    def test_breakdowns(self):
        s = T.score_translation(self.items, self.preds("oracle"))
        self.assertEqual(set(s["by_lang"]), {"fr", "es", "nl", "de"})
        self.assertEqual(set(s["by_direction"]), {"to", "from"})
        self.assertEqual(set(s["by_category"]), {"word", "phrase", "sentence", "date"})
        self.assertIn("sentence:front", s["by_subtype"])
        self.assertIn("fr|to|sentence", s["grid"])
        self.assertTrue({"plural", "adj_order", "adj_inflection", "negation", "elision", "v2", "case", "copula", "date_format"} <= set(s["by_phenomenon"]))

    def _one(self, it, output, **extra):
        return T.score_translation([it], {it["id"]: {"id": it["id"], "output": output, **extra}})["rows"][0]

    def test_accents_cap_and_multiline(self):
        it = next(i for i in self.items if i["lang"] == "fr" and i["category"] == "word" and i["subtype"] == "noun" and i["reference"] == "fenêtre"
                  or i["lang"] == "fr" and i["reference"] == "fenêtre")
        r = self._one(it, "fenetre")
        self.assertEqual((r["exact"], r["exact_noaccent"]), (0, 1))
        capped = self._one(it, it["reference"], hit_cap=True, n_tokens=40)
        self.assertEqual((capped["exact"], capped["loop"], capped["tokens"]), (0, 1, 40))
        multi = self._one(it, "\n\n" + it["reference"] + "\nand then some extra words")
        self.assertEqual(multi["exact"], 1)  # only the first line counts
        spaced = self._one(it, "  " + it["reference"] + "  ")
        self.assertEqual(spaced["exact"], 1)

    def test_case_and_punctuation_matter_for_exact_match(self):
        it = next(i for i in self.items if i["category"] == "sentence")
        self.assertEqual(self._one(it, it["reference"].lower())["exact"], 0)
        self.assertEqual(self._one(it, it["reference"].rstrip("."))["exact"], 0)
        self.assertGreater(self._one(it, it["reference"].rstrip("."))["chrf"], 90)

    def test_missing_predictions(self):
        preds = self.preds("oracle")
        preds.pop(self.items[0]["id"])
        with self.assertRaises(ValueError):
            T.score_translation(self.items, preds)
        self.assertEqual(T.score_translation(self.items, preds, allow_missing=True)["n_missing"], 1)

    def test_compare(self):
        a = T.score_translation(self.items, self.preds("oracle"))
        b = T.score_translation(self.items, self.preds("word-for-word"))
        r = T.compare_translation(a, b)
        self.assertEqual(r["verdict"], "A_better")
        self.assertGreater(r["chrf_diff"], 0)
        self.assertEqual(T.compare_translation(a, a)["verdict"], "inconclusive")
        other = T.generate(n=3, seed=99)
        c = T.score_translation(other, {p["id"]: p for p in T.baseline_preds(other, "oracle")})
        with self.assertRaises(ValueError):
            T.compare_translation(a, c)


class TranslateCliTests(unittest.TestCase):
    def setUp(self):
        self.tmp = Path(tempfile.mkdtemp())
        self.addCleanup(shutil.rmtree, self.tmp, ignore_errors=True)

    def run_cli(self, *argv):
        out = io.StringIO()
        with contextlib.redirect_stdout(out):
            code = bench_main(list(argv))
        return code, out.getvalue()

    def test_end_to_end(self):
        items = self.tmp / "i.jsonl"
        code, out = self.run_cli("translate-gen", "--out", str(items), "--n", "1", "--langs", "fr", "nl")
        self.assertEqual(code, 0)
        for kind in ("oracle", "word-for-word"):
            self.run_cli("translate-baseline", "--items", str(items), "--kind", kind, "--out", str(self.tmp / f"{kind}.jsonl"))
            code, out = self.run_cli("translate-score", "--items", str(items), "--pred", str(self.tmp / f"{kind}.jsonl"),
                                     "--run-id", kind, "--out-json", str(self.tmp / f"{kind}.json"))
            self.assertEqual(code, 0)
            self.assertIn("chrF", out)
        code, out = self.run_cli("translate-compare", "--a", str(self.tmp / "oracle.json"), "--b", str(self.tmp / "word-for-word.json"))
        self.assertEqual((code, "A_better" in out), (0, True))
        j = json.loads((self.tmp / "oracle.json").read_text())
        self.assertEqual(j["meta"]["items_sha256"], D.sha256_file(items))
        self.assertTrue({"rows", "exact", "chrf", "by_lang", "by_phenomenon", "grid"} <= set(j))

    def test_items_load_in_the_review_view_format(self):
        items = self.tmp / "i.jsonl"
        self.run_cli("translate-gen", "--out", str(items), "--n", "1")
        problems, summary = D.validate(D.load_jsonl(items)[:0] or [{"id": r["id"], "input": r["input"], "gold": r["gold"]} for r in D.load_jsonl(items)])
        self.assertEqual([p for p in problems if "duplicate input" not in p], [])

    def test_compare_rejects_different_item_files(self):
        for name, seed in (("a", "0"), ("b", "1")):
            items = self.tmp / f"{name}.jsonl"
            self.run_cli("translate-gen", "--out", str(items), "--n", "1", "--seed", seed)
            self.run_cli("translate-baseline", "--items", str(items), "--kind", "oracle", "--out", str(self.tmp / f"{name}.p"))
            self.run_cli("translate-score", "--items", str(items), "--pred", str(self.tmp / f"{name}.p"), "--out-json", str(self.tmp / f"{name}.json"))
        code, out = self.run_cli("translate-compare", "--a", str(self.tmp / "a.json"), "--b", str(self.tmp / "b.json"))
        self.assertEqual(code, 1)
        self.assertIn("different item files", out)


if __name__ == "__main__":
    unittest.main()
