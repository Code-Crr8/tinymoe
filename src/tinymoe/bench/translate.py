"""Translation benchmark: English <-> French, Spanish, Dutch, German, from rule tables.

The corpus is generated from explicit grammar and vocabulary tables, so the gold
translation of every item is exact and the data needs nothing external. The tables
were written by hand and are NOT reviewed by native speakers: the test suite pins
hand-checked sentences, and the items can be reviewed in the UI's Review tab (they
carry input/gold/types fields). Treat it as a toy test of grammar skills, not as a
measure of general translation quality.

Item categories:
  word      one word: noun, verb (infinitive), adjective, number 1-20, weekday, month
  phrase    determiner + adjective + noun, with gender, number, adjective position and
            inflection ("the red car" -> "la voiture rouge" / "de rode auto")
  sentence  simple present, SVO ("svo"), negation ("neg"), copula ("copula") and a
            fronted adverb ("front": verb-second in Dutch and German)
  date      "5 March 2024" -> "5 mars 2024", "5 de marzo de 2024", "5. März 2024"

Both directions are generated (en->X and X->en). The prompt format is
"Translate English to French.\\nEnglish: ...\\nFrench:", optionally with k examples.

Scoring: exact match, exact match ignoring accents, chrF (character n-gram F-score,
n up to 6, beta 2, as in sacreBLEU's default), word error rate, language fidelity
(is the output in the target language), copied-source rate, token-cap rate, and
accuracy per grammar phenomenon (plural, adj_order, adj_inflection, negation,
elision, v2, case, copula, date_format).
"""

from __future__ import annotations

import random
import re
import unicodedata
from collections import Counter

from .data import load_jsonl, stable_hash
from .metrics import _rate
from .stats import bootstrap_ci, paired_bootstrap_diff, percentile
from .text import has_repetition_loop, levenshtein, normalize

LANGS = {"fr": "French", "es": "Spanish", "nl": "Dutch", "de": "German"}
CATEGORIES = ("word", "phrase", "sentence", "date")

# --------------------------------------------------------------------------- vocabulary
# nouns: English singular -> plural, animate flag, then per language (singular, plural, gender).
# fr/es gender m/f; nl article de/het; de gender m/f/n. Every noun starts with a consonant in
# every language, so there is no French elision and no Spanish el/ella rule to handle.
NOUNS = {
    "cat": dict(pl="cats", an=True, fr=("chat", "chats", "m"), es=("gato", "gatos", "m"), nl=("kat", "katten", "de"), de=("Katze", "Katzen", "f")),
    "dog": dict(pl="dogs", an=True, fr=("chien", "chiens", "m"), es=("perro", "perros", "m"), nl=("hond", "honden", "de"), de=("Hund", "Hunde", "m")),
    "boy": dict(pl="boys", an=True, fr=("garçon", "garçons", "m"), es=("chico", "chicos", "m"), nl=("jongen", "jongens", "de"), de=("Junge", "Jungen", "m")),
    "girl": dict(pl="girls", an=True, fr=("fille", "filles", "f"), es=("chica", "chicas", "f"), nl=("meisje", "meisjes", "het"), de=("Mädchen", "Mädchen", "n")),
    "horse": dict(pl="horses", an=True, fr=("cheval", "chevaux", "m"), es=("caballo", "caballos", "m"), nl=("paard", "paarden", "het"), de=("Pferd", "Pferde", "n")),
    "book": dict(pl="books", an=False, fr=("livre", "livres", "m"), es=("libro", "libros", "m"), nl=("boek", "boeken", "het"), de=("Buch", "Bücher", "n")),
    "car": dict(pl="cars", an=False, fr=("voiture", "voitures", "f"), es=("coche", "coches", "m"), nl=("auto", "auto's", "de"), de=("Auto", "Autos", "n")),
    "house": dict(pl="houses", an=False, fr=("maison", "maisons", "f"), es=("casa", "casas", "f"), nl=("huis", "huizen", "het"), de=("Haus", "Häuser", "n")),
    "table": dict(pl="tables", an=False, fr=("table", "tables", "f"), es=("mesa", "mesas", "f"), nl=("tafel", "tafels", "de"), de=("Tisch", "Tische", "m")),
    "window": dict(pl="windows", an=False, fr=("fenêtre", "fenêtres", "f"), es=("ventana", "ventanas", "f"), nl=("raam", "ramen", "het"), de=("Fenster", "Fenster", "n")),
    "street": dict(pl="streets", an=False, fr=("rue", "rues", "f"), es=("calle", "calles", "f"), nl=("straat", "straten", "de"), de=("Straße", "Straßen", "f")),
    "bed": dict(pl="beds", an=False, fr=("lit", "lits", "m"), es=("cama", "camas", "f"), nl=("bed", "bedden", "het"), de=("Bett", "Betten", "n")),
}
# adjectives: fr = (m sg, f sg, m pl, f pl, position); es = (m sg, f sg, m pl, f pl) placed after the
# noun; nl = (predicative, attributive with -e); de = stem (endings added by declension rules).
ADJS = {
    "red": dict(fr=("rouge", "rouge", "rouges", "rouges", "after"), es=("rojo", "roja", "rojos", "rojas"), nl=("rood", "rode"), de="rot"),
    "big": dict(fr=("grand", "grande", "grands", "grandes", "before"), es=("grande", "grande", "grandes", "grandes"), nl=("groot", "grote"), de="groß"),
    "small": dict(fr=("petit", "petite", "petits", "petites", "before"), es=("pequeño", "pequeña", "pequeños", "pequeñas"), nl=("klein", "kleine"), de="klein"),
    "blue": dict(fr=("bleu", "bleue", "bleus", "bleues", "after"), es=("azul", "azul", "azules", "azules"), nl=("blauw", "blauwe"), de="blau"),
    "black": dict(fr=("noir", "noire", "noirs", "noires", "after"), es=("negro", "negra", "negros", "negras"), nl=("zwart", "zwarte"), de="schwarz"),
    "white": dict(fr=("blanc", "blanche", "blancs", "blanches", "after"), es=("blanco", "blanca", "blancos", "blancas"), nl=("wit", "witte"), de="weiß"),
    "green": dict(fr=("vert", "verte", "verts", "vertes", "after"), es=("verde", "verde", "verdes", "verdes"), nl=("groen", "groene"), de="grün"),
    "fast": dict(fr=("rapide", "rapide", "rapides", "rapides", "after"), es=("rápido", "rápida", "rápidos", "rápidas"), nl=("snel", "snelle"), de="schnell"),
}
# verbs: English base -> 3rd person singular; then per language (infinitive, 3sg, 3pl).
VERBS = {
    "see": dict(s3="sees", fr=("voir", "voit", "voient"), es=("ver", "ve", "ven"), nl=("zien", "ziet", "zien"), de=("sehen", "sieht", "sehen")),
    "want": dict(s3="wants", fr=("vouloir", "veut", "veulent"), es=("querer", "quiere", "quieren"), nl=("willen", "wil", "willen"), de=("wollen", "will", "wollen")),
    "have": dict(s3="has", fr=("avoir", "a", "ont"), es=("tener", "tiene", "tienen"), nl=("hebben", "heeft", "hebben"), de=("haben", "hat", "haben")),
    "take": dict(s3="takes", fr=("prendre", "prend", "prennent"), es=("tomar", "toma", "toman"), nl=("nemen", "neemt", "nemen"), de=("nehmen", "nimmt", "nehmen")),
    "find": dict(s3="finds", fr=("trouver", "trouve", "trouvent"), es=("encontrar", "encuentra", "encuentran"), nl=("vinden", "vindt", "vinden"), de=("finden", "findet", "finden")),
    "open": dict(s3="opens", fr=("ouvrir", "ouvre", "ouvrent"), es=("abrir", "abre", "abren"), nl=("openen", "opent", "openen"), de=("öffnen", "öffnet", "öffnen")),
    "read": dict(s3="reads", fr=("lire", "lit", "lisent"), es=("leer", "lee", "leen"), nl=("lezen", "leest", "lezen"), de=("lesen", "liest", "lesen")),
    "buy": dict(s3="buys", fr=("acheter", "achète", "achètent"), es=("comprar", "compra", "compran"), nl=("kopen", "koopt", "kopen"), de=("kaufen", "kauft", "kaufen")),
}
COPULA = {"en": ("is", "are"), "fr": ("est", "sont"), "es": ("es", "son"), "nl": ("is", "zijn"), "de": ("ist", "sind")}
NUMBERS = {
    "en": "one two three four five six seven eight nine ten eleven twelve thirteen fourteen fifteen sixteen seventeen eighteen nineteen twenty".split(),
    "fr": "un deux trois quatre cinq six sept huit neuf dix onze douze treize quatorze quinze seize dix-sept dix-huit dix-neuf vingt".split(),
    "es": "uno dos tres cuatro cinco seis siete ocho nueve diez once doce trece catorce quince dieciséis diecisiete dieciocho diecinueve veinte".split(),
    "nl": "een twee drie vier vijf zes zeven acht negen tien elf twaalf dertien veertien vijftien zestien zeventien achttien negentien twintig".split(),
    "de": "eins zwei drei vier fünf sechs sieben acht neun zehn elf zwölf dreizehn vierzehn fünfzehn sechzehn siebzehn achtzehn neunzehn zwanzig".split(),
}
DAYS = {
    "en": "Monday Tuesday Wednesday Thursday Friday Saturday Sunday".split(),
    "fr": "lundi mardi mercredi jeudi vendredi samedi dimanche".split(),
    "es": "lunes martes miércoles jueves viernes sábado domingo".split(),
    "nl": "maandag dinsdag woensdag donderdag vrijdag zaterdag zondag".split(),
    "de": "Montag Dienstag Mittwoch Donnerstag Freitag Samstag Sonntag".split(),
}
MONTHS = {
    "en": "January February March April May June July August September October November December".split(),
    "fr": "janvier février mars avril mai juin juillet août septembre octobre novembre décembre".split(),
    "es": "enero febrero marzo abril mayo junio julio agosto septiembre octubre noviembre diciembre".split(),
    "nl": "januari februari maart april mei juni juli augustus september oktober november december".split(),
    "de": "Januar Februar März April Mai Juni Juli August September Oktober November Dezember".split(),
}
ADVERBS = {"en": ("Today", "Now"), "fr": ("Aujourd'hui", "Maintenant"), "es": ("Hoy", "Ahora"),
           "nl": ("Vandaag", "Nu"), "de": ("Heute", "Jetzt")}
NEG_WORD = {"fr": "pas", "es": "no", "nl": "niet", "de": "nicht"}
ANIMATE = [k for k, v in NOUNS.items() if v["an"]]
THINGS = [k for k, v in NOUNS.items() if not v["an"]]


# --------------------------------------------------------------------------- noun phrases


def _de_adj(stem: str, mode: str, case: str, gender: str, plural: bool) -> str:
    """German adjective endings. mode weak (after der/die/das) or mixed (after ein)."""
    if plural:
        end = "en"
    elif mode == "weak":
        end = "en" if case == "acc" and gender == "m" else "e"
    else:  # mixed, singular only
        end = {"m": "en" if case == "acc" else "er", "f": "e", "n": "es"}[gender]
    return stem + end


def np_text(lang: str, noun: str, det: str, number: str, adj: str | None, role: str = "subj") -> str:
    """One noun phrase. det is 'def' or 'indef' (indef only singular); role 'subj'/'obj' (German case)."""
    n = NOUNS[noun]
    if lang == "en":
        word = noun if number == "sg" else n["pl"]
        return " ".join(["the" if det == "def" else "a"] + ([adj] if adj else []) + [word])
    sg, pl, g = n[lang]
    word = sg if number == "sg" else pl
    plural = number == "pl"
    if lang == "fr":
        art = "les" if plural else ({"def": {"m": "le", "f": "la"}, "indef": {"m": "un", "f": "une"}}[det][g])
        before, after = [], []
        if adj:
            forms = ADJS[adj]["fr"]
            form = forms[(0 if g == "m" else 1) + (2 if plural else 0)]
            (before if forms[4] == "before" else after).append(form)
        return " ".join([art] + before + [word] + after)
    if lang == "es":
        art = ({"def": {"m": "los", "f": "las"}, "indef": {}}[det][g] if plural
               else {"def": {"m": "el", "f": "la"}, "indef": {"m": "un", "f": "una"}}[det][g])
        form = []
        if adj:
            forms = ADJS[adj]["es"]
            form = [forms[(0 if g == "m" else 1) + (2 if plural else 0)]]
        return " ".join([art, word] + form)
    if lang == "nl":
        art = "de" if plural else ({"def": g, "indef": "een"}[det])
        form = []
        if adj:
            base, inflected = ADJS[adj]["nl"]
            bare = det == "indef" and not plural and g == "het"  # een rood huis, but een rode auto
            form = [base if bare else inflected]
        return " ".join([art] + form + [word])
    if lang == "de":
        case = "nom" if role == "subj" else "acc"
        if plural:
            art = "die"
        elif det == "def":
            art = {"m": {"nom": "der", "acc": "den"}, "f": {"nom": "die", "acc": "die"}, "n": {"nom": "das", "acc": "das"}}[g][case]
        else:
            art = {"m": {"nom": "ein", "acc": "einen"}, "f": {"nom": "eine", "acc": "eine"}, "n": {"nom": "ein", "acc": "ein"}}[g][case]
        form = []
        if adj:
            form = [_de_adj(ADJS[adj]["de"], "weak" if det == "def" else "mixed", case, g, plural)]
        return " ".join([art] + form + [word])
    raise ValueError(lang)


def np_tags(lang: str, noun: str, det: str, number: str, adj: str | None, role: str) -> list[str]:
    tags = []
    if number == "pl":
        tags.append("plural")
    if adj:
        if lang in ("fr", "es"):
            tags.append("adj_agreement")
            if lang == "es" or ADJS[adj]["fr"][4] == "after":
                tags.append("adj_order")
        else:
            tags.append("adj_inflection")
    if lang == "de" and role == "obj" and NOUNS[noun]["de"][2] == "m" and number == "sg":
        tags.append("case")
    return tags


# --------------------------------------------------------------------------- sentences


def _verb_form(lang: str, verb: str, number: str) -> str:
    v = VERBS[verb]
    if lang == "en":
        return v["s3"] if number == "sg" else verb
    return v[lang][1] if number == "sg" else v[lang][2]


def _cap(s: str) -> str:
    return s[0].upper() + s[1:]


def sentence_text(lang: str, spec: dict) -> tuple[str, list[str]]:
    """Return (sentence, phenomenon tags). spec keys: kind svo|neg|copula|front, subj, obj, verb, adv, adj_pred."""
    kind, subj = spec["kind"], spec["subj"]
    s_np = np_text(lang, subj["noun"], subj["det"], subj["number"], subj.get("adj"), "subj")
    tags = np_tags(lang, subj["noun"], subj["det"], subj["number"], subj.get("adj"), "subj")
    plural = subj["number"] == "pl"
    if kind == "copula":
        cop = COPULA[lang][1 if plural else 0]
        pred = spec["adj_pred"]
        if lang == "en":
            p = pred
        elif lang in ("fr", "es"):
            g = NOUNS[subj["noun"]][lang][2]
            forms = ADJS[pred][lang]
            p = forms[(0 if g == "m" else 1) + (2 if plural else 0)]
            tags.append("adj_agreement")
        else:
            p = ADJS[pred][lang][0] if lang == "nl" else ADJS[pred]["de"]
        tags = [t for t in tags if t != "adj_order"] + ["copula"]
        return _cap(f"{s_np} {cop} {p}") + ".", sorted(set(tags))
    obj = spec["obj"]
    o_np = np_text(lang, obj["noun"], obj["det"], obj["number"], obj.get("adj"), "obj")
    tags += np_tags(lang, obj["noun"], obj["det"], obj["number"], obj.get("adj"), "obj")
    verb = spec["verb"]
    vf = _verb_form(lang, verb, subj["number"])
    if kind == "neg":
        tags.append("negation")
        if lang == "en":
            core = f"{s_np} {'do' if plural else 'does'} not {verb} {o_np}"
        elif lang == "fr":
            ne = "n'" if vf[0] in "aeiouhéèêà" else "ne "
            if ne == "n'":
                tags.append("elision")
            core = f"{s_np} {ne}{vf} pas {o_np}"
        elif lang == "es":
            core = f"{s_np} no {vf} {o_np}"
        else:  # nl, de: the negation goes after the definite object
            core = f"{s_np} {vf} {o_np} {NEG_WORD[lang]}"
        return _cap(core) + ".", sorted(set(tags))
    if kind == "front":
        adv = ADVERBS[lang][spec["adv"]]
        if lang in ("nl", "de"):
            tags.append("v2")
            core = f"{adv} {vf} {s_np} {o_np}"
        else:
            core = f"{adv} {s_np} {vf} {o_np}"
        return core + ".", sorted(set(tags))
    core = f"{s_np} {vf} {o_np}"
    return _cap(core) + ".", sorted(set(tags))


def _rand_np(rng, animate: bool, allow_indef: bool = True, with_adj: bool | None = None) -> dict:
    noun = rng.choice(ANIMATE if animate else THINGS)
    number = rng.choice(["sg", "sg", "pl"])
    det = "def" if number == "pl" or not allow_indef else rng.choice(["def", "indef"])
    adj = rng.choice(list(ADJS)) if (rng.random() < 0.5 if with_adj is None else with_adj) else None
    return {"noun": noun, "det": det, "number": number, "adj": adj}


def make_spec(rng, subtype: str) -> dict:
    if subtype == "copula":
        return {"kind": "copula", "subj": _rand_np(rng, rng.random() < 0.5, allow_indef=False, with_adj=False),
                "adj_pred": rng.choice(list(ADJS))}
    subj = _rand_np(rng, True)
    obj = _rand_np(rng, False, allow_indef=subtype != "neg")  # negation uses definite objects only
    spec = {"kind": subtype, "subj": subj, "obj": obj, "verb": rng.choice(list(VERBS))}
    if subtype == "front":
        spec["adv"] = rng.randrange(2)
    return spec


# --------------------------------------------------------------------------- items

LANG_NAME = {"en": "English", **LANGS}


def _content(rng, lang: str, category: str, subtype: str):
    """Return (english, target, tags)."""
    if category == "word":
        if subtype == "noun":
            k = rng.choice(list(NOUNS))
            return k, NOUNS[k][lang][0], ["lexicon:noun"]
        if subtype == "verb":
            k = rng.choice(list(VERBS))
            return f"to {k}", VERBS[k][lang][0], ["lexicon:verb"]
        if subtype == "adjective":
            k = rng.choice(list(ADJS))
            t = ADJS[k][lang][0] if lang != "de" else ADJS[k]["de"]
            return k, t, ["lexicon:adjective"]
        if subtype == "number":
            i = rng.randrange(20)
            return NUMBERS["en"][i], NUMBERS[lang][i], ["lexicon:number"]
        if subtype == "day":
            i = rng.randrange(7)
            return DAYS["en"][i], DAYS[lang][i], ["lexicon:day"]
        i = rng.randrange(12)
        return MONTHS["en"][i], MONTHS[lang][i], ["lexicon:month"]
    if category == "phrase":
        np_ = _rand_np(rng, rng.random() < 0.5, with_adj=True)
        np_["adj"] = np_["adj"] or rng.choice(list(ADJS))
        tgt = np_text(lang, np_["noun"], np_["det"], np_["number"], np_["adj"], "subj")
        return (np_text("en", np_["noun"], np_["det"], np_["number"], np_["adj"]), tgt,
                sorted(set(np_tags(lang, np_["noun"], np_["det"], np_["number"], np_["adj"], "subj"))))
    if category == "sentence":
        spec = make_spec(rng, subtype)
        en, _ = sentence_text("en", spec)
        tgt, tags = sentence_text(lang, spec)
        return en, tgt, tags
    d, m, y = rng.randint(2, 28), rng.randrange(12), rng.randint(2020, 2029)
    fmt = {"fr": f"{d} {MONTHS['fr'][m]} {y}", "es": f"{d} de {MONTHS['es'][m]} de {y}",
           "nl": f"{d} {MONTHS['nl'][m]} {y}", "de": f"{d}. {MONTHS['de'][m]} {y}"}[lang]
    return f"{d} {MONTHS['en'][m]} {y}", fmt, ["date_format"]


SUBTYPES = {"word": ("noun", "verb", "adjective", "number", "day", "month"), "phrase": ("np",),
            "sentence": ("svo", "neg", "copula", "front"), "date": ("date",)}


def _prompt(src_lang: str, tgt_lang: str, source: str, shots: list[tuple[str, str]]) -> str:
    sn, tn = LANG_NAME[src_lang], LANG_NAME[tgt_lang]
    head = f"Translate {sn} to {tn}.\n"
    ex = "".join(f"{sn}: {a}\n{tn}: {b}\n\n" for a, b in shots)
    return f"{head}{ex}{sn}: {source}\n{tn}:"


def generate(langs=tuple(LANGS), directions=("to", "from"), categories=CATEGORIES, n=4, seed=0, shots=0):
    for l in langs:
        if l not in LANGS:
            raise ValueError(f"unknown language {l!r}")
    for c in categories:
        if c not in CATEGORIES:
            raise ValueError(f"unknown category {c!r}")
    items = []
    for lang in langs:
        for d in directions:
            for cat in categories:
                for sub in SUBTYPES[cat]:
                    for i in range(n):
                        rng = random.Random(stable_hash(f"{lang}|{d}|{cat}|{sub}|{i}", seed))
                        en, tgt, tags = _content(rng, lang, cat, sub)
                        src, ref = (en, tgt) if d == "to" else (tgt, en)
                        s_lang, t_lang = ("en", lang) if d == "to" else (lang, "en")
                        ex: list[tuple[str, str]] = []
                        for j in range(shots):
                            r2 = random.Random(stable_hash(f"shot|{lang}|{d}|{cat}|{sub}|{i}|{j}", seed))
                            for _ in range(20):
                                e2, t2, _ = _content(r2, lang, cat, sub)
                                a, b = (e2, t2) if d == "to" else (t2, e2)
                                if a != src and (a, b) not in ex:
                                    ex.append((a, b))
                                    break
                        items.append({"id": f"{lang}-{d}-{cat}-{sub}-{i}", "lang": lang, "direction": d, "category": cat,
                                      "subtype": sub, "source": src, "reference": ref, "phenomena": tags,
                                      "input": src, "gold": ref, "types": tags, "shots": shots,
                                      "prompt": _prompt(s_lang, t_lang, src, ex)})
    return items


# --------------------------------------------------------------------------- language detection


def _vocab() -> dict[str, set[str]]:
    v: dict[str, set[str]] = {k: set() for k in ("en", *LANGS)}
    for noun, n in NOUNS.items():
        v["en"] |= {noun, n["pl"]}
        for l in LANGS:
            v[l] |= {n[l][0].lower(), n[l][1].lower()}
    for adj, a in ADJS.items():
        v["en"].add(adj)
        v["fr"] |= {x.lower() for x in a["fr"][:4]}
        v["es"] |= {x.lower() for x in a["es"]}
        v["nl"] |= {x.lower() for x in a["nl"]}
        v["de"].add(a["de"].lower())
        v["de"] |= {_de_adj(a["de"], m, c, g, p).lower() for m in ("weak", "mixed") for c in ("nom", "acc") for g in "mfn" for p in (False,)}
        v["de"] |= {a["de"].lower() + "en", a["de"].lower() + "e"}
    for verb, x in VERBS.items():
        v["en"] |= {verb, x["s3"]}
        for l in LANGS:
            v[l] |= {w.lower() for w in x[l]}
    for l, forms in COPULA.items():
        v[l] |= set(forms)
    for l in v:
        if l in NUMBERS:
            v[l] |= {w.lower() for w in NUMBERS[l] + DAYS[l] + MONTHS[l]}
    for l, (a, b) in ADVERBS.items():
        v[l] |= {a.lower(), b.lower()}
    v["en"] |= {"the", "a", "to", "does", "do", "not"}
    v["fr"] |= {"le", "la", "les", "un", "une", "ne", "n'", "pas"}
    v["es"] |= {"el", "la", "los", "las", "un", "una", "no", "de"}
    v["nl"] |= {"de", "het", "een", "niet"}
    v["de"] |= {"der", "die", "das", "den", "ein", "eine", "einen", "nicht"}
    return v


_VOCAB = None


def language_scores(text: str) -> dict[str, int]:
    global _VOCAB
    _VOCAB = _VOCAB or _vocab()
    toks = re.findall(r"[\wÀ-ÿ']+", text.lower())
    return {l: sum(t in _VOCAB[l] or t.rstrip("'.") in _VOCAB[l] for t in toks) for l in _VOCAB}


def detect_language(text: str) -> str:
    """The one language whose vocabulary covers most tokens, else 'unknown' (no match or a
    tie). A heuristic over this benchmark's own vocabulary."""
    score = language_scores(text)
    best = max(score.values())
    winners = [l for l, c in score.items() if c == best]
    return winners[0] if best > 0 and len(winners) == 1 else "unknown"


def in_language(text: str, lang: str) -> bool:
    """True if `lang` has the best vocabulary match (a tie counts: 'table', 'six' and
    'September' are words in several of the languages)."""
    score = language_scores(text)
    best = max(score.values())
    return best > 0 and score[lang] == best


# --------------------------------------------------------------------------- metrics


def strip_accents(s: str) -> str:
    s = s.replace("ß", "ss")
    return "".join(c for c in unicodedata.normalize("NFD", s) if unicodedata.category(c) != "Mn")


def _ngrams(s: str, n: int) -> Counter:
    return Counter(s[i : i + n] for i in range(len(s) - n + 1))


def chrf(hyp: str, ref: str, max_n: int = 6, beta: float = 2.0) -> float:
    """Sentence chrF, 0 to 100: character n-grams (whitespace removed), averaged over
    n = 1..max_n, F-score with recall weighted beta times as much as precision."""
    h, r = re.sub(r"\s+", "", hyp), re.sub(r"\s+", "", ref)
    if not h and not r:
        return 100.0
    if not h or not r:
        return 0.0
    precs, recs = [], []
    for n in range(1, max_n + 1):
        hn, rn = _ngrams(h, n), _ngrams(r, n)
        if not hn or not rn:
            continue
        match = sum((hn & rn).values())
        precs.append(match / sum(hn.values()))
        recs.append(match / sum(rn.values()))
    if not precs:
        return 0.0
    p, rc = sum(precs) / len(precs), sum(recs) / len(recs)
    if p + rc == 0:
        return 0.0
    return 100.0 * (1 + beta**2) * p * rc / (beta**2 * p + rc)


def wer(hyp: str, ref: str) -> float:
    h, r = hyp.split(), ref.split()
    if not r:
        return 0.0 if not h else 1.0
    # edit distance over word tokens, reusing the character routine on token ids
    ids: dict[str, str] = {}
    enc = lambda ws: "".join(ids.setdefault(w, chr(0x100 + len(ids))) for w in ws)
    return levenshtein(enc(h), enc(r)) / len(r)


def first_line(text: str) -> str:
    for line in (text or "").splitlines():
        if line.strip():
            return line.strip()
    return ""


# --------------------------------------------------------------------------- scoring


def _lookup_maps():
    """word-for-word dictionaries built from the vocabulary tables (en -> X and X -> en)."""
    to = {l: {"the": "le", "a": "un", "does": "", "do": "", "not": ""} for l in LANGS}
    to["es"].update({"the": "el", "a": "un"})
    to["nl"].update({"the": "de", "a": "een"})
    to["de"].update({"the": "der", "a": "ein"})
    for l in LANGS:
        for noun, n in NOUNS.items():
            to[l][noun], to[l][n["pl"]] = n[l][0], n[l][1]
        for adj, a in ADJS.items():
            to[l][adj] = a[l][0] if l != "de" else a["de"]
        for verb, x in VERBS.items():
            to[l][verb], to[l][x["s3"]] = x[l][2], x[l][1]
            to[l]["to " + verb] = x[l][0]
        for i, w in enumerate(NUMBERS["en"]):
            to[l][w] = NUMBERS[l][i]
        for i, w in enumerate(DAYS["en"]):
            to[l][w.lower()] = DAYS[l][i]
        for i, w in enumerate(MONTHS["en"]):
            to[l][w.lower()] = MONTHS[l][i]
        to[l]["today"], to[l]["now"] = ADVERBS[l][0].lower(), ADVERBS[l][1].lower()
        to[l]["is"], to[l]["are"] = COPULA[l]
    frm = {l: {v.lower(): k for k, v in to[l].items() if v and k not in ("the", "a", "does", "do", "not")} for l in LANGS}
    for l in LANGS:
        for i in range(7):
            frm[l][DAYS[l][i].lower()] = DAYS["en"][i]
        for i in range(12):
            frm[l][MONTHS[l][i].lower()] = MONTHS["en"][i]
    return to, frm


_MAPS = None


def word_for_word(source: str, lang: str, direction: str) -> str:
    """Diagnostic baseline: translate each word on its own, keep the word order."""
    global _MAPS
    _MAPS = _MAPS or _lookup_maps()
    to, frm = _MAPS
    m = to[lang] if direction == "to" else frm[lang]
    out = []
    for tok in re.findall(r"[\wÀ-ÿ']+|[.,]", source):
        low = tok.lower()
        if low in m:
            out.append(m[low])
        elif low in ("the", "a", "la", "le", "les", "un", "une", "el", "los", "las", "de", "het", "een", "der", "die", "das", "den", "ein", "eine"):
            out.append("the" if direction == "from" else m.get(low, low))
        else:
            out.append(tok)
    text = " ".join(w for w in out if w).replace(" .", ".")
    return text[:1].upper() + text[1:] if source.endswith(".") else text


def baseline_preds(items, kind):
    out = []
    for it in items:
        if kind == "oracle":
            o = it["reference"]
        elif kind == "empty":
            o = ""
        elif kind == "copy":
            o = it["source"]
        elif kind == "word-for-word":
            o = word_for_word(it["source"], it["lang"], it["direction"])
        else:
            raise ValueError(f"unknown baseline {kind!r}")
        out.append({"id": it["id"], "output": o})
    return out


def score_translation(items, preds, allow_missing=False):
    rows, missing, words = [], [], False
    for it in items:
        p = preds.get(it["id"])
        if p is None:
            missing.append(it["id"])
            continue
        out = first_line(p.get("output", ""))
        hyp, ref = normalize(out), normalize(it["reference"])
        tgt = it["lang"] if it["direction"] == "to" else "en"
        if "n_tokens" in p:
            toks = int(p["n_tokens"])
        else:
            toks, words = len(out.split()), True
        capped = bool(p.get("hit_cap", False))
        rows.append({
            "id": it["id"], "fp": f"{stable_hash(it['prompt'], 0):016x}", "lang": it["lang"], "direction": it["direction"],
            "category": it["category"], "subtype": it["subtype"], "phenomena": it["phenomena"],
            "exact": int(hyp == ref and not capped), "exact_noaccent": int(strip_accents(hyp) == strip_accents(ref) and not capped),
            "chrf": chrf(hyp, ref), "wer": wer(hyp, ref), "copied": int(hyp == normalize(it["source"]) and hyp != ref),
            "in_target_lang": int(in_language(hyp, tgt)), "loop": int(capped or has_repetition_loop(hyp)),
            "tokens": toks, "len_ratio": (len(hyp.split()) / max(1, len(ref.split()))), "source": it["source"],
            "reference": it["reference"], "pred": out[:200]})
    if missing and not allow_missing:
        raise ValueError(f"{len(missing)} items have no prediction, e.g. {missing[:5]}")
    s: dict = {"n": len(rows), "n_missing": len(missing)}
    mean = lambda sub, key: sum(r[key] for r in sub) / len(sub) if sub else None
    s["exact"] = _rate(sum(r["exact"] for r in rows), len(rows))
    s["exact_noaccent"] = _rate(sum(r["exact_noaccent"] for r in rows), len(rows))
    s["chrf"] = {"mean": mean(rows, "chrf"), "ci": list(bootstrap_ci([r["chrf"] for r in rows], n_boot=500)[1:]) if rows else None}
    s["wer"] = mean(rows, "wer")
    s["in_target_lang"] = _rate(sum(r["in_target_lang"] for r in rows), len(rows))
    s["copied"] = _rate(sum(r["copied"] for r in rows), len(rows))
    s["loop"] = _rate(sum(r["loop"] for r in rows), len(rows))
    s["len_ratio"] = mean(rows, "len_ratio")

    def grp(key_fn):
        g: dict = {}
        for r in rows:
            for k in key_fn(r):
                g.setdefault(k, []).append(r)
        return {k: {"exact": _rate(sum(x["exact"] for x in v), len(v)), "chrf": mean(v, "chrf")} for k, v in sorted(g.items())}

    s["by_lang"] = grp(lambda r: [r["lang"]])
    s["by_direction"] = grp(lambda r: [r["direction"]])
    s["by_category"] = grp(lambda r: [r["category"]])
    s["by_subtype"] = grp(lambda r: [f"{r['category']}:{r['subtype']}"])
    s["by_phenomenon"] = grp(lambda r: r["phenomena"])
    s["grid"] = grp(lambda r: [f"{r['lang']}|{r['direction']}|{r['category']}"])
    toks = [r["tokens"] for r in rows]
    s["tokens"] = {"mean": sum(toks) / len(toks) if toks else None, "p95": percentile(toks, 95) if toks else None,
                   "source": "words (fallback)" if words else "reported"}
    s["rows"] = rows
    return s


def compare_translation(a: dict, b: dict, n_boot=2000, seed=0):
    ra = {r["id"]: r for r in a["rows"]}
    rb = {r["id"]: r for r in b["rows"]}
    if set(ra) != set(rb) or any(ra[i]["fp"] != rb[i]["fp"] for i in ra):
        raise ValueError("runs cover different items; score both on the same item file")
    ids = sorted(ra)
    ex = paired_bootstrap_diff([ra[i]["exact"] for i in ids], [rb[i]["exact"] for i in ids], n_boot, seed)
    cf = paired_bootstrap_diff([ra[i]["chrf"] for i in ids], [rb[i]["chrf"] for i in ids], n_boot, seed)
    verdict = "A_better" if ex[1] > 0 else "A_worse" if ex[2] < 0 else "inconclusive"
    return {"verdict": verdict, "exact_diff": ex[0], "exact_ci": [ex[1], ex[2]], "chrf_diff": cf[0],
            "chrf_ci": [cf[1], cf[2]], "n": len(ids)}


def load_items(path):
    return load_jsonl(path)
