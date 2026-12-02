"""Rule-based error generator: clean sentence in, realistic mistake out.

The clean sentence is always the gold answer. Error types:
agreement, tense, article, preposition, typo, word_order, countable, confusable,
duplication, omission, plus optional user-supplied regex rules.

Design rules:
  * Precision over recall: a rule only fires where the corrupted text is clearly
    wrong, so the original is the one right answer.
  * Rules come from general, published error categories. They must never be
    copied from your private evaluation sentences.
  * Each error type is a list of "groups" (sub-patterns). One group is chosen
    uniformly, then one candidate inside it, so frequent words such as "to" do
    not dominate.
"""

from __future__ import annotations

import random
import re
from dataclasses import dataclass, field

TOKEN_RE = re.compile(r"(\s*)(\w+(?:'\w+)?|[^\w\s])")
Tok = tuple[str, str]  # (leading whitespace, token)


def tokenize(s: str) -> list[Tok]:
    return [(m.group(1), m.group(2)) for m in TOKEN_RE.finditer(s)]


def detok(toks: list[Tok]) -> str:
    return "".join(w + t for w, t in toks)


def match_case(src: str, repl: str) -> str:
    if len(src) > 1 and src.isupper():
        return repl.upper()
    if src[:1].isupper():
        return repl[:1].upper() + repl[1:]
    return repl


def _low(toks: list[Tok]) -> list[str]:
    return [t.lower() for _, t in toks]


def _replace(toks: list[Tok], i: int, new: str) -> list[Tok]:
    out = list(toks)
    out[i] = (toks[i][0], new)
    return out


def _delete(toks: list[Tok], i: int) -> list[Tok]:
    out = toks[:i] + toks[i + 1 :]
    if i == 0 and out:
        out[0] = ("", out[0][1])
    return out


def _insert(toks: list[Tok], i: int, new: str) -> list[Tok]:
    """Insert `new` before position i (i >= 1)."""
    return toks[:i] + [(" ", new)] + toks[i:]


def _swap(toks: list[Tok], i: int, j: int) -> list[Tok]:
    """Swap the words at i and j, keeping each slot's leading whitespace."""
    out = list(toks)
    out[i] = (toks[i][0], toks[j][1])
    out[j] = (toks[j][0], toks[i][1])
    return out


def _is_word(t: str) -> bool:
    return t[:1].isalpha()


# --------------------------------------------------------------------------- lexicons

_BASES = (
    "play like want need live work make take come see know think give find tell use "
    "eat run read write walk love help start watch speak say get look feel keep leave "
    "bring buy wear sleep open close drive cook visit enjoy study try carry teach wash "
    "miss fix meet begin sit stand go do have"
).split()


def _third(b: str) -> str:
    irregular = {"go": "goes", "do": "does", "have": "has"}
    if b in irregular:
        return irregular[b]
    if b.endswith("y") and b[-2] not in "aeiou":
        return b[:-1] + "ies"
    if b.endswith(("ch", "sh", "ss", "x")):
        return b + "es"
    return b + "s"


BASE_TO_3SG = {b: _third(b) for b in _BASES}
THIRD_TO_BASE = {v: k for k, v in BASE_TO_3SG.items()}

IRREG_PAST = {
    "went": "go", "saw": "see", "ate": "eat", "took": "take", "made": "make",
    "came": "come", "gave": "give", "found": "find", "told": "tell",
    "thought": "think", "knew": "know", "bought": "buy", "wrote": "write",
    "ran": "run", "got": "get", "said": "say", "had": "have", "did": "do",
    "met": "meet", "left": "leave", "kept": "keep", "felt": "feel",
    "brought": "bring", "wore": "wear", "slept": "sleep", "drove": "drive",
    "spoke": "speak", "began": "begin", "sat": "sit", "stood": "stand",
}
PARTICIPLE_TO_PAST = {
    "gone": "went", "seen": "saw", "eaten": "ate", "taken": "took", "given": "gave",
    "written": "wrote", "done": "did", "known": "knew", "begun": "began",
    "spoken": "spoke", "driven": "drove", "broken": "broke",
}


def _regular_past(b: str) -> str:
    if b.endswith("e"):
        return b + "d"
    if b.endswith("y") and b[-2] not in "aeiou":
        return b[:-1] + "ied"
    return b + "ed"


_IRREG_BASES = set(IRREG_PAST.values()) | {"read"}
REG_PAST_TO_BASE = {_regular_past(b): b for b in _BASES if b not in _IRREG_BASES}
PAST_TO_BASE = {**IRREG_PAST, **REG_PAST_TO_BASE}
VERB_FORMS = set(BASE_TO_3SG) | set(THIRD_TO_BASE) | set(PAST_TO_BASE)

P3 = {"he", "she", "it"}
PPL = {"they", "we", "you", "i"}
BE_FIX_3 = {"is": "are", "was": "were", "doesn't": "don't"}
BE_FIX_PL = {"are": "is", "were": "was", "don't": "doesn't"}
PAST_MARKERS = {"yesterday", "ago", "last", "earlier", "once", "when"}

COLLOCATIONS = [
    ({"interested"}, {"in"}, ["on", "at"]),
    ({"depend", "depends", "depended", "depending"}, {"on"}, ["of", "from"]),
    ({"good", "bad"}, {"at"}, ["in", "on"]),
    ({"afraid", "proud", "full"}, {"of"}, ["from"]),
    ({"married"}, {"to"}, ["with"]),
    ({"arrive", "arrives", "arrived", "arriving"}, {"at", "in"}, ["to"]),
    ({"responsible"}, {"for"}, ["of"]),
    ({"listen", "listens", "listened", "listening"}, {"to"}, ["at"]),
    ({"different"}, {"from"}, ["of"]),
    ({"similar"}, {"to"}, ["with"]),
    ({"worried"}, {"about"}, ["of"]),
]
WEEKDAYS = {"monday", "tuesday", "wednesday", "thursday", "friday", "saturday", "sunday",
            "mondays", "tuesdays", "wednesdays", "thursdays", "fridays", "saturdays", "sundays"}
MONTHS = {"january", "february", "march", "april", "may", "june", "july", "august",
          "september", "october", "november", "december"}
DISCUSS = {"discuss", "discussed", "discusses", "discussing"}

ADJ = set(
    "big small red blue green black white new old good bad beautiful large little long "
    "short happy young tall nice hot cold fast slow heavy famous popular important "
    "interesting delicious expensive cheap dark bright quiet loud soft hard easy".split()
)
DETERMINERS = {"a", "an", "the", "my", "your", "his", "her", "its", "our", "their",
               "this", "that", "these", "those", "some", "many", "two", "three"}
STOP_AFTER_ADJ = {"and", "or", "but", "than", "to", "in", "on", "at", "of", "for", "with",
                  "is", "are", "was", "were"}
WH = {"what", "where", "when", "why", "how", "who"}
AUX = {"is", "are", "was", "were", "do", "does", "did", "can", "will", "should", "would", "could"}
SUBJ = {"i", "you", "he", "she", "it", "we", "they"}
FREQ = {"always", "usually", "often", "never", "sometimes", "rarely", "seldom",
        "generally", "normally", "frequently"}
LIKE_VERBS = {"like", "likes", "liked", "love", "loves", "loved", "enjoy", "enjoys", "enjoyed",
              "hate", "hates", "miss", "misses"}

UNCOUNTABLE_ERR = {
    "information": "informations", "advice": "advices", "furniture": "furnitures",
    "homework": "homeworks", "equipment": "equipments", "luggage": "luggages",
    "knowledge": "knowledges", "research": "researches", "progress": "progresses",
    "weather": "weathers", "music": "musics",
}
IRREG_PLURAL_ERR = {"children": "childs", "people": "peoples", "men": "mans",
                    "women": "womans", "feet": "foots", "teeth": "tooths", "mice": "mouses"}
NUMBER_WORDS = {"two", "three", "four", "five", "six", "seven", "eight", "nine", "ten",
                "several", "many", "few"}

CONFUSABLES = [
    ("their", "there", "they're"), ("its", "it's"), ("your", "you're"),
    ("then", "than"), ("to", "too"), ("affect", "effect"), ("lose", "loose"),
    ("whose", "who's"), ("quiet", "quite"), ("accept", "except"),
    ("weather", "whether"), ("were", "where"), ("principal", "principle"),
]
DUP_WORDS = {"the", "a", "an", "to", "of", "in", "on", "at", "is", "are", "was", "were",
             "and", "that", "it", "he", "she", "they", "we", "you", "my", "his", "her", "i"}
OMIT_AUX = {"is", "are", "was", "were", "am", "will", "can", "has", "have", "been"}
OMIT_TO_AFTER = {"want", "wants", "wanted", "need", "needs", "needed", "hope", "hopes",
                 "hoped", "decided", "try", "tries", "tried"}

_ROWS = ["qwertyuiop", "asdfghjkl", "zxcvbnm"]
KEY_NEIGHBORS: dict[str, list[str]] = {}
for _r, _row in enumerate(_ROWS):
    for _c, _ch in enumerate(_row):
        nb = []
        if _c > 0:
            nb.append(_row[_c - 1])
        if _c < len(_row) - 1:
            nb.append(_row[_c + 1])
        if _r + 1 < len(_ROWS):
            for dc in (-1, 0):
                if 0 <= _c + dc < len(_ROWS[_r + 1]):
                    nb.append(_ROWS[_r + 1][_c + dc])
        if _r - 1 >= 0:
            for dc in (0, 1):
                if 0 <= _c + dc < len(_ROWS[_r - 1]):
                    nb.append(_ROWS[_r - 1][_c + dc])
        KEY_NEIGHBORS[_ch] = nb


@dataclass
class Context:
    known_words: set[str] | None = None
    rules: list[dict] = field(default_factory=list)
    # Words of the original sentence. Typos are only made in these, never in a
    # word that an earlier error already changed.
    typo_ok: set[str] | None = None


# --------------------------------------------------------------------------- error types
# Each returns a list of groups; each group is a list of candidate token lists.


def t_agreement(toks, rng, ctx):
    low = _low(toks)
    g1, g2, g3 = [], [], []
    for i in range(1, len(toks)):
        p, t = low[i - 1], low[i]
        if p in P3 and t in THIRD_TO_BASE:
            g1.append(_replace(toks, i, match_case(toks[i][1], THIRD_TO_BASE[t])))
        if p in PPL and t in BASE_TO_3SG:
            g2.append(_replace(toks, i, match_case(toks[i][1], BASE_TO_3SG[t])))
        if p in P3 and t in BE_FIX_3:
            g3.append(_replace(toks, i, match_case(toks[i][1], BE_FIX_3[t])))
        if p in PPL and t in BE_FIX_PL:
            g3.append(_replace(toks, i, match_case(toks[i][1], BE_FIX_PL[t])))
    return [g for g in (g1, g2, g3) if g]


def _is_past_marker_sentence(low):
    return any(w in PAST_MARKERS for w in low)


def t_tense(toks, rng, ctx):
    low = _low(toks)
    marker = _is_past_marker_sentence(low)
    g1, g2 = [], []
    for i in range(1, len(toks)):
        base = PAST_TO_BASE.get(low[i])
        if base and (marker or low[i - 1] in P3):
            g1.append(_replace(toks, i, match_case(toks[i][1], base)))
        if low[i] in PARTICIPLE_TO_PAST and low[i - 1] in {"have", "has", "had"}:
            g2.append(_replace(toks, i, match_case(toks[i][1], PARTICIPLE_TO_PAST[low[i]])))
    return [g for g in (g1, g2) if g]


def t_article(toks, rng, ctx):
    low = _low(toks)
    g1, g2 = [], []
    for i in range(1, len(toks)):
        if low[i] in {"a", "an", "the"} and i + 1 < len(toks) and _is_word(toks[i + 1][1]):
            g1.append(_delete(toks, i))
        if i + 1 < len(toks) and _is_word(toks[i + 1][1]):
            nxt = low[i + 1][0]
            if low[i] == "a" and nxt not in "aeiou":
                g2.append(_replace(toks, i, match_case(toks[i][1], "an")))
            elif low[i] == "an" and nxt in "aeiou" and low[i + 1] not in {"hour", "honest"}:
                g2.append(_replace(toks, i, match_case(toks[i][1], "a")))
    return [g for g in (g1, g2) if g]


def t_preposition(toks, rng, ctx):
    low = _low(toks)
    g1, g2, g3 = [], [], []
    for i in range(len(toks) - 1):
        for heads, correct, wrong in COLLOCATIONS:
            if low[i] in heads and low[i + 1] in correct:
                for w in wrong:
                    g1.append(_replace(toks, i + 1, match_case(toks[i + 1][1], w)))
        if low[i] == "on" and low[i + 1] in WEEKDAYS:
            g2.extend(_replace(toks, i, match_case(toks[i][1], w)) for w in ("in", "at"))
        if low[i] == "in" and low[i + 1] in MONTHS:
            g2.extend(_replace(toks, i, match_case(toks[i][1], w)) for w in ("on", "at"))
        if low[i] == "in" and i + 2 < len(toks) and low[i + 1] == "the" and low[i + 2] in {
            "morning", "afternoon", "evening"
        }:
            g2.append(_replace(toks, i, match_case(toks[i][1], "on")))
        if low[i] == "at" and low[i + 1] == "night":
            g2.append(_replace(toks, i, match_case(toks[i][1], "in")))
        if low[i] in DISCUSS and i + 1 < len(toks) and low[i + 1] != "about" and _is_word(toks[i + 1][1]):
            g3.append(_insert(toks, i + 1, "about"))
    return [g for g in (g1, g2, g3) if g]


TYPO_KINDS = ("transpose", "delete", "duplicate", "substitute")


def _typo_variants(word: str, rng: random.Random) -> dict[str, str]:
    """One random variant per typo kind, at inner positions (never the first letter)."""
    n = len(word)
    out: dict[str, str] = {}
    j = rng.randrange(1, n - 1)
    if word[j] != word[j + 1]:
        out["transpose"] = word[:j] + word[j + 1] + word[j] + word[j + 2 :]
    j = rng.randrange(1, n)
    out["delete"] = word[:j] + word[j + 1 :]
    j = rng.randrange(1, n)
    out["duplicate"] = word[: j + 1] + word[j] + word[j + 1 :]
    j = rng.randrange(1, n)
    ch = word[j]
    nb = KEY_NEIGHBORS.get(ch.lower())
    if nb:
        r = rng.choice(nb)
        out["substitute"] = word[:j] + (r.upper() if ch.isupper() else r) + word[j + 1 :]
    return out


def t_typo(toks, rng, ctx):
    idx = [
        i for i, (_, t) in enumerate(toks)
        if t.isalpha() and len(t) >= 4 and not t.isupper()
        and (ctx.typo_ok is None or t.lower() in ctx.typo_ok)
    ]
    if not idx:
        return []
    groups: dict[str, list[list[Tok]]] = {k: [] for k in TYPO_KINDS}
    for _ in range(6):
        i = rng.choice(idx)
        word = toks[i][1]
        for kind, v in _typo_variants(word, rng).items():
            if v.lower() == word.lower():
                continue
            if ctx.known_words is not None and v.lower() in ctx.known_words:
                continue  # would turn into a real word: not a clear typo
            groups[kind].append(_replace(toks, i, v))
    return [g for g in groups.values() if g]


def t_word_order(toks, rng, ctx):
    low = _low(toks)
    n = len(toks)
    g1, g2, g3, g4 = [], [], [], []
    for i in range(1, n - 1):
        if (low[i] in ADJ and low[i - 1] in DETERMINERS and _is_word(toks[i + 1][1])
                and low[i + 1] not in ADJ and low[i + 1] not in STOP_AFTER_ADJ
                and low[i + 1] not in VERB_FORMS):
            g1.append(_swap(toks, i, i + 1))
    for i in range(n - 2):
        if low[i] in WH and low[i + 1] in AUX and low[i + 2] in SUBJ:
            g2.append(_swap(toks, i + 1, i + 2))
    for i in range(n - 2):
        if low[i] in FREQ and low[i + 1] in VERB_FORMS and _is_word(toks[i + 2][1]):
            g3.append(_swap(toks, i, i + 1))
    for i in range(n):
        if low[i] not in LIKE_VERBS:
            continue
        for j in range(i + 2, n - 1):
            if low[j] == "very" and low[j + 1] == "much" and (j + 2 == n or not _is_word(toks[j + 2][1])):
                moved = [(" ", toks[j][1]), (" ", toks[j + 1][1])]
                g4.append(toks[: i + 1] + moved + toks[i + 1 : j] + toks[j + 2 :])
    return [g for g in (g1, g2, g3, g4) if g]


def t_countable(toks, rng, ctx):
    low = _low(toks)
    g1, g2, g3, g4 = [], [], [], []
    for i in range(len(toks)):
        if low[i] in UNCOUNTABLE_ERR:
            g1.append(_replace(toks, i, match_case(toks[i][1], UNCOUNTABLE_ERR[low[i]])))
        if low[i] == "much" and i + 1 < len(toks) and low[i + 1] in UNCOUNTABLE_ERR:
            g2.append(_replace(toks, i, match_case(toks[i][1], "many")))
        if low[i] in IRREG_PLURAL_ERR:
            g3.append(_replace(toks, i, match_case(toks[i][1], IRREG_PLURAL_ERR[low[i]])))
        if i > 0 and low[i - 1] in NUMBER_WORDS:
            w = low[i]
            if len(w) >= 4 and w.endswith("s") and not w.endswith(("ss", "us", "is")) and w not in VERB_FORMS:
                if w.endswith("ies"):
                    s = w[:-3] + "y"
                elif w.endswith(("ches", "shes", "xes", "sses")):
                    s = w[:-2]
                else:
                    s = w[:-1]
                g4.append(_replace(toks, i, match_case(toks[i][1], s)))
    return [g for g in (g1, g2, g3, g4) if g]


def t_confusable(toks, rng, ctx):
    low = _low(toks)
    groups = []
    for cset in CONFUSABLES:
        cands = []
        for i, w in enumerate(low):
            if w in cset:
                for other in cset:
                    if other != w:
                        cands.append(_replace(toks, i, match_case(toks[i][1], other)))
        if cands:
            groups.append(cands)
    return groups


def t_duplication(toks, rng, ctx):
    cands = [
        toks[: i + 1] + [(" ", toks[i][1])] + toks[i + 1 :]
        for i, (_, t) in enumerate(toks)
        if t.lower() in DUP_WORDS
    ]
    return [cands] if cands else []


def t_omission(toks, rng, ctx):
    low = _low(toks)
    g1, g2 = [], []
    for i in range(1, len(toks) - 1):
        if low[i] in OMIT_AUX and _is_word(toks[i + 1][1]):
            g1.append(_delete(toks, i))
        if low[i] == "to" and low[i - 1] in OMIT_TO_AFTER and _is_word(toks[i + 1][1]):
            g2.append(_delete(toks, i))
    return [g for g in (g1, g2) if g]


ERROR_TYPES = {
    "agreement": t_agreement,
    "tense": t_tense,
    "article": t_article,
    "preposition": t_preposition,
    "typo": t_typo,
    "word_order": t_word_order,
    "countable": t_countable,
    "confusable": t_confusable,
    "duplication": t_duplication,
    "omission": t_omission,
}
DEFAULT_WEIGHTS = {
    "agreement": 0.16, "tense": 0.10, "article": 0.16, "preposition": 0.10, "typo": 0.16,
    "word_order": 0.06, "countable": 0.08, "confusable": 0.08, "duplication": 0.04,
    "omission": 0.06,
}


def compile_rules(raw: list[dict]) -> list[dict]:
    """User rules: {"category", "pattern", "replace", "weight"?}. Regex applied to one
    match at a time. Rules must come from general error lists, never from test data."""
    rules = []
    for r in raw:
        for key in ("category", "pattern", "replace"):
            if key not in r:
                raise ValueError(f"rule is missing '{key}': {r}")
        rules.append({**r, "re": re.compile(r["pattern"]), "weight": float(r.get("weight", 0.08))})
    return rules


def _rule_groups(sentence: str, rule: dict) -> list[list[list[Tok]]]:
    cands = []
    for m in rule["re"].finditer(sentence):
        new = sentence[: m.start()] + m.expand(rule["replace"]) + sentence[m.end() :]
        if new != sentence:
            cands.append(tokenize(new))
    return [cands] if cands else []


def corrupt(
    sentence: str,
    rng: random.Random,
    n_errors: int = 1,
    weights: dict[str, float] | None = None,
    known_words: set[str] | None = None,
    rules: list[dict] | None = None,
) -> tuple[str, list[str]] | None:
    """Return (corrupted sentence, error types applied) or None if nothing applies.
    Applies up to n_errors errors, preferring distinct types."""
    weights = DEFAULT_WEIGHTS if weights is None else weights
    ctx = Context(known_words=known_words, rules=rules or [],
                  typo_ok=set(_low(tokenize(sentence))))
    cur, used = sentence, []
    for _ in range(n_errors):
        toks = tokenize(cur)
        avail: dict[str, list] = {}
        for name, fn in ERROR_TYPES.items():
            if weights.get(name, 0) > 0:
                groups = [g for g in fn(toks, rng, ctx) if g]
                if groups:
                    avail[name] = groups
        for rule in ctx.rules:
            groups = _rule_groups(cur, rule)
            if groups:
                avail[rule["category"]] = groups
        if not avail:
            break
        rule_w = {r["category"]: r["weight"] for r in ctx.rules}
        names = list(avail)
        fresh = [n for n in names if n not in used] or names
        for _attempt in range(8):
            w = [weights.get(n, rule_w.get(n, 0.0)) or 1e-9 for n in fresh]
            name = rng.choices(fresh, weights=w)[0]
            group = rng.choice(avail[name])
            new = detok(rng.choice(group))
            if new != cur and new.strip():
                cur = new
                used.append(name)
                break
        else:
            break
    if cur == sentence:
        return None
    return cur, used
