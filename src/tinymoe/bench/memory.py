"""Memory benchmark: needle in a haystack, with depths given as percentages.

A fact (the needle) is hidden at X% depth of a filler text; the model must recall
it. Item kinds:

  single   one needle at depth d%                     "find it at 30%"
  multi    k needles at fixed depths, each asked      "at 10% find A, at 50% find B, at 90% find C"
  chain    needle A at a%, needle B at b%: A names a person, B gives that person's
           favourite fruit; a decoy fact sits elsewhere   "find A at 20%, then follow it to B at 70%"
  control  no needle at all: measures how often the answer is guessed

Formats: "completion" (default; the text ends with a stem such as "Mira's favorite
fruit is" and the model continues, so a plain language model needs no instruction
tuning) and "qa" (### Context / ### Question / ### Answer).

Everything is generated from seeds with the standard library. Needle words never
appear in the filler, so a correct answer has to come from the needle.
Lengths are counted in words; a trained tokenizer will give somewhat more tokens.
"""

from __future__ import annotations

import random
import re
from collections import defaultdict

from .data import load_jsonl, stable_hash
from .metrics import _rate
from .stats import paired_bootstrap_diff

COLORS = ["red", "blue", "green", "black", "white", "yellow", "purple", "orange"]
OBJECTS = ["box", "lamp", "door", "chest", "drawer", "bag", "safe", "locker"]
NAMES = ["Mira", "Tomas", "Lena", "Omar", "Iris", "Jonas", "Nadia", "Felix", "Rosa", "Hugo",
         "Anika", "Pavel", "Sofia", "Idris", "Greta", "Marco", "Yuki", "Elena", "Bruno", "Clara"]
FRUITS = ["plum", "pear", "lemon", "mango", "peach", "grape", "melon", "cherry", "banana",
          "apple", "fig", "lime", "papaya", "guava", "apricot", "quince"]
CITIES = ["Paris", "Rome", "Lima", "Oslo", "Cairo", "Delhi", "Tokyo", "Quito", "Accra",
          "Hanoi", "Dublin", "Vienna", "Seoul", "Kyiv", "Lagos", "Prague"]

_SUBJ = ["the farmer", "the teacher", "a neighbour", "the baker", "the old sailor",
         "a young painter", "the librarian", "my cousin", "the postman", "a traveller"]
_VERB = ["walked along", "looked at", "talked about", "waited near", "worked beside",
         "sat quietly by", "wandered past", "stopped at"]
_PLACE = ["the river", "the market", "the hill", "the bridge", "the school", "the orchard",
          "the harbour", "the station", "the old mill", "the village square"]
_WHEN = ["in the morning", "after lunch", "during the storm", "before sunset",
         "on a quiet day", "late in the evening", "at the start of spring"]

# The filler must never contain a word a needle depends on.
NEEDLE_WORDS = {w.lower() for w in COLORS + OBJECTS + NAMES + FRUITS + CITIES}
NEEDLE_WORDS |= {"code", "key", "favorite", "fruit", "lives", "belongs", "owns", "person"}


def _filler_sentence(rng: random.Random) -> str:
    s = f"{rng.choice(_SUBJ)} {rng.choice(_VERB)} {rng.choice(_PLACE)} {rng.choice(_WHEN)}."
    return s[0].upper() + s[1:]


def _clean_filler(lines: list[str]) -> list[str]:
    out = []
    for l in lines:
        l = " ".join(l.split())
        if 4 <= len(l.split()) <= 30 and not (set(re.findall(r"[a-z']+", l.lower())) & NEEDLE_WORDS):
            out.append(l)
    return out


# --------------------------------------------------------------------------- facts


class _Facts:
    """Draws facts with unique keys inside one item."""

    def __init__(self, rng: random.Random):
        self.rng, self.used = rng, set()

    def _unique(self, pool_fn):
        for _ in range(100):
            v = pool_fn()
            if v not in self.used:
                self.used.add(v)
                return v
        raise RuntimeError("could not draw a unique key")

    def code(self):
        color, obj = self._unique(lambda: (self.rng.choice(COLORS), self.rng.choice(OBJECTS)))
        num = str(self.rng.randint(1000, 9999))
        return {"text": f"The code for the {color} {obj} is {num}.",
                "stem": f"The code for the {color} {obj} is",
                "question": f"What is the code for the {color} {obj}?", "value": num}

    def fruit(self):
        name = self._unique(lambda: self.rng.choice(NAMES))
        f = self.rng.choice(FRUITS)
        return {"text": f"{name}'s favorite fruit is {f}.", "stem": f"{name}'s favorite fruit is",
                "question": f"What is {name}'s favorite fruit?", "value": f}

    def city(self):
        name = self._unique(lambda: self.rng.choice(NAMES))
        c = self.rng.choice(CITIES)
        return {"text": f"{name} lives in {c}.", "stem": f"{name} lives in",
                "question": f"Where does {name} live?", "value": c.lower()}

    def any(self):
        return self.rng.choice([self.code, self.fruit, self.city])()


# --------------------------------------------------------------------------- assembly


def _assemble(rng, length, needles, filler=None):
    """needles: list of dicts with text, depth (0-100). Returns (text, placed, n_words)
    where placed carries each needle's measured depth."""
    sents, words = [], 0
    pool = filler
    while words < length:
        s = rng.choice(pool) if pool else _filler_sentence(rng)
        sents.append(s)
        words += len(s.split())
    n = len(sents)
    order = sorted(range(len(needles)), key=lambda i: (needles[i]["depth"], i))
    segs = [(s, None) for s in sents]
    # insert from the back so earlier positions stay valid
    for i in reversed(order):
        pos = max(0, min(n, round(needles[i]["depth"] / 100 * n)))
        segs.insert(pos, (needles[i]["text"], i))
    total = sum(len(t.split()) for t, _ in segs)
    seen, placed = 0, [None] * len(needles)
    for t, idx in segs:
        if idx is not None:
            placed[idx] = {**needles[idx], "actual_depth": round(100 * seen / total, 1)}
        seen += len(t.split())
    return " ".join(t for t, _ in segs), placed, total


def _prompt(fmt, haystack, stem, question):
    if fmt == "qa":
        return f"### Context:\n{haystack}\n### Question:\n{question}\n### Answer:\n"
    return f"{haystack}\n\n{stem}"


def _item(kind, i, length, depth, depth2, rng, fmt, target, needles, filler, set_id=None, **extra):
    text, placed, total = _assemble(rng, length, needles, filler)
    slim = [{"role": n["role"], "depth": n["depth"], "actual_depth": n["actual_depth"],
             "text": n["text"], "value": n["value"]} for n in placed]
    it = {"id": f"{kind}-L{length}-d{depth}" + (f"-{depth2}" if depth2 is not None else "") + f"-{i}",
          "kind": kind, "length": length, "n_words": total, "depth": depth,
          "depth2": depth2, "format": fmt, "needles": slim, "question": target["question"],
          "stem": target["stem"], "answer": target["value"],
          "prompt": _prompt(fmt, text, target["stem"], target["question"])}
    if set_id:
        it["set_id"] = set_id
    it.update(extra)
    return it


def generate(
    lengths=(100, 200, 300), depths=tuple(range(0, 101, 10)), n=5,
    kinds=("single", "multi", "chain", "control"), multi_depths=((10, 50, 90),),
    chain_depths=(0, 25, 50, 75, 100), fmt="completion", seed=0, filler_lines=None,
):
    if fmt not in ("completion", "qa"):
        raise ValueError("format must be 'completion' or 'qa'")
    for k in kinds:
        if k not in ("single", "multi", "chain", "control"):
            raise ValueError(f"unknown kind {k!r}")
    filler = _clean_filler(filler_lines) if filler_lines else None
    if filler_lines is not None and not filler:
        raise ValueError("no usable filler sentences (4-30 words, none using needle words)")
    items = []

    def rng_for(*key):
        return random.Random(stable_hash("|".join(map(str, key)), seed))

    for L in lengths:
        if "single" in kinds:
            for d in depths:
                for i in range(n):
                    rng = rng_for("single", L, d, i)
                    f = _Facts(rng).any() | {"role": "target", "depth": d}
                    items.append(_item("single", i, L, d, None, rng, fmt, f, [f], filler))
        if "multi" in kinds:
            for tup in multi_depths:
                for i in range(n):
                    rng = rng_for("multi", L, tup, i)
                    facts = _Facts(rng)
                    needles = [facts.any() | {"role": f"needle{j + 1}", "depth": dd} for j, dd in enumerate(tup)]
                    sid = f"multi-L{L}-{'_'.join(map(str, tup))}-{i}"
                    for j, dd in enumerate(tup):
                        # same haystack for every question of the set: rebuild with the same rng seed
                        r2 = rng_for("multi-text", L, tup, i)
                        items.append(_item("multi", f"{i}-n{j + 1}", L, dd, None, r2, fmt, needles[j],
                                           needles, filler, set_id=sid, tuple=list(tup)))
        if "chain" in kinds:
            for a in chain_depths:
                for b in chain_depths:
                    for i in range(n):
                        rng = rng_for("chain", L, a, b, i)
                        facts = _Facts(rng)
                        color, obj = rng.choice(COLORS), rng.choice(OBJECTS)
                        owner = facts._unique(lambda: rng.choice(NAMES))
                        other = facts._unique(lambda: rng.choice(NAMES))
                        fruit, decoy_fruit = rng.sample(FRUITS, 2)
                        free = [x for x in chain_depths if x not in (a, b)] or [50]
                        needles = [
                            {"role": "key", "depth": a, "value": owner.lower(),
                             "text": f"The key to the {color} {obj} belongs to {owner}."},
                            {"role": "target", "depth": b, "value": fruit,
                             "text": f"{owner}'s favorite fruit is {fruit}."},
                            {"role": "decoy", "depth": rng.choice(free), "value": decoy_fruit,
                             "text": f"{other}'s favorite fruit is {decoy_fruit}."},
                        ]
                        tgt = {"question": f"What is the favorite fruit of the person who owns the key to the {color} {obj}?",
                               "stem": f"The favorite fruit of the person who owns the key to the {color} {obj} is",
                               "value": fruit}
                        items.append(_item("chain", i, L, a, b, rng, fmt, tgt, needles, filler))
        if "control" in kinds:
            for i in range(n):
                rng = rng_for("control", L, i)
                f = _Facts(rng).any()
                items.append(_item("control", i, L, None, None, rng, fmt, f, [], filler))
    return items


# --------------------------------------------------------------------------- scoring


def extract_answer(text: str) -> str:
    """First word of the model output, lower-cased (letters, digits, inner apostrophe)."""
    m = re.search(r"[A-Za-z0-9]+(?:'[A-Za-z]+)?", text or "")
    return m.group(0).lower() if m else ""


def baseline_preds(items, kind):
    out = []
    for it in items:
        ns = sorted(it["needles"], key=lambda n: n["depth"])
        if kind == "oracle":
            # knows the answer wherever the text contains it; nothing to find in a control item
            o = it["answer"] if it["kind"] != "control" else ""
        elif kind == "empty":
            o = ""
        elif kind == "last-needle":
            o = ns[-1]["value"] if ns else ""
        elif kind == "first-needle":
            o = ns[0]["value"] if ns else ""
        else:
            raise ValueError(f"unknown baseline {kind!r}")
        out.append({"id": it["id"], "output": o})
    return out


def _grid(rows, key_fn):
    cells: dict[str, list[int]] = defaultdict(list)
    for r in rows:
        cells[key_fn(r)].append(r["correct"])
    return {k: _rate(sum(v), len(v)) for k, v in cells.items()}


def score_memory(items, preds, allow_missing=False, threshold=0.9):
    rows, missing = [], []
    for it in items:
        p = preds.get(it["id"])
        if p is None:
            missing.append(it["id"])
            continue
        out = extract_answer(p.get("output", ""))
        rows.append({
            "id": it["id"], "fp": f"{stable_hash(it['prompt'], 0):016x}", "kind": it["kind"],
            "length": it["length"], "depth": it["depth"],
            "depth2": it.get("depth2"), "set_id": it.get("set_id"),
            "correct": int(out == it["answer"].lower()), "pred": p.get("output", "")[:80],
            "answer": it["answer"], "question": it["question"],
            "needles": [{"role": n["role"], "depth": n["depth"], "text": n["text"]} for n in it["needles"]],
        })
    if missing and not allow_missing:
        raise ValueError(f"{len(missing)} items have no prediction, e.g. {missing[:5]}")
    real = [r for r in rows if r["kind"] != "control"]
    s: dict = {"n": len(rows), "n_missing": len(missing)}
    s["overall"] = _rate(sum(r["correct"] for r in real), len(real))
    s["by_kind"] = {k: _rate(sum(r["correct"] for r in real if r["kind"] == k),
                             sum(1 for r in real if r["kind"] == k))
                    for k in sorted({r["kind"] for r in real})}
    lengths = sorted({r["length"] for r in real})
    s["lengths"] = lengths
    for kind in ("single", "multi"):
        sub = [r for r in real if r["kind"] == kind]
        if sub:
            s[f"grid_{kind}"] = {"depths": sorted({r["depth"] for r in sub}), "lengths": sorted({r["length"] for r in sub}),
                                 "cells": _grid(sub, lambda r: f"{r['length']}|{r['depth']}")}
    ch = [r for r in real if r["kind"] == "chain"]
    if ch:
        s["grid_chain"] = {"depths_a": sorted({r["depth"] for r in ch}), "depths_b": sorted({r["depth2"] for r in ch}),
                           "lengths": sorted({r["length"] for r in ch}),
                           "cells": _grid(ch, lambda r: f"{r['length']}|{r['depth']}|{r['depth2']}")}
    pos = [r for r in real if r["kind"] in ("single", "multi")]
    s["by_depth"] = {str(d): v for d, v in sorted(_grid(pos, lambda r: r["depth"]).items())}
    s["by_length"] = {str(L): v for L, v in sorted(_grid(real, lambda r: r["length"]).items())}
    edges = [r["correct"] for r in pos if r["depth"] <= 10 or r["depth"] >= 90]
    mid = [r["correct"] for r in pos if 30 <= r["depth"] <= 70]
    s["middle_gap"] = ({"edges": _rate(sum(edges), len(edges)), "middle": _rate(sum(mid), len(mid)),
                        "gap": sum(edges) / len(edges) - sum(mid) / len(mid)} if edges and mid else None)
    single = [r for r in real if r["kind"] == "single"]
    eff = None
    for L in lengths:
        sub = [r["correct"] for r in single if r["length"] == L]
        if not sub or sum(sub) / len(sub) < threshold:
            break
        eff = L
    s["effective_length"] = {"threshold": threshold, "value": eff, "basis": "single needles, all depths"} if single else None
    sets: dict[str, list[int]] = defaultdict(list)
    for r in real:
        if r["kind"] == "multi":
            sets[r["set_id"]].append(r["correct"])
    s["all_found"] = _rate(sum(all(v) for v in sets.values()), len(sets)) if sets else None
    ctrl = [r["correct"] for r in rows if r["kind"] == "control"]
    s["control_guess_rate"] = _rate(sum(ctrl), len(ctrl)) if ctrl else None
    s["rows"] = rows
    return s


def compare_memory(a: dict, b: dict, n_boot=2000, seed=0):
    ra = {r["id"]: r["correct"] for r in a["rows"] if r["kind"] != "control"}
    rb = {r["id"]: r["correct"] for r in b["rows"] if r["kind"] != "control"}
    fa = {r["id"]: r["fp"] for r in a["rows"]}
    fb = {r["id"]: r["fp"] for r in b["rows"]}
    if set(ra) != set(rb) or any(fa[i] != fb[i] for i in ra):
        raise ValueError("runs cover different items; score both on the same item file")
    ids = sorted(ra)
    d = paired_bootstrap_diff([ra[i] for i in ids], [rb[i] for i in ids], n_boot, seed)
    verdict = "A_better" if d[1] > 0 else "A_worse" if d[2] < 0 else "inconclusive"
    return {"verdict": verdict, "diff": d[0], "ci": [d[1], d[2]], "n": len(ids)}


def load_items(path):
    return load_jsonl(path)
