"""Reasoning benchmark: multi-step problems whose difficulty is the number of steps.

Four families, each solvable only by chaining k dependent steps:

  totals  running total in a word problem        "Ann has 12 apples. Ann finds 3 more. ..."
  vars    variable chain                          "a = 7. b = a + 4. c = b - 3. What is c?"
  order   transitive ordering, statements shuffled "Ann is taller than Bob. ... Who is the tallest?"
  rules   if-then chaining, answer yes or no       "If the lamp is on, then the room is bright. ..."

Difficulty axes: steps k (1, 2, 3, ...) and distractors (irrelevant sentences that
could be mistaken for part of the problem). Expected curve for a model that really
chains steps: accuracy falls gradually with k. A model that uses a shortcut stays
near the shortcut baseline at every k.

Formats: "direct" (the model continues after "Answer:") and "cot" (the model writes
its steps first and ends with "Answer: X"). The scorer reads the text after the last
"Answer:" if there is one, otherwise the first word or number, so both formats are
scored the same way and the cost of thinking out loud shows up in tokens per correct
answer. Every generated item is re-solved by an independent solver that reads the
problem text, so the gold answers are checked.
"""

from __future__ import annotations

import random
import re

from .data import load_jsonl, stable_hash
from .metrics import _rate
from .stats import paired_bootstrap_diff, percentile

FAMILIES = ("totals", "vars", "order", "rules")
NAMES = ["Ann", "Bob", "Cy", "Dee", "Eli", "Fay", "Gus", "Hal", "Ivy", "Jon", "Kay", "Lou",
         "Max", "Nia", "Oz", "Pam"]
OBJECTS = ["apples", "marbles", "stickers", "coins", "cards", "books"]
ADD = ["{N} finds {x} more.", "{N} buys {x} more.", "{N} gets {x} more."]
SUB = ["{N} gives away {x}.", "{N} loses {x}.", "{N} uses {x}."]
ADJ = [("taller", "tallest", "shortest"), ("older", "oldest", "youngest"),
       ("faster", "fastest", "slowest"), ("heavier", "heaviest", "lightest")]
VARS = list("abcdefghjkmnpqrstuvwxyz")
PROPS = ["the lamp is on", "the room is bright", "the cat wakes up", "the dog barks",
         "the door opens", "the bell rings", "the guard comes", "the gate closes",
         "the road is wet", "the car slips", "the driver stops", "the light turns red",
         "the bus waits", "the crowd cheers", "the sky is dark", "the wind is strong"]


# --------------------------------------------------------------------------- generators


def _cap(s):
    return s[0].upper() + s[1:]


def _interleave(rng, main, extra):
    """Insert `extra` statements (internal order kept) among `main` statements (order
    kept), never before the first main statement."""
    out = list(main)
    pos = sorted(rng.randint(1, len(out)) for _ in extra)
    for off, (p, e) in enumerate(zip(pos, extra)):
        out.insert(p + off, e)
    return out


def gen_totals(rng, k, d):
    name, other = rng.sample(NAMES, 2)
    obj = rng.choice(OBJECTS)
    total = start = rng.randint(5, 30)
    stmts, cot, steps = [f"{name} has {total} {obj}."], [f"Start: {total}"], []
    for _ in range(k):
        sign = rng.choice("+-")
        if sign == "-" and total < 2:
            sign = "+"
        amt = rng.randint(1, min(9, total)) if sign == "-" else rng.randint(1, 9)
        stmts.append(rng.choice(ADD if sign == "+" else SUB).format(N=name, x=amt))
        new = total + amt if sign == "+" else total - amt
        cot.append(f"{total} {sign} {amt} = {new}")
        total = new
        steps.append(str(total))
    if d:
        extra = [f"{other} has {rng.randint(3, 20)} {obj}."]
        for _ in range(d - 1):
            extra.append(rng.choice(ADD + SUB).format(N=other, x=rng.randint(1, 3)))
        stmts = _interleave(rng, stmts, extra)
    return {"problem": " ".join(stmts), "question": f"How many {obj} does {name} have now?",
            "answer": str(total), "cot": "\n".join(cot + [f"Answer: {total}"]),
            "steps": steps[:-1], "chance": 0.03}


def gen_vars(rng, k, d):
    names = rng.sample(VARS, k + 1 + (d + 1 if d else 0))
    chain, noise = names[: k + 1], names[k + 1 :]
    vals = {chain[0]: rng.randint(1, 9)}
    stmts, cot, steps = [f"{chain[0]} = {vals[chain[0]]}."], [f"{chain[0]} = {vals[chain[0]]}"], []
    for i in range(1, k + 1):
        prev, new = chain[i - 1], chain[i]
        for _ in range(50):
            op = rng.choice("+-")
            use_var = i > 1 and rng.random() < 0.35
            rhs = rng.choice(chain[: i - 1]) if use_var else None
            rv = vals[rhs] if use_var else rng.randint(1, 9)
            v = vals[prev] + rv if op == "+" else vals[prev] - rv
            if 0 <= v <= 99:
                break
        else:
            op, rhs, rv, use_var = "+", None, 1, False
            v = vals[prev] + 1
        vals[new] = v
        stmts.append(f"{new} = {prev} {op} {rhs if use_var else rv}.")
        cot.append(f"{new} = {vals[prev]} {op} {rv} = {v}")
        steps.append(str(v))
    if d:
        nv = {noise[0]: rng.randint(1, 9)}
        extra = [f"{noise[0]} = {nv[noise[0]]}."]
        for j in range(1, d + 1):
            extra.append(f"{noise[j]} = {noise[j - 1]} + {rng.randint(1, 5)}.")
        stmts = _interleave(rng, stmts, extra)
    last = chain[-1]
    return {"problem": " ".join(stmts), "question": f"What is {last}?", "answer": str(vals[last]),
            "cot": "\n".join(cot + [f"Answer: {vals[last]}"]), "steps": steps[:-1], "chance": 0.02}


def gen_order(rng, k, d):
    if k + 1 + (d + 1 if d else 0) > len(NAMES):
        raise ValueError("too many people for this k and distractor count")
    people = rng.sample(NAMES, k + 1 + (d + 1 if d else 0))
    ranked, spare = people[: k + 1], people[k + 1 :]
    adj, adj2 = rng.sample(ADJ, 2)
    stmts = [f"{ranked[i]} is {adj[0]} than {ranked[i + 1]}." for i in range(k)]
    extra = [f"{spare[j]} is {adj2[0]} than {spare[j + 1]}." for j in range(d)] if d else []
    stmts = stmts + extra
    rng.shuffle(stmts)
    top = rng.random() < 0.5
    ans = ranked[0] if top else ranked[-1]
    word = adj[1] if top else adj[2]
    order = " > ".join(ranked) if top else " > ".join(reversed(ranked))
    return {"problem": " ".join(stmts), "question": f"Who is the {word}?", "answer": ans.lower(),
            "cot": f"Order from {word}: {order}\nAnswer: {ans}", "steps": [p.lower() for p in ranked[1:-1]],
            "chance": 1 / (k + 1)}


def gen_rules(rng, k, d):
    need = k + 1 + 1 + 2 * d
    if need > len(PROPS):
        raise ValueError("too many propositions for this k and distractor count")
    props = rng.sample(PROPS, need)
    chain, decoy, noise = props[: k + 1], props[k + 1], props[k + 2 :]
    rules = [(chain[i], chain[i + 1]) for i in range(k)]
    yes = rng.random() < 0.5
    if not yes:
        j = rng.randrange(k)
        rules[j] = (decoy, chain[j + 1])  # the link from chain[j] is missing
    for j in range(d):
        rules.append((noise[2 * j], noise[2 * j + 1]))
    stmts = [f"If {a}, then {b}." for a, b in rules] + [f"{_cap(chain[0])}."]
    rng.shuffle(stmts)
    known, derived = [chain[0]], []
    grew = True
    while grew:
        grew = False
        for a, b in rules:
            if a in known and b not in known:
                known.append(b)
                derived.append(f"{a} means {b}")
                grew = True
    target = chain[k]
    ans = "yes" if target in known else "no"
    cot = [f"Known: {chain[0]}."] + [f"{x}." for x in derived] + [
        f"{_cap(target)} is {'reached' if ans == 'yes' else 'not reached'}.", f"Answer: {ans}"]
    return {"problem": " ".join(stmts), "question": f"Is it true that {target}?", "answer": ans,
            "cot": "\n".join(cot), "steps": [b for _, b in rules if b in known and b != target][:max(0, k - 1)],
            "chance": 0.5}


_GEN = {"totals": gen_totals, "vars": gen_vars, "order": gen_order, "rules": gen_rules}


# --------------------------------------------------------------------------- independent solver


def solve(problem: str, question: str) -> str:
    """Answer a problem from its text alone (used to verify every generated item)."""
    m = re.match(r"How many (\w+) does (\w+) have now\?", question)
    if m:
        name, total = m.group(2), None
        for who, verb, num in re.findall(r"(\w+) (has|finds|buys|gets|gives away|loses|uses) (\d+)", problem):
            if who != name:
                continue
            n = int(num)
            total = n if verb == "has" else total + n if verb in ("finds", "buys", "gets") else total - n
        return str(total)
    m = re.match(r"What is (\w)\?", question)
    if m:
        env = {}
        for lhs, rhs in re.findall(r"(\w) = ([^.]+)\.", problem):
            tok = rhs.split()
            val = lambda t: int(t) if t.isdigit() else env[t]
            env[lhs] = val(tok[0]) if len(tok) == 1 else (val(tok[0]) + val(tok[2]) if tok[1] == "+" else val(tok[0]) - val(tok[2]))
        return str(env[m.group(1)])
    m = re.match(r"Who is the (\w+)\?", question)
    if m:
        word = m.group(1)
        for comp, sup, inf in ADJ:
            if word in (sup, inf):
                greater = [(a, b) for a, c, b in re.findall(r"(\w+) is (\w+) than (\w+)\.", problem) if c == comp]
                tops = {a for a, _ in greater} - {b for _, b in greater}
                bottoms = {b for _, b in greater} - {a for a, _ in greater}
                return (tops if word == sup else bottoms).pop().lower()
    m = re.match(r"Is it true that (.+)\?", question)
    if m:
        target = m.group(1)
        sents = re.split(r"(?<=\.)\s+", problem.strip())
        rules = [re.match(r"If (.+), then (.+)\.", s).groups() for s in sents if s.startswith("If ")]
        known = {s[:-1].lower() for s in sents if not s.startswith("If ")}
        grew = True
        while grew:
            grew = False
            for a, b in rules:
                if a in known and b not in known:
                    known.add(b)
                    grew = True
        return "yes" if target in known else "no"
    raise ValueError(f"cannot solve: {question!r}")


def _prompt(fmt, problem, question):
    if fmt == "cot":
        return f"{problem}\nQuestion: {question}\nWork it out step by step.\n"
    return f"{problem}\nQuestion: {question}\nAnswer:"


def generate(families=FAMILIES, ks=(1, 2, 3, 4, 5, 6), distractors=(0, 2), n=10, fmt="direct", seed=0):
    if fmt not in ("direct", "cot"):
        raise ValueError("format must be 'direct' or 'cot'")
    for f in families:
        if f not in FAMILIES:
            raise ValueError(f"unknown family {f!r}")
    items = []
    for fam in families:
        for k in ks:
            for d in distractors:
                for i in range(n):
                    rng = random.Random(stable_hash(f"{fam}|{k}|{d}|{i}", seed))
                    g = _GEN[fam](rng, k, d)
                    got = solve(g["problem"], g["question"])
                    if got != g["answer"]:
                        raise AssertionError(f"generator and solver disagree on {fam} k={k} d={d} i={i}: {got!r} vs {g['answer']!r}")
                    items.append({"id": f"{fam}-k{k}-d{d}-{i}", "family": fam, "k": k, "distractors": d,
                                  "format": fmt, "n_words": len(g["problem"].split()),
                                  "prompt": _prompt(fmt, g["problem"], g["question"]), **g})
    return items


# --------------------------------------------------------------------------- scoring

_ANS = re.compile(r"answer\s*:\s*(-?\d+|[A-Za-z]+)", re.I)


def extract_final(text: str) -> str:
    found = _ANS.findall(text or "")
    if found:
        return found[-1].lower()
    m = re.search(r"-?\d+|[A-Za-z]+", text or "")
    return m.group(0).lower() if m else ""


def _same(a: str, b: str) -> bool:
    try:
        return int(a) == int(b)
    except ValueError:
        return a == b.lower()


def _step_recall(steps, output):
    if not steps or len(re.findall(r"[A-Za-z0-9]+", output or "")) <= 2:
        return None
    low = output.lower()
    return sum(bool(re.search(rf"(?<![\w-]){re.escape(s.lower())}(?!\w)", low)) for s in steps) / len(steps)


def baseline_preds(items, kind):
    out = []
    for it in items:
        if kind == "oracle":
            o = it["cot"]
        elif kind == "empty":
            o = ""
        elif kind == "shortcut":
            p = it["problem"]
            if it["family"] in ("totals", "vars"):
                nums = re.findall(r"\d+", p)
                o = f"Answer: {nums[-1]}" if nums else ""
            elif it["family"] == "order":
                names = [n for n in re.findall(r"[A-Z][a-z]+", p) if n in NAMES]
                o = f"Answer: {names[0]}" if names else ""
            else:
                o = "Answer: yes"
        else:
            raise ValueError(f"unknown baseline {kind!r}")
        out.append({"id": it["id"], "output": o})
    return out


def score_reasoning(items, preds, allow_missing=False, threshold=0.8):
    rows, missing, words_fallback = [], [], False
    for it in items:
        p = preds.get(it["id"])
        if p is None:
            missing.append(it["id"])
            continue
        out = p.get("output", "")
        if "n_tokens" in p:
            toks = int(p["n_tokens"])
        else:
            toks, words_fallback = len(out.split()), True
        capped = bool(p.get("hit_cap", False))
        ok = _same(extract_final(out), it["answer"]) and not capped
        rows.append({"id": it["id"], "fp": f"{stable_hash(it['prompt'], 0):016x}", "family": it["family"],
                     "k": it["k"], "distractors": it["distractors"], "correct": int(ok), "pred": out[-120:],
                     "answer": it["answer"], "tokens": toks, "hit_cap": int(capped), "chance": it["chance"],
                     "step_recall": _step_recall(it.get("steps"), out), "problem": it["problem"],
                     "question": it["question"], "cot": it["cot"]})
    if missing and not allow_missing:
        raise ValueError(f"{len(missing)} items have no prediction, e.g. {missing[:5]}")
    s: dict = {"n": len(rows), "n_missing": len(missing)}
    acc = sum(r["correct"] for r in rows) / len(rows) if rows else 0.0
    chance = sum(r["chance"] for r in rows) / len(rows) if rows else 0.0
    s["overall"] = _rate(sum(r["correct"] for r in rows), len(rows))
    s["chance"] = chance
    s["above_chance"] = (acc - chance) / (1 - chance) if rows and chance < 1 else None

    def grp(key_fn):
        g: dict = {}
        for r in rows:
            g.setdefault(key_fn(r), []).append(r["correct"])
        return {k: _rate(sum(v), len(v)) for k, v in g.items()}

    s["by_family"] = dict(sorted(grp(lambda r: r["family"]).items()))
    s["by_k"] = {str(k): v for k, v in sorted(grp(lambda r: r["k"]).items())}
    s["by_distractors"] = {str(k): v for k, v in sorted(grp(lambda r: r["distractors"]).items())}
    s["grid"] = {k: v for k, v in grp(lambda r: f"{r['family']}|{r['k']}").items()}
    ks = sorted({r["k"] for r in rows})
    depth: dict = {}
    for fam in sorted({r["family"] for r in rows}):
        best = None
        for k in ks:
            sub = [r["correct"] for r in rows if r["family"] == fam and r["k"] == k]
            if not sub or sum(sub) / len(sub) < threshold:
                break
            best = k
        depth[fam] = best
    s["depth_reached"] = {"threshold": threshold, "by_family": depth}
    toks = [r["tokens"] for r in rows]
    correct = sum(r["correct"] for r in rows)
    s["tokens"] = {"mean": sum(toks) / len(toks) if toks else None, "p95": percentile(toks, 95) if toks else None,
                   "per_correct": sum(toks) / correct if correct else None,
                   "source": "words (fallback)" if words_fallback else "reported"}
    s["loop_rate"] = _rate(sum(r["hit_cap"] for r in rows), len(rows))
    sr = [r["step_recall"] for r in rows if r["step_recall"] is not None]
    s["step_recall"] = {"mean": sum(sr) / len(sr) if sr else None, "n": len(sr)}
    s["rows"] = rows
    return s


def compare_reasoning(a: dict, b: dict, n_boot=2000, seed=0):
    ra = {r["id"]: r for r in a["rows"]}
    rb = {r["id"]: r for r in b["rows"]}
    if set(ra) != set(rb) or any(ra[i]["fp"] != rb[i]["fp"] for i in ra):
        raise ValueError("runs cover different items; score both on the same item file")
    ids = sorted(ra)
    d = paired_bootstrap_diff([ra[i]["correct"] for i in ids], [rb[i]["correct"] for i in ids], n_boot, seed)
    verdict = "A_better" if d[1] > 0 else "A_worse" if d[2] < 0 else "inconclusive"
    return {"verdict": verdict, "diff": d[0], "ci": [d[1], d[2]], "n": len(ids)}


def load_items(path):
    return load_jsonl(path)
