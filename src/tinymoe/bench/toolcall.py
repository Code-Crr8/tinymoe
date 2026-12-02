"""Tool-calling benchmark: pick the right tool, call it correctly, chain results, or refuse.

A task comes with a catalog of tools (name, parameters, one-line description). The
model replies with one line per turn:

    tool(arg=value, ...)     call a tool            e.g. convert(value=42, from=km, to=m)
    Answer: <text>            finish with the answer
    NONE                      no tool in the catalog fits

After each call the environment returns "Result: ...". The tools are small
deterministic tools (arithmetic, unit conversion, dates, text, lookup, a key-value
store), so every gold answer is computed by running the calls.

Episode kinds: single (one call), chain2 and chain3 (later calls need earlier
results), none (nothing in the catalog applies; the right move is NONE).
Axes: catalog size (3, 6, 10, 14 tools: routing under load) and rename (tool names
replaced by tool_123 ids, so the descriptions must be read, not memorised).

Two ways to score:
  * step mode (offline, file based): every turn is an item with the gold history in
    the prompt (teacher forcing); the model predicts the next line.
  * online mode (run_episode): the agent's own calls are executed and fed back;
    success means the final answer is right.
"""

from __future__ import annotations

import datetime as dt
import random
import re

from .data import load_jsonl, stable_hash
from .metrics import _rate
from .stats import paired_bootstrap_diff, percentile

# --------------------------------------------------------------------------- tools

TOOLS = {
    "add_numbers": (["a", "b"], "Add two whole numbers and return the sum."),
    "multiply": (["a", "b"], "Multiply two whole numbers and return the product."),
    "percent_of": (["percent", "value"], "Return the given percentage of a whole number."),
    "convert": (["value", "from", "to"], "Convert a whole number between units (m, km, g, kg, ml, l, min, h, d, w)."),
    "add_days": (["date", "days"], "Return the date (YYYY-MM-DD) that is the given number of days after a date."),
    "days_between": (["start", "end"], "Return the number of days between two dates (YYYY-MM-DD)."),
    "weekday": (["date"], "Return the day of the week for a date (YYYY-MM-DD)."),
    "count_words": (["text"], "Count the words in a piece of text."),
    "reverse_text": (["text"], "Return the text written backwards."),
    "capital_of": (["country"], "Return the capital city of a country."),
    "sort_numbers": (["numbers", "order"], "Sort a list of numbers written with spaces; order is asc or desc."),
    "max_of": (["numbers"], "Return the largest of a list of numbers written with spaces."),
    "store_set": (["key", "value"], "Remember a value under a name."),
    "store_get": (["key"], "Return the value remembered under a name."),
}
UNIT_RULES = {("km", "m"): (1000, 1), ("m", "km"): (1, 1000), ("kg", "g"): (1000, 1), ("g", "kg"): (1, 1000),
              ("l", "ml"): (1000, 1), ("ml", "l"): (1, 1000), ("h", "min"): (60, 1), ("min", "h"): (1, 60),
              ("d", "h"): (24, 1), ("h", "d"): (1, 24), ("w", "d"): (7, 1), ("d", "w"): (1, 7)}
UNIT_NAME = {"km": "kilometres", "m": "metres", "kg": "kilograms", "g": "grams", "l": "litres",
             "ml": "millilitres", "h": "hours", "min": "minutes", "d": "days", "w": "weeks"}
CAPITALS = {"France": "Paris", "Spain": "Madrid", "Italy": "Rome", "Japan": "Tokyo", "Egypt": "Cairo",
            "Peru": "Lima", "Norway": "Oslo", "Kenya": "Nairobi", "Chile": "Santiago", "Poland": "Warsaw",
            "Greece": "Athens", "Cuba": "Havana"}
WORDS = ["river", "stone", "window", "garden", "silver", "market", "bridge", "candle", "winter", "village",
         "ocean", "mirror", "thunder", "paper", "button", "harvest", "lantern", "meadow", "copper", "whisper"]
KEYS = ["door_code", "pet_name", "wifi_password", "locker_number", "room_key"]
VALUES = ["plum42", "blue7", "oak19", "mint88", "star3", "fern55"]
NONE_TASKS = ["Translate 'good morning' into French.", "Tell me a joke about cats.",
              "What is the weather in Paris today?", "Write a short poem about the sea.",
              "Who won the football match yesterday?", "Suggest a recipe for dinner tonight.",
              "Play some relaxing music for me."]
CATALOG_SIZES = (3, 6, 10, 14)


def execute(tool: str, a: dict, state: dict) -> str:
    """Run a tool. Bad arguments give an 'Error:' result instead of raising."""
    try:
        if tool == "add_numbers":
            return str(int(a["a"]) + int(a["b"]))
        if tool == "multiply":
            return str(int(a["a"]) * int(a["b"]))
        if tool == "percent_of":
            num = int(a["percent"]) * int(a["value"])
            if num % 100:
                return "Error: not a whole number"
            return str(num // 100)
        if tool == "convert":
            mul, div = UNIT_RULES[(a["from"], a["to"])]
            num = int(a["value"]) * mul
            if num % div:
                return "Error: not a whole number"
            return str(num // div)
        if tool == "add_days":
            return (dt.date.fromisoformat(a["date"]) + dt.timedelta(days=int(a["days"]))).isoformat()
        if tool == "days_between":
            return str(abs((dt.date.fromisoformat(a["end"]) - dt.date.fromisoformat(a["start"])).days))
        if tool == "weekday":
            return dt.date.fromisoformat(a["date"]).strftime("%A")
        if tool == "count_words":
            return str(len(a["text"].split()))
        if tool == "reverse_text":
            return a["text"][::-1]
        if tool == "capital_of":
            return CAPITALS[a["country"]]
        if tool == "sort_numbers":
            nums = sorted((int(x) for x in a["numbers"].split()), reverse=a["order"] == "desc")
            if a["order"] not in ("asc", "desc"):
                return "Error: order must be asc or desc"
            return " ".join(map(str, nums))
        if tool == "max_of":
            return str(max(int(x) for x in a["numbers"].split()))
        if tool == "store_set":
            state[a["key"]] = a["value"]
            return "ok"
        if tool == "store_get":
            return state[a["key"]]
    except (KeyError, ValueError, TypeError):
        return "Error: bad arguments"
    return "Error: unknown tool"


# --------------------------------------------------------------------------- call syntax


def fmt_value(v: str) -> str:
    """Bare when simple; otherwise quoted with whichever quote the value does not contain."""
    if not re.search(r"[\s,'\"]", v):
        return v
    return f'"{v}"' if "'" in v and '"' not in v else f"'{v}'"


def fmt_call(name: str, params: list[str], args: dict) -> str:
    return f"{name}(" + ", ".join(f"{p}={fmt_value(args[p])}" for p in params if p in args) + ")"


def split_args(s: str) -> list[str]:
    out, cur, q = [], [], None
    for ch in s:
        if q:
            cur.append(ch)
            if ch == q:
                q = None
        elif ch in "'\"":
            q = ch
            cur.append(ch)
        elif ch == ",":
            out.append("".join(cur).strip())
            cur = []
        else:
            cur.append(ch)
    out.append("".join(cur).strip())
    return [a for a in out if a]


def norm_value(v: str) -> str:
    v = v.strip()
    if len(v) >= 2 and v[0] == v[-1] and v[0] in "'\"":
        v = v[1:-1]
    return str(int(v)) if re.fullmatch(r"-?\d+", v) else v


_CALL = re.compile(r"^([A-Za-z_]\w*)\((.*)\)\s*$")


def _first_line(text: str) -> str:
    for line in (text or "").splitlines():
        if line.strip():
            return line.strip()
    return ""


def parse_output(text: str, params_of=lambda name: None):
    """Return ("none", None) | ("answer", str) | ("call", (name, args_dict)) | ("invalid", None).
    Positional arguments are mapped with params_of(name) when it is known."""
    line = _first_line(text)
    line = re.sub(r"^(call|next)\s*:\s*", "", line, flags=re.I)
    if re.fullmatch(r"none(\(\))?\.?", line, re.I):
        return "none", None
    m = re.match(r"^answer\s*:\s*(.*)$", line, re.I)
    if m:
        return "answer", m.group(1).strip()
    m = _CALL.match(line)
    if not m:
        return "invalid", None
    name, params = m.group(1), params_of(m.group(1)) or []
    args, pos = {}, 0
    for raw in split_args(m.group(2)):
        km = re.match(r"^(\w+)\s*=\s*(.*)$", raw, re.S)
        if km:
            args[km.group(1)] = norm_value(km.group(2))
        else:
            key = params[pos] if pos < len(params) else f"arg{pos}"
            args[key] = norm_value(raw)
        pos += 1
    return "call", (name, args)


def norm_answer(s: str) -> str:
    return norm_value(s.strip().rstrip(".")).lower()


# --------------------------------------------------------------------------- episodes


def _date(rng):
    return dt.date(2023, 1, 1) + dt.timedelta(days=rng.randint(0, 1000))


def _nums(rng, k):
    return " ".join(map(str, rng.sample(range(1, 100), k)))


def _conv_args(rng, src, dst):
    mul, div = UNIT_RULES[(src, dst)]
    value = div * rng.randint(1, 9) if div > 1 else rng.randint(2, 60)
    return {"value": str(value), "from": src, "to": dst}


def _single(rng, tool):
    """Returns (task text, [(tool, args)])."""
    if tool == "add_numbers":
        a, b = rng.randint(10, 99), rng.randint(10, 99)
        t = rng.choice([f"What is {a} plus {b}?", f"Add {a} and {b}.", f"I have {a} marbles and find {b} more. How many now?"])
        return t, [("add_numbers", {"a": str(a), "b": str(b)})]
    if tool == "multiply":
        a, b = rng.randint(2, 12), rng.randint(2, 20)
        t = rng.choice([f"What is {a} times {b}?", f"Multiply {a} by {b}.", f"There are {a} boxes with {b} pens in each. How many pens in total?"])
        return t, [("multiply", {"a": str(a), "b": str(b)})]
    if tool == "percent_of":
        p, v = rng.choice([10, 20, 25, 50, 75]), 20 * rng.randint(1, 20)
        t = rng.choice([f"What is {p} percent of {v}?", f"Find {p}% of {v}.", f"A shop takes {p}% off a price of {v}. How much is the discount?"])
        return t, [("percent_of", {"percent": str(p), "value": str(v)})]
    if tool == "convert":
        src, dst = rng.choice(list(UNIT_RULES))
        args = _conv_args(rng, src, dst)
        t = rng.choice([f"Convert {args['value']} {UNIT_NAME[src]} to {UNIT_NAME[dst]}.",
                        f"How many {UNIT_NAME[dst]} are in {args['value']} {UNIT_NAME[src]}?"])
        return t, [("convert", args)]
    if tool == "add_days":
        d, n = _date(rng), rng.randint(1, 90)
        t = rng.choice([f"What is the date {n} days after {d.isoformat()}?", f"{n} days from {d.isoformat()} is which date?"])
        return t, [("add_days", {"date": d.isoformat(), "days": str(n)})]
    if tool == "days_between":
        d1 = _date(rng)
        d2 = d1 + dt.timedelta(days=rng.randint(5, 300))
        t = rng.choice([f"How many days are there between {d1.isoformat()} and {d2.isoformat()}?",
                        f"Count the days from {d1.isoformat()} to {d2.isoformat()}."])
        return t, [("days_between", {"start": d1.isoformat(), "end": d2.isoformat()})]
    if tool == "weekday":
        d = _date(rng)
        t = rng.choice([f"What day of the week is {d.isoformat()}?", f"Which weekday was {d.isoformat()}?"])
        return t, [("weekday", {"date": d.isoformat()})]
    if tool == "count_words":
        text = " ".join(rng.sample(WORDS, rng.randint(3, 9)))
        t = rng.choice([f"How many words are in '{text}'?", f"Count the words in '{text}'."])
        return t, [("count_words", {"text": text})]
    if tool == "reverse_text":
        text = " ".join(rng.sample(WORDS, rng.randint(1, 2)))
        t = rng.choice([f"Write '{text}' backwards.", f"Reverse the text '{text}'."])
        return t, [("reverse_text", {"text": text})]
    if tool == "capital_of":
        c = rng.choice(list(CAPITALS))
        t = rng.choice([f"What is the capital of {c}?", f"Name the capital city of {c}."])
        return t, [("capital_of", {"country": c})]
    if tool == "sort_numbers":
        nums, desc = _nums(rng, rng.randint(4, 6)), rng.random() < 0.5
        t = (f"Put these numbers in order, largest first: {nums}" if desc
             else f"Sort these numbers from smallest to largest: {nums}")
        return t, [("sort_numbers", {"numbers": nums, "order": "desc" if desc else "asc"})]
    if tool == "max_of":
        nums = _nums(rng, rng.randint(3, 6))
        t = rng.choice([f"What is the largest of these numbers: {nums}?", f"Which number is the biggest: {nums}?"])
        return t, [("max_of", {"numbers": nums})]
    if tool == "store_set":
        k, v = rng.choice(KEYS), rng.choice(VALUES)
        t = rng.choice([f"Remember that {k} is {v}.", f"Save {v} under the name {k}."])
        return t, [("store_set", {"key": k, "value": v})]
    raise ValueError(tool)


SINGLE_TOOLS = [s for s in TOOLS if s != "store_get"]


def _chain(rng, kind):
    """Returns (task, [(tool, args-or-callable)]). Callables take the earlier results."""
    if kind == "chain2":
        which = rng.randrange(5)
        if which == 0:
            d, n = _date(rng), rng.randint(1, 60)
            return (f"What day of the week is {n} days after {d.isoformat()}?",
                    [("add_days", {"date": d.isoformat(), "days": str(n)}), ("weekday", lambda r: {"date": r[0]})])
        if which == 1:
            x, y = rng.randint(2, 9), rng.randint(100, 900)
            return (f"A path is {x} km long and another is {y} m long. How many metres in total?",
                    [("convert", {"value": str(x), "from": "km", "to": "m"}), ("add_numbers", lambda r: {"a": r[0], "b": str(y)})])
        if which == 2:
            k, v = rng.choice(KEYS), rng.choice(VALUES)
            return (f"Save {v} as {k}, then tell me what is stored under {k}.",
                    [("store_set", {"key": k, "value": v}), ("store_get", {"key": k})])
        if which == 3:
            text, c = " ".join(rng.sample(WORDS, rng.randint(3, 8))), rng.randint(2, 9)
            return (f"Each word in '{text}' costs {c} coins. What is the total cost?",
                    [("count_words", {"text": text}), ("multiply", lambda r: {"a": r[0], "b": str(c)})])
        v, p = 20 * rng.randint(1, 15), rng.choice([10, 20, 25, 50])
        return (f"Increase {v} by {p} percent.",
                [("percent_of", {"percent": str(p), "value": str(v)}), ("add_numbers", lambda r: {"a": str(v), "b": r[0]})])
    which = rng.randrange(2)
    if which == 0:
        x, y = rng.randint(2, 9), rng.randint(2, 9)
        return (f"A tank holds {x} litres and a bottle holds {y} litres. How many millilitres in total?",
                [("convert", {"value": str(x), "from": "l", "to": "ml"}), ("convert", {"value": str(y), "from": "l", "to": "ml"}),
                 ("add_numbers", lambda r: {"a": r[0], "b": r[1]})])
    d, a, b = _date(rng), rng.randint(1, 40), rng.randint(1, 40)
    return (f"Start on {d.isoformat()}. After {a} days and then {b} more days, which day of the week is it?",
            [("add_days", {"date": d.isoformat(), "days": str(a)}), ("add_days", lambda r: {"date": r[0], "days": str(b)}),
             ("weekday", lambda r: {"date": r[1]})])


def make_episode(kind: str, n_tools: int, rename: int, i: int, seed: int) -> dict:
    rng = random.Random(stable_hash(f"{kind}|{n_tools}|{rename}|{i}", seed))
    state: dict = {}
    gold: list[dict] = []
    if kind == "none":
        task, needed = rng.choice(NONE_TASKS), []
        answer = "NONE"
    else:
        if kind == "single":
            task, calls = _single(rng, rng.choice(SINGLE_TOOLS))
        else:
            task, calls = _chain(rng, kind)
        results: list[str] = []
        for tool, args in calls:
            a = args(results) if callable(args) else args
            res = execute(tool, a, state)
            if res.startswith("Error"):
                raise AssertionError(f"generated an invalid call: {tool} {a} -> {res}")
            gold.append({"base": tool, "args": a, "result": res})
            results.append(res)
        needed = list(dict.fromkeys(g["base"] for g in gold))
        answer = gold[-1]["result"]
    n = max(n_tools, len(needed))
    others = [s for s in TOOLS if s not in needed]
    names = needed + rng.sample(others, n - len(needed))
    rng.shuffle(names)
    shown = {s: (f"tool_{rng.randint(100, 999)}" if rename else s) for s in names}
    if len(set(shown.values())) < len(shown):  # id collision: draw again deterministically
        used: set = set()
        for s in names:
            while True:
                nm = f"tool_{rng.randint(100, 999)}" if rename else s
                if nm not in used:
                    used.add(nm)
                    shown[s] = nm
                    break
    catalog = [{"name": shown[s], "base": s, "params": TOOLS[s][0], "description": TOOLS[s][1]} for s in names]
    for g in gold:
        g["tool"] = shown[g["base"]]
    return {"id": f"{kind}-n{n_tools}-r{rename}-{i}", "kind": kind, "n_tools": n_tools, "n_catalog": n,
            "rename": rename, "task": task, "catalog": catalog, "gold": gold, "answer": answer,
            "none": kind == "none"}


def verify_episode(ep: dict) -> None:
    """Replay the gold calls and check the recorded results and answer."""
    state: dict = {}
    for g in ep["gold"]:
        res = execute(g["base"], g["args"], state)
        if res != g["result"]:
            raise AssertionError(f"{ep['id']}: replay gives {res!r}, recorded {g['result']!r}")
    if ep["gold"] and ep["gold"][-1]["result"] != ep["answer"]:
        raise AssertionError(f"{ep['id']}: answer is not the last result")


def generate(kinds=("single", "chain2", "chain3", "none"), sizes=CATALOG_SIZES, renames=(0, 1), n=5, seed=0):
    for k in kinds:
        if k not in ("single", "chain2", "chain3", "none"):
            raise ValueError(f"unknown kind {k!r}")
    eps = []
    for kind in kinds:
        for size in sizes:
            for rn in renames:
                for i in range(n):
                    ep = make_episode(kind, size, rn, i, seed)
                    verify_episode(ep)
                    eps.append(ep)
    return eps


# --------------------------------------------------------------------------- prompts and steps

HEADER = ("You can use these tools:\n{tools}\n"
          "Reply with one call such as tool(arg=value), or Answer: <text> when you are done, "
          "or NONE if no tool fits.\n")


def catalog_text(ep: dict) -> str:
    return "\n".join(f"- {c['name']}({', '.join(c['params'])}): {c['description']}" for c in ep["catalog"])


def build_prompt(ep: dict, history: list[tuple[str, str]]) -> str:
    out = HEADER.format(tools=catalog_text(ep)) + f"\nTask: {ep['task']}\n"
    for call, result in history:
        out += f"Call: {call}\nResult: {result}\n"
    return out + "Next:"


def _params(ep):
    by = {c["name"]: c["params"] for c in ep["catalog"]}
    return lambda name: by.get(name)


def episode_steps(ep: dict) -> list[dict]:
    """One item per turn, with the gold history in the prompt (teacher forcing)."""
    params = _params(ep)
    steps, hist = [], []
    base = {"episode": ep["id"], "kind": ep["kind"], "n_tools": ep["n_tools"], "n_catalog": ep["n_catalog"],
            "rename": ep["rename"], "task": ep["task"], "catalog": [c["name"] for c in ep["catalog"]]}
    if ep["none"]:
        return [{**base, "id": f"{ep['id']}-s0", "step": 0, "n_steps": 0, "step_kind": "none", "target": "NONE",
                 "prompt": build_prompt(ep, [])}]
    for j, g in enumerate(ep["gold"]):
        call = fmt_call(g["tool"], params(g["tool"]), g["args"])
        steps.append({**base, "id": f"{ep['id']}-s{j}", "step": j, "n_steps": len(ep["gold"]), "step_kind": "call",
                      "target": call, "gold_tool": g["tool"], "gold_args": g["args"],
                      "prompt": build_prompt(ep, hist)})
        hist.append((call, g["result"]))
    steps.append({**base, "id": f"{ep['id']}-s{len(ep['gold'])}", "step": len(ep["gold"]), "n_steps": len(ep["gold"]),
                  "step_kind": "answer", "target": f"Answer: {ep['answer']}", "prompt": build_prompt(ep, hist)})
    return steps


def make_steps(episodes):
    return [s for ep in episodes for s in episode_steps(ep)]


# --------------------------------------------------------------------------- offline scoring


def baseline_preds(steps, kind):
    out = []
    for st in steps:
        if kind == "oracle":
            o = st["target"]
        elif kind == "empty":
            o = ""
        elif kind == "always-none":
            o = "NONE"
        elif kind == "first-tool":
            o = f"{st['catalog'][0]}()"
        else:
            raise ValueError(f"unknown baseline {kind!r}")
        out.append({"id": st["id"], "output": o})
    return out


def _judge_step(st: dict, output: str) -> dict:
    cat = {n: None for n in st["catalog"]}
    kind, val = parse_output(output)
    j = {"valid": kind != "invalid", "tool_ok": False, "args_ok": False, "correct": False,
         "hallucinated": False, "false_abstain": False, "abstain_ok": False}
    if st["step_kind"] == "none":
        j["abstain_ok"] = j["correct"] = kind == "none"
        return j
    if kind == "none":
        j["false_abstain"] = True
        return j
    if st["step_kind"] == "answer":
        j["correct"] = kind == "answer" and norm_answer(val) == norm_answer(st["target"].split(":", 1)[1])
        return j
    if kind == "call":
        name, args = val
        j["hallucinated"] = name not in cat
        j["tool_ok"] = name == st["gold_tool"]
        gold = {k: norm_value(v) for k, v in st["gold_args"].items()}
        if j["tool_ok"]:
            _, args = parse_output(output, lambda n: _params_from_prompt(st, n))[1]
            j["args_ok"] = args == gold
        j["correct"] = j["tool_ok"] and j["args_ok"]
    return j


def _params_from_prompt(st, name):
    m = re.search(rf"^- {re.escape(name)}\(([^)]*)\)", st["prompt"], re.M)
    return [p.strip() for p in m.group(1).split(",")] if m else None


def score_agent(steps, preds, allow_missing=False):
    rows, missing, words = [], [], False
    for st in steps:
        p = preds.get(st["id"])
        if p is None:
            missing.append(st["id"])
            continue
        out = p.get("output", "")
        if "n_tokens" in p:
            toks = int(p["n_tokens"])
        else:
            toks, words = len(out.split()), True
        j = _judge_step(st, out)
        rows.append({"id": st["id"], "fp": f"{stable_hash(st['prompt'], 0):016x}", "episode": st["episode"],
                     "kind": st["kind"], "n_tools": st["n_tools"], "rename": st["rename"], "step": st["step"],
                     "step_kind": st["step_kind"], "ep_steps": 1 if st["step_kind"] == "none" else st["n_steps"] + 1,
                     "tokens": toks, "target": st["target"], "pred": out[:160],
                     "task": st["task"], "prompt": st["prompt"], **j})
    if missing and not allow_missing:
        raise ValueError(f"{len(missing)} steps have no prediction, e.g. {missing[:5]}")
    s: dict = {"n": len(rows), "n_missing": len(missing)}
    rate = lambda sub, key="correct": _rate(sum(r[key] for r in sub), len(sub))
    s["overall"] = rate(rows)

    def grp(key_fn, sub=rows):
        g: dict = {}
        for r in sub:
            g.setdefault(key_fn(r), []).append(r)
        return {k: rate(v) for k, v in sorted(g.items(), key=lambda kv: str(kv[0]))}

    s["by_step_kind"] = grp(lambda r: r["step_kind"])
    s["by_kind"] = grp(lambda r: r["kind"])
    s["by_n_tools"] = {str(k): v for k, v in grp(lambda r: r["n_tools"]).items()}
    s["by_rename"] = {str(k): v for k, v in grp(lambda r: r["rename"]).items()}
    s["grid"] = {f"{k}": v for k, v in grp(lambda r: f"{r['kind']}|{r['n_tools']}").items()}
    calls = [r for r in rows if r["step_kind"] == "call"]
    first = [r for r in calls if r["step"] == 0]
    s["routing"] = rate(first, "tool_ok")
    s["routing_by_n_tools"] = {str(k): rate(v, "tool_ok") for k, v in sorted({n: [r for r in first if r["n_tools"] == n] for n in {r["n_tools"] for r in first}}.items())}
    tool_ok = [r for r in calls if r["tool_ok"]]
    s["args_given_tool"] = _rate(sum(r["args_ok"] for r in tool_ok), len(tool_ok))
    s["answer_step"] = rate([r for r in rows if r["step_kind"] == "answer"])
    nones = [r for r in rows if r["step_kind"] == "none"]
    s["abstain_recall"] = rate(nones, "abstain_ok") if nones else None
    s["false_abstain"] = _rate(sum(r["false_abstain"] for r in rows if r["step_kind"] != "none"), len([r for r in rows if r["step_kind"] != "none"]))
    s["hallucinated_tool"] = _rate(sum(r["hallucinated"] for r in calls), len(calls)) if calls else None
    s["invalid"] = _rate(sum(not r["valid"] for r in rows), len(rows))
    eps: dict = {}
    for r in rows:
        eps.setdefault(r["episode"], []).append(r)
    done = {e: all(x["correct"] for x in v) and len(v) == v[0]["ep_steps"] for e, v in eps.items()}
    s["episodes_complete"] = _rate(sum(done.values()), len(done))
    s["episodes_by_kind"] = {k: _rate(sum(done[e] for e in done if e.startswith(k + "-")), sum(1 for e in done if e.startswith(k + "-")))
                             for k in sorted({r["kind"] for r in rows})}
    toks = [r["tokens"] for r in rows]
    correct = sum(r["correct"] for r in rows)
    s["tokens"] = {"mean": sum(toks) / len(toks) if toks else None, "p95": percentile(toks, 95) if toks else None,
                   "per_correct": sum(toks) / correct if correct else None,
                   "source": "words (fallback)" if words else "reported"}
    s["rows"] = rows
    return s


def compare_agent(a: dict, b: dict, n_boot=2000, seed=0):
    ra = {r["id"]: r for r in a["rows"]}
    rb = {r["id"]: r for r in b["rows"]}
    if set(ra) != set(rb) or any(ra[i]["fp"] != rb[i]["fp"] for i in ra):
        raise ValueError("runs cover different steps; score both on the same step file")
    ids = sorted(ra)
    d = paired_bootstrap_diff([ra[i]["correct"] for i in ids], [rb[i]["correct"] for i in ids], n_boot, seed)
    verdict = "A_better" if d[1] > 0 else "A_worse" if d[2] < 0 else "inconclusive"
    return {"verdict": verdict, "diff": d[0], "ci": [d[1], d[2]], "n": len(ids)}


# --------------------------------------------------------------------------- online mode


def run_episode(ep: dict, agent_fn, max_calls: int = 6) -> dict:
    """Let an agent act: its calls are executed and the results fed back."""
    state: dict = {}
    hist: list[tuple[str, str]] = []
    params = _params(ep)
    by_shown = {c["name"]: c["base"] for c in ep["catalog"]}
    res = {"id": ep["id"], "kind": ep["kind"], "n_tools": ep["n_tools"], "rename": ep["rename"],
           "gold_calls": len(ep["gold"]), "calls": 0, "invalid": 0, "hallucinated": 0, "ended": "limit",
           "success": False}
    for _ in range(max_calls + 1):
        out = agent_fn(build_prompt(ep, hist))
        kind, val = parse_output(out, params)
        if kind == "none":
            res["ended"] = "none"
            res["success"] = bool(ep["none"])
            return res
        if kind == "answer":
            res["ended"] = "answer"
            res["success"] = (not ep["none"]) and norm_answer(val) == norm_answer(ep["answer"])
            return res
        if kind == "invalid":
            res["invalid"] += 1
            hist.append((_first_line(out)[:60] or "(empty)", "Error: could not read the call"))
            continue
        name, args = val
        res["calls"] += 1
        if name not in by_shown:
            res["hallucinated"] += 1
            result = "Error: unknown tool"
        else:
            result = execute(by_shown[name], args, state)
        hist.append((fmt_call(name, params(name) or list(args), args), result))
    return res


def summarize_online(results: list[dict]) -> dict:
    n = len(results)
    ok = [r for r in results if r["success"]]
    real = [r for r in results if r["kind"] != "none"]
    s = {"n": n, "success": _rate(len(ok), n)}
    s["by_kind"] = {k: _rate(sum(r["success"] for r in results if r["kind"] == k), sum(1 for r in results if r["kind"] == k))
                    for k in sorted({r["kind"] for r in results})}
    s["by_n_tools"] = {str(k): _rate(sum(r["success"] for r in results if r["n_tools"] == k), sum(1 for r in results if r["n_tools"] == k))
                        for k in sorted({r["n_tools"] for r in results})}
    s["extra_calls_per_episode"] = (sum(max(0, r["calls"] - r["gold_calls"]) for r in real) / len(real)) if real else None
    s["invalid_per_episode"] = sum(r["invalid"] for r in results) / n if n else None
    s["hallucinated_per_episode"] = sum(r["hallucinated"] for r in results) / n if n else None
    s["hit_call_limit"] = _rate(sum(r["ended"] == "limit" for r in results), n)
    return s


def make_agent(kind: str, ep: dict):
    """Baseline agents. 'oracle' cheats (reads the episode); 'keyword' reads only the prompt."""
    if kind == "oracle":
        script = [fmt_call(g["tool"], _params(ep)(g["tool"]), g["args"]) for g in ep["gold"]]
        script.append("NONE" if ep["none"] else f"Answer: {ep['answer']}")
        it = iter(script)
        return lambda prompt: next(it, "NONE")
    if kind == "none":
        return lambda prompt: "NONE"
    if kind == "keyword":
        return _keyword_agent
    raise ValueError(f"unknown agent {kind!r}")


_STOP = set("the a an of to in and is are for how what many which on from with it that this these".split())


def _keyword_agent(prompt: str) -> str:
    results = re.findall(r"^Result: (.*)$", prompt, re.M)
    if results:
        return f"Answer: {results[-1]}"
    task = re.search(r"^Task: (.*)$", prompt, re.M).group(1)
    tw = {w for w in re.findall(r"[a-z]+", task.lower()) if w not in _STOP}
    best, score = None, 0
    for name, params, desc in re.findall(r"^- (\w+)\(([^)]*)\): (.*)$", prompt, re.M):
        dw = {w for w in re.findall(r"[a-z]+", (desc + " " + name.replace("_", " ")).lower()) if w not in _STOP}
        sc = len(tw & dw)
        if sc > score:
            best, score, plist = name, sc, [p.strip() for p in params.split(",")]
    if best is None:
        return "NONE"
    nums = re.findall(r"-?\d+", task)
    dates = re.findall(r"\d{4}-\d{2}-\d{2}", task)
    quoted = re.findall(r"'([^']*)'", task)
    vals = []
    for p in plist:
        if p in ("date", "start", "end") and dates:
            vals.append(dates.pop(0))
        elif p in ("text",) and quoted:
            vals.append(quoted[0])
        elif p == "numbers" and nums:
            vals.append(" ".join(nums))
        elif nums and p in ("a", "b", "value", "percent", "days"):
            vals.append(nums.pop(0))
        else:
            vals.append("?")
    return f"{best}(" + ", ".join(f"{p}={fmt_value(v)}" for p, v in zip(plist, vals)) + ")"


def load_items(path):
    return load_jsonl(path)
