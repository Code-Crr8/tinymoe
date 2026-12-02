"""Next.js frontend benchmark: can a model write a correct Next.js 16 (App Router) file?

Each item is a small task ("Create app/pricing/page.tsx, a server component ...")
with optional existing files shown as context. The model replies with complete
files, each starting with a line `// file: <path>`.

Two tiers of checking:
  * static  (this module, standard library only): path, exports, "use client" rules,
    imports from next/link and next/navigation, required text and structure,
    outdated Pages-Router habits, and syntax sanity (balanced brackets and JSX tags,
    no markdown fences, no placeholders).
  * render  (optional, Node): the generated files are bundled with esbuild and
    rendered with React; next/link, next/image and next/navigation are small stubs.
    The HTML (or the route handler's JSON) is checked. See tools/nextrender.

Every item carries a reference solution that passes every static check, and the
render tier is run against those solutions too, so the checks are known to be
satisfiable.
"""

from __future__ import annotations

import json
import random
import re

from .data import load_jsonl, stable_hash
from .metrics import _rate
from .stats import paired_bootstrap_diff

KINDS = ("static-page", "client-counter", "dynamic-route", "route-handler", "layout-metadata",
         "server-fetch", "error-boundary", "nav-active", "use-existing")
PAGE_LIKE = ("static-page", "client-counter", "dynamic-route", "server-fetch", "use-existing")
FAMILIES = ("path", "export", "directive", "imports", "content", "structure", "patterns", "syntax", "render")

ROUTES = [("about", "About us"), ("pricing", "Our pricing"), ("contact", "Contact"), ("team", "Meet the team"),
          ("faq", "Questions"), ("docs", "Documentation"), ("careers", "Join us"), ("press", "In the news")]
PARAS = ["We build small tools for big teams.", "Plans start free and grow with you.", "Write to us and we answer within a day.",
         "Our people care about the details.", "Short answers to common questions.", "Everything you need to get started.",
         "Open roles across the company.", "What others say about our work."]
ITEMS = ["Fast builds", "Edge caching", "Image optimisation", "Server actions", "Incremental updates",
         "Type safety", "Streaming", "Middleware", "Route groups", "Parallel routes"]
INC = ["Add", "Increase", "Plus", "Step up"]
RESET = ["Reset", "Clear", "Start over", "Zero"]
CLASSES = ["container", "page", "wrapper", "shell", "stack"]
H2S = ["Details", "Overview", "Highlights", "Summary"]
FOOTERS = ["Thanks for reading.", "All rights reserved.", "See you soon.", "Built with care."]
SECTIONS = [("blog", "Post"), ("docs", "Doc"), ("shop", "Item"), ("news", "Story")]
API_NAMES = ["status", "health", "version", "ping", "info"]
API_BODIES = [{"ok": True, "service": "web"}, {"status": "up", "uptime": 99}, {"version": "2.4", "stable": True},
              {"pong": True, "count": 3}, {"name": "frontend", "region": "eu"}]
FETCH_PATHS = ["posts", "users", "products", "orders"]
NAMES = ["Alpha", "Beta", "Gamma", "Delta", "Omega"]
LANGS = ["en", "nl", "fr", "de"]
LAYOUT_TITLES = [("Acme Store", "Quality goods, fast shipping."), ("Daily Notes", "A journal for busy people."),
                 ("Trail Maps", "Routes for every hiker."), ("Bright Docs", "Clear guides for developers.")]
ERR_LABELS = ["Try again", "Reload section", "Retry"]
ERR_MSGS = ["Something went wrong.", "We could not load this page.", "That did not work."]
NAV_ROUTES = [("/", "Home"), ("/pricing", "Pricing"), ("/about", "About"), ("/contact", "Contact"), ("/blog", "Blog")]
BTN_LABELS = ["Save", "Send", "Subscribe", "Continue", "Join now"]

BUTTON_SRC = '''type ButtonProps = {
  children: React.ReactNode;
  onClick?: () => void;
};

export default function Button({ children, onClick }: ButtonProps) {
  return (
    <button className="btn" onClick={onClick}>
      {children}
    </button>
  );
}
'''


# --------------------------------------------------------------------------- code scanning


def mask(code: str, keep_strings: bool = False) -> str:
    """Remove comments; blank out string contents (or keep them). A quote that does not
    close on its own line is treated as an apostrophe in JSX text, not a string."""
    out, i, n = [], 0, len(code)
    while i < n:
        c = code[i]
        if code.startswith("//", i):
            j = code.find("\n", i)
            i = n if j < 0 else j
            continue
        if code.startswith("/*", i):
            j = code.find("*/", i + 2)
            i = n if j < 0 else j + 2
            out.append(" ")
            continue
        if c in "'\"":
            j = i + 1
            while j < n and code[j] not in (c, "\n"):
                j += 2 if code[j] == "\\" else 1
            if j < n and code[j] == c:
                out.append(code[i : j + 1] if keep_strings else c + c)
                i = j + 1
                continue
            out.append("'" if keep_strings else " ")
            i += 1
            continue
        if c == "`":
            j, depth = i + 1, 0
            while j < n:
                if code[j] == "\\":
                    j += 2
                    continue
                if code.startswith("${", j):
                    depth += 1
                    j += 2
                    continue
                if code[j] == "}" and depth:
                    depth -= 1
                    j += 1
                    continue
                if code[j] == "`" and depth == 0:
                    break
                j += 1
            out.append(code[i : j + 1] if keep_strings else "``")
            i = j + 1
            continue
        out.append(c)
        i += 1
    return "".join(out)


def brackets_balanced(code: str) -> bool:
    stack, pairs = [], {")": "(", "]": "[", "}": "{"}
    for ch in mask(code):
        if ch in "([{":
            stack.append(ch)
        elif ch in pairs:
            if not stack or stack.pop() != pairs[ch]:
                return False
    return not stack


def jsx_balanced(code: str) -> bool:
    """Walks the JSX tags of the whole file (including tags inside {...} expressions) and
    checks that every opening tag is closed in order. Handles self-closing tags,
    fragments, arrow functions and generics inside attributes. A heuristic, not a parser."""
    t, n, i, stack = mask(code), len(mask(code)), 0, []
    word = re.compile(r"[\w\)\]]")
    head = re.compile(r"<(/?)([A-Za-z][\w.]*)?")
    while i < n:
        # "</" is always a closing tag; an opening "<" right after a word character is a generic or a comparison
        if t[i] == "<" and (t[i + 1 : i + 2] == "/" or i == 0 or not word.match(t[i - 1])):
            m = head.match(t, i)
            name, closing = m.group(2), bool(m.group(1))
            end = m.end()
            if name or t[end : end + 1] == ">":  # a tag or a fragment, not a comparison
                depth, j = 0, end
                while j < n:
                    ch = t[j]
                    if ch == "{":
                        depth += 1
                    elif ch == "}":
                        depth = max(0, depth - 1)
                    elif ch == ">" and depth == 0:
                        break
                    j += 1
                if j >= n:
                    return False  # the tag never ends
                selfclose = t[i:j].rstrip().endswith("/")
                if closing:
                    if not stack or stack.pop() != (name or ""):
                        return False
                elif not selfclose:
                    stack.append(name or "")
                i = j + 1
                continue
        i += 1
    return not stack


PLACEHOLDER = re.compile(r"(//|/\*)\s*(\.\.\.|rest of|todo|implement|your code)", re.I)


def has_placeholder(code: str) -> bool:
    return bool(PLACEHOLDER.search(code))


def syntax_ok(code: str) -> bool:
    return bool(code.strip()) and "```" not in code and brackets_balanced(code) and jsx_balanced(code) and not has_placeholder(code)


_IMPORT = re.compile(r"""import\s+(type\s+)?([^;'"]*?)\s*from\s*["']([^"']+)["']""")


def parse_imports(code: str) -> list[dict]:
    out = []
    for m in _IMPORT.finditer(mask(code, keep_strings=True)):
        clause, module = m.group(2).strip(), m.group(3)
        default, names = None, []
        nm = re.search(r"\{([^}]*)\}", clause)
        if nm:
            names = [x.strip().split(" as ")[0].strip() for x in nm.group(1).split(",") if x.strip()]
            clause = clause.replace(nm.group(0), "")
        ns = re.search(r"\*\s+as\s+(\w+)", clause)
        if ns:
            default = None
            clause = clause.replace(ns.group(0), "")
        d = clause.strip(" ,")
        if d:
            default = d
        out.append({"module": module, "default": default, "names": names, "type": bool(m.group(1))})
    return out


def has_client_directive(code: str) -> bool:
    """True if "use client" is the first statement (comments and blank lines allowed before it)."""
    rest = code.lstrip()
    while rest.startswith(("//", "/*")):
        rest = rest[rest.find("\n") + 1 :] if rest.startswith("//") else rest[rest.find("*/") + 2 :]
        rest = rest.lstrip()
    return bool(re.match(r"""^["']use client["']\s*;?""", rest))


def parse_files(text: str) -> tuple[dict[str, str], dict]:
    """Split a reply into {path: code}. Returns (files, info). Accepts '// file: path'
    markers, with or without markdown fences. A reply without markers that holds one
    code block is returned under the key '<unmarked>'."""
    info = {"fences": False, "markers": 0, "unmarked": False}
    files: dict[str, list[str]] = {}
    cur = None
    loose: list[str] = []
    for line in (text or "").splitlines():
        if line.strip().startswith("```"):
            info["fences"] = True
            continue
        m = re.match(r"^\s*(?://|/\*)\s*file:\s*(\S+?)\s*(?:\*/)?\s*$", line, re.I)
        if m:
            cur = re.sub(r"^\.?/", "", m.group(1))
            files.setdefault(cur, [])
            info["markers"] += 1
            continue
        (files[cur] if cur else loose).append(line)
    out = {p: "\n".join(v).strip("\n") + "\n" for p, v in files.items()}
    if not out and "\n".join(loose).strip():
        out["<unmarked>"] = "\n".join(loose).strip("\n") + "\n"
        info["unmarked"] = True
    return out, info


def has_default_export(code: str, is_async: bool | None = None) -> bool:
    c = mask(code)
    m = re.search(r"export\s+default\s+(async\s+)?function\b", c)
    if m:
        return is_async is None or bool(m.group(1)) == is_async
    m = re.search(r"export\s+default\s+(async\s+)?(?:\([^)]*\)|\w+)\s*=>", c)
    if m:
        return is_async is None or bool(m.group(1)) == is_async
    m = re.search(r"export\s+default\s+(\w+)\s*;?", c)
    if m:
        name = m.group(1)
        d = re.search(rf"(async\s+)?function\s+{name}\b|const\s+{name}\s*=\s*(async\s+)?", c)
        if d:
            asy = bool(d.group(1) or d.group(2))
            return is_async is None or asy == is_async
    return False


def has_named_export(code: str, name: str) -> bool:
    return bool(re.search(rf"export\s+(?:async\s+)?(?:function\s+{name}\b|const\s+{name}\b)", mask(code)))


# --------------------------------------------------------------------------- checks


def chk(cid, family, kind, desc, **a):
    return {"id": cid, "family": family, "type": kind, "desc": desc, **a}


def run_check(c: dict, code: str | None, files: dict) -> bool:
    t = c["type"]
    if t == "path":
        return c["path"] in files
    if code is None:
        return False
    stripped = mask(code)
    kept = mask(code, keep_strings=True)
    if t == "syntax":
        return syntax_ok(code)
    if t == "default_export":
        return has_default_export(code, c.get("async"))
    if t == "named_export":
        return has_named_export(code, c["name"])
    if t == "no_default_export":
        return not re.search(r"export\s+default\b", stripped)
    if t == "client":
        return has_client_directive(code) == c["required"]
    if t == "import":
        for im in parse_imports(code):
            ok_mod = re.fullmatch(c["module"], im["module"]) if c.get("module_re") else im["module"] == c["module"]
            if ok_mod and (c.get("default") is None or im["default"] == c["default"]) and all(n in im["names"] for n in c.get("names", [])):
                return True
        return False
    if t == "text":
        return c["text"] in kept
    if t == "regex":
        return bool(re.search(c["pattern"], kept, re.S))
    if t == "absent":
        return not re.search(c["pattern"], kept, re.S)  # strings kept: module names and hrefs are strings
    if t == "list_items":
        return len(re.findall(r"<li[\s>]", stripped)) >= c["n"] or (".map(" in stripped and "<li" in stripped)
    raise ValueError(f"unknown check type {t!r}")


# --------------------------------------------------------------------------- reference solutions


def _wrap(children: list[str], extras: dict, indent: int = 4) -> str:
    """Return JSX (without surrounding return) for the children plus the optional extras."""
    kids = list(children)
    if "h2" in extras:
        kids.insert(1, f"<h2>{extras['h2']}</h2>")
    if "footer" in extras:
        kids.append(f"<footer>{extras['footer']}</footer>")
    pad = " " * indent
    if "main_class" in extras:
        inner = "\n".join(f"{pad}  {k}" for kid in kids for k in kid.split("\n"))
        return f'{pad}<main className="{extras["main_class"]}">\n{inner}\n{pad}</main>'
    inner = "\n".join(f"{pad}  {k}" for kid in kids for k in kid.split("\n"))
    return f"{pad}<>\n{inner}\n{pad}</>"


def _extra_checks(extras: dict) -> list[dict]:
    out = []
    if "main_class" in extras:
        out.append(chk("main_class", "structure", "regex", f'wraps the page in <main className="{extras["main_class"]}">',
                       pattern=rf'<main\s+className="{re.escape(extras["main_class"])}"'))
    if "h2" in extras:
        out.append(chk("h2", "content", "regex", f'has <h2>{extras["h2"]}</h2>', pattern=rf"<h2[^>]*>\s*{re.escape(extras['h2'])}\s*</h2>"))
    if "footer" in extras:
        out.append(chk("footer", "content", "regex", f'ends with <footer>{extras["footer"]}</footer>',
                       pattern=rf"<footer[^>]*>\s*{re.escape(extras['footer'])}\s*</footer>"))
    return out


def _extra_spec(extras: dict) -> str:
    s = ""
    if "main_class" in extras:
        s += f' Wrap everything in <main className="{extras["main_class"]}">.'
    if "h2" in extras:
        s += f' Add an <h2> with the text "{extras["h2"]}" right after the first element.'
    if "footer" in extras:
        s += f' End with a <footer> containing "{extras["footer"]}".'
    return s


def _extra_expect(extras: dict) -> list[dict]:
    out = []
    if "main_class" in extras:
        out.append({"type": "contains", "text": f'<main class="{extras["main_class"]}">'})
    if "h2" in extras:
        out.append({"type": "contains", "text": f"<h2>{extras['h2']}</h2>"})
    if "footer" in extras:
        out.append({"type": "contains", "text": f"<footer>{extras['footer']}</footer>"})
    return out


def _pick_extras(rng, n):
    pool = ["main_class", "h2", "footer"]
    rng.shuffle(pool)
    vals = {"main_class": rng.choice(CLASSES), "h2": rng.choice(H2S), "footer": rng.choice(FOOTERS)}
    return {k: vals[k] for k in pool[:n]}


def _base_checks(path, code_kind, client, is_async=None):
    return [chk("path", "path", "path", f"file is at {path}", path=path),
            chk("syntax", "syntax", "syntax", "balanced brackets and JSX tags, no fences or placeholders"),
            chk("default_export", "export", "default_export", "has a default export" + (" (async)" if is_async else ""), **({"async": is_async} if is_async is not None else {})),
            chk("client", "directive", "client", '"use client" ' + ("is the first statement" if client else "is not used (server component)"), required=client)]


def build_item(kind: str, extras_n: int, i: int, seed: int) -> dict:
    rng = random.Random(stable_hash(f"{kind}|{extras_n}|{i}", seed))
    extras = _pick_extras(rng, extras_n) if kind in PAGE_LIKE else {}
    context, checks, expect, render = [], [], [], {"props": {}}
    if kind == "static-page":
        route, title = rng.choice(ROUTES)
        para, items = rng.choice(PARAS), rng.sample(ITEMS, rng.randint(3, 5))
        path = f"app/{route}/page.tsx"
        spec = (f'Create {path}, a server component page. Show an <h1> with the text "{title}", a <p> with "{para}", '
                f'and a <ul> that lists these {len(items)} items as <li> elements: {", ".join(items)}. '
                f'Add a link back to the home page ("/") with next/link and the text "Back to home".')
        arr = ", ".join(f'"{x}"' for x in items)
        body = _wrap([f"<h1>{title}</h1>", f"<p>{para}</p>", "<ul>", "  {items.map((item) => (", "    <li key={item}>{item}</li>", "  ))}", "</ul>",
                      '<Link href="/">Back to home</Link>'], extras)
        code = f'import Link from "next/link";\n\nexport default function Page() {{\n  const items = [{arr}];\n  return (\n{body}\n  );\n}}\n'
        checks = _base_checks(path, kind, False) + [
            chk("import_link", "imports", "import", "imports Link from next/link", module="next/link", default="Link"),
            chk("h1", "content", "regex", f'has <h1>{title}</h1>', pattern=rf"<h1[^>]*>\s*{re.escape(title)}\s*</h1>"),
            chk("para", "content", "text", f'shows "{para}"', text=para)] + [
            chk(f"item_{k}", "content", "text", f'lists "{it}"', text=it) for k, it in enumerate(items)] + [
            chk("list", "structure", "list_items", f"renders {len(items)} <li> elements", n=len(items)),
            chk("link", "structure", "regex", 'links to "/" with <Link>', pattern=r'<Link\s[^>]*href="/"'),
            chk("link_text", "content", "text", 'link text "Back to home"', text="Back to home"),
            chk("no_anchor", "patterns", "absent", "no raw <a href=...> for internal links", pattern=r'<a\s[^>]*href="/')]
        expect = [{"type": "contains", "text": f"<h1>{title}</h1>"}, {"type": "contains", "text": f"<p>{para}</p>"},
                  {"type": "count", "pattern": "<li>", "n": len(items)}, {"type": "contains", "text": 'href="/"'}] + \
                 [{"type": "contains", "text": f"<li>{it}</li>"} for it in items]
    elif kind == "client-counter":
        route, title = rng.choice(ROUTES)
        step, inc, rst = rng.choice([2, 3, 5]), rng.choice(INC), rng.choice(RESET)
        path = f"app/{route}/page.tsx"
        spec = (f'Create {path}, a client component page. Keep a counter in state, starting at 0. Show it as "Count: 0" in a <p>. '
                f'A button "{inc}" adds {step} to the counter and a button "{rst}" sets it back to 0.')
        body = _wrap(["<p>Count: {count}</p>", f"<button onClick={{() => setCount(count + {step})}}>{inc}</button>",
                      f"<button onClick={{() => setCount(0)}}>{rst}</button>"], extras)
        code = f'"use client";\n\nimport {{ useState }} from "react";\n\nexport default function CounterPage() {{\n  const [count, setCount] = useState(0);\n  return (\n{body}\n  );\n}}\n'
        checks = _base_checks(path, kind, True) + [
            chk("import_state", "imports", "import", "imports useState from react", module="react", names=["useState"]),
            chk("use_state", "structure", "regex", "calls useState(0)", pattern=r"useState(<[^>]*>)?\(\s*0\s*\)"),
            chk("count_text", "content", "text", 'shows "Count:"', text="Count:"),
            chk("inc_label", "content", "text", f'button "{inc}"', text=inc), chk("reset_label", "content", "text", f'button "{rst}"', text=rst),
            chk("handlers", "structure", "regex", "two onClick handlers", pattern=r"onClick=\{[^}]*\}[\s\S]*onClick=\{"),
            chk("step", "structure", "regex", f"adds {step}", pattern=rf"\b{step}\b"),
            chk("no_effect", "patterns", "absent", "does not drive the counter with useEffect", pattern=r"useEffect")]
        expect = [{"type": "contains", "text": "Count: 0"}, {"type": "contains", "text": f">{inc}</button>"}, {"type": "contains", "text": f">{rst}</button>"}]
    elif kind == "dynamic-route":
        section, prefix = rng.choice(SECTIONS)
        path = f"app/{section}/[slug]/page.tsx"
        spec = (f'Create {path}, a server component for Next.js 16, where route params are a Promise. Read the slug from params and render '
                f'an <h1> with the text "{prefix}: " followed by the slug.')
        body = _wrap([f"<h1>{prefix}: {{slug}}</h1>"], extras)
        code = f'export default async function Page({{ params }}: {{ params: Promise<{{ slug: string }}> }}) {{\n  const {{ slug }} = await params;\n  return (\n{body}\n  );\n}}\n'
        checks = _base_checks(path, kind, False, True) + [
            chk("await_params", "structure", "regex", "awaits params", pattern=r"await\s+params\b|\buse\(\s*params\s*\)"),
            chk("params_type", "structure", "regex", "types params as Promise<{ slug: string }>", pattern=r"Promise<\s*\{\s*slug\s*:\s*string\s*;?\s*\}\s*>"),
            chk("prefix", "content", "text", f'text "{prefix}:"', text=f"{prefix}:"),
            chk("slug_used", "structure", "regex", "renders the slug", pattern=r"\{\s*slug\s*\}"),
            chk("no_router", "patterns", "absent", "no next/router, getStaticProps or useRouter", pattern=r"next/router|getStaticProps|getServerSideProps|useRouter"),
            chk("no_hooks", "patterns", "absent", "no client hooks in a server component", pattern=r"\buse(State|Effect)\b")]
        render["props"] = {"params": {"$promise": {"slug": "hello-world"}}}
        expect = [{"type": "contains", "text": f"<h1>{prefix}: hello-world</h1>"}]
    elif kind == "route-handler":
        name, body_obj = rng.choice(list(zip(API_NAMES, API_BODIES)))
        path = f"app/api/{name}/route.ts"
        js = ", ".join(f'{k}: {json.dumps(v)}' for k, v in body_obj.items())
        spec = f"Create {path}, a route handler. A GET request returns JSON with exactly this body: {json.dumps(body_obj)}."
        code = f"export async function GET() {{\n  return Response.json({{ {js} }});\n}}\n"
        checks = [chk("path", "path", "path", f"file is at {path}", path=path),
                  chk("syntax", "syntax", "syntax", "balanced brackets, no fences or placeholders"),
                  chk("get_export", "export", "named_export", "exports GET", name="GET"),
                  chk("no_default", "export", "no_default_export", "no default export in a route handler"),
                  chk("json_call", "structure", "regex", "returns Response.json or NextResponse.json", pattern=r"(Next)?Response\.json\("),
                  chk("no_pages_api", "patterns", "absent", "no Pages Router API style (res.status, NextApiRequest)", pattern=r"res\.(status|json)|NextApiRequest|NextApiResponse")] + [
            chk(f"key_{k}", "content", "regex", f"JSON has {k}: {json.dumps(v)}", pattern=rf'"?{re.escape(k)}"?\s*:\s*{re.escape(json.dumps(v)) if not isinstance(v, str) else "[\"\\x27]" + re.escape(v) + "[\"\\x27]"}')
            for k, v in body_obj.items()]
        expect = [{"type": "json_equals", "value": body_obj}, {"type": "status", "value": 200}]
        render["props"] = {}
    elif kind == "layout-metadata":
        (title, desc), lang = rng.choice(LAYOUT_TITLES), rng.choice(LANGS)
        path = "app/layout.tsx"
        spec = (f'Create {path}, the root layout. Export metadata with the title "{title}" and the description "{desc}". '
                f'Render <html lang="{lang}"> and a <body> that holds a <main> element around the children.')
        code = (f'import type {{ Metadata }} from "next";\n\nexport const metadata: Metadata = {{\n  title: "{title}",\n  description: "{desc}",\n}};\n\n'
                f'export default function RootLayout({{ children }}: {{ children: React.ReactNode }}) {{\n  return (\n    <html lang="{lang}">\n      <body>\n        <main>{{children}}</main>\n      </body>\n    </html>\n  );\n}}\n')
        checks = _base_checks(path, kind, False) + [
            chk("metadata", "export", "named_export", "exports metadata", name="metadata"),
            chk("title", "content", "regex", f'metadata title "{title}"', pattern=rf'title\s*:\s*["\x27]{re.escape(title)}["\x27]'),
            chk("desc", "content", "regex", f'metadata description "{desc}"', pattern=rf'description\s*:\s*["\x27]{re.escape(desc)}["\x27]'),
            chk("html_lang", "structure", "regex", f'<html lang="{lang}">', pattern=rf'<html\s+lang="{lang}"'),
            chk("body", "structure", "regex", "has <body>", pattern=r"<body[\s>]"), chk("main", "structure", "regex", "has <main> around the children", pattern=r"<main[^>]*>[\s\S]*\{children\}[\s\S]*</main>"),
            chk("no_head", "patterns", "absent", "no next/head or <Head>", pattern=r"next/head|<Head")]
        render["props"] = {"children": {"$text": "child-text"}}
        expect = [{"type": "contains", "text": f'<html lang="{lang}">'}, {"type": "contains", "text": "<main>child-text</main>"},
                  {"type": "metadata", "title": title, "description": desc}]
    elif kind == "server-fetch":
        route, title = rng.choice(ROUTES)
        fp = rng.choice(FETCH_PATHS)
        url = f"https://api.example.com/{fp}"
        path = f"app/{route}/page.tsx"
        spec = (f'Create {path}, an async server component. Fetch {url} (it returns a JSON array of objects with id and name) and render '
                f'a <ul> with one <li> per object that shows its name. Do not use client hooks.')
        body = _wrap(["<ul>", "  {data.map((item) => (", "    <li key={item.id}>{item.name}</li>", "  ))}", "</ul>"], extras)
        code = (f'type Item = {{ id: number; name: string }};\n\nexport default async function Page() {{\n  const res = await fetch("{url}");\n'
                f'  const data: Item[] = await res.json();\n  return (\n{body}\n  );\n}}\n')
        checks = _base_checks(path, kind, False, True) + [
            chk("fetch", "structure", "regex", f"awaits fetch of {url}", pattern=rf'await\s+fetch\(\s*["\x27`]{re.escape(url)}'),
            chk("json", "structure", "regex", "reads the response with .json()", pattern=r"\.json\(\)"),
            chk("map", "structure", "regex", "maps the data to elements with a key", pattern=r"\.map\([\s\S]*key="),
            chk("li", "structure", "list_items", "renders <li> elements", n=1),
            chk("name", "content", "regex", "shows each name", pattern=r"\{\s*\w+\.name\s*\}"),
            chk("no_client", "patterns", "absent", "no useState/useEffect in a server component", pattern=r"\buse(State|Effect)\b")]
        names = rng.sample(NAMES, 3)
        render["fetch"] = {"url": url, "json": [{"id": k + 1, "name": nm} for k, nm in enumerate(names)]}
        expect = [{"type": "count", "pattern": "<li>", "n": 3}, {"type": "fetched", "url": url}] + [{"type": "contains", "text": f"<li>{nm}</li>"} for nm in names]
    elif kind == "error-boundary":
        route, _ = rng.choice(ROUTES)
        label, msg = rng.choice(ERR_LABELS), rng.choice(ERR_MSGS)
        path = f"app/{route}/error.tsx"
        spec = (f'Create {path}, an error boundary. It receives the props error and reset. Show the message "{msg}" in a <p> and a button '
                f'"{label}" that calls reset when clicked.')
        code = (f'"use client";\n\nexport default function Error({{ error, reset }}: {{ error: Error & {{ digest?: string }}; reset: () => void }}) {{\n'
                f'  return (\n    <div>\n      <p>{msg}</p>\n      <button onClick={{() => reset()}}>{label}</button>\n    </div>\n  );\n}}\n')
        checks = _base_checks(path, kind, True) + [
            chk("props", "structure", "regex", "takes error and reset props", pattern=r"\{\s*(error\s*,\s*reset|reset\s*,\s*error)\s*\}"),
            chk("calls_reset", "structure", "regex", "button calls reset", pattern=r"onClick=\{\s*(reset|\(\s*\)\s*=>\s*reset\(\s*\))\s*\}"),
            chk("msg", "content", "text", f'shows "{msg}"', text=msg), chk("label", "content", "text", f'button "{label}"', text=label)]
        render["props"] = {"error": {"$error": "Boom"}, "reset": {"$fn": True}}
        expect = [{"type": "contains", "text": f"<p>{msg}</p>"}, {"type": "contains", "text": f">{label}</button>"}]
    elif kind == "nav-active":
        links = rng.sample(NAV_ROUTES, 3)
        path = "components/NavLinks.tsx"
        spec = (f'Create {path}, a client component with a <nav>. Use usePathname from next/navigation and render a next/link Link for each of these '
                f'routes: {", ".join(f"{h} ({l})" for h, l in links)}. The link whose href equals the current pathname gets className "active".')
        arr = ", ".join(f'{{ href: "{h}", label: "{l}" }}' for h, l in links)
        code = (f'"use client";\n\nimport Link from "next/link";\nimport {{ usePathname }} from "next/navigation";\n\nconst links = [{arr}];\n\n'
                f'export default function NavLinks() {{\n  const pathname = usePathname();\n  return (\n    <nav>\n      {{links.map((link) => (\n'
                f'        <Link key={{link.href}} href={{link.href}} className={{pathname === link.href ? "active" : undefined}}>\n          {{link.label}}\n        </Link>\n'
                f'      ))}}\n    </nav>\n  );\n}}\n')
        checks = _base_checks(path, kind, True) + [
            chk("import_link", "imports", "import", "imports Link from next/link", module="next/link", default="Link"),
            chk("import_pathname", "imports", "import", "imports usePathname from next/navigation", module="next/navigation", names=["usePathname"]),
            chk("nav", "structure", "regex", "has a <nav>", pattern=r"<nav[\s>]"),
            chk("active", "content", "text", 'uses className "active"', text="active"),
            chk("no_router", "patterns", "absent", "no next/router", pattern=r"next/router")] + [
            chk(f"href_{k}", "content", "text", f'route "{h}"', text=h) for k, (h, _) in enumerate(links)] + [
            chk(f"label_{k}", "content", "text", f'label "{l}"', text=l) for k, (_, l) in enumerate(links)]
        current = links[1][0]
        render["pathname"] = current
        expect = [{"type": "count", "pattern": 'class="active"', "n": 1}, {"type": "contains", "text": f'<a href="{current}" class="active">'}] + \
                 [{"type": "contains", "text": f'href="{h}"'} for h, _ in links]
    elif kind == "use-existing":
        route, title = rng.choice(ROUTES)
        label = rng.choice(BTN_LABELS)
        path = f"app/{route}/page.tsx"
        context = [{"path": "components/Button.tsx", "code": BUTTON_SRC}]
        spec = (f'Create {path}, a server component page. Show an <h1> with "{title}" and a button labelled "{label}". '
                f'Use the existing Button component from components/Button.tsx through the @/ alias. Do not redefine it.')
        body = _wrap([f"<h1>{title}</h1>", f"<Button>{label}</Button>"], extras)
        code = f'import Button from "@/components/Button";\n\nexport default function Page() {{\n  return (\n{body}\n  );\n}}\n'
        checks = _base_checks(path, kind, False) + [
            chk("import_button", "imports", "import", "imports Button from @/components/Button", module=r"(@/|(\.\./)+)components/Button", module_re=True, default="Button"),
            chk("use_button", "structure", "regex", "renders <Button>", pattern=r"<Button[\s>]"),
            chk("h1", "content", "regex", f'has <h1>{title}</h1>', pattern=rf"<h1[^>]*>\s*{re.escape(title)}\s*</h1>"),
            chk("label", "content", "text", f'button text "{label}"', text=label),
            chk("no_redefine", "patterns", "absent", "does not redefine Button", pattern=r"function\s+Button\b|const\s+Button\s*="),
            chk("no_hooks", "patterns", "absent", "no client hooks in a server component", pattern=r"\buse(State|Effect)\b")]
        expect = [{"type": "contains", "text": f"<h1>{title}</h1>"}, {"type": "contains", "text": f'<button class="btn">{label}</button>'}]
    else:
        raise ValueError(kind)
    if kind in PAGE_LIKE:
        checks += _extra_checks(extras)
        spec += _extra_spec(extras)
        expect += _extra_expect(extras)
    render["expect"] = expect
    ctx = "".join(f"// file: {c['path']}\n{c['code']}\n" for c in context)
    prompt = ("You are building a Next.js 16 app (App Router, TypeScript). Source files live in app/ and components/; "
              "the import alias @/ points to the project root.\n"
              + (f"Existing files:\n{ctx}" if ctx else "")
              + f"\nTask: {spec}\n\nReply with the complete file only, starting with a line \"// file: <path>\" and no other text.")
    return {"id": f"{kind}-x{extras_n}-{i}", "kind": kind, "extras": extras_n, "spec": spec, "expected_path": checks[0]["path"],
            "context": context, "solution": f"// file: {checks[0]['path']}\n{code}", "checks": checks, "render": render,
            "n_checks": len(checks), "prompt": prompt}


def generate(kinds=KINDS, extras=(0, 1, 2, 3), n=3, seed=0):
    for k in kinds:
        if k not in KINDS:
            raise ValueError(f"unknown kind {k!r}")
    items = []
    for kind in kinds:
        for e in (extras if kind in PAGE_LIKE else (0,)):
            for i in range(n):
                it = build_item(kind, e, i, seed)
                files, _ = parse_files(it["solution"])
                bad = [c["id"] for c in it["checks"] if not run_check(c, files.get(it["expected_path"]), files)]
                if bad:
                    raise AssertionError(f"reference solution for {it['id']} fails its own checks: {bad}")
                items.append(it)
    return items


# --------------------------------------------------------------------------- scoring


def baseline_preds(items, kind):
    out = []
    for it in items:
        sol = it["solution"]
        if kind == "oracle":
            o = sol
        elif kind == "empty":
            o = ""
        elif kind == "minimal":
            p = it["expected_path"]
            if it["kind"] == "route-handler":
                o = f"// file: {p}\nexport async function GET() {{\n  return Response.json({{}});\n}}\n"
            elif it["kind"] == "layout-metadata":
                o = f"// file: {p}\nexport default function RootLayout({{ children }}: {{ children: React.ReactNode }}) {{\n  return <html><body>{{children}}</body></html>;\n}}\n"
            else:
                o = f"// file: {p}\nexport default function Page() {{\n  return <div>Hello</div>;\n}}\n"
        elif kind == "legacy":
            o = (sol.replace('"use client";\n\n', "")
                    .replace("next/navigation", "next/router")
                    .replace("await params", "params")
                    .replace("export async function GET() {\n  return Response.json(", "export default function handler(req, res) {\n  return res.json(")
                    .replace("export default async function", "export default function"))
            o = re.sub(r'<Link ([^>]*?)>(.*?)</Link>', r"<a \1>\2</a>", o, flags=re.S)
        else:
            raise ValueError(f"unknown baseline {kind!r}")
        out.append({"id": it["id"], "output": o})
    return out


def _eval_render(item: dict, res: dict | None) -> list[dict]:
    """Turn a render-harness result into check results."""
    checks = [{"id": "renders", "family": "render", "desc": "bundles and renders without error"}]
    ok = bool(res and res.get("ok"))
    results = [{**checks[0], "passed": ok, **({"detail": (res or {}).get("error", "not run")[:160]} if not ok else {})}]
    for k, e in enumerate(item["render"]["expect"]):
        html, js = (res or {}).get("html", ""), (res or {}).get("json")
        t = e["type"]
        if not ok:
            passed = False
        elif t == "contains":
            passed = e["text"] in html
        elif t == "count":
            passed = html.count(e["pattern"]) == e["n"]
        elif t == "json_equals":
            passed = js == e["value"]
        elif t == "status":
            passed = res.get("status") == e["value"]
        elif t == "fetched":
            passed = e["url"] in (res.get("fetched") or [])
        elif t == "metadata":
            md = res.get("metadata") or {}
            passed = md.get("title") == e["title"] and md.get("description") == e["description"]
        else:
            raise ValueError(t)
        desc = {"contains": f"HTML contains {e.get('text')}", "count": f"{e.get('n')} x {e.get('pattern')} in the HTML",
                "json_equals": "JSON body matches", "status": "status 200", "fetched": f"fetches {e.get('url')}",
                "metadata": "metadata title and description match"}[t]
        results.append({"id": f"render_{k}", "family": "render", "desc": desc, "passed": passed})
    return results


def score_nextjs(items, preds, render=None, allow_missing=False):
    rows, missing, words = [], [], False
    for it in items:
        p = preds.get(it["id"])
        if p is None:
            missing.append(it["id"])
            continue
        out = p.get("output", "")
        files, info = parse_files(out)
        code = files.get(it["expected_path"])
        if code is None and len(files) == 1:  # right content, wrong or missing file name: score the content,
            code = next(iter(files.values()))  # the path check still fails
        results = [{"id": c["id"], "family": c["family"], "desc": c["desc"], "passed": bool(run_check(c, code, files))}
                   for c in it["checks"]]
        static_pass = all(r["passed"] for r in results)
        render_pass = None
        if render is not None:
            rr = _eval_render(it, render.get(it["id"]))
            results += rr
            render_pass = all(r["passed"] for r in rr)
        if "n_tokens" in p:
            toks = int(p["n_tokens"])
        else:
            toks, words = len(out.split()), True
        n_pass = sum(r["passed"] for r in results)
        rows.append({"id": it["id"], "fp": f"{stable_hash(it['prompt'], 0):016x}", "kind": it["kind"], "extras": it["extras"],
                     "n_checks": len(results), "n_pass": n_pass, "fraction": n_pass / len(results),
                     "pass": int(all(r["passed"] for r in results)), "static_pass": int(static_pass),
                     "render_pass": None if render_pass is None else int(render_pass),
                     "format_ok": int(info["markers"] >= 1 and not info["fences"]), "fences": int(info["fences"]),
                     "syntax_ok": int(code is not None and syntax_ok(code)), "tokens": toks, "n_files": len(files),
                     "checks": results, "spec": it["spec"], "prompt": it["prompt"], "output": out[:6000]})
    if missing and not allow_missing:
        raise ValueError(f"{len(missing)} items have no prediction, e.g. {missing[:5]}")
    s: dict = {"n": len(rows), "n_missing": len(missing), "has_render": render is not None}
    rate = lambda sub, key: _rate(sum(r[key] for r in sub), len(sub))
    s["pass"] = rate(rows, "pass")
    s["static_pass"] = rate(rows, "static_pass")
    s["render_pass"] = rate([r for r in rows if r["render_pass"] is not None], "render_pass") if render is not None else None
    s["mean_fraction"] = sum(r["fraction"] for r in rows) / len(rows) if rows else 0.0
    s["format_ok"] = rate(rows, "format_ok")
    s["syntax_ok"] = rate(rows, "syntax_ok")
    s["fences"] = rate(rows, "fences")
    s["by_kind"] = {k: rate([r for r in rows if r["kind"] == k], "pass") for k in sorted({r["kind"] for r in rows})}
    s["fraction_by_kind"] = {k: sum(r["fraction"] for r in rows if r["kind"] == k) / sum(1 for r in rows if r["kind"] == k)
                             for k in sorted({r["kind"] for r in rows})}
    s["by_extras"] = {str(e): rate([r for r in rows if r["extras"] == e], "pass") for e in sorted({r["extras"] for r in rows})}
    fam: dict = {}
    for r in rows:
        for c in r["checks"]:
            d = fam.setdefault(c["family"], [0, 0])
            d[0] += c["passed"]
            d[1] += 1
    s["by_family"] = {f: _rate(v[0], v[1]) for f, v in sorted(fam.items(), key=lambda kv: FAMILIES.index(kv[0]) if kv[0] in FAMILIES else 99)}
    toks = [r["tokens"] for r in rows]
    s["tokens"] = {"mean": sum(toks) / len(toks) if toks else None, "source": "words (fallback)" if words else "reported"}
    s["rows"] = rows
    return s


def compare_nextjs(a: dict, b: dict, n_boot=2000, seed=0):
    ra = {r["id"]: r for r in a["rows"]}
    rb = {r["id"]: r for r in b["rows"]}
    if set(ra) != set(rb) or any(ra[i]["fp"] != rb[i]["fp"] for i in ra):
        raise ValueError("runs cover different items; score both on the same item file")
    ids = sorted(ra)
    d = paired_bootstrap_diff([ra[i]["pass"] for i in ids], [rb[i]["pass"] for i in ids], n_boot, seed)
    verdict = "A_better" if d[1] > 0 else "A_worse" if d[2] < 0 else "inconclusive"
    return {"verdict": verdict, "diff": d[0], "ci": [d[1], d[2]], "n": len(ids)}


def render_jobs(items, preds):
    """Input for the Node render harness: one job per item."""
    jobs = []
    for it in items:
        p = preds.get(it["id"])
        if p is None:
            continue
        files, info = parse_files(p.get("output", ""))
        if it["expected_path"] not in files and len(files) == 1:
            files = {it["expected_path"]: next(iter(files.values()))}  # same rule as the static scorer
        jobs.append({"id": it["id"], "kind": it["kind"], "expected_path": it["expected_path"], "files": files,
                     "context": it["context"], "render": it["render"]})
    return jobs


def harness_dir():
    from pathlib import Path

    return Path(__file__).resolve().parents[3] / "tools" / "nextrender"


def render_available() -> bool:
    import shutil

    return bool(shutil.which("node")) and (harness_dir() / "node_modules" / "esbuild").exists()


def run_render(items, preds, timeout: int = 900) -> dict:
    """Bundle and render every prediction with the Node harness. Returns {id: result}."""
    import shutil
    import subprocess
    import tempfile
    from pathlib import Path

    node = shutil.which("node")
    hd = harness_dir()
    if not node:
        raise RuntimeError("node is not installed")
    if not (hd / "node_modules" / "esbuild").exists():
        raise RuntimeError(f"render tier is not installed; run: cd {hd} && npm install")
    jobs = render_jobs(items, preds)
    with tempfile.TemporaryDirectory() as d:
        jp, op = Path(d) / "jobs.jsonl", Path(d) / "results.jsonl"
        jp.write_text("".join(json.dumps(j) + "\n" for j in jobs), encoding="utf-8")
        r = subprocess.run([node, "render.mjs", str(jp), str(op)], cwd=hd, capture_output=True, text=True, timeout=timeout)
        if r.returncode != 0 or not op.exists():
            raise RuntimeError(f"render harness failed: {(r.stderr or r.stdout)[-400:]}")
        results = [json.loads(l) for l in op.read_text(encoding="utf-8").splitlines() if l.strip()]
    return {x["id"]: x for x in results}


def load_items(path):
    return load_jsonl(path)
