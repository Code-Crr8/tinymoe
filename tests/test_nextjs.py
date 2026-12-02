import contextlib
import io
import json
import re
import shutil
import tempfile
import unittest
from pathlib import Path

from tinymoe.bench import data as D
from tinymoe.bench import nextjs as N
from tinymoe.bench.cli import main as bench_main

VALID_TSX = '''"use client";
import { useState } from "react";
// a comment with ( unbalanced
/* and { another */
export default function Page({ params }: { params: Promise<{ slug: string }> }) {
  const [n, setN] = useState<number>(0);
  const label = n > 1 ? "many (really)" : `one ${n}`;
  return (
    <main className="a">
      <p>Don't worry (really)</p>
      <button onClick={() => setN(n + 1)}>Add</button>
      <br />
    </main>
  );
}
'''


def one(kind="static-page", extras=0, i=0, seed=0):
    return N.build_item(kind, extras, i, seed)


def score_one(item, output):
    return N.score_nextjs([item], {item["id"]: {"id": item["id"], "output": output}})["rows"][0]


def failed(row):
    return {c["id"] for c in row["checks"] if not c["passed"]}


class ScanTests(unittest.TestCase):
    def test_mask_removes_comments_and_blanks_strings(self):
        m = N.mask('x = "(" // c (\ny = 1 /* { */ + 2')
        self.assertNotIn("c (", m)
        self.assertNotIn("{", m)
        self.assertIn('x = ""', m)
        self.assertIn("y = 1", m)
        self.assertEqual(N.mask('a = "keep me"', keep_strings=True), 'a = "keep me"')
        self.assertEqual(N.mask("`a ${b} c`"), "``")

    def test_a_lone_apostrophe_in_jsx_text_is_not_a_string(self):
        self.assertTrue(N.brackets_balanced("<p>Don't (stop)</p>"))
        self.assertTrue(N.brackets_balanced("<p>It's {x} and it's (fine)</p>"))

    def test_bracket_balance(self):
        self.assertTrue(N.brackets_balanced(VALID_TSX))
        self.assertFalse(N.brackets_balanced("function f( { return 1; }"))
        self.assertFalse(N.brackets_balanced("const a = [1, 2;"))
        self.assertFalse(N.brackets_balanced("}"))
        self.assertTrue(N.brackets_balanced('const s = "(";'))  # a bracket inside a string is not a bracket

    def test_jsx_balance(self):
        self.assertTrue(N.jsx_balanced(VALID_TSX))
        self.assertTrue(N.jsx_balanced("<><div><p>hi</p><br /></div></>"))
        self.assertTrue(N.jsx_balanced("const x: Array<string> = useState<number>(0);"))
        self.assertTrue(N.jsx_balanced("type P = { params: Promise<{ slug: string }> };"))
        self.assertTrue(N.jsx_balanced('<Link href="/" className={a > b ? "x" : "y"}>go</Link>'))
        self.assertFalse(N.jsx_balanced("<div><p>hi</div>"))
        self.assertFalse(N.jsx_balanced("<div><p>hi</p>"))
        self.assertFalse(N.jsx_balanced("<div></div></div>"))
        self.assertFalse(N.jsx_balanced("<div><br></div>"))  # JSX needs <br />
        # self-closing tags with arrow functions in their attributes, and tags inside expressions
        self.assertTrue(N.jsx_balanced('const A = () => (<div><Image src={x} onLoad={() => f()} /><ul>{xs.map((x) => (<li key={x}>{x}</li>))}</ul></div>);'))
        self.assertFalse(N.jsx_balanced('const A = () => (<ul>{xs.map((x) => (<li key={x}>{x}</ul>))}</ul>);'))
        # JSX inside a function body is checked (braces of the body must not hide it)
        self.assertFalse(N.jsx_balanced("export default function P() {\n  return (\n    <main>\n      <ul>\n    </main>\n  );\n}\n"))
        self.assertTrue(N.jsx_balanced("if (a < b) { x = a < b ? 1 : 2; }"))  # comparisons are not tags
        self.assertTrue(N.jsx_balanced("<h1>About us</h1><p>x</p>"))  # a closing tag right after text

    def test_placeholders_and_fences_break_syntax_sanity(self):
        self.assertFalse(N.syntax_ok("export default function A() {\n  // ...rest of the code\n}\n"))
        self.assertFalse(N.syntax_ok("```tsx\nexport default function A() {}\n```"))
        self.assertTrue(N.syntax_ok("export default function A() {\n  // return a number\n  return 1;\n}\n"))
        self.assertFalse(N.syntax_ok("   "))

    def test_parse_imports(self):
        code = ('import Link from "next/link";\nimport { useState, useEffect as e } from "react";\n'
                "import Def, { a, b } from '../x';\nimport type { Metadata } from \"next\";\nimport * as ns from \"lib\";\n")
        ims = {i["module"]: i for i in N.parse_imports(code)}
        self.assertEqual(ims["next/link"]["default"], "Link")
        self.assertEqual(ims["react"]["names"], ["useState", "useEffect"])
        self.assertEqual((ims["../x"]["default"], ims["../x"]["names"]), ("Def", ["a", "b"]))
        self.assertTrue(ims["next"]["type"])
        self.assertIsNone(ims["lib"]["default"])

    def test_client_directive_position(self):
        self.assertTrue(N.has_client_directive('"use client";\nimport x from "y";'))
        self.assertTrue(N.has_client_directive("'use client'\nexport default 1"))
        self.assertTrue(N.has_client_directive('// note\n/* more */\n\n"use client";\n'))
        self.assertFalse(N.has_client_directive('import x from "y";\n"use client";'))
        self.assertFalse(N.has_client_directive('const s = "use client";'))

    def test_parse_files(self):
        out, info = N.parse_files("// file: app/a/page.tsx\nA\n// file: ./components/B.tsx\nB\n")
        self.assertEqual(set(out), {"app/a/page.tsx", "components/B.tsx"})
        self.assertEqual((info["markers"], info["fences"]), (2, False))
        out, info = N.parse_files("```tsx\n// file: /app/p.tsx\ncode\n```")
        self.assertEqual(list(out), ["app/p.tsx"])
        self.assertTrue(info["fences"])
        out, info = N.parse_files("/* file: app/x.ts */\nX")
        self.assertEqual(list(out), ["app/x.ts"])
        out, info = N.parse_files("export default function A() {}\n")
        self.assertEqual(list(out), ["<unmarked>"])
        self.assertTrue(info["unmarked"])
        self.assertEqual(N.parse_files("")[0], {})

    def test_default_and_named_exports(self):
        self.assertTrue(N.has_default_export("export default function Page() {}"))
        self.assertTrue(N.has_default_export("export default async function Page() {}", True))
        self.assertFalse(N.has_default_export("export default function Page() {}", True))
        self.assertFalse(N.has_default_export("export default async function Page() {}", False))
        self.assertTrue(N.has_default_export("export default () => <div />;"))
        self.assertTrue(N.has_default_export("const P = async () => {};\nexport default P;", True))
        self.assertFalse(N.has_default_export("// export default function A() {}"))
        self.assertFalse(N.has_default_export("export function A() {}"))
        self.assertTrue(N.has_named_export("export async function GET() {}", "GET"))
        self.assertTrue(N.has_named_export("export const GET = async () => {};", "GET"))
        self.assertFalse(N.has_named_export("// export function GET() {}", "GET"))


class GenerateTests(unittest.TestCase):
    def setUp(self):
        self.items = N.generate(n=4, seed=1)

    def test_counts_ids_determinism(self):
        want = 5 * 4 * 4 + 4 * 4  # five page-like kinds x four extras x n, four others x n
        self.assertEqual(len(self.items), want)
        self.assertEqual(len({i["id"] for i in self.items}), len(self.items))
        self.assertEqual(N.generate(n=4, seed=1), self.items)
        self.assertNotEqual([i["spec"] for i in N.generate(n=4, seed=2)], [i["spec"] for i in self.items])

    def test_every_reference_solution_passes_every_static_check(self):
        big = N.generate(n=30, seed=9)  # generate() raises if one does not; checked again here
        preds = {i["id"]: {"id": i["id"], "output": i["solution"]} for i in big}
        s = N.score_nextjs(big, preds)
        self.assertEqual(s["pass"]["rate"], 1.0)
        self.assertEqual(s["syntax_ok"]["rate"], 1.0)

    def test_extras_add_requirements(self):
        by = {}
        for i in self.items:
            if i["kind"] in N.PAGE_LIKE:
                by.setdefault(i["extras"], []).append(i["n_checks"])
        means = {k: sum(v) / len(v) for k, v in by.items()}
        self.assertTrue(means[0] < means[1] < means[2] < means[3], means)
        for i in self.items:
            if i["kind"] not in N.PAGE_LIKE:
                self.assertEqual(i["extras"], 0)

    def test_paths_prompts_and_context(self):
        for i in self.items:
            self.assertTrue(i["solution"].startswith(f"// file: {i['expected_path']}\n"))
            self.assertEqual(i["checks"][0]["path"], i["expected_path"])
            self.assertIn(i["spec"], i["prompt"])
            self.assertIn("Next.js 16", i["prompt"])
            self.assertTrue(i["prompt"].rstrip().endswith("no other text."))
            self.assertTrue(i["expected_path"].endswith((".tsx", ".ts")))
        ue = next(i for i in self.items if i["kind"] == "use-existing")
        self.assertEqual(ue["context"][0]["path"], "components/Button.tsx")
        self.assertIn("// file: components/Button.tsx", ue["prompt"])

    def test_dynamic_route_tasks_pin_the_next_16_params_convention(self):
        for i in self.items:
            if i["kind"] == "dynamic-route":
                self.assertIn("params are a Promise", i["spec"])
                self.assertRegex(i["expected_path"], r"^app/\w+/\[slug\]/page\.tsx$")

    def test_validation(self):
        with self.assertRaises(ValueError):
            N.generate(kinds=("static-page", "blog"))


class MutationTests(unittest.TestCase):
    """Break one reference solution in one way; the matching check must fail."""

    def sol(self, item):
        return item["solution"]

    def test_static_page(self):
        it = one("static-page", 0)
        s = self.sol(it)
        self.assertEqual(failed(score_one(it, s.replace('import Link from "next/link";\n', ""))), {"import_link"})
        r = score_one(it, s.replace('<Link href="/">Back to home</Link>', '<a href="/">Back to home</a>'))
        self.assertEqual(failed(r), {"link", "no_anchor"})
        self.assertEqual(failed(score_one(it, s.replace("import Link", '"use client";\nimport Link', 1))), {"client"})
        self.assertEqual(failed(score_one(it, s.replace(f"// file: {it['expected_path']}", "// file: app/other/page.tsx"))), {"path"})
        first_item = re.search(r'const items = \["([^"]+)"', s).group(1)
        r = score_one(it, s.replace(f'"{first_item}", ', ""))
        self.assertIn("item_0", failed(r))

    def test_client_counter(self):
        it = one("client-counter", 0)
        s = self.sol(it)
        self.assertEqual(failed(score_one(it, s.replace('"use client";\n\n', ""))), {"client"})
        self.assertIn("import_state", failed(score_one(it, s.replace('import { useState } from "react";\n', ""))))

    def test_dynamic_route(self):
        it = one("dynamic-route", 0)
        s = self.sol(it)
        self.assertIn("await_params", failed(score_one(it, s.replace("await params", "params"))))
        self.assertIn("default_export", failed(score_one(it, s.replace("export default async function", "export default function"))))
        self.assertIn("params_type", failed(score_one(it, s.replace("Promise<{ slug: string }>", "{ slug: string }"))))

    def test_route_handler(self):
        it = one("route-handler", 0)
        s = self.sol(it)
        self.assertIn("no_default", failed(score_one(it, s + "\nexport default function handler() {}\n")))
        legacy = s.replace("export async function GET() {\n  return Response.json(", "export default function handler(req, res) {\n  return res.json(")
        self.assertTrue({"get_export", "no_default", "json_call", "no_pages_api"} <= failed(score_one(it, legacy)))
        key = next(c["id"] for c in it["checks"] if c["id"].startswith("key_"))
        k = key[4:]
        self.assertIn(key, failed(score_one(it, re.sub(rf"\b{k}:", f"{k}_x:", s))))

    def test_layout_metadata(self):
        it = one("layout-metadata", 0)
        s = self.sol(it)
        self.assertIn("metadata", failed(score_one(it, s.replace("export const metadata", "const metadata"))))
        self.assertIn("html_lang", failed(score_one(it, re.sub(r'lang="\w+"', 'lang="zz"', s))))
        self.assertIn("no_head", failed(score_one(it, s.replace("<body>", "<Head></Head><body>"))))

    def test_server_fetch(self):
        it = one("server-fetch", 0)
        s = self.sol(it)
        self.assertIn("no_client", failed(score_one(it, s.replace("const res", "useEffect(() => {}, []);\n  const res"))))
        self.assertIn("fetch", failed(score_one(it, s.replace("api.example.com", "other.example.org"))))
        self.assertIn("map", failed(score_one(it, s.replace(" key={item.id}", ""))))

    def test_error_boundary(self):
        it = one("error-boundary", 0)
        s = self.sol(it)
        self.assertEqual(failed(score_one(it, s.replace('"use client";\n\n', ""))), {"client"})
        self.assertIn("calls_reset", failed(score_one(it, s.replace("reset()", "console.log(1)"))))
        self.assertIn("props", failed(score_one(it, s.replace("{ error, reset }", "props"))))

    def test_nav_active(self):
        it = one("nav-active", 0)
        s = self.sol(it)
        r = score_one(it, s.replace("next/navigation", "next/router"))
        self.assertTrue({"import_pathname", "no_router"} <= failed(r))
        self.assertIn("active", failed(score_one(it, s.replace('"active"', '"on"'))))

    def test_use_existing(self):
        it = one("use-existing", 0)
        s = self.sol(it)
        inline = s.replace('import Button from "@/components/Button";\n', "function Button({ children }: { children: React.ReactNode }) {\n  return <button>{children}</button>;\n}\n")
        self.assertTrue({"import_button", "no_redefine"} <= failed(score_one(it, inline)))
        relative = s.replace("@/components/Button", "../../components/Button")
        self.assertEqual(failed(score_one(it, relative)), set())  # a relative import is also fine

    def test_truncated_and_unbalanced_code_fails_syntax(self):
        it = one("static-page", 2)
        s = self.sol(it)
        self.assertIn("syntax", failed(score_one(it, s[:-40])))
        self.assertIn("syntax", failed(score_one(it, s.replace("</ul>", ""))))
        self.assertIn("syntax", failed(score_one(it, s.replace("export default function Page() {", "export default function Page() {\n  // TODO implement"))))

    def test_extras_are_checked(self):
        it = one("static-page", 3)
        s = self.sol(it)
        ids = {c["id"] for c in it["checks"]}
        self.assertTrue({"main_class", "h2", "footer"} <= ids)
        self.assertEqual(failed(score_one(it, re.sub(r"<footer>.*?</footer>", "", s, flags=re.S))), {"footer"})
        self.assertEqual(failed(score_one(it, re.sub(r"<h2>.*?</h2>", "", s, flags=re.S))), {"h2"})

    def test_format_handling(self):
        it = one("static-page", 0)
        s = self.sol(it)
        fenced = score_one(it, "```tsx\n" + s + "```")
        self.assertEqual((fenced["pass"], fenced["format_ok"], fenced["fences"]), (1, 0, 1))  # reported, not failed
        body = s.split("\n", 1)[1]
        unmarked = score_one(it, body)
        self.assertEqual(failed(unmarked), {"path"})  # content is right, the file name was not given
        self.assertGreater(unmarked["fraction"], 0.9)
        extra = score_one(it, s + "// file: app/junk.ts\nexport const x = 1;\n")
        self.assertEqual((extra["pass"], extra["n_files"]), (1, 2))  # extra files are ignored


class ScoreTests(unittest.TestCase):
    def setUp(self):
        self.items = N.generate(n=3, seed=4)

    def preds(self, kind):
        return {p["id"]: p for p in N.baseline_preds(self.items, kind)}

    def test_baselines(self):
        o = N.score_nextjs(self.items, self.preds("oracle"))
        self.assertEqual((o["pass"]["rate"], o["mean_fraction"], o["format_ok"]["rate"]), (1.0, 1.0, 1.0))
        e = N.score_nextjs(self.items, self.preds("empty"))
        self.assertEqual((e["pass"]["rate"], e["mean_fraction"]), (0.0, 0.0))
        m = N.score_nextjs(self.items, self.preds("minimal"))
        self.assertEqual(m["pass"]["rate"], 0.0)
        self.assertTrue(0.2 < m["mean_fraction"] < 0.7)
        lg = N.score_nextjs(self.items, self.preds("legacy"))
        self.assertTrue(0.0 < lg["pass"]["rate"] < 0.5)
        self.assertLess(lg["by_family"]["directive"]["rate"], 1.0)
        self.assertEqual(lg["by_family"]["content"]["rate"], 1.0)  # legacy habits change APIs, not wording

    def test_breakdowns(self):
        s = N.score_nextjs(self.items, self.preds("oracle"))
        self.assertEqual(set(s["by_kind"]), set(N.KINDS))
        self.assertEqual(set(s["by_extras"]), {"0", "1", "2", "3"})
        self.assertTrue({"path", "export", "directive", "imports", "content", "structure", "patterns", "syntax"} <= set(s["by_family"]))
        self.assertIsNone(s["render_pass"])

    def test_missing_predictions(self):
        preds = self.preds("oracle")
        preds.pop(self.items[0]["id"])
        with self.assertRaises(ValueError):
            N.score_nextjs(self.items, preds)
        self.assertEqual(N.score_nextjs(self.items, preds, allow_missing=True)["n_missing"], 1)

    def test_compare(self):
        a = N.score_nextjs(self.items, self.preds("oracle"))
        b = N.score_nextjs(self.items, self.preds("minimal"))
        self.assertEqual(N.compare_nextjs(a, b)["verdict"], "A_better")
        self.assertEqual(N.compare_nextjs(a, a)["verdict"], "inconclusive")
        other = N.generate(n=3, seed=99)
        c = N.score_nextjs(other, {p["id"]: p for p in N.baseline_preds(other, "oracle")})
        with self.assertRaises(ValueError):
            N.compare_nextjs(a, c)

    def test_render_result_evaluation_without_node(self):
        it = one("server-fetch", 0)
        names = [e["text"] for e in it["render"]["expect"] if e["type"] == "contains"]
        good = {"ok": True, "html": "<ul>" + "".join(f"<li>{n[4:-5]}</li>" for n in names) + "</ul>", "fetched": [it["render"]["fetch"]["url"]]}
        res = N._eval_render(it, good)
        self.assertTrue(all(r["passed"] for r in res), [r for r in res if not r["passed"]])
        bad = N._eval_render(it, {"ok": False, "error": "SyntaxError: boom"})
        self.assertFalse(any(r["passed"] for r in bad))
        self.assertIn("boom", bad[0]["detail"])
        self.assertFalse(any(r["passed"] for r in N._eval_render(it, None)))
        rh = one("route-handler", 0)
        body = next(e["value"] for e in rh["render"]["expect"] if e["type"] == "json_equals")
        self.assertTrue(all(r["passed"] for r in N._eval_render(rh, {"ok": True, "json": body, "status": 200})))
        self.assertFalse(all(r["passed"] for r in N._eval_render(rh, {"ok": True, "json": {"x": 1}, "status": 200})))

    def test_render_jobs_map_an_unmarked_reply_to_the_expected_file(self):
        it = one("static-page", 0)
        body = it["solution"].split("\n", 1)[1]
        jobs = N.render_jobs([it], {it["id"]: {"id": it["id"], "output": body}})
        self.assertEqual(list(jobs[0]["files"]), [it["expected_path"]])


@unittest.skipUnless(N.render_available(), "render tier not installed (cd tools/nextrender && npm install)")
class RenderTierTests(unittest.TestCase):
    def test_reference_solutions_render_and_pass_every_expectation(self):
        items = N.generate(n=2, seed=6)
        preds = {i["id"]: {"id": i["id"], "output": i["solution"]} for i in items}
        res = N.run_render(items, preds)
        s = N.score_nextjs(items, preds, render=res)
        bad = [(r["id"], c["desc"]) for r in s["rows"] for c in r["checks"] if not c["passed"]]
        self.assertEqual(bad, [])
        self.assertEqual((s["pass"]["rate"], s["render_pass"]["rate"]), (1.0, 1.0))

    def test_broken_syntax_is_reported_as_a_transpile_failure(self):
        it = one("static-page", 0)
        broken = it["solution"].replace("</ul>", "")
        res = N.run_render([it], {it["id"]: {"id": it["id"], "output": broken}})[it["id"]]
        self.assertFalse(res["ok"])
        self.assertEqual(res["stage"], "transpile")

    def test_a_missing_file_and_a_non_component_are_reported(self):
        it = one("static-page", 0)
        two = "// file: app/a/page.tsx\nexport default function A() { return null; }\n// file: app/b/page.tsx\nexport default function B() { return null; }\n"
        res = N.run_render([it], {it["id"]: {"id": it["id"], "output": two}})[it["id"]]
        self.assertEqual((res["ok"], res["stage"]), (False, "missing"))  # several files, none at the expected path
        one_file = "// file: app/else/page.tsx\nexport default function A() { return <p>hi</p>; }\n"
        res = N.run_render([it], {it["id"]: {"id": it["id"], "output": one_file}})[it["id"]]
        self.assertTrue(res["ok"])  # a sole file is rendered even at the wrong path
        res = N.run_render([it], {it["id"]: {"id": it["id"], "output": f"// file: {it['expected_path']}\nexport const x = 1;\n"}})[it["id"]]
        self.assertEqual((res["ok"], res["stage"]), (False, "render"))

    def test_legacy_habits_fail_where_they_should(self):
        items = N.generate(kinds=("dynamic-route", "nav-active", "client-counter"), n=2, seed=6)
        preds = {p["id"]: p for p in N.baseline_preds(items, "legacy")}
        s = N.score_nextjs(items, preds, render=N.run_render(items, preds))
        self.assertEqual(s["pass"]["rate"], 0.0)
        self.assertLess(s["render_pass"]["rate"], 1.0)


class NextjsCliTests(unittest.TestCase):
    def setUp(self):
        self.tmp = Path(tempfile.mkdtemp())
        self.addCleanup(shutil.rmtree, self.tmp, ignore_errors=True)

    def run_cli(self, *argv):
        out = io.StringIO()
        with contextlib.redirect_stdout(out):
            code = bench_main(list(argv))
        return code, out.getvalue()

    def test_static_end_to_end(self):
        items = self.tmp / "i.jsonl"
        code, out = self.run_cli("nextjs-gen", "--out", str(items), "--n", "1", "--extras", "0", "2")
        self.assertEqual(code, 0)
        for kind in ("oracle", "minimal"):
            self.run_cli("nextjs-baseline", "--items", str(items), "--kind", kind, "--out", str(self.tmp / f"{kind}.jsonl"))
            code, out = self.run_cli("nextjs-score", "--items", str(items), "--pred", str(self.tmp / f"{kind}.jsonl"),
                                     "--run-id", kind, "--out-json", str(self.tmp / f"{kind}.json"))
            self.assertEqual(code, 0)
            self.assertIn("pass@1", out)
        code, out = self.run_cli("nextjs-compare", "--a", str(self.tmp / "oracle.json"), "--b", str(self.tmp / "minimal.json"))
        self.assertEqual((code, "A_better" in out), (0, True))
        j = json.loads((self.tmp / "oracle.json").read_text())
        self.assertEqual(j["meta"]["items_sha256"], D.sha256_file(items))
        self.assertTrue({"rows", "pass", "by_kind", "by_family", "by_extras"} <= set(j))

    @unittest.skipUnless(N.render_available(), "render tier not installed")
    def test_render_end_to_end(self):
        items = self.tmp / "i.jsonl"
        self.run_cli("nextjs-gen", "--out", str(items), "--n", "1", "--extras", "0")
        self.run_cli("nextjs-baseline", "--items", str(items), "--kind", "oracle", "--out", str(self.tmp / "p.jsonl"))
        code, out = self.run_cli("nextjs-render", "--items", str(items), "--pred", str(self.tmp / "p.jsonl"), "--out", str(self.tmp / "r.jsonl"))
        self.assertEqual(code, 0)
        code, out = self.run_cli("nextjs-score", "--items", str(items), "--pred", str(self.tmp / "p.jsonl"),
                                 "--render", str(self.tmp / "r.jsonl"), "--out-json", str(self.tmp / "s.json"))
        self.assertIn("render checks pass", out)
        self.assertEqual(json.loads((self.tmp / "s.json").read_text())["render_pass"]["rate"], 1.0)

    def test_compare_rejects_different_item_files(self):
        for name, seed in (("a", "0"), ("b", "1")):
            items = self.tmp / f"{name}.jsonl"
            self.run_cli("nextjs-gen", "--out", str(items), "--n", "1", "--extras", "0", "--seed", seed)
            self.run_cli("nextjs-baseline", "--items", str(items), "--kind", "oracle", "--out", str(self.tmp / f"{name}.p"))
            self.run_cli("nextjs-score", "--items", str(items), "--pred", str(self.tmp / f"{name}.p"), "--out-json", str(self.tmp / f"{name}.json"))
        code, out = self.run_cli("nextjs-compare", "--a", str(self.tmp / "a.json"), "--b", str(self.tmp / "b.json"))
        self.assertEqual(code, 1)
        self.assertIn("different item files", out)


if __name__ == "__main__":
    unittest.main()
