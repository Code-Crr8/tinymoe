// Usage: node render.mjs <jobs.jsonl> <results.jsonl>
// Each job: {id, kind, expected_path, files: {path: code}, context: [{path, code}], render: {props, pathname, fetch}}
// Each result: {id, ok, stage?, error?, html?, json?, status?, metadata?, fetched?}
import { build } from "esbuild";
import fs from "node:fs";
import path from "node:path";
import { fileURLToPath, pathToFileURL } from "node:url";
import React from "react";
import { renderToStaticMarkup } from "react-dom/server";

const here = path.dirname(fileURLToPath(import.meta.url));
const [jobsPath, outPath] = process.argv.slice(2);
if (!jobsPath || !outPath) {
  console.error("usage: node render.mjs <jobs.jsonl> <results.jsonl>");
  process.exit(2);
}

const work = path.join(here, ".work");
fs.mkdirSync(path.join(work, "stubs"), { recursive: true });
const STUBS = {
  "next/link": `import React from "react"; export default function Link({ href, children, ...rest }) { return React.createElement("a", { href, ...rest }, children); }`,
  "next/image": `import React from "react"; export default function Image({ src, alt, width, height, ...rest }) { return React.createElement("img", { src, alt, width, height, ...rest }); }`,
  "next/navigation": `export const usePathname = () => globalThis.__PATHNAME__ ?? "/"; export const useRouter = () => ({ push() {}, replace() {}, back() {}, refresh() {} }); export const useSearchParams = () => new URLSearchParams(); export const useParams = () => ({}); export const notFound = () => { throw new Error("NEXT_NOT_FOUND"); };`,
};
const alias = {};
for (const [name, src] of Object.entries(STUBS)) {
  const file = path.join(work, "stubs", name.replace("/", "-") + ".mjs");
  fs.writeFileSync(file, src);
  alias[name] = file;
}

const decode = (v) => {
  if (v && typeof v === "object") {
    if ("$promise" in v) return Promise.resolve(v.$promise);
    if ("$text" in v) return v.$text;
    if ("$error" in v) return new Error(v.$error);
    if ("$fn" in v) return () => {};
    return Object.fromEntries(Object.entries(v).map(([k, x]) => [k, decode(x)]));
  }
  return v;
};
const write = (dir, rel, code) => {
  const file = path.join(dir, rel);
  fs.mkdirSync(path.dirname(file), { recursive: true });
  fs.writeFileSync(file, code);
};

const jobs = fs.readFileSync(jobsPath, "utf8").split("\n").filter(Boolean).map((l) => JSON.parse(l));
const out = [];
for (const job of jobs) {
  const fail = (stage, e) => out.push({ id: job.id, ok: false, stage, error: String(e?.errors?.[0]?.text ?? e?.message ?? e).slice(0, 300) });
  const dir = path.join(work, job.id);
  fs.rmSync(dir, { recursive: true, force: true });
  fs.mkdirSync(dir, { recursive: true });
  for (const c of job.context || []) write(dir, c.path, c.code);
  for (const [p, code] of Object.entries(job.files || {})) write(dir, p, code);
  write(dir, "tsconfig.json", JSON.stringify({ compilerOptions: { jsx: "react-jsx", baseUrl: ".", paths: { "@/*": ["./*"] } } }));
  const entry = path.join(dir, job.expected_path);
  if (!fs.existsSync(entry)) { fail("missing", "expected file was not produced"); continue; }
  const bundle = path.join(dir, "out.mjs");
  try {
    await build({
      entryPoints: [entry], outfile: bundle, bundle: true, format: "esm", platform: "node", jsx: "automatic", alias,
      external: ["react", "react-dom", "react/jsx-runtime", "react/jsx-dev-runtime"],
      tsconfig: path.join(dir, "tsconfig.json"), logLevel: "silent",
    });
  } catch (e) { fail("transpile", e); continue; }

  const r = job.render || {};
  globalThis.__PATHNAME__ = r.pathname || "/";
  const fetched = [];
  const realFetch = globalThis.fetch;
  if (r.fetch) {
    globalThis.fetch = async (url) => { fetched.push(String(url)); return { ok: true, status: 200, json: async () => r.fetch.json, text: async () => JSON.stringify(r.fetch.json) }; };
  }
  try {
    const mod = await import(pathToFileURL(bundle).href + "?t=" + Date.now());
    if (job.kind === "route-handler") {
      if (typeof mod.GET !== "function") throw new Error("no GET export");
      const res = await mod.GET(new Request("http://localhost/api"));
      out.push({ id: job.id, ok: true, status: res.status, json: await res.json() });
    } else {
      const Comp = mod.default;
      if (typeof Comp !== "function") throw new Error("no default component export");
      const props = decode(r.props || {});
      const isAsync = Comp.constructor.name === "AsyncFunction";
      const html = isAsync ? renderToStaticMarkup(await Comp(props)) : renderToStaticMarkup(React.createElement(Comp, props));
      out.push({ id: job.id, ok: true, html, metadata: mod.metadata ?? null, fetched });
    }
  } catch (e) { fail("render", e); }
  finally { globalThis.fetch = realFetch; }
}
fs.writeFileSync(outPath, out.map((o) => JSON.stringify(o)).join("\n") + "\n");
