# tinymoe

A hobby lab for building a tiny mixture-of-experts language model from separately
trained experts on one RTX 3080, with a grammar corrector as the test case. It
lives in its own folder and is independent of the rest of this repository.
The agreed plan is in `docs/PLAN.md`.

## Status

| Step | State |
|---|---|
| Benchmark (metrics, splits, test lock, paired comparison) | done, `docs/BENCHMARK.md` |
| Memory benchmark (needle in a haystack: depth, several needles, chains) | done, `docs/BENCHMARK.md` section 9 |
| Reasoning benchmark (multi-step problems; difficulty is the number of steps) | done, `docs/BENCHMARK.md` section 10 |
| Tool-calling benchmark (pick the tool, arguments, chains, NONE) | done, `docs/BENCHMARK.md` section 11 |
| Next.js benchmark (write App Router files; static checks plus an optional React render tier) | done, `docs/BENCHMARK.md` section 12 |
| Translation benchmark (English with French, Spanish, Dutch, German; grammar phenomena) | done, `docs/BENCHMARK.md` section 13; tables not yet reviewed by a native speaker |
| Grammar error generator and dataset builder | done on a demo corpus; needs a real clean-sentence corpus and your review of samples |
| Time-box, checkpoint, resume and data-order skeleton | done and tested with a fake clock; model hooks not written |
| Web UI (review samples, compare results, watch a run, roadmap, plan path, kanban board, flowcharts) | done, `ui/index.html`; same plan in `docs/ROADMAP.md` |
| Tokenizer, fp16 24M model, training script | not started; waiting for "go". Target: Windows, RTX 3080, you run it (`setup.ps1`, `run.ps1`) |
| Ternary model, looping, n-gram memory, sleep, MoE | not started |

Everything so far is standard-library Python and runs without a GPU. The one optional
exception is the Next.js render tier, which needs Node and `npm install` in `tools/nextrender`.

## Run it on a model

`run_benchmarks.ps1` (Windows) or `python -m tinymoe.bench suite --model NAME` runs the fixed benchmark
items against a model served by Ollama or any OpenAI-style server, scores them, and writes score files
the UI loads. See `docs/USING_THE_BENCHMARK.md`. `run_ui.ps1` opens the lab with a Run tab
(start, retry and stop runs from the browser).

## Quick start

```bash
cd tinymoe
export PYTHONPATH=src
python -m unittest discover -s tests
python -m tinymoe.bench --help        # run and suite use a real model; score predictions, split, lock, compare, memory, reasoning, tool-calling, Next.js and translation tests
python -m tinymoe.data build --clean tests/fixtures/clean_demo.txt --out-dir /tmp/demo
python -m tinymoe.data inspect --data /tmp/demo/train.jsonl --n 30
```

## Web UI

Open `ui/index.html` in any browser. No server and no install: it is one file.

| View | What it does |
|---|---|
| Review | Step through generated mistakes with the diff highlighted; mark each pair good, ambiguous or bad with `g`, `a`, `b`; see which error types need rewriting; export your verdicts. |
| Results | Load `bench score --out-json` files; compare runs with 95% intervals and the same paired verdict rule as the command line. |
| Memory | Load `bench memory-score --out-json` files: recall by length and depth, several needles, the chain grid, and an inspector that shows where each hidden fact sits. |
| Reasoning | Load `bench reasoning-score --out-json` files: accuracy against the number of steps with a chance line, steps solved, tokens per correct answer, and an inspector showing gold steps next to the model's. |
| Tool calling | Load `bench toolcall-score --out-json` files: routing as the catalog grows, arguments, chains, NONE handling, and an inspector that shows the exact prompt the model sees. |
| Next.js | Load `bench nextjs-score --out-json` files: pass rate, which check families fail, pass rate as requirements are added, and an inspector with every check marked pass or fail. |
| Translation | Load `bench translate-score --out-json` files: exact match and chrF by language and direction, which grammar fails, and an inspector with word-level differences from the reference. |
| Training | Load the log from `run_training(..., log=JsonlLog(path))`: loss, learning rate, time-box, checkpoints. |
| Roadmap | Stages, gates, milestones, and the four inputs that wait on you. |
| Plan | Path to slice 0, a kanban board you can drag cards on, and flowcharts of how a question is answered and of the build order with its gates. |

It opens with demo data (invented sentences; baseline scores and a simulated run
produced by the real tools). Files you load are read in the browser and never
uploaded. It has no model or training in it, and `tests/test_ui_contract.py` keeps
its embedded data in step with the Python tools.

## Layout

```
src/tinymoe/bench/   scorer: text stats data metrics compare report cli, memory.py (needle in a haystack), reasoning.py (multi-step problems), toolcall.py (tool calling), nextjs.py (Next.js tasks), translate.py (translation)
src/tinymoe/data/    errors.py (error generator), grammar.py (dataset builder), cli
src/tinymoe/train/   timebox.py ckpt.py shuffle.py loop.py (resumable training driver)
ui/                  index.html (the web UI, one self-contained file)
tools/nextrender/    optional Node render harness for the Next.js benchmark (npm install once)
tests/               unit and end-to-end tests; fixtures use invented sentences
docs/                PLAN.md, BENCHMARK.md, eval_data_template.jsonl
results/             results matrix CSVs (tracked)
data/                private data, git-ignored
```

## Rules for every training run

Short throughput benchmark first; steps computed from measured tokens/s for a
~50 minute budget; stop on a wall-clock deadline; checkpoint every ~5 minutes
(model, optimizer, step, RNG, data position) with automatic resume; learning-rate
schedule tied to progress. `src/tinymoe/train/` implements the control flow and
`tests/test_train.py` proves that a crash and resume reproduces an uninterrupted run.

## Known limits of the synthetic data

- Rules fire only where the corrupted text is clearly wrong, so the original is the
  one right answer, but some pairs are still arguable.
- Error types that apply to almost any sentence (typos, articles) are
  over-represented compared with narrow ones (word order); `stats.json` reports each
  type's actual share against its target.
- Identity pairs (input equals gold) are added at most once per sentence, so with
  many variants per sentence their share falls below the target.
- L1-specific mistakes are not built in. Add them with `--rules` from general error
  lists, never from your own test sentences.
