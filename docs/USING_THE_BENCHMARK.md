# Using the benchmark on a real model

You give it a model that runs on your PC; it asks the model the same fixed questions every
time, scores the answers, and writes files the web UI can open. Standard-library Python only.
Tested here only against a fake local server that answers perfectly, not against a real model
and not on Windows, so expect a first-run hiccup or two and tell me what it says.

## What it measures

| Benchmark | Asks the model to | Items in the small run |
|---|---|---|
| translate | translate English with Dutch, French, Spanish and German, both ways | 192 |
| reasoning | solve multi-step problems (totals, variables, ordering, rules) | 96 |
| memory | find a fact hidden in a longer text (needle in a haystack) | 120 |
| toolcall | pick the right tool and fill its arguments, or say none fits | 160 steps |
| nextjs | write a Next.js 16 App Router file (the slowest: long answers) | 24 |

Grammar correction needs your own sentences; see the last section. Details of each benchmark
are in `docs/BENCHMARK.md`.

## One-time setup (Windows)

1. Install **Python 3.10 or newer** from python.org and tick "Add python.exe to PATH".
2. Install **Ollama** from ollama.com, then pull a model in PowerShell:
   ```powershell
   ollama pull <model-tag>
   ```
   Check the exact tag on ollama.com/library (for Gemma 3n E4B I believe it is `gemma3n:e4b`,
   but I have not verified it).
3. Unzip `tinymoe-benchmark.zip`, open PowerShell in that folder.
   If PowerShell refuses to run the script: `Set-ExecutionPolicy -Scope Process Bypass`.

## Run it from the web page (Run tab)

```powershell
.un_ui.ps1
```

This opens the lab in your browser (at http://localhost:8765) with a **Run** tab: server
address, API key (typed in the page, kept in memory only, never saved), model (the "List
models" button fills it in), run name, size, items per benchmark, and which benchmarks.
**Start** runs it, **Retry (resume)** continues after a stop or error without asking again for
finished items, **Fresh run** deletes that run's answers and starts over, **Stop** stops after
the current item. When a run finishes, its results are loaded into the other tabs. The helper
listens on this computer only. Opening `ui\index.html` as a plain file still works for browsing
results, but the Run tab needs the helper.

## Run

Try a quick check first (10 items per benchmark, a minute or two):

```powershell
.\run_benchmarks.ps1 -Model <model-tag> -Limit 10
```

Then the whole small run:

```powershell
.\run_benchmarks.ps1 -Model <model-tag>
```

Leave out the slow one while you try things: `-Only translate reasoning memory toolcall`.
`-Scale full` runs the generators' full sizes: more items, tighter intervals, a lot longer.
If a run stops (sleep, crash), run the same command again; it resumes where it left off.

## Read the results

The terminal prints one line per benchmark with a 95% interval, for example
`translate  exact match  41.7%  [35.0, 48.7]  n=192`. The files are in `results\<model>\`:
`<benchmark>.score.json` (open these in the UI) and `<benchmark>.pred.jsonl` (what the model said).

Open `ui\index.html` in a browser, go to the matching tab (Reasoning, Memory, Translation,
Tool calling, Next.js) and use "Load files". The inspector there shows each item's prompt,
the model's answer and what went wrong.

## Compare two models

Run the script for each model, then:

```powershell
$env:PYTHONPATH = "src"
python -m tinymoe.bench translate-compare --a results\modelA\translate.score.json --b results\modelB\translate.score.json
```

Every run uses the same items (fixed seeds), so the comparison is paired. Overlapping
intervals mean "cannot tell"; the verdict follows the rule in `docs/PLAN.md`.
Comparisons are only fair between runs of the same scale, and a `-Limit` run is a subset.

## Base models and instruct models

By default the prompt goes in as plain text (raw mode) with greedy decoding (temperature 0), no
chat template. That suits base models. For instruct or chat models, such as Gemma, also try
`-Chat`, which lets Ollama apply the model's own template. Chat models tend to answer in
sentences, which the scorers may mark wrong where the content is right; report which mode
you used. Do not tune prompts per model.

## Other servers (llama.cpp, LM Studio, anything OpenAI-style)

Point it at the server's address. It adds `/v1/completions` itself, and a trailing `/v1` on
the address is fine. Servers that serve one model, such as `llama-server`, accept any
`-Model` name; LM Studio and vLLM need the real model name. `-RunId` names the results folder.

```powershell
.\run_benchmarks.ps1 -Model local -Backend openai -HostUrl http://127.0.0.1:8080/v1 -RunId mymodel
```

## Limits to know

- Items are generated from rule tables and templates. A model can be good here and still
  weak on free text; use this to compare models and stages, not to rank them in general.
- The small run has wide intervals. Read the interval, not just the percentage.
- Memory prompts are a few hundred words. Ollama's window is set to 4096 tokens; a model
  with a smaller window will fail the longer ones, and that shows up as a low score.
- Nothing here sends data anywhere except to the model server you point it at.

## Your grammar sentences (optional)

Keep your own sentences in `data\eval_private\` (git-ignored) in the format of
`docs\eval_data_template.jsonl`, then:

```powershell
$env:PYTHONPATH = "src"
python -m tinymoe.bench run --items data\eval_private\dev.jsonl --out results\mymodel\grammar.pred.jsonl --model <model-tag>
python -m tinymoe.bench score --data data\eval_private\dev.jsonl --pred results\mymodel\grammar.pred.jsonl --split dev --run-id mymodel --out-json results\mymodel\grammar.score.json
```

Use the dev split to compare models; the locked test split is for final decisions only
(`docs/BENCHMARK.md` section 1).
