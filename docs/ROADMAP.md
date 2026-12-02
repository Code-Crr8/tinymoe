# tinymoe roadmap, board and flow

The same content is in the **Plan** tab of `ui/index.html` (Path, Board, Flow). The board
there lets you move cards; this file is the shipped default. If you change one, change
the other: `tests/test_ui_contract.py` checks that every card title is here.

## Roadmap

Each step ends in a gate, decided on the existing benchmarks with non-overlapping 95%
intervals. A failed gate stops everything after it.

| # | Step | Gate | Cost |
|---|---|---|---|
| 0 | Windows setup and GPU check | bf16 works, tokens/s measured | minutes |
| 1 | Tokenizer (English + about 10% Dutch) and 24M trunk, then frozen | G0: writes coherent English, floors recorded | 1 session |
| 2 | Arithmetic expert, trained alone | G1: beats the trunk on reasoning | 1 session |
| 3 | Dutch expert, trained alone | G1: beats the trunk on translation | 1 session |
| 4 | Tree router: split, solve, compose | G2: scores hold within each expert's interval; oracle gap small | 2 sessions |
| 5 | Add Grammar by retraining the router only | G3: old experts unchanged and bit-identical; Grammar beats the trunk | 1 session |
| 6 | Dynamic router: experts added by a card, trained once on randomised catalogs | G4: a held-out expert added by card is within the interval of a router retrained with it | 1-2 sessions |
| 7 | Nightly bake: an automatic job teaches the card to the router and rolls back on a failed gate | G5: audit passes without the card; every old expert unchanged and bit-identical | 1 session per night |
| later | Ternary base, looping, n-gram memory, more experts, image and audio, sleep | per-item gates, each one change and one benchmark | later |

A session is under one hour. About 6 to 7 GPU hours in total for slice 0 (an estimate until
the throughput benchmark replaces it).

## Board

### Backlog (needs your machine) (13)

- **setup.ps1, GPU check and throughput benchmark** (model). Needs your machine.
- **Tokenizer: English plus about 10% Dutch** (model). About 8k tokens.
- **24M model and training script** (model). bf16 training, 16-bit storage.
- **Train the trunk (G0)** (model). One session under 1 hour.
- **Arithmetic expert (G1)** (model). FFN-only add-on, trained alone.
- **Dutch expert (G1)** (model). Translation benchmark with --langs nl.
- **Train the tree router (G2)** (router). Decompose, solve, compose; about two sessions.
- **Add Grammar by retraining the router only (G3)** (router). Old experts must stay bit-identical.
- **Dynamic router: train on randomised catalogs (G4)** (router). It learns to read cards, not expert names; a held-out expert added by card only.
- **Two-arm G3: add Grammar by card and by retraining** (router). Keep the retrain path as the fallback.
- **Nightly bake job on Windows (G5)** (model). Task Scheduler, under 1 hour, checkpointed, bakes the card into the router, promotes or rolls back.
- **Future branch: DeepSeek-style KV caching for cards and expert prompts** (model). Cache keyed by weights hash and prefix; hits must be bit-identical; see RESEARCH section 9.
- **After slice 0: ternary, looping, n-gram, more experts, image and audio, sleep** (model). Each: one change, one benchmark, one gate.

### Ready after go (no GPU) (9)

- **Composition benchmark with gold trees** (bench). Questions needing two experts, built from the generators.
- **Tree audit scoring** (router). Tree accuracy, sub-prompt validity, composition accuracy, oracle gap.
- **Router tab in the UI** (ui). Confusion matrix, load per expert, oracle gap.
- **Gemma E4B reference row** (bench). You run it in Ollama or llama.cpp; we score it.
- **Forgetting check** (bench). Weight hashes and score intervals before and after adding an expert.
- **Record the goal: per-skill parity with Gemma E4B** (docs). One expert and one benchmark at a time.
- **Expert card format and registry** (router). One JSON card per expert: description, input slots, prompt template, 5+ examples, prototype vector, benchmark id.
- **Unseen-experts split for the tool-calling benchmark** (bench). Cards the router never trained on, scored against a router retrained with them.
- **Bake gate and rollback logic** (router). Versioned router store, atomic promote, rollback; tested with a fake clock like the time-box.

### Waiting on you (4)

- **Say go to start building** (you). Nothing on the model side is built before this.
- **Python and CUDA versions; does the 3080 drive the monitor?** (you). Sizes the batch and the VRAM margin.
- **Find a grammar dataset on Hugging Face** (you). 300+ test, 100-200 dev, about 300 already correct; check licences.
- **Review the Dutch translation tables** (you). You are the native speaker.

### Done (9)

- **Benchmark scorer, test lock, paired comparison** (bench). Wilson intervals, paired bootstrap, locked test set.
- **Memory, reasoning, tool-calling, Next.js and translation benchmarks** (bench). All with generators, baselines and mutation-tested checkers.
- **Grammar error generator and dataset builder** (data). Demo corpus only; needs real sentences.
- **Time-box, checkpoint and resume skeleton** (model). Crash and resume proven with a fake clock.
- **Lab web UI** (ui). Review, results, one tab per benchmark, training, roadmap.
- **Whiteboard research and slice 0 plan** (docs). docs/RESEARCH.md with sources, gates G0 to G3.
- **Decisions: expert order, tree router, Windows target** (docs). Arithmetic, then Dutch, then grammar.
- **New repo Code-Crr8/tinymoe** (docs). Private; the plan and the whole lab.
- **Roadmap, board and flowchart** (ui). This tab and docs/ROADMAP.md.

In progress: nothing.

## Flow

How one question is answered. The tree router is a small model on the trunk. It splits the
question and writes one prompt per step in the format that step's expert was trained on.
Each prompt goes to a single expert, and an earlier answer can feed a later prompt as
`{step1}`. The composer merges the answers. If nothing needs a specialist the router goes
straight to the composer.

```mermaid
flowchart TB
    Q[Question] --> R["Tree router<br/>small model on the trunk"]
    R -- "prompt 1" --> A["Arithmetic<br/>trunk + FFN add-on"]
    R -- "prompt 2" --> D["Dutch<br/>trunk + FFN add-on"]
    R -- "prompt 3" --> G["Grammar<br/>trunk + FFN add-on"]
    A -- "{step1}" --> D
    A -- "answer 1" --> C["Composer<br/>trunk + shared expert"]
    D -- "answer 2" --> C
    G -- "answer 3" --> C
    R -. "no specialist" .-> C
    C --> F[Final answer]
```

The order of the first build. A failed gate stops everything after it.

```mermaid
flowchart TB
    S0["Windows setup and GPU check"] --> C0{"check: bf16 works,<br/>tokens/s measured"}
    C0 -- pass --> T["Train trunk: 24M, English + 10% Dutch"]
    T --> G0{"G0: coherent English,<br/>floors recorded"}
    G0 -- pass --> EA["Arithmetic expert, trained alone"]
    EA --> G1a{"G1: beats the trunk<br/>on reasoning"}
    G1a -- pass --> ED["Dutch expert, trained alone"]
    ED --> G1b{"G1: beats the trunk<br/>on translation"}
    G1b -- pass --> TR["Tree router: split, solve, compose"]
    TR --> G2{"G2: scores hold,<br/>oracle gap small"}
    G2 -- pass --> EG["Add Grammar, retrain the router only"]
    EG --> G3{"G3: old experts unchanged,<br/>bit-identical"}
    G3 -- pass --> L["After slice 0: ternary, looping, ..."]
    C0 -- fail --> X["stop and fix"]
    G0 -- fail --> X
    G1a -- fail --> X
    G1b -- fail --> X
    G2 -- fail --> X
    G3 -- fail --> X
```

The life of a new expert once the dynamic router exists. By day the router reads the card in
context and its decisions are logged. Overnight an automatic job bakes that routing into the
router's weights. A gate decides: promote the new router version, or roll back and try again
the next night. Nothing here changes an expert.

```mermaid
flowchart TB
    E["Expert trained alone, passes G1"] --> K["Write its card, add it to the registry"]
    K --> W["Day: router reads the card in context<br/>decisions are logged"]
    W -- night --> B["Bake: card routing taught to the router weights"]
    B --> G{"gate: audit passes,<br/>experts bit-identical"}
    G -- pass --> P["Promote new router version<br/>the card leaves the context"]
    G -- fail --> RB["Roll back<br/>card stays in context"]
    RB -. next night .-> W
```
