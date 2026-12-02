# tinymoe plan

Goal: learn how a mixture-of-experts language model works by building one from
separately trained experts on one RTX 3080 (10 GB), with a grammar corrector as the
test case. Later question: can one expert be updated without damaging the others?

Status: planning agreed; benchmark, data generator and time-box skeleton are built
(see README). No model has been trained.

## Decisions

- Phase 1 model: 24M parameters (d=384, 12 layers, SwiGLU h=1024, RoPE, RMSNorm,
  tied embeddings), trained in bf16, stored as 16-bit, about 48 MB.
- Tokenizer: byte-level BPE, 8,192 tokens, trained on a multi-domain mix. Plain-text
  delimiters ("### Incorrect:" / "### Corrected:"), no new special tokens.
- Phase 2 model: ternary, about 215M parameters including ternary embeddings
  (d=1024, 16 layers), about 46-47 MB at equal footprint. Ternary g128 (fp16 scale
  per 128 weights), dense trit packing. bf16 warm start, switch to ternary halfway.
  Fallback: 141M ternary weights with fp16 embeddings.
- Every training run is under 1 hour and never aborted: throughput benchmark first,
  steps from measured tokens/s for a ~50 minute budget (margin 0.92), stop on a
  wall-clock deadline, checkpoint every ~5 minutes, auto-resume, LR schedule tied to
  progress = max(step/planned_steps, elapsed/budget). Phase 2 is chunked: many
  sessions of under 1 hour each, with the schedule fixed up front.
- Comparison between phases: accuracy against stored bytes, tokens seen and GPU
  hours. Speed is not compared.
- Kill rule: compare at equal tokens against an equal-token fp16 control. Drop the
  ternary model if it is worse on exact match or over-correction with
  non-overlapping intervals and the gap is not narrowing; at the end, drop it if it
  is worse than the final phase-1 model. Overlapping intervals are inconclusive.
- Test data: your real mistakes, never used in training or in generating errors.
  Dev picks checkpoints; the test set is locked and scored with `--final`.

## Direction update (2026-12-02): the whiteboard plan

The user's whiteboard ("One frozen trunk, many plug-in experts") is the plan being
researched. Its experts are examples and the first build is deliberately tiny: slice 0
(English trunk, a grammar expert and an arithmetic expert, a router, then a Dutch expert
added by retraining the router only; about 6 to 7 GPU hours), see `docs/RESEARCH.md`
section 5. It extends the stages below: Phase 1 and 2 are stages 1 and 2; Alpha is the
MoE stage (about 16 experts plus a shared expert, router last); beta is an n-gram
profile per expert (counts, not a learned table); charley is looping; delta is image
and audio; echo is the per-expert sleep. Findings, risks and the benchmark map are in
`docs/RESEARCH.md`. The main one: looping placed after the experts breaks "train each
expert alone", so decide its place before training any expert. The Roadmap tab in the
UI shows which built benchmark measures each phase.

Routing decision (2026-12-02): experts are chosen by an explicit written plan, one expert
per step, steps handing results over as text; see `docs/RESEARCH.md` section 7.

Dynamic router and nightly bake (2026-12-02): after slice 0, experts are added by a card the
router reads in context, and an automatic night job bakes the card into the router, with a
gate and rollback; see `docs/RESEARCH.md` section 8.

## Metrics

1. Exact match on sentences with an error (headline 1).
2. Over-correction rate on already-correct sentences (headline 2).
3. Loop / no-stop rate, generated tokens per answer, refinement rounds 1-3.
4. Perplexity per domain and synthetic validation, as the tie-break.

5. Memory (needle in a haystack, `docs/BENCHMARK.md` section 9): recall by text length and
   needle depth, several needles, and a two-step chain; effective length. Used to ask
   whether looping (stage 3), n-gram memory (stage 4) and sleep (stage 5) change what
   the model can recall, and how the 24M and ternary models compare.

6. Reasoning (`docs/BENCHMARK.md` section 10): accuracy against the number of steps for
   running totals, variable chains, ordering and if-then rules, with and without
   distractors; steps solved; tokens per correct answer. This is the metric the
   looping stage (3) is meant to move: does a looped core solve more steps at the
   same parameter count, and what does it cost in tokens?

7. Tool calling (`docs/BENCHMARK.md` section 11): routing (right tool first) as the catalog
   grows, arguments, chained calls, and saying NONE when nothing fits. Routing is the
   same decision a mixture-of-experts router makes, so it is also a useful early signal
   for stage 6.

8. Next.js (`docs/BENCHMARK.md` section 12): can the model write a correct Next.js 16
   App Router file; pass rate against the number of requirements, and which check
   families fail. Static checks always; a real React render check when Node is installed.

9. Translation (`docs/BENCHMARK.md` section 13): exact match and chrF for English with
   French, Spanish, Dutch and German in both directions, and which grammar fails
   (agreement, adjective position and endings, negation, verb-second). A natural
   candidate for a translation expert in the MoE stage.

Decoding: greedy, no repetition penalty. A loop counts as a wrong answer.

## Roadmap (each stage must beat its control to stay)

| # | Stage | Gate | GPU time |
|---|---|---|---|
| 0 | Benchmark and data | eval sets locked, error samples reviewed | none |
| 1 | fp16 24M: base, then grammar expert | reference results | ~2.5 h |
| 2 | Ternary 215M | beats or ties stage 1 | 5-12 h |
| 3 | Looping (prelude, looped core run 1-3 times, coda) | beats non-looped controls at equal parameters and equal FLOPs | +3-5 h |
| 4 | N-gram memory (Engram-style hashed tables, zero-init gates) | beats the same bytes spent on more layers | +2-3 h |
| 5 | Sleep-lite (fast adapter -> slow low-rank adapter; on-policy distillation + edit-similarity reward; reset) | forgets less than SFT with replay | +3-4 h |
| 6 | MoE (BTX merge, router-only training, one new expert per session) and full sleep | forgetting suite passes | ~4 h, +3 h, then ~1.7 h per expert |

Order note: looping and n-gram memory change the architecture, so they come before
branching experts. Sleep is post-training. The full sleep framework needs MoE
(pre-allocated low-rank experts, random expert routing), so only a dense "lite"
version runs at stage 5.

## Milestones

M0 environment ready; M1 benchmark locked; M2 time-box proven (dry run with a
deliberate kill and resume); M3 fp16 base; M4 fp16 grammar expert (reference score);
M5 ternary gate 0 (no divergence at the switch); M6 ternary verdict; M7 looping
verdict; M8 n-gram verdict; M9 sleep-lite verdict; M10 first MoE; M11 add and update
experts (selective update vs update everything).

## Risks and first checks

- Check first: GPU, driver, torch and bf16 support; then the throughput benchmark;
  then your eval split, before any training.
- Synthetic-to-real gap is the biggest risk. Broaden the error generator from
  published error taxonomies, never from your test sentences.
- Ternary at small scale degrades more than at large scale. The kill rule covers it.
- Evaluate quantized models with quantized weights, not the latent weights.
- Weak models loop; the loop rate is logged at every checkpoint as a health signal.
- Sources I could only read as summaries: the Google "sleep" paper (the blog text
  was pasted, the paper itself was not read), BitNet recipe details (garbled
  rendering), Engram (abstract-level). Read the primary sources before stages 2, 4, 5.
- Measured numbers replace every estimate here (tokens/s, GPU hours, sizes).

## Machine

Windows, Ryzen 7 3700X (8 cores), RTX 3080 10 GB (Ampere, bf16, no ternary kernels), 32 GB
RAM. 24M fp16 and the slice 0 experts fit easily; the ~215M ternary phase needs about
3.5-4 GB before activations (estimate), so it trains with a small micro-batch and gradient
accumulation. `torch.compile` is off by default on Windows; the attention kernel that ran
is recorded by the throughput benchmark. Ternary will not train faster than fp16 on this
card, which is fine because speed is not a metric. Keep the PC awake (Sleep: Never, pause
Windows Update) during a run; checkpoints and auto-resume cover a surprise restart. All
memory figures are estimates until measured. The Roadmap tab shows the same table.

## Open inputs

Decided: Windows, Ryzen 3700X, RTX 3080 10 GB, 32 GB RAM, plenty of disk; the user runs
the code; personal use with open-source preferred; the user is Dutch. Expert order:
arithmetic, Dutch, grammar. Still needed: Python and CUDA versions, whether the 3080
drives the monitor, a grammar dataset found on Hugging Face (real mistakes with
corrections: 300+ test, 100-200 dev, about 300 already correct), and the "go" to build.
