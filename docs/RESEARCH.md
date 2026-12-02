# Research notes: "One frozen trunk, many plug-in experts"

Date: 2026-12-02. Source of the plan: the user's whiteboard (read-only; not modified).
Method: web searches per component. Most papers were seen as abstracts or search
snippets, not read in full; each claim below says what it rests on. Nothing here has
been run on a model: no model has been trained yet.

## 1. The plan, as read from the board

- **Roadmap:** Phase 1 24M fp16 base, Phase 2 100M ternary base, then Alpha (text
  experts and router), beta (n-gram profile per expert), charley (loop the layers N
  times, shared weights), delta (image and audio), echo (daily "sleep": each expert
  learns from its own flaws). A note asks to compare the two bases through the
  benchmark, with pros and cons.
- **Architecture:** a frozen trunk (embeddings and attention) trained on general text
  in three languages plus code. In each layer a router chooses among: skip (zero
  output), an always-on shared multilingual expert, skill experts (arithmetic,
  algebra, geometry and trigonometry, calculus and analysis, logic, general code,
  with Flutter, Rust, JavaScript, Python and Go as add-ons to the code expert) and
  language experts (English, Dutch, French, Grammar). Output is the shared expert
  plus the chosen experts, summed. An LM head and MTP heads (next 2 to 4 tokens) sit on top.
- **Training order:** trunk, then freeze; each expert alone as an add-on to the frozen
  trunk; routers last with experts frozen, on mixed data including pure grammar; an
  optional short joint fine-tune; encoders and projectors alone, then the router again;
  a new expert later means retraining the router only.
- That is about 16 experts plus the shared one, two modalities, MTP heads, looping and
  a nightly update loop.

## 2. How much of it is established

| Piece | Evidence | Status |
|---|---|---|
| Train experts separately from one shared seed, then combine into an MoE | [Branch-Train-MiX](https://arxiv.org/abs/2403.07816): FFNs become experts, other weights averaged, then router fine-tuning. [Branch-Train-Merge](https://arxiv.org/pdf/2208.03306) before it | Established (large models). BTX fine-tunes the router; whether it also freezes the experts was not checked |
| Language-specific experts | [X-ELM](https://arxiv.org/abs/2401.10440) (EMNLP 2024): per-cluster experts beat a dense model at equal compute, new experts added without forgetting; 1.7B seed, up to 21B tokens | Established at 1.7B. Not tested near 24M-100M |
| Always-on shared expert plus routed experts | [DeepSeekMoE](https://arxiv.org/abs/2401.06066): shared experts hold common knowledge and reduce redundancy among routed ones | Established |
| Skip / zero output | [MoE++](https://arxiv.org/abs/2410.07348) (ICLR 2025): zero, copy and constant experts let simple tokens use less compute; authors report 1.1-2.1x expert throughput | Established idea; the numbers are the authors' own |
| Router-only training over frozen, independently trained experts | [TT-LoRA MoE](https://arxiv.org/pdf/2504.21190), [LoRA-Mixer](https://arxiv.org/pdf/2507.00029) (plug-and-play regime), [hard-routed reasoning LoRAs](https://arxiv.org/pdf/2606.31413) | Established for LoRA experts. Snippets only |
| Adding an expert later by retraining only the router | [Nexus](https://arxiv.org/abs/2408.15901): domain-aware router; authors report 18.8% relative gain when extending with one new expert on limited data | Plausible; needs the router built for it (Nexus changes the router design) |
| New language without forgetting: freeze the base, train new experts, replay under 1% | [MoE-LPR](https://ojs.aaai.org/index.php/AAAI/article/download/34805/36960), [DeltaMoE](https://arxiv.org/html/2605.18083v1), [Neutral residues](https://arxiv.org/html/2410.02744v1) | Established pattern; none is Dutch- or tiny-model-specific |
| Ternary experts with a full-precision router | [MoTE](https://arxiv.org/pdf/2506.14435): BitNet-style ternary experts, router kept in BF16; other router-aware quantization papers align the quantized router to the full-precision one | Established practice: keep the router out of the ternary part |
| Layer sharing combined with experts | [MoEUT](https://arxiv.org/abs/2405.16039) (NeurIPS 2024): shared layers plus MoE slightly outperform standard Transformers at less compute; layer sharing was found crucial | Established, but trained that way from the start |
| Adding looping to an already trained model | [Retrofitted recurrence](https://arxiv.org/abs/2511.07384): works with a curriculum of recurrences; [training-free looping](https://arxiv.org/pdf/2605.23872): naive reapplication of a block usually hurts | Needs training. See section 3, point 1 |
| MTP heads | [Gloeckle et al.](https://arxiv.org/abs/2404.19737): worse than next-token at small sizes, better at scale; [curriculum paper](https://arxiv.org/pdf/2505.22757): small models struggle, no self-speculative gain with its reverse curriculum; a Korean small-model study found about 2 points lower | Evidence points against MTP at 24M-100M |
| Frozen LM, train only a projector for images or audio | LLaVA-style stage 1 (projector only, image-caption pairs); one 2026 audio preprint, [2608.18132](https://arxiv.org/pdf/2608.18132), single unreplicated result | Established for vision at 1-3B+; audio evidence thin |
| n-gram profile per expert, used to sort data and cross-check the router | I found no paper doing exactly this. Related: [Engram](https://arxiv.org/abs/2601.07372) (a learned hashed n-gram table inside the model), TF-IDF cluster routing in X-ELM/BTM | Novel as stated; untested |
| Each expert learns from its own flaws daily | [Google sleep framework](https://arxiv.org/abs/2606.03979) (read as a pasted blog, paper not read): fast memory consolidated into new low-rank experts by distillation plus an edit-similarity reward, with "dreaming" | Related, not the same: it consolidates new facts rather than correcting errors |
| Update only the experts a task uses | The user cited ESFT; my search did not find it. MoE-LPR, DeltaMoE above do a version of this | Unverified here |

## 3. Problems with the plan as drawn

These are my own assessments from the evidence above and from how the pieces interact.

1. **Looping after the experts breaks "train each expert alone".** Phase charley
   loops the layers N times with shared weights, but every expert was trained against
   a trunk that runs once. Retrofitting recurrence works only with training, and naive
   reuse of a block hurts. Either loop the trunk in Phase 1/2 so every expert is
   trained inside the loop (as MoEUT does), or accept retraining the experts. Of
   everything on the board this is the most expensive thing to get wrong.
2. **Frozen attention limits what an expert can learn.** Experts only change FFNs. A
   trunk trained on general text may lack the features a code or Dutch expert needs.
   Check with a cheap probe before training 16 experts: one expert on the frozen trunk
   against the same expert with attention also trainable.
3. **The tokenizer is now a major decision.** Three languages plus code in a small
   vocabulary gives long token sequences; a large vocabulary makes the embedding table
   a big part of a 24M model (32k tokens x 384 dimensions is about 12M parameters).
   Measure tokens per word per language and per code language before training.
4. **MTP heads: expect no gain at this size.** Cheap to try last, and easy to drop.
5. **Ternary and the router:** keep the router (and the shared expert) in higher
   precision, as MoTE does. The board does not say. The quantization question for
   Phase 2 is separate and already has a kill rule.
6. **Compute is large.** About 16 experts at roughly one session each, plus the shared
   expert, routers, two modalities and the trunk. At about 50M tokens per session for a
   100M ternary model (an estimate, to be replaced by the benchmark) the trunk alone
   needs many sessions. Order matters so a failed gate stops early.
7. **Two-level experts need a definition.** "Flutter, Rust, JavaScript... add-ons to
   the general code expert" is a hierarchy: a specialist presumably adds a low-rank
   residual to the code expert's output when selected. No literature found on that
   exact shape; define it before building.
8. **The n-gram sorter is easy for languages, unknown for skills.** Dutch against
   French is a solved kind of problem; algebra against calculus text may not be. It
   needs its own measurement.
9. **Multimodal (delta) is the largest unknown.** The encoders can outweigh the whole
   language model, there are no experts for image tokens, and no benchmark exists. Do
   it last, and only after text works.
10. **Sleep (echo) needs a definition of "flaws".** Our benchmarks make verifiable
    rewards possible, but training on the benchmark's own generators invites
    overfitting to its templates. Use different seeds and keep real data in the test.

## 4. Which benchmark measures which phase

Built means it exists in `tinymoe` and has a UI tab.

| Phase | What it must show | Built | Gap |
|---|---|---|---|
| 1 vs 2 (24M fp16 vs 100M ternary) | Same accuracy at equal bytes; kill rule | grammar, memory, reasoning, tool calling, translation (fr, nl), Next.js | per-domain perplexity script (`eval_lm.py`) |
| Alpha, arithmetic / logic experts | Expert beats the trunk on its skill with no loss elsewhere | reasoning (`totals`, `vars`, `order`, `rules`); tool calling (calculator tools) | dedicated algebra, geometry/trigonometry and calculus generators |
| Alpha, code experts | Per-language pass rate | Next.js (covers JavaScript/TypeScript) | Python (stdlib execution), Rust, Go, Flutter; at least Python and JavaScript runnable |
| Alpha, language experts | Translation and fluency | translation with `--langs fr nl` (English is the other side); grammar (needs your real sentences) | Dutch and French fluency beyond templates; Spanish and German exist but are not in the plan |
| Alpha, router | Chooses the right expert; no collapse | tool-calling routing against catalog size is an analogue | a router audit: expert use per domain, agreement with oracle domain labels |
| Alpha, adding an expert | No damage to the others | forgetting suite is planned, not written | forgetting matrix across all built benchmarks |
| Beta, n-gram | Sorts raw text correctly; agrees with the router | generators label every item by language and domain | a sorting benchmark: classify mixed text into language and skill |
| Charley, looping | More steps solved at equal parameters | reasoning accuracy against steps, memory chain items | none; decide placement first (section 3.1) |
| Delta, image and audio | Captioning or classification | none | new synthetic image and audio sets |
| Echo, sleep | Learns new things, forgets less | none yet | continual tasks and forgetting matrix |
| MTP | Draft acceptance and speed | none | acceptance rate measurement (speed was dropped as a goal) |

## 5. Start small: slice 0

The experts on the whiteboard are examples. The first build proves the mechanism with
as few parts as possible, and everything else waits for it to pass its gates. The
benchmarks it needs already exist.

**What is in it**
- One 24M fp16 trunk, English only, general text, then frozen (the board's Phase 1).
  Tokenizer of about 8k tokens, since there is one language.
- The trunk's own feedforward layers act as the always-on shared expert (BTX style).
- Experts, each trained alone as an FFN-only add-on to the frozen trunk, in this order:
  A. **Arithmetic** (benchmark: reasoning, running totals and variable chains; no
     outside data, easiest to see a result)
  B. **Dutch to and from English** (benchmark: translation, `--langs nl`)
  C. **Grammar** (benchmark: grammar; needs the user's real sentences, so it goes last)
- A top-1 router per layer, trained last with the experts frozen. Expert C is added by
  retraining only the router (gate G3).

These three are a suggestion because each has a built, checkable benchmark and the
domains are easy to tell apart. Swap them freely.

**Gates, each decided on the benchmark with the usual rule (non-overlapping 95% intervals)**

| Gate | Question | Pass when |
|---|---|---|
| G0 | Is the trunk a usable base? | It writes coherent English and the benchmark floors are recorded |
| G1 | Does each expert help alone? | Each expert beats the trunk on its own benchmark (arithmetic on reasoning, Dutch on translation) |
| G2 | Does the merged model keep that? | Each score is within the interval of its expert alone, and the router sends the right domain to the right expert (router audit) |
| G3 | Can a third expert be added cleanly? | After retraining only the router, A and B are unchanged within their intervals, their weights are bit-identical, and the added expert beats the trunk on its benchmark |

**Cost.** One trunk session, three expert sessions, two router sessions and the
evaluations: roughly 6 to 7 GPU hours in sessions under one hour each, against the
many tens of hours of the full board. A failed gate stops everything after it.

**What is left out, on purpose:** the ternary base (Phase 2), looping, n-gram
profiles, the skip option, MTP heads, image and audio, sleep, and every other expert.
Each is added later by the same pattern: one change, one benchmark, one gate.

**Why this also settles the looping problem for now.** With two or three experts,
adding looping later and retraining them costs a few sessions instead of sixteen. The
rule still holds: loop the trunk before building many experts. But slice 0 does not
need the decision.

**Still to build for the slice** (no GPU needed unless noted): the router audit (which
expert each token used, by domain), the forgetting check (weight hashes and benchmark
intervals before and after adding an expert), and, on the GPU machine, the MoE merge
and router training. PyTorch is not installed in the build container, so those need
your machine.

## 6. Later, in order of how cheaply they can be checked

Dutch and French experts, then a ternary base (kill rule), then looping, then more
skill experts (algebra, geometry and so on, with new generators), code specialists,
the n-gram cross-check, MTP as an experiment, and last image and audio and sleep.

## 7. Decisions (2026-12-02) and what is still open

Decided:
- Order of experts: Arithmetic first (no outside data, exact scoring, easiest to see a
  result), Dutch second (the user reviews it), Grammar last (needs a dataset the user
  finds on Hugging Face).
- The user is Dutch. Dutch review is theirs; Dutch is also their native language for
  the grammar benchmark (general error lists only, never their own sentences).
- Data: personal use, open-source preferred. Record every source and licence in
  `data/SOURCES.md`; check each dataset card before use.
- Tokenizer trained on English plus about 10% Dutch, and the trunk text gets about 10%
  Dutch, so a frozen trunk is not blind to Dutch. If G3 still fails, that is a result
  about frozen trunks, not a bug.
- Machine: Windows, Ryzen 3700X, RTX 3080 10 GB, 32 GB RAM, plenty of disk. The user
  runs the code: `setup.ps1` plus one `run.ps1` per stage, eager PyTorch with built-in
  fused attention (`torch.compile` optional, Triton is not official on Windows),
  atomic checkpoints with `os.replace`, batch sized from free VRAM.

- Routing design (user's choice): an **explicit multi-step plan**, as in tool calling.
  The model first writes a plan in plain text ("step 1: arithmetic, step 2: dutch"),
  then each step runs with exactly one expert active, and steps pass results to each
  other as text. This replaces per-token, per-layer top-1 as the main router and
  fixes mixing mid-answer: experts never have to cooperate inside a layer. Tags are
  plain words, not new special tokens, so a new expert needs only planner training.
  Planning ability must come from the trunk or a small planner trained last, because
  the trunk is otherwise frozen. The tool-calling benchmark (right tool first, chains,
  NONE) already measures this kind of decision; a composition benchmark with gold plans
  from the generators is still to build. Measures: plan accuracy (right experts in the
  right order), step handoff correctness, both-correct rate against each expert alone,
  and the oracle gap (score with the learned plan against the gold plan forced).
  Risks: a wrong plan corrupts everything after it, plans cost tokens, and the planner
  needs compositional training data. Token-level top-1 stays as a comparison arm.

- The router is a **tree model** (user's choice, refining the plan above): a small
  orchestrator that breaks the question into sub-questions with dependencies
  (`{step1}` placeholders), writes each sub-prompt in the exact format its expert was
  trained on, sends it to one expert, and composes the final answer from the results.
  A linear plan is the tree with no branching. It is a language model, not a gate in
  a layer, so it is trained last on gold trees from the generators and is the part
  retrained whenever an expert (and its prompt format) is added. Slice 0 uses depth 2
  (decompose, solve, compose) with two or three nodes. Measures: tree accuracy,
  sub-prompt validity (the sub-prompt alone, given to the expert, is answered right),
  composition accuracy, and the oracle gap at each level. Per-token top-1 stays as a
  comparison arm. Gate G2 becomes this tree audit.

Still open: Python and CUDA versions, whether the 3080 drives the monitor, which
grammar and Dutch datasets and their licences, and the explicit "go" to build.

## 8. Dynamic router and the nightly bake (decided 2026-12-02)

Goal: adding an expert needs no manual router retraining, and an automatic night job makes
the router know the expert by itself. Builds on the tree router (section 7); it starts after
slice 0 passes G3, so slice 1.

**Expert card.** One JSON file per expert: name, one-line description, input slots, the exact
prompt template it was trained on, at least 5 examples, a prototype vector (mean embedding of
its training prompts), and its benchmark id with the G1 result. The registry is a folder of
cards; adding an expert is adding a file, after a human has trained it and seen it pass G1.

**Dynamic router.** The tree router reads the cards in context. About 16 cards at roughly 80
tokens each is about 1.3k tokens (estimate), more than a small context can spare, so once the
registry has more than about 8 cards a similarity shortlist (top 3 to 4 by embedding) picks
which cards to show. The router is trained once on randomised catalogs (fake experts with
shuffled names, descriptions and templates) so it learns to read, not to remember. Templates
use a small standard set of slots so filling them is pattern-following.
G4: an expert it never trained on, added by card only, is within the interval of a router
retrained with that expert (unseen-experts split in the tool-calling benchmark).

**Nightly bake (sleep).** By day the card is in the context and the routing decisions are
logged (wake). Overnight a time-boxed job (under 1 hour, checkpointed, auto-resume; the same
engine as training) distils the with-card router into the router's own weights: teacher is the
router with the card, student is the router without it, on-policy, with replay of older
cards' examples so nothing is forgotten. The material is synthetic "dreams" built from the
cards' examples and the generators, never from the user's private or test sentences. This is
the sleep idea applied to the router; the earlier per-expert sleep stage is separate.

**What a night changes.** The job is an update, not a retrain. It warm-starts from the router
version in use, never from random weights, and trains only a small low-rank adapter on the
router (fast memory), leaving the base router untouched. The training set is tonight's new
cards, a capped replay sample of every older baked card (a fixed number of examples per card,
so a night stays under an hour however many experts exist) and the canary set. Low learning
rate, few steps. It skips the night when no new card is waiting. Every few nights, or when
adapters pile up, a consolidation step merges them into the router (slow memory) and must
pass the same G5 gate. The adapter and router are shared by all experts, so this is not purely
additive: a new card can shift how older ones route, which is what replay and the gate are
for. A full router retrain from scratch costs one to two sessions and changes every expert's
routing at once, so it is only a periodic fallback if the canary trend shows drift.

**Bake gate (G5).** Promote the baked router only if all hold: (1) plan accuracy for the new
expert without the card is within the interval of with the card; (2) every older expert's plan
accuracy is unchanged within its interval; (3) every expert's weight hash is bit-identical,
because only the router may change; (4) locked test sets were never touched. Otherwise roll
back: the previous router version stays, the card stays in context, the reason is logged, and
the bake is tried again the next night. Router versions are stored with an atomic promote.

**Automation on this machine.** Windows Task Scheduler starts the job at night with a single-
instance lock and a hard deadline; it needs the PC on and a wake timer allowed. It writes a
report the UI can load. A fixed canary set is scored every night so slow drift over many
nights is visible as a trend. Automatic covers bake, gate and rollback; registering a new
expert stays a human decision.

**Risks.** The baked router may forget older experts (replay and the gate are the defence); a
tiny model may distil lossily (the gate catches it, and the card simply stays in context); a
tiny router may not generalise to unseen cards at all (then G4 fails and we keep the retrain
path); the PC may be off or restarted overnight (the job resumes later, and the system works
with the card still in context); and a model that reads cards can be misled by a bad card, so
cards are checked against the expert's benchmark before registering. The sleep framework
itself was only read as a blog summary, not the paper.

**Still to build:** card format and registry, unseen-experts split, bake gate and rollback
logic with a fake clock (all no-GPU); then the router training and the bake job on your
machine.

## 9. Future branch: DeepSeek-style caching (pathfinding, 2026-12-02)

Not part of slice 0 or 1. Mapped from search results, mostly secondary sources; every number
below should be checked against DeepSeek's own pages before anyone relies on it.

**How the API cache works.** It is a prefix cache on disk, on by default. The server keeps the
attention keys and values (the KV cache) of prompts it has processed. A later request that
starts with exactly the same prefix reuses them and skips that part of the prefill; the usage
response reports hit and miss tokens, and hit tokens are billed at a small fraction (about a
tenth in one third-party summary). It is best-effort: entries are cleared when unused and
hits are not guaranteed. The minimum prefix size is unconfirmed (one source says 1,024
tokens; I could not confirm the 64 I had in mind).
Official: <https://api-docs.deepseek.com/guides/kv_cache>, <https://api-docs.deepseek.com/news/news0802>.

**Why storing it is cheap: MLA.** Multi-head Latent Attention caches one low-rank latent per
token (plus a small RoPE key) instead of full keys and values for every head, so the cache is
far smaller. One secondary source gives about 70 KB per token for DeepSeek-V3 against 516 KB
for Llama-3.1 405B. A small cache is cheap to park on disk and to reload, which is what makes
a disk tier practical. A LinkedIn post claims the disk tier runs on DeepSeek's 3FS file system
and cuts a 128K-token first-token time from 13 s to 0.5 s; treat that as unverified.
Sources: <https://arxiv.org/pdf/2405.04434> (V2), <https://arxiv.org/pdf/2412.19437> (V3).

**System side.** Prefill and decode run as separate services with expert parallelism and
overlapped batches; a secondary summary of DeepSeek's disclosure reports a 56.3% cache hit
rate and a large margin on a theoretical revenue basis. Treat as marketing-grade until read in
the original post.

**Separate but related: Engram.** DeepSeek's conditional-memory module does O(1) hashed n-gram
lookups as a second sparsity axis beside MoE, and its tables can sit in host memory with under
3% overhead (paper's claim). This is the board's "beta"; <https://arxiv.org/html/2601.07372v1>.
I found nothing on DeepSeek Sparse Attention in this pass.

**Why it is efficient, in one line.** Real workloads repeat long prefixes (system prompts,
chat history, few-shot examples). Prefill is compute-heavy, storage is cheap, and a compact KV
makes a big disk tier fast, so a hit trades a cheap read for expensive compute.

**What it would mean for tinymoe**
- *The expert catalog is a shared prefix.* With the dynamic router (section 8) the cards are
  the same on every request, so their KV can be computed once and reused. Order matters: only
  an identical prefix hits, so keep cards in a fixed order and append new ones at the end.
- *Each expert could ship a prefilled prompt* (template and examples) next to its weights, and
  load both from SSD together.
- *Every update invalidates caches.* The cache key must include the weights version, so a
  nightly bake (new router weights) or an expert patch (new expert weights) makes the old KV
  invalid. The cache is keyed by (weights hash, prefix tokens).
- *Size at our scale.* With plain multi-head attention at d=384 and 12 layers, the cache is
  about 18 KB per token in fp16 (my estimate), so a 1.3k-token card prefix is about 24 MB. That
  already fits in RAM or on the SSD; a latent or grouped-KV design could shrink it, but MLA is
  designed in from the start of training and is not a cheap retrofit.
- *Caching does not replace the bake.* It removes the compute of reading the card, not its
  length in the context or the dependence on the tiny model's ability to read cards.
- *Test:* a cache hit must give bit-identical output to an uncached run, and the saving is
  measured as prefill time per router step on the 3080. Speed is not a model metric here, but
  it matters for the system's latency.

**Open questions.** Whether prefix reuse is high enough in a personal assistant to matter; the
real MLA numbers from the V2 and V3 reports; what DeepSeek's sparse attention adds; whether any
of this is worth the added complexity before the router works.

