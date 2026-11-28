# Brief: a small mixture-of-experts chat model, trained from scratch

Working name: to be chosen by the owner later.

## What this is

The owner trained TinyLM (`E:\TinyLM`, read-only reference): a 10.5M-parameter dense
decoder trained on TinyStories, a dataset of synthetic children's stories. Its weakness is
the data: the model only knows that one narrow world.

This project is the next step. A language model with mixture-of-experts layers, between
50M and 150M total parameters, trained from random initialization on general text and
then on conversations, on a budget of a few dollars. The goal the owner set, in their
words: able to hold a really, really simple conversation. Factual accuracy is not the
bar. Short, coherent, on-topic replies to simple everyday messages across a few turns
are the bar.

Scale and honesty both matter. A model this small trained this cheaply will be limited,
and the write-up says exactly how.

## Outside judges

1. **Language-model quality.** Bits per byte on a standard public test set, computed by
   one script for this model and for reference models with different tokenizers (GPT-2
   small at 124M, and a current small open model of similar size), so the comparison does
   not depend on tokenization.
2. **Conversation, judged blind by people.** Before any training, write and freeze a set
   of at least 150 simple conversation openers and short multi-turn exchanges. After
   training, collect replies from this model and from reference models: DialoGPT-small
   as a 2019 baseline of similar size, a current open model near 135M parameters, and
   Qwen3.5-0.8B as an upper reference. Build a local web page that shows pairs of replies
   with the source hidden and records which one the reader prefers. The owner and people
   they recruit do the judging; report win rates with confidence intervals. **Prepare the
   page and the reply sets, then stop on that track; do not simulate judgments.** An
   automatic judge may be used for a preliminary number, labelled as preliminary.
3. **Does the mixture of experts help?** Train dense baselines with the same active
   parameters per token and with the same total parameters, on the same data for the same
   number of tokens. Report the result whichever way it goes. Analyse the router: how
   often each expert is used, whether any are dead, and whether experts specialise by
   kind of text.
4. **Cost.** Total dollars and GPU-hours for the final model, taken from the ledger.
5. **It runs.** A command-line chat, a static web page, and an ONNX export whose outputs
   are verified against PyTorch. Keep the export to standard operators: the owner has a
   separate WebGPU runtime project (`E:\Flagships\runtime`, read-only) that should later
   be able to load it.

## From-scratch boundary

Write yourself: the model (attention, the expert layers, the router and its auxiliary
losses), the training loop, the data pipeline, sampling, and the chat format. PyTorch is
the training framework. The tokenizer is trained on this project's own data; a library
may do the BPE training, or reuse the owner's TinyLM tokenizer code.

Not allowed: pretrained weights of any kind, including embeddings, and training against
another model's outputs or logits at training time.

Public datasets are fine, **including published synthetic conversation and instruction
datasets that other people generated with large models**. Using such a dataset is not
the banned practice. What is banned is querying another model during this project to
produce data or targets. Record each dataset's source, licence and size in `DATA.md`, and
tag every training example with its kind (conversation, general or encyclopedic text,
instructions and questions, stories) so router specialisation can be measured. The mix is
yours to choose; conversation is the priority.

**The data has to match the model and the budget.** A model of 50M to 150M parameters
needs on the order of a billion or more tokens of general text before it generalises; a
few million tokens are simply memorised, however the budget is spent. Plan for a large
public corpus of general text (web or encyclopedic, streamed and tokenized on Modal into
a Volume rather than downloaded to this PC), and for conversation and instruction data in
the tens to hundreds of millions of tokens. Size the token budget from the measured
throughput, then make sure the corpus is larger than what one pass will consume.

Record every dependency and what it is used for in `DEPENDENCIES.md`.

## Compute limits

This is the binding constraint, so plan around it.

- Modal: a hard cap of **$10 for this project** (raised from $7 on 27 November 2026). The login is saved; invoke Modal as
  `uv run --with modal python -m modal ...`. Look up Modal's current prices. Every Modal
  function has a timeout. Checkpoint to a Modal Volume often enough that a preempted or
  timed-out run loses little, and make every run resumable. Before a run, append a row
  with the worst-case cost to `E:\Flagships\_orchestrator\modal-ledger.csv`; after it,
  append the actual. Stop when this project's rows reach the cap. An existing deployed
  app named `tinylm-story-20261125` belongs to the owner; leave it alone.
- Local: one RTX 3050 with 8 GB, shared with other projects. Good for tests, small
  ablations and long cheap runs when it is free. Check free GPU memory first.
- **Measure before you spend.** Run a pilot of a few minutes to measure tokens per second
  for candidate configurations. Measure at least three GPU types and compare tokens per
  dollar, not tokens per second or price per hour: the cheapest GPU per hour is often not
  the cheapest per token. Choose the model size and
  the token budget from those measurements, write the plan and its expected cost in
  `PROTOCOL.md`, and only then start the main run. Look up current practice for training
  small language models quickly rather than relying on defaults, and measure what each
  change buys.

## Milestones

- **M0 Protocol.** Related work on mixture-of-experts at small scale, read and cited from
  sources you opened. The frozen conversation set. The budget plan.
- **M1 Data and tokenizer.** Prefer preparing large data on Modal and storing it in a
  Volume over downloading it to this PC.
- **M2 Model and tests.** Routing correctness, causal masking, gradient checks, an
  overfit-one-batch test, and a short local training run.
- **M3 Pilot** on the chosen GPU, and the sizing decision.
- **M4 Ablation** of mixture-of-experts against dense, at a scale the budget allows.
- **M5 Main run**: pretraining, then conversational fine-tuning.
- **M6 Evaluation**: bits per byte, reference models, the blind-judging page, router
  analysis.
- **M7 Chat interfaces and ONNX export.**
- **M8 Write-up.** A README with the limits stated plainly, a model card, and
  `docs/TOUR.md`. Sample conversations in the README are the first twenty prompts of the
  frozen set at a fixed seed, unedited, never hand-picked.

## Ground rules

- **Private and local.** No `git push`, no creating repositories, no model or dataset
  uploads, no posts. Reading papers, docs and public code is fine.
- **Numbers are measured.** Every number comes from a script whose raw output is
  committed under `results/`. Negative results are reported as they are.
- **Citations are verified.** Every reference has a URL or DOI you opened.
- **Continuity.** Keep `PROGRESS.md` current: where things stand, what is next, dead ends
  already tried. Commit in small steps. A new session must be able to resume from the
  repository alone, including how to resume a Modal run.
- **Shared machine.** Other builds run at the same time on this PC (16 cores, 32 GB RAM).
  Cap parallelism at 4 jobs. Keep this project under 10 GB on disk. Put shared model
  downloads in `E:\Flagships\_cache\hf` (set `HF_HOME`).
- **Installs.** Official installers and registries only, in a project environment, never
  the system Python. Do not change security settings.
- **Other folders are read-only**, except the Modal ledger and the shared cache named
  above.
- **Secrets.** Never print or commit tokens or credentials.
- **Writing.** Use the Humanizer skill for prose: plain, specific, no filler.
- **The owner has to be able to explain all of it.** Favour readable code. `docs/TOUR.md`
  covers the architecture from first principles (what a mixture of experts is, how the
  router is trained, why the auxiliary losses exist), the data, the training recipe and
  what each choice bought, each result, the limits, and 25 questions a skeptical
  interviewer would ask, with answers.

## Status report

End every session with: the milestone reached, the headline numbers and the script behind
each, Modal dollars used so far, what is waiting on human judging, what is unverified,
and the next three steps.

## Bandwidth (added 27 November 2026; this overrides anything above that conflicts)

The owner's internet connection is metered and expensive. Downloads to this PC are now
the scarcest resource in the project.

- **Reuse what is on disk.** Before downloading anything, check whether it is already
  here: this project's folders, the shared model cache `E:\Flagships\_cache\hf`, and the
  shared package cache `E:\Flagships\_cache\uv` (set `UV_CACHE_DIR` to it; do not use a
  per-project package cache, and do not create a new environment when an existing one
  will do).
- **Download what the work truly needs, and nothing else** (updated 27 November 2026 by
  the owner: do not let saving bandwidth seriously hold up progress, but do not waste
  it). The owner has about 15 GB left for everything they do. A download is justified
  when the project cannot move forward without it and there is no copy on disk and no
  way to do the step on the cloud side. It is waste when it duplicates something already
  here, when a smaller artefact would do, or when it is a convenience. Think twice above
  500 MB, and for anything above 2 GB record it under "Waiting for the owner" in
  PROGRESS.md instead of fetching it.
- **Move heavy data to the cloud side.** Where this project is allowed to use Modal,
  fetch large models and datasets inside Modal and bring back only results, so the bytes
  never cross the owner's connection. Where it is not allowed to use Modal, this rule
  limit simply applies. Results and model files brought back from Modal count toward it: bring back the smallest artefact that does the job (scores, logs, a quantized or half-precision model), never raw checkpoints or datasets.
- Record every download over 20 MB (what, size, why) in PROGRESS.md.
