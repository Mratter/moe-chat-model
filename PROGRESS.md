# Progress

## Protocol v2

M1 rebuilt on 27 November. The private Volume is `chat-moe-training-v2`. Its packed training splits contain 1,001,002,523 general tokens, 61,263,595 conversation tokens, 24,432,413 instruction tokens and 340,896 fiction tokens. The worker fitted an 8,192-entry BPE on filtered v2 training text. Source revisions, split sizes and the checksums of all sixteen packed files are in `results/data-v2.json`. All 150 frozen prompts retain their original bytes. V1’s 8,986,761 tokens and original tokenizer remain the M2 correctness fixture only.

The stopped v1 L4 controller held the Windows file lock after its app stopped. Its app had zero running containers and no provider billing rows on reconciliation. Keep its $0.27 reservation until a provider charge is reported or billing is closed. The v2 CPU preparation job completed. The first v2 L4 sandbox timed out before returning a worker. No pilot timings were recovered from either sandbox. A timed Modal Function with the official PyTorch wheel now runs the same preregistered trials. Never resume a GPU job through the old sandbox launcher.

From the repository root, set `$env:UV_CACHE_DIR="E:/Flagships/_cache/uv"`. Run `.venv/Scripts/python rent.py pilot L4`, and likewise for L40S and A100. Each command reserves worst-case cost, calls Modal through uv, checks the private Volume and resumes unfinished trials. Reconcile after each launch with `.venv/Scripts/python billing.py`. After three completed pilots run `.venv/Scripts/python size_run.py`, record the choice, manifest hash and expected cost in PROTOCOL.md, then use `rent.py ablation DEVICE`, `rent.py pretrain DEVICE` and `rent.py sft DEVICE`. Use `.venv/Scripts/python check.py` for the frozen prompts, corpus receipt, sampling bounds, M2 checks and current ledger. Human judging awaits the four complete reply sets.

M3 completed on A100, L40S and H100. L4 stayed in the allocation queue and was cancelled. The sizing decision is frozen in PROTOCOL.md and results/sizing.json. The chosen A100 cell supports a plan of 1.008 billion pretraining tokens and 60.78 million fine-tuning input tokens. Run `.venv/Scripts/python rent.py ablation A100` first. All three arms have the same 19,709,952 target tokens and pass the per-kind capacity check.

M4 finished. Each arm saw 19,709,952 targets. Macro validation cross-entropies were 4.4118 nats (MoE), 4.3864 (dense active) and 4.2740 (dense total). The dense arms also ran faster. See results/ablation.json and analyze.py. Pretraining started on the A100 under app `ap-SzGidl0afAz0TXMHvo9xpU`. Use its app logs to read checkpoint updates, and `chat-moe-training-v2:/pretrain/progress.json` for the durable step number. The single launch reserves $4.68 and has a 7,269-second execution timeout. If it finishes, reconcile then run the SFT stage. If the controller disappears, inspect the app state and receipt before renting a replacement.

All reference reply sets are complete. GPT-2 scored 1.1843 BPB and SmolLM2-135M base scored 1.0723 BPB over the same 1,291,951 WikiText bytes. The project reply set and project BPB depend on the fine-tuned checkpoint. No human votes have been recorded. Both comparison controls beat the early sparse arm. The first two interrupted L4 sandboxes have zero reported charges and their original bounds remain in the cap calculation pending late billing. The separate L4 Function incurred a small CPU image-build charge.

The packed corpus and checkpoints stay on the private Volume. Reproducible raw download cache files were released after verifying the pack manifest. To measure retained storage, run `uv run --with modal python storage.py`; `billing.py` reconciles identified Volume billing rows when they appear. An interrupted training relaunch reads the durable step count and reserves for the remaining work.

## Metered connection

The owner added the bandwidth limit during pretraining on 27 November. The corpus, reference scores, reference replies, npm archives, project environment and WikiText test file were already available. The shared uv cache served the installed Modal 1.6.4 client offline. The full-precision training checkpoint stays in the private Volume. The fine-tuning worker will save a 16-bit inference copy, measure the rounding against the master on four held-out windows, and record its byte count and SHA-256. The fetch command permits an inference file up to 200,000,000 bytes. Project BPB, frozen replies and ONNX use that same inference copy. The ONNX file is built on this PC. No new transfer over 20 MB has occurred since the limit was added.

The first pretraining allocation reached its 7,269-second limit. Modal billed $4.35098555. A second allocation resumed the same optimizer and sample schedule and saved step 123,831. Its receipt is `results/modal/pretrain-ba49eef6ee.json`, with a $2.35 maximum reservation and a 3,442-second timeout.

Pretraining finished all 164,125 updates and 1,008,384,000 targets across the two allocations. Modal metered $5.26171896 and 2.44457 A100 GPU-hours. The full-precision master checksum is in `results/pretrain.json`. Conversational fine-tuning started with the registered per-kind offsets. Its receipt is `results/modal/sft-72953083a9.json`.

## Deviation D1: everyday-conversation fine-tune (28 November)

Diagnosis (`drift.py`, `results/drift.json`, `results/drift-replies.json`): Everyday Conversations supplied 0.42% of the first fine-tune's 51.5M supervised targets; Smol-Magpie-Ultra (median reply 462 tokens, mostly coding, writing, math, analysis, editing, reasoning, role-play and planning) supplied the rest. 93.6% of targets had no user turn in their 128-token window. 75% of first fine-tune replies ran to the 64-token cap.

Fix: turn-aligned rows (whole earlier turns + one reply), 65% Everyday / 35% short Magpie replies, from `/pretrain/weights.pt`. `sft2` (1,500 updates) overfit (1.03 nats train vs 2.15 held out). `sft3` (600 updates) was kept by the rule registered in PROTOCOL.md before its replies were read (`compare.py`, `results/compare-sft.json`, `results/final.json`). BPB: sft1 1.806, sft2 1.874, sft3 1.689. Business/planning word-list hits on the 150 frozen prompts: 12.7% -> 4.7%; median reply 64 -> 36.5 tokens; shares a content word with the last user turn 58.7% -> 61.3%. Replies are shorter and less off-track but still mostly incoherent.

Kept weights: `work/sft3-weights.pt` (121,977,861 bytes, sha256 f956b6fb..., download over 20 MB, needed for local chat and ONNX). sft2 weights stay on the Volume. ONNX (`results/onnx.json`) rebuilt from sft3 and checked against PyTorch at six lengths (max abs error 4.6e-5). CLI chat and the static page were run; the judging page serves the sft3 set with zero votes.

Modal this session: $0.2245 metered (three CPU audit/build jobs, two A100 fine-tunes, two CPU scoring jobs). Remote scoring: `$env:CHAT_MOE_RUN="sft3"; rent.py replies CPU`.

Next: collect human votes (`judge.py`); if more conversation quality is wanted, the data ceiling is Everyday Conversations' 7,413 replies, so a larger everyday dialogue source is the next lever.

## Deviation D2: SODA and DailyDialog (28 November)

`dialogue.py` built rows on Modal: 891,350 SODA replies from 250,000 dialogues (CC BY 4.0) and 35,006 DailyDialog replies (CC BY-NC-SA 4.0), with 2% and 5% of dialogues held out, plus the D1 rows. `sft4` trained for 8,000 updates (70% SODA, 12% DailyDialog, 12% Everyday, 6% Magpie). Held-out loss bottomed at update 7,500 (mean 2.224) and rose slightly by 8,000, so no retry. The worker delivered update 7,500 (`results/sft4.json`).

Registered comparison (`results/compare-sft.json`): sft4 reached 2.00 bits per byte, median reply 11 tokens and 1.3% business-or-planning hits, but shared a content word with the last user turn in only 25.3% of replies (first twenty prompts: 20%). Its held-out Everyday loss on the D1 readout was 2.302. It fails the rule, so sft3 stays the kept model. ONNX, the README samples and the judging set are unchanged from sft3. Its replies read like short social turns but often ignore the question; the overlap measure penalizes that, and only human votes can settle which reads better. sft4 weights stay on the Volume (`/sft4/inference-fp16.pt`; `fetch_final.py sft4` if the owner wants them).

Modal for D2: $0.2304 (row build $0.0048, fine-tune $0.2101, scoring $0.0155). Session total: $0.4549. No new download.

## Deviation D3 applied: sft4 is the chat default (28 November)

The blind model-judged comparison (`blind_models.py`, `results/blind/summary.json`) met its registered rule, so `chat.py`, the browser page and the judging page now default to sft4. sft3 remains the D1/D2 kept model and can be chosen with `chat.py --model sft3` or from the page's menu. `export.py` writes `work/site/sft4.onnx` and `sft3.onnx`, each checked against PyTorch at six lengths (largest error 3.8e-5 and 4.6e-5, with every top token agreeing), plus `models.json`. `judge.py` serves sft4 against the three references and sft3, for 600 pairs; 0 votes are recorded, and votes now store which project set they judged. `check.py` verifies the default and recomputes the blind summary from the judge files and the stored key. It also checks that the sheet matches the recorded replies, and checks both exports and both weight files. Headless Edge loaded the page: sft4 was selected by default and replied to "Hello! How are you today?". README samples are sft4's first twenty replies. MODEL_CARD.md covers the DailyDialog terms. docs/TOUR.md is rewritten for the final state. No Modal spend; no downloads.
