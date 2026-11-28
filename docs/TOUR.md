# How the model works, and how well

## From a message to the next token

The tokenizer starts with a way to represent every byte. During fitting, it repeatedly merges frequent adjacent symbols. This lets short, frequent pieces share an ID and lets unfamiliar strings fall back to smaller pieces. Fitting uses training text only. The tokenizer preserves whitespace. A multibyte character can occupy several tokens.

A chat exchange has the form `<|user|>message<|end|><|assistant|>reply<|end|>`. The first marker tells the model who is speaking. The end marker is a target it can learn to emit. At inference, the program appends an assistant marker and asks for one token at a time. It divides logits by 0.8, keeps the top forty and samples. Generation stops at a role boundary, an end marker or 64 new tokens. Cropping the left side of long histories bounds the context. Training used 128-token windows. Although the position table has 256 entries, positions beyond the training window received no language-loss gradient. Both chat interfaces use the most recent 128 tokens.

## Attention and experts

The input to each of the six blocks is a row of 512 numbers per token. Token and learned position embeddings supply the initial rows. Attention projects them to queries, keys and values. Each of eight heads uses the similarity of a query to earlier keys to weight their values. A causal mask stops information from future positions. Residual connections add each sublayer’s contribution to its input. Layer normalization precedes attention and the feed-forward sublayer.

A dense feed-forward sublayer sends every token through the same two matrices and a GELU. This model has four such networks per block. Each has a hidden width of 2,048. A learned linear router computes four scores for each normalized token. The softmax turns the scores into probabilities. The token goes to the expert with the highest probability. The block multiplies its result by that probability, restores the token to its original position and adds the residual. There is no capacity cutoff or token dropping. The token embedding matrix also produces the final vocabulary logits. [Model implementation](../model.py)

The discrete choice has no ordinary derivative. Away from a tie, the selected probability still changes smoothly with the router scores. The language loss can therefore train the router through the output scale. Two other terms shape its gradients. If expert i receives fraction fᵢ of the tokens and its mean softmax probability is pᵢ, the balance penalty is 0.01 × E × Σ fᵢpᵢ for E experts. The other penalty is 0.001 times the mean squared log-sum-exp of the scores. It discourages very large logits. The model averages these penalties over layers and adds them to cross-entropy. [Switch Transformers](https://www.jmlr.org/papers/v23/21-0998.html), [ST-MoE](https://arxiv.org/abs/2202.08906)

## Pretraining data and schedule

The pretraining corpus has 1,001,002,523 general training tokens from FineWeb-Edu. It also has 61,263,595 conversation tokens (Everyday Conversations and full Smol-Magpie-Ultra chats), 24,432,413 instruction tokens (separate Magpie files) and 340,896 fiction tokens (NLTK Gutenberg). [Measured split sizes](../results/data-v2.json)

The data worker drops examples containing a normalized frozen utterance before fitting BPE or encoding. It assigns split and kind, encodes the turns, and writes unsigned 16-bit token IDs plus one mask byte per token. Mask one means assistant text or its end marker. During pretraining all target positions count. During fine-tuning the loss ignores user content and role markers.

The schedule selects a kind for each window, then permutes window indices within that kind with a coprime stride. A complete traversal visits each index once. Pretraining ran 164,125 updates of 48 windows of 128 tokens, which is 1,008,384,000 targets. It cost $5.26 metered and 2.44 A100 GPU-hours over two allocations. [Sampler](../sampling.py), [pretraining receipt](../results/pretrain.json), [cost analysis](../results/analysis.json)

Each update predicts the next token at many positions, backpropagates the language and router losses, clips the gradient norm at one and takes a fused AdamW step. The learning rate warms up over the first 3% of updates and follows a cosine schedule with a 10% floor. Peak rates are 0.0006 for pretraining and 0.00015 for every fine-tune. PyTorch autocast uses bfloat16 on the GPU. A checkpoint includes optimizer state, settings, timing counters and update number. The CPU regression test compares every resumed weight to an uninterrupted run. [Training loop](../train.py), [correctness tests](../verify_model.py)

The M3 pilot timed two architectures at batch 16 and 48 on three GPU types. On the A100 the four-expert batch-48 cell processed about 3.08 times as many tokens per second as batch 16. The A100 gave the highest steady-state tokens per dollar, at 303 million. Including cold start and all four trial cells, Modal billed about 66.0 million tokens per dollar on A100, 70.9 million on L40S and 6.4 million on H100. [Pilot and sizing results](../results/sizing.json)

## Does the mixture of experts help? Not here

The ablation trained three fresh models on exactly the same 19,709,952 targets. One was the four-expert model. One was a dense model with the same active parameters per token (23.2 million). One was a dense model with the same total parameters (61.0 million). Mean held-out cross-entropy across the four text kinds was 4.4118 nats for the sparse model, 4.3864 for dense-active and 4.2740 for dense-total. Both dense models were better, and both ran faster: 430,672 and 230,705 tokens per second against 185,010. At this scale and budget, the mixture of experts bought nothing. The project kept it because the brief asked for a mixture-of-experts model and the sizing had been frozen before the ablation result. One seed and one short budget leave the comparison uncertain, but the direction is clear. [Ablation output](../results/ablation.json)

Router analysis of the pretrained model found no dead expert in any layer on the held-out sample. Expert use is uneven: in layer 1 one expert takes 3,885 of 8,192 assignments. Differences between text kinds are modest. The largest total variation distance between two kinds' expert fractions is 0.28, between questions and stories in layer 5. Such differences can reflect punctuation, length or role markers. Inferring semantic expertise would need interventions. [Router analysis](../results/analysis.json)

## What went wrong in the first fine-tune

sft1 ran 9,893 updates on the registered mix of 85 conversation and 15 instruction windows per hundred. It answered greetings but drifted into business advice, code and stories. For example, "I am feeling a bit tired today." got advice on starting a business. `drift.py` audited the cause on Modal. It rebuilt the packed conversation stream token for token, all 61,263,595 tokens, and replayed sft1's exact windows. Everyday Conversations supplied 0.42% of the 51.5 million supervised targets. Smol-Magpie-Ultra supplied the rest. Its replies have a median of 462 tokens (Everyday: 34), mostly coding, creative writing, math, data analysis, editing, reasoning, role-play and planning. 40% of Magpie replies match a business-or-planning word list, against 6% for Everyday. Because windows were 128-token slices of long replies, 93.6% of supervised targets had no user turn anywhere in view. The model mostly learned to continue a long reply, not to answer a message. 75% of sft1's frozen-prompt replies ran to the 64-token cap. [Audit](../results/drift.json), [reply measures](../results/drift-replies.json)

## The later fine-tunes

All later fine-tunes start again from the pretrained weights and keep the model, batch, length and learning rate. They change the rows. Each row now starts at a turn boundary: as many whole earlier turns as fit in 128 tokens, then one supervised reply, padded.

- **sft2 and sft3 (deviation D1).** Rows came from all 7,413 Everyday Conversations replies and 9,695 short Magpie first exchanges. The Magpie rows came from a shard no earlier stage read, restricted to four request categories, with each reply cut to whole sentences within 48 tokens. The sampling mix was 65/35. sft2 ran 1,500 updates and overfit: 1.03 nats on training rows against 2.15 held out. sft3 ran 600 updates. [Rows](../results/drift.json), [sft2](../results/sft2.json), [sft3](../results/sft3.json)
- **sft4 (deviation D2).** It added 891,350 SODA replies from 250,000 dialogues and 35,006 DailyDialog replies, with 2% and 5% of dialogues held out. Sampling was 70% SODA, 12% DailyDialog, 12% Everyday and 6% Magpie. Held-out reply loss, read every 500 updates, fell from 2.42 to its minimum of 2.224 at update 7,500 of 8,000, and that update was delivered. [Rows](../results/dialogue.json), [sft4](../results/sft4.json)

| | sft1 | sft2 | sft3 | sft4 |
| --- | ---: | ---: | ---: | ---: |
| WikiText-2 bits per byte | 1.806 | 1.874 | 1.689 | 2.000 |
| Median reply, tokens | 64 | 36 | 36.5 | 11 |
| Shares a content word with the user's last turn | 58.7% | 60.7% | 61.3% | 25.3% |
| Business-or-planning word list | 12.7% | 8.7% | 4.7% | 1.3% |
| Held-out Everyday reply loss, nats | 2.185 | 2.154 | 2.119 | 2.302 |

[Comparison output](../results/compare-sft.json)

## Why the rule kept sft3 but the default is sft4

The D1 and D2 rules were registered before each run's replies were read. A later fine-tune had to beat sft1 on content-word overlap, the business word list and held-out Everyday loss. D2 added a gate on the first twenty prompts. sft3 passed and had the lowest Everyday loss, so the rule kept it. sft4 failed: its short replies share a word with the user's message only 25.3% of the time.

The overlap measure turned out to reward the wrong thing. A long reply that repeats the user's nouns scores well even when it makes no sense. A short social reply ("I'm doing well, thank you. How about you?") often shares no content word with the message. Deviation D3 therefore asked two model judges, Claude Opus 5.5 and Claude Sonnet 5.5, to compare the recorded sft3 and sft4 replies blind on all 150 prompts. Its rule was registered first. Opus preferred sft4 in 51 pairs and sft3 in 9, with 90 ties. Sonnet preferred sft4 in 69 and sft3 in 15, with 66 ties. The pooled share for sft4 was 0.66, with a 95% interval of 0.617 to 0.702, and agreement between the judges was kappa 0.56. sft4 became the chat default; sft3 stays the model the D1/D2 rule kept. The lesson is that a cheap automatic proxy for "responds to the message" can rank models backwards. Its numbers belong beside judgments of the replies, not in place of them. [Blind summary](../results/blind/summary.json), [method](../blind_models.py)

## How good is it?

Not good. Most replies from both models are poor, which is why so many blind pairs were ties. sft4 usually produces a short, conversational-sounding turn that is often off the point: "My new kitten fell asleep in my shoe." gets "Oh, sorry for your sleep. It's been really sleepy." sft3 produces longer replies that drift. Neither reliably follows earlier turns or remembers a name. On WikiText-2 the project's best score, 1.689 bits per byte, trails GPT-2 small (1.184) and SmolLM2-135M (1.072) by the same script. Those models saw far more data and compute. No human has voted yet; the judging page is ready and its votes override the model-judged default.

## How to read the measurements

For bits per byte, evaluate.py reads the same WikiText-2 raw-test Parquet file for every system. It splits the rows at top-level article titles and scores every content token once, with maximum context 128 and stride 64. It checks that decoding the IDs gives back the original string. The summed negative log likelihood is divided by ln(2) and the number of UTF-8 bytes. Lower means the model assigned the bytes higher probability. [Evaluation implementation](../evaluate.py)

The word measures in `drift.py` are fixed regular expressions. A hit is a word match, not a judgment. Held-out reply loss is masked cross-entropy on replies the fine-tune never trained on. In the rule, it is read on 16 random held-out Everyday rows per model, which is a small and noisy sample.

The human page gives each rater a repeatable randomized pair order and randomized sides. The server holds the source key. It pits the default (sft4) against DialoGPT-small, SmolLM2-135M-Instruct, Qwen3.5-0.8B and sft3, which makes 600 pairs. Ties count as half. The report averages votes within each prompt and resamples prompts for a 95% interval. It is conditional on the recruited readers. [Judging implementation](../judge.py)

## Running the trained weights

The CLI evaluates only the expert selected by each token. For the browser, the exporter computes all expert outputs and masks off the unselected ones. This avoids data-dependent scatter shapes in the browser backend. There is one ONNX file per chat model. Each takes one variable-length int64 token sequence and returns the final position's vocabulary logits. Each is compared with the sparsely dispatched PyTorch decoder at six input lengths. The largest absolute logit difference was 3.8e-5 for sft4 and 4.6e-5 for sft3, and the top token agreed every time. [ONNX exporter](../export.py), [sft4 check](../results/onnx-sft4.json), [sft3 check](../results/onnx-sft3.json), [browser chat](../web/index.html)

## Licences

FineWeb-Edu is ODC-By 1.0, with individual pages keeping their rights. SmolTalk's Everyday Conversations and Smol-Magpie-Ultra list Apache 2.0. The Gutenberg texts are public domain. SODA is CC BY 4.0. DailyDialog is CC BY-NC-SA 4.0 and its card forbids commercial use. sft4 was trained partly on DailyDialog, so the cautious reading is that sft4's weights are for noncommercial use and share-alike. sft3 contains no DailyDialog or SODA data. Whether weights are a derivative work is unsettled; this is not legal advice. [Data and terms](../DATA.md), [model card](../MODEL_CARD.md)

## Questions an interviewer might ask

1. **Is this model good?** No. It can produce a short, friendly-sounding turn, but most replies miss the point. Two model judges called 90 and 66 of 150 pairs ties, mostly because both replies were poor. Its best WikiText-2 score, 1.689 bits per byte, is far behind GPT-2 small's 1.184.
2. **What was trained from scratch?** All decoder weights, embeddings, positional vectors, routers and the BPE merges. Reference models enter only the evaluation, and model judges only the D3 comparison of recorded replies.
3. **Why mixture of experts if the dense model did better?** The brief asked for one, and the model size was frozen from the pilot before the ablation. The ablation then showed both dense controls beating the sparse model at equal targets, and running faster. The write-up reports that rather than hiding it. A rebuilt project at this budget should use a dense model.
4. **Are any experts dead?** None on the held-out sample in any layer. Use is uneven, and the differences between text kinds are modest, at most 0.28 total variation distance. They are not evidence of semantic specialisation.
5. **What went wrong in the first fine-tune?** The mix. Everyday conversation was 0.42% of supervised targets, Magpie replies had a median of 462 tokens, and 93.6% of targets had no user turn in their window. The model learned to continue long replies.
6. **How do you know that, rather than guess?** `drift.py` rebuilt the packed stream on Modal and found it identical to the trained one, token for token. It then replayed the exact fine-tuning windows and counted where each target came from.
7. **What did turn-aligned rows change?** Every supervised reply now has its user turn in view. Replies dropped from a 64-token median to about 36 (sft3) and 11 (sft4).
8. **Why did sft2 fail?** Repetition. About 6.5 passes over 7,413 Everyday replies drove training loss to 1.03 nats while held-out loss stayed at 2.15. sft3, with 40% of the updates, was better on every measure.
9. **Why add SODA and DailyDialog?** After D1, the remaining limit was data: there was too little everyday dialogue. SODA and DailyDialog added over 900,000 short social replies.
10. **How was sft4's step count chosen?** By held-out reply loss read every 500 updates. It was lowest at update 7,500 and slightly higher at 8,000, so that update was delivered and no retry was needed.
11. **Why is the default not the model your own rule kept?** The rule's main measure, content-word overlap, turned out to favour long replies that repeat the user's words. The rule kept sft3. A separately registered blind comparison then found that both model judges preferred sft4. The interval for the pooled preference lay above one half. The default follows that judgment of the replies; the D1/D2 record still says sft3. Human votes can reverse it.
12. **Why trust model judges at all?** Only provisionally. They saw only the anonymised sheet, the rule was fixed in advance, and two different models agreed (kappa 0.56). They are still not people, and the README says so.
13. **Why is sft4 worse on WikiText-2?** Its fine-tuning moved it furthest toward short dialogue. Its unmasked loss on general text rose to 4.36 nats against 3.15 for the pretrained model. Bits per byte measure encyclopedic prose, not conversation.
14. **How did you protect the frozen evaluation?** The 150 prompts were frozen before training, and their byte hash is checked. Literal normalized utterances were excluded from every training source, including SODA (7,678 dialogues) and DailyDialog (489).
15. **Can you rule out contamination?** No. Only literal matches were excluded. Paraphrases, and overlap with the reference models' own training data, remain possible.
16. **Why use published synthetic data?** The brief permits it. It provides turn-formatted text at a scale this budget can use. Its style and mistakes carry over; Magpie's long, advice-heavy style is what caused the first drift.
17. **Why keep the expert's probability in the output?** It gives the language loss a differentiable path to the router's scores.
18. **Why the balancing and log-sum-exp terms?** Balance discourages early concentration on one expert. The log-sum-exp term keeps router scores at a stable scale.
19. **What do active parameters mean here?** Total trainable weights minus the experts a token does not use. Embeddings, attention and router count as active.
20. **Why choose the A100?** It gave the highest eligible steady-state tokens per dollar in the pilot. L40S was slightly cheaper all-in for the short pilot itself.
21. **What did it cost?** Pretraining was $5.26 and 2.44 A100 GPU-hours. sft4 added $0.21. The whole project's metered total is $6.73 of a $10 cap. Open reservations bring the exposure to $7.22.
22. **Can someone reuse sft4?** Cautiously, for noncommercial purposes and under share-alike terms, because DailyDialog is CC BY-NC-SA 4.0. sft3 has no DailyDialog data. This is not legal advice.
23. **Does the ONNX export match PyTorch?** Yes, at six lengths for both models, with a largest logit difference of 4.6e-5 and top-token agreement everywhere. That covers ONNX Runtime on CPU. The owner's WebGPU runtime still needs its own test.
24. **Why show the first twenty replies?** The rule was frozen in advance, so a lucky conversation cannot replace a prescribed sample. The README shows sft4's twenty unedited.
25. **What would make the conclusions stronger?** Human votes from several readers, more than one training seed, and a larger held-out readout than 16 rows. A dense model trained on the same final recipe would also test whether the mixture of experts costs conversation quality.
