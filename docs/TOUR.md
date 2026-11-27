# How the model works

## From a message to the next token

The tokenizer starts with a way to represent every byte. During fitting, it repeatedly merges frequent adjacent symbols. This lets short, frequent pieces share an ID and lets unfamiliar strings fall back to smaller pieces. Fitting uses training text only. The tokenizer preserves whitespace. A multibyte character can occupy several tokens.

A chat exchange has the form `<|user|>message<|end|><|assistant|>reply<|end|>`. The first marker tells the model who is speaking. The end marker is a target it can learn to emit. At inference, the program appends an assistant marker and asks for one token at a time. It divides logits by 0.8, keeps the top forty and samples. Generation stops at a role boundary, an end marker or 64 new tokens. Cropping the left side of long histories bounds the context. Training used 128-token windows. Although the position table has 256 entries, positions beyond the training window received no language-loss gradient. Both chat interfaces use the most recent 128 tokens.

## Attention and experts

The input to each of the six blocks is a row of 512 numbers per token. Token and learned position embeddings supply the initial rows. Attention projects them to queries, keys and values. Each of eight heads uses the similarity of a query to earlier keys to weight their values. A causal mask stops information from future positions. Residual connections add each sublayer’s contribution to its input. Layer normalization precedes attention and the feed-forward sublayer.

A dense feed-forward sublayer sends every token through the same two matrices and a GELU. This model has four such networks per block. Each has a hidden width of 2,048. A learned linear router computes four scores for each normalized token. The softmax turns the scores into probabilities. The token goes to the expert with the highest probability. The block multiplies its result by that probability, restores the token to its original position and adds the residual. There is no capacity cutoff or token dropping. The token embedding matrix also produces the final vocabulary logits. [Model implementation](../model.py)

The discrete choice has no ordinary derivative. The selected probability still changes smoothly with the router scores away from a tie. The language loss can therefore train the router through the output scale. Two other terms shape its gradients. If expert i receives fraction fᵢ of the tokens and its mean softmax probability is pᵢ, the balance penalty is 0.01 × E × Σ fᵢpᵢ for E experts. The other penalty is 0.001 times the mean squared log-sum-exp of the scores. It discourages very large logits. The model averages these penalties over layers and adds them to cross-entropy. [Switch Transformers](https://www.jmlr.org/papers/v23/21-0998.html), [ST-MoE](https://arxiv.org/abs/2202.08906)

## What the data buys

The replacement corpus has over a billion general training tokens and over 85 million conversation and instruction tokens. FineWeb-Edu supplies broad English prose. Full Magpie and Everyday Conversations dialogues supply turns. Separate Magpie files supply request–answer pairs. Some assistant replies are lengthy. The fiction slice is small enough that its weight matters to the maximum affordable fresh-token schedule. [Sources and licensing](../DATA.md), [measured split sizes](../results/data-v2.json)

The data worker drops examples containing a normalized frozen utterance before fitting BPE or encoding. It assigns split and kind, encodes the turns, and writes unsigned 16-bit token IDs plus one mask byte per token. Mask one means assistant text or its end marker. During pretraining all target positions count. During fine-tuning the loss ignores user content and role markers. Long responses can span several windows. A sampled window can begin halfway through an answer. The model sometimes has to predict the continuation without seeing the request.

The schedule selects a kind for each window. A coprime stride permutes window indices within that kind. A complete traversal visits each index once. The single overlap between adjacent windows is input context. Their prediction targets are disjoint. Fine-tuning starts after the indices used by pretraining for each kind. A launcher checks all requested counts before paying for a worker. The worker verifies the packed bytes and repeats the capacity check. This controls repeated access to packed positions. Two upstream pages can still contain the same prose. [Sampler](../sampling.py), [capacity calculation](../size_run.py)

## What the training choices bought

Each update predicts the next token at many positions, backpropagates the language and router losses, clips the gradient norm at one and takes a fused AdamW step. The learning rate warms up over the first 3% of updates and follows a cosine schedule with a 10% floor. Peak rates are 0.0006 for pretraining and 0.00015 for fine-tuning. PyTorch autocast uses bfloat16 on the GPU. Gradients, optimizer states and model weights use ordinary PyTorch parameter precision. Fixed update numbers determine the data order. A checkpoint includes optimizer state, settings, timing counters and update number. The CPU regression test compares every resumed weight to an uninterrupted run. [Training loop](../train.py), [correctness tests](../verify_model.py)

M3 changed GPU type, architecture and batch size. All trials used the same sampler, context, warmup exclusion and held-out windows. On the A100 the four-expert batch-48 cell processed about 3.08 times as many tokens per second as batch 16. The eight-expert architecture did less feed-forward work per token and dispatched more, smaller expert batches. It ran slower in this pilot. Batching improvements and the choice of hardware have measurements. The learning-rate schedule and auxiliary coefficients were held fixed. This experiment cannot estimate their individual effects. [Pilot and sizing results](../results/sizing.json)

Including cold start and all four trial cells, Modal billed about 66.0 million tokens per dollar on A100, 70.9 million on L40S and 6.4 million on H100. L40S was cheaper for this short mixed workload. The preregistered choice for sustained batch-48 training used steady-state rates, where A100 led. The final model’s ledger reports the realized cost. [Metered comparison](../results/analysis.json)

## How to read the measurements

The ablation uses three fresh models trained on exactly the same windows. One dense model matches the MoE’s active parameter count and the other matches its total count. For a bias-free two-matrix expert, one extra hidden unit adds two times the block width in weights. Adding half the expert count to each dense hidden width accounts for the router matrix. Matching parameters does not equalize kernel launches or memory traffic. Throughput measures the combined effect.

The per-kind routing tables count the expert chosen by each token at each layer. Zero assignments means dead on this particular held-out sample. Total variation distance is half the sum of absolute differences between two kinds’ expert fractions. It ranges from zero for identical distributions to one for disjoint distributions. A difference between fiction and questions can reflect punctuation, formatting or vocabulary. Inferring semantic expertise would require interventions. Held-out cross-entropy is an ordinary, unmasked next-token readout, including after fine-tuning.

For bits per byte, evaluate.py reads the same WikiText-2 raw-test Parquet file for every system. It joins rows with newlines and splits at top-level article titles. An initial boundary ID provides context for the first token of each document. It scores every content token once with maximum context 128 and stride 64. It checks that decoding the content IDs yields exactly the original string. The sum of negative log likelihoods in nats is divided by ln(2) and the number of UTF-8 bytes. Lower values mean the model assigned higher probability to those bytes. The short common context and text serialization are part of the result. [Evaluation implementation](../evaluate.py)

The blind page gives each rater a repeatable randomized pair order and randomized sides. The server holds the source key. The database records one vote per rater, prompt and reference. Ties count as half. The report averages votes within each prompt and gives observed prompts equal weight. Its 95% percentile interval resamples prompt groups together. It is conditional on the recruited readers. The interface can be resumed under the same rater name. [Judging implementation](../judge.py)

## Running the trained weights

The CLI evaluates only the expert selected by each token. For the browser, the exporter computes all expert outputs and masks off the unselected ones. This costs extra arithmetic and avoids requiring a browser backend to implement data-dependent scatter shapes. The ONNX input is one variable-length sequence of int64 token IDs. Its output is the final position’s vocabulary logits. Sampling and the conversation history live outside the graph. The export check compares these logits directly to the original sparsely dispatched PyTorch decoder at several input lengths. [ONNX exporter](../export.py), [browser chat](../web/index.html)

## Questions an interviewer might ask

1. **What was trained from scratch?** All decoder weights, embeddings, positional vectors, routers and the BPE merges. The comparison models enter only the evaluation.
2. **Why use published synthetic chats?** They provide enough turn-formatted text for meaningful training under this budget. Their style and mistakes can carry over.
3. **What went wrong in v1?** Its 8.99 million tokens included only 3.38 million general tokens. The proposed spending could quickly recycle most of the training set.
4. **How did you protect the human evaluation?** Freeze 150 prompts before training, verify the byte hash and exclude literal normalized utterances from both BPE and packed examples.
5. **Can you rule out contamination?** Only the tested literal matches and intentional inclusion of test splits. Paraphrases and overlap with public reference-model pretraining remain possible.
6. **Why tag the data?** The sampler can enforce kind-specific exposure, and held-out counts can show whether routing differs by text kind.
7. **What makes attention causal?** Position t only attends to keys up to t. A gradient test verifies zero dependence of prefix logits on later input embeddings.
8. **Do sequences share document context?** Adjacent packed examples can occur in one causal window. End markers mark the boundary. There is no separate cross-document attention mask.
9. **Why retain the expert’s probability?** It gives language loss a differentiable path to the router’s scores.
10. **Does every expert get task gradients on every batch?** An expert with no assignments receives no token-dependent learning signal in that batch. The empty-expert test exercises that case.
11. **Why train a balancing term?** Early concentration can deprive other experts of examples. This term discourages concentration without forcing equal counts at inference.
12. **Why penalize router log-sum-exp?** Large absolute scores can harm numerical stability. That penalty acts on their scale.
13. **What do active parameters mean here?** Total trainable weights minus the inactive feed-forward experts per token. The shared embeddings, output projection, attention and router count as active.
14. **Does the sparse model use proportionally less memory?** Every expert’s weights and training optimizer states still occupy memory.
15. **Why two dense controls?** One asks what the same active-weight budget can do. The other asks what the same total storage can do when all feed-forward weights participate.
16. **What else is held fixed?** The tokenizer, windows, update count, sequence length, optimizer settings, seed and evaluation windows across ablation arms.
17. **Why choose the A100?** It gave the highest eligible steady-state tokens per dollar among completed device trials. The metric includes an allowance for CPU and memory.
18. **What does the pilot timer omit?** The first four updates, checkpoint writes, setup and held-out evaluation. Provider charges include billed resources outside that timed inner loop.
19. **What happens on interruption?** The next bounded launch loads the latest compatible optimizer and model checkpoint. Finished pilot cells already have reports.
20. **How much text repeated?** No planned target window repeats within the main model’s two stages. The dense and sparse controls deliberately share examples. Upstream duplicate wording is a separate question.
21. **Why can a fluent model fail at conversation?** Ordinary next-token loss rewards plausible continuations. A reply can be fluent while ignoring the user or losing a detail from an earlier turn.
22. **Why compare in bits per byte?** Tokenizers split identical text differently. Normalizing the log probability by identical original bytes gives a common denominator.
23. **Why show the first twenty replies?** The rule was frozen in advance. A lucky conversation cannot replace one of the prescribed samples.
24. **Does running ONNX prove WebGPU support?** The parity check exercises standard operators in ONNX Runtime. Browser inference uses WASM. The owner’s separate WebGPU runtime needs its own integration test.
25. **What would make the conclusions stronger?** Independent training seeds, more held-out text by kind and completed votes from several readers. Each addresses a different source of uncertainty.
