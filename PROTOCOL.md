# Training and evaluation protocol

The target is a few turns of everyday English. A reply can be fluent and still forget the last thing the speaker said. We will measure next-token prediction and conversation separately.

## Design choices before training

A dense decoder uses the same feed-forward weights for every token. Switch Transformers route a token through one expert. We will keep the selected expert's softmax probability in the output so the language loss can train the router. We'll count assignments before mixing the outputs. An auxiliary loss penalises concentrating both assignments and probability on the same expert. A small squared log-sum-exp penalty keeps router logits in a manageable range. [Switch Transformers](https://www.jmlr.org/papers/v23/21-0998.html), [ST-MoE](https://arxiv.org/abs/2202.08906)

At small scale, Tapaninaho found gains from routing projections on BabyLM. Jain et al. reported a BabyLM gain with experts that see different amounts of context. Those architectures change more than the feed-forward layer, and their benchmarks test different skills than chatting. Here the attention, tokenizer and token order will be shared across the three arms. One dense arm uses the width of a single expert. The other uses the combined width of all experts. Record the small parameter difference due to the router. [MoEP](https://aclanthology.org/2025.babylm-main.39/), [XpertGPT](https://aclanthology.org/2026.babylm-main.60/)

SmolLM2 evaluated data choices with cheaper experiments and changed the mix during training. We will pretrain on tagged text and conversations, then train on assistant replies. Pack short examples for pretraining. Time candidate batch sizes with the same sequence length, optimizer step, device and precision. Record throughput after warmup and sample held-out loss. A few dollars buys too little compute to assume that a larger model wins. [SmolLM2](https://arxiv.org/html/2502.02737v1)

## Cost before the pilot

Provisional envelopes in USD: data and pilot 0.60, three-arm comparison 1.80, main training 4.00, evaluation and recovery 0.60. The total cap is 7.00. The L4 list price is $0.000222 per second, CPU $0.0000131 per physical core-second and RAM $0.00000222 per GiB-second. For each proposed paid call bound resources, container count, setup, idle time, timeout and retries. Reserve the maximum in the shared ledger before launch. Reconcile actuals separately, keeping unreconciled reservations in the cap. Freeze model size, target tokens and expected cost here after the pilot. [Modal pricing](https://modal.com/pricing)

## Frozen outcomes

- Each line in `eval/conversations.tsv` is one prompt. Tabs separate user, assistant and user utterances in order. All systems get exactly that history. Fixed seed 1729 plus the one-based line number, temperature 0.8, top-k 40, maximum 64 new tokens. Stop at end of reply. Use each reference's native format and disable thinking for Qwen where supported. Publish the first twenty project replies verbatim.
- Score WikiText-2 raw test with GPT-2 small, SmolLM2-135M base and our model. Use identical UTF-8 text, document boundary convention and a common maximum context. Count each content token exactly once with a rolling context and divide summed negative log likelihood by ln(2) and the number of original bytes. Record revisions, context, stride, bytes and exclusions. Keep test data out of tuning.
- For each prompt compare our model with each of DialoGPT-small, SmolLM2-135M-Instruct and Qwen3.5-0.8B. Randomize pair order and sides per rater. Keep the answer key separate from the page. Readers choose left, right or tie based on coherence, relevance and fit to prior turns. Report per-reference scores with ties worth half, counts of prompts and raters, and 95% intervals by resampling prompts with their votes together. Interpret intervals as conditional on the people recruited. Wait for real votes.
- For the ablation fix the split, sampled windows, batch size, optimizer, seed, token count and held-out readout before running. Report cross-entropy, throughput, parameters and router counts by layer and data kind. A dead expert has zero held-out assignments. Report rarely selected experts as counts too. One seed cannot estimate training variance.
