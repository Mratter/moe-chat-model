# Model card

## Intended use

A private research model for short, everyday English conversations. The experiment tests how much conversation a small routed decoder can learn on a fixed budget. It has no retrieval, tools, factual verification or safety fine-tuning. Its replies can invent facts, echo training material, switch topics or generate offensive content. It is unsuitable for decisions that depend on a reliable answer.

## Architecture and training

Six causal decoder blocks, width 512, eight attention heads, four feed-forward experts per block, top-one routing and a learned position table. The total parameter count is 60,974,080. The project’s active-weight count is 23,225,344 per token. Inputs use a project-trained 8,192-symbol byte-level BPE. Training and chat use a 128-token window. All weights start at random initialization. Known references and model revisions are confined to evaluation.

Pretraining combines educational web pages, published synthetic conversation and instructions, and a small public-domain fiction slice. Fine-tuning scores assistant text and end markers.

Two fine-tunes of the same pretrained weights are offered. sft4, the chat default, was fine-tuned on 70% SODA, 12% DailyDialog, 12% Everyday Conversations and 6% short Magpie replies (deviation D2). sft3 was fine-tuned on Everyday Conversations and short Magpie replies only (D1); it contains no SODA or DailyDialog data. Model judges chose sft4 as the default under D3; the registered D1/D2 rule kept sft3. See README.md for both models' numbers. The brief permits already published synthetic data. No model was queried to produce training targets. The frozen conversations were excluded by normalized literal matching. [Source data and terms](DATA.md), [data manifest](results/data-v2.json), [protocol](PROTOCOL.md)

## Evidence and limits

Each control model received 19,709,952 tokens and the same held-out readout. Mean cross-entropy across four text kinds was 4.4118 nats for the sparse arm, 4.3864 for dense-active and 4.2740 for dense-total. Both dense models also trained faster on the comparison hardware. One seed and one early training budget leave uncertainty about other settings. [Ablation output](results/ablation.json)

WikiText-2 raw-test bits per byte measures next-token prediction on the specified serialization. Human preference measures conversational fit to a particular prompt. The blind comparison uses DialoGPT-small, SmolLM2-135M-Instruct and Qwen3.5-0.8B. The last is a larger upper reference. Readers can select a tie. Results depend on the people recruited, which prompts receive votes and the fixed sample drawn from each model. No automatic preferences are filled in for missing readers. [Evaluation protocol](PROTOCOL.md)

The training kinds are broad. Router preference for one kind can reflect punctuation, length or role markers. A zero count only describes the sampled validation windows. Public training sets can contain duplicated text or passages related to published benchmarks. Direct checking cannot establish whether a reference model has seen a test item.

## Licences of the fine-tuning data

SODA is released under CC BY 4.0. DailyDialog is released under CC BY-NC-SA 4.0, and its dataset card says it may not be used commercially. This project is private and noncommercial. For anyone reusing the sft4 weights, the cautious reading is to treat them as a derivative of DailyDialog. That means noncommercial use only, attribution to the DailyDialog and SODA authors, and sharing any derived model under the same CC BY-NC-SA 4.0 terms. Whether model weights are a derivative work is legally unsettled. This is not legal advice. sft3 was not trained on DailyDialog or SODA. Its fine-tuning data (Everyday Conversations and Smol-Magpie-Ultra) list Apache 2.0, and its pretraining data are the same as sft4's. [Sources and terms](DATA.md)

## Access

The tokenizer and experiment receipts are tracked locally. The final PyTorch weights and browser ONNX file are private artifacts. The owner has not selected a public name or a model distribution licence. [Local usage](README.md)
