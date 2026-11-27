# Model card

## Intended use

A private research model for short, everyday English conversations. The experiment tests how much conversation a small routed decoder can learn on a fixed budget. It has no retrieval, tools, factual verification or safety fine-tuning. Its replies can invent facts, echo training material, switch topics or generate offensive content. It is unsuitable for decisions that depend on a reliable answer.

## Architecture and training

Six causal decoder blocks, width 512, eight attention heads, four feed-forward experts per block, top-one routing and a learned position table. The total parameter count is 60,974,080. The project’s active-weight count is 23,225,344 per token. Inputs use a project-trained 8,192-symbol byte-level BPE. Training and chat use a 128-token window. All weights start at random initialization. Known references and model revisions are confined to evaluation.

Pretraining combines educational web pages, published synthetic conversation and instructions, and a small public-domain fiction slice. Fine-tuning scores assistant text and end markers. The brief permits already published synthetic data. No model was queried to produce training targets. The frozen conversations were excluded by normalized literal matching. [Source data and terms](DATA.md), [data manifest](results/data-v2.json), [protocol](PROTOCOL.md)

## Evidence and limits

Each control model received 19,709,952 tokens and the same held-out readout. Mean cross-entropy across four text kinds was 4.4118 nats for the sparse arm, 4.3864 for dense-active and 4.2740 for dense-total. Both dense models also trained faster on the comparison hardware. One seed and one early training budget leave uncertainty about other settings. [Ablation output](results/ablation.json)

WikiText-2 raw-test bits per byte measures next-token prediction on the specified serialization. Human preference measures conversational fit to a particular prompt. The blind comparison uses DialoGPT-small, SmolLM2-135M-Instruct and Qwen3.5-0.8B. The last is a larger upper reference. Readers can select a tie. Results depend on the people recruited, which prompts receive votes and the fixed sample drawn from each model. No automatic preferences are filled in for missing readers. [Evaluation protocol](PROTOCOL.md)

The training kinds are broad. Router preference for one kind can reflect punctuation, length or role markers. A zero count only describes the sampled validation windows. Public training sets can contain duplicated text or passages related to published benchmarks. Direct checking cannot establish whether a reference model has seen a test item.

## Access

The tokenizer and experiment receipts are tracked locally. The final PyTorch weights and browser ONNX file are private artifacts. The owner has not selected a public name or a model distribution licence. [Local usage](README.md)
