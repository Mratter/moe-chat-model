# A small mixture-of-experts chat model

This experiment asks how far a small decoder trained from scratch on a few dollars can go in everyday conversation. The four-expert model has 60,974,080 trainable parameters and uses 23,225,344 per token under the project’s active-parameter convention. The model, router, training loop, sampling code and chat format are in this repository. The BPE tokenizer fitted the project’s training text.

## Run it locally

Use the project environment described in DEPENDENCIES.md. After fine-tuning, `.venv/Scripts/python fetch_final.py` recovers and verifies the private model file. Start a conversation with `.venv/Scripts/python chat.py`. Type `/quit` to finish.

To build the browser chat, fetch the two npm archives listed in DEPENDENCIES.md and run `.venv/Scripts/python export.py`. Serve it with `.venv/Scripts/python -m http.server 49782 --bind 127.0.0.1 --directory work/site`. Open `http://127.0.0.1:49782`. The static files perform inference in the browser. The generated `work/site/model.onnx` takes one int64 token sequence and returns logits for the next token.

To judge conversations, run `.venv/Scripts/python judge.py` and open `http://127.0.0.1:8072`. Each person uses a distinct rater name. They can stop and return under that name. The page records votes locally in `work/judging.sqlite`. Run `.venv/Scripts/python judge.py --report` to calculate win rates and prompt-cluster confidence intervals from the real votes collected so far.

## Reproduce the experiment

The study began with a much smaller human-written corpus. The owner stopped that run before the paid comparison. Protocol v2 uses a new tokenizer, over a billion general training tokens and more than 85 million conversation and instruction tokens. Individual training targets are allocated without replacement. [Protocol and revisions](PROTOCOL.md), [data and licences](DATA.md)

The A100 won the three-device comparison by measured tokens per dollar. A cancelled L4 allocation yielded no timing. The sparse, dense-active and dense-total comparison arms start from fresh weights and replay identical windows. [Pilot results and sizing](results/sizing.json)

For the environment, recovery commands and current stage, see [dependencies](DEPENDENCIES.md) and [progress](PROGRESS.md). The [tour](docs/TOUR.md) follows a message through the decoder, explains the losses and measurements, and answers 25 questions about the experiment.

## First twenty frozen conversations

Sampling uses seed 1729 plus the one-based prompt number, temperature 0.8, top-k 40 and at most 64 new tokens. The histories are the first twenty lines in the pretraining freeze. The reply after each `Model>` is copied verbatim. [Sample renderer](samples.py)
