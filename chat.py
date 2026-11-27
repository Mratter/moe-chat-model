"""Generate local chat replies using the final v2 checkpoint and tokenizer."""

import argparse
import json
from pathlib import Path

import torch
from tokenizers import Tokenizer

from check import final
from model import Config, Decoder
from prepare import END, USER, ASSISTANT, SPECIAL


def load(weights=None):
    config = Config(**json.loads(Path("results/sizing.json").read_text())["config"])
    model = Decoder(config)
    model.load_state_dict(torch.load(weights or final()["weights"], map_location="cpu", weights_only=True))
    return model.eval(), Tokenizer.from_file("tokenizer-v2.json")


@torch.inference_mode()
def reply(model, tok, turns, seed):
    ids = []
    for i, text in enumerate(turns):
        if any(m in text for m in SPECIAL):
            raise ValueError("A turn contains a reserved chat marker")
        ids += [ASSISTANT if i % 2 else USER] + tok.encode(text).ids + [END]
    ids.append(ASSISTANT)
    generated = []
    rng = torch.Generator().manual_seed(seed)
    for _ in range(64):
        logits = model(torch.tensor([ids[-min(128, model.c.context) :]]))[0][0, -1]
        scores, vocab = (logits / 0.8).topk(40)
        token = vocab[torch.multinomial(scores.softmax(0), 1, generator=rng)].item()
        if token in (END, USER, ASSISTANT):
            break
        generated.append(token)
        ids.append(token)
    return tok.decode(generated)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--message")
    parser.add_argument("--seed", type=int, default=1729)
    parser.add_argument("--weights", help="defaults to the kept fine-tune in results/final.json")
    args = parser.parse_args()
    torch.set_num_threads(2)
    model, tok = load(args.weights)
    history = []
    while True:
        try:
            user = args.message if args.message is not None else input("You> ")
        except (EOFError, KeyboardInterrupt):
            break
        if user.strip() == "/quit":
            break
        history.append(user)
        answer = reply(model, tok, history, args.seed + len(history) // 2)
        print(answer)
        history.append(answer)
        if args.message is not None:
            break
