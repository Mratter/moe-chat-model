"""Compare two fine-tunes on the frozen prompts and record which one is kept (deviation D1).

.venv/Scripts/python compare.py           -> results/compare-sft.json, results/final.json
The decision rule is written in PROTOCOL.md before the second fine-tune's replies were read.
"""

import json
from pathlib import Path

import torch
from tokenizers import Tokenizer

from drift import replies_report

CANDIDATES = {
    "project": dict(weights="work/final-weights.pt", receipt="results/sft.json"),
    "project-sft2": dict(weights="work/sft2-weights.pt", receipt="results/sft2.json"),
}
# Five everyday messages named by the owner, sent alone at the chat command's default seed.
FIVE = ["Hello! How are you today?", "I am feeling a bit tired today.", "What is your favorite food?",
        "Can you tell me something about dogs?", "What should I do this weekend?"]


def held_out(tag):
    """Masked reply cross-entropy on held-out Everyday Conversations rows, from the sft2 worker readout."""
    report = json.loads(Path("results/sft2.json").read_text())
    valid = report["parents"]["sft1"] if tag == "project" else report["training"]["valid"]
    return {k: v["ce_nats"] for k, v in valid.items()}


def main():
    from chat import load, reply

    torch.set_num_threads(2)
    tok = Tokenizer.from_file("tokenizer-v2.json")
    prompts = Path("eval/conversations.tsv").read_text(encoding="utf8").splitlines()
    out = {"rule": "Keep project-sft2 only if, on the 150 frozen prompts, it shares a content word with the last "
                   "user turn more often, matches the business/planning word list less often, and its held-out "
                   "Everyday Conversations reply loss is lower. Otherwise keep project.", "candidates": {}}
    for tag, c in CANDIDATES.items():
        model, _ = load(c["weights"])
        row = replies_report(f"results/eval/replies-{tag}.json", prompts, tok)
        row["bpb"] = json.loads(Path(f"results/eval/bpb-{tag}.json").read_text())["bpb"]
        row["held_out_ce_nats"] = held_out(tag)
        row["five_messages_seed_1729"] = {m: reply(model, tok, [m], 1729) for m in FIVE}
        out["candidates"][tag] = row
    a, b = out["candidates"]["project"], out["candidates"]["project-sft2"]
    on_topic = "shares_a_content_word_with_last_user_turn"
    better = (b["rates"][on_topic] > a["rates"][on_topic]
              and b["rates"]["business_or_planning"] < a["rates"]["business_or_planning"]
              and b["held_out_ce_nats"]["everyday"] < a["held_out_ce_nats"]["everyday"])
    kept = "project-sft2" if better else "project"
    out["kept"] = kept
    Path("results/compare-sft.json").write_bytes((json.dumps(out, indent=2, ensure_ascii=False) + "\n").encode())
    Path("results/final.json").write_bytes((json.dumps({"tag": kept, **CANDIDATES[kept]}, indent=2) + "\n").encode())
    print(json.dumps(out, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
