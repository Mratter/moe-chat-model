"""Compare the fine-tunes on the frozen prompts and record which one is kept (deviations D1 and D2).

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
    "project-sft3": dict(weights="work/sft3-weights.pt", receipt="results/sft3.json"),
    "project-sft4": dict(weights="work/sft4-weights.pt", receipt="results/sft4.json"),
}
# Five everyday messages named by the owner, sent alone at the chat command's default seed.
FIVE = ["Hello! How are you today?", "I am feeling a bit tired today.", "What is your favorite food?",
        "Can you tell me something about dogs?", "What should I do this weekend?"]


def held_out(tag):
    """Masked reply cross-entropy on held-out Everyday Conversations rows, from the sft2 worker readout."""
    if tag == "project":
        valid = json.loads(Path("results/sft2.json").read_text())["parents"]["sft1"]
    else:
        report = json.loads(Path(CANDIDATES[tag]["receipt"]).read_text())
        # D2 delivers the update chosen by held-out loss; read the same readout for that update.
        valid = report.get("selected_valid") or report["training"]["valid"]
    return {k: v["ce_nats"] for k, v in valid.items()}


def main():
    from chat import load, reply

    torch.set_num_threads(2)
    tok = Tokenizer.from_file("tokenizer-v2.json")
    prompts = Path("eval/conversations.tsv").read_text(encoding="utf8").splitlines()
    out = {"rule": "A later fine-tune passes if, on the 150 frozen prompts, it shares a content word with the last "
                   "user turn more often than project, matches the business/planning word list less often, and its "
                   "held-out Everyday Conversations reply loss is lower. Keep the passing one with the lowest held-out "
                   "Everyday loss; if none passes keep project. D2 adds a gate on the first twenty frozen prompts "
                   "(the README samples): the reply must share a content word with the last user turn at least as "
                   "often as project and match the list/markdown pattern no more often.", "candidates": {}}
    for tag, c in CANDIDATES.items():
        # Weights stay on Modal unless kept; replies and scores came from rent.py replies CPU.
        model = load(c["weights"])[0] if Path(c["weights"]).exists() else None
        row = replies_report(f"results/eval/replies-{tag}.json", prompts, tok)
        row["first_twenty"] = replies_report(f"results/eval/replies-{tag}.json", prompts, tok, limit=20)
        row["bpb"] = json.loads(Path(f"results/eval/bpb-{tag}.json").read_text())["bpb"]
        row["held_out_ce_nats"] = held_out(tag)
        if model is not None:
            row["five_messages_seed_1729"] = {m: reply(model, tok, [m], 1729) for m in FIVE}
        out["candidates"][tag] = row
    a = out["candidates"]["project"]
    on_topic = "shares_a_content_word_with_last_user_turn"
    passing = [t for t, b in out["candidates"].items() if t != "project"
               and b["rates"][on_topic] > a["rates"][on_topic]
               and b["rates"]["business_or_planning"] < a["rates"]["business_or_planning"]
               and b["held_out_ce_nats"]["everyday"] < a["held_out_ce_nats"]["everyday"]
               and b["first_twenty"]["rates"][on_topic] >= a["first_twenty"]["rates"][on_topic]
               and b["first_twenty"]["rates"]["markdown_list"] <= a["first_twenty"]["rates"]["markdown_list"]]
    out["passing"] = passing
    kept = min(passing, key=lambda t: out["candidates"][t]["held_out_ce_nats"]["everyday"]) if passing else "project"
    out["kept"] = kept
    Path("results/compare-sft.json").write_bytes((json.dumps(out, indent=2, ensure_ascii=False) + "\n").encode())
    Path("results/final.json").write_bytes((json.dumps({"tag": kept, **CANDIDATES[kept]}, indent=2) + "\n").encode())
    print(json.dumps(out, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
