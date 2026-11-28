"""Blind pairwise comparison of two fine-tunes by model judges (PROTOCOL.md, deviation D3).

build  writes the sheet the judges read and a key they never see.
score  reads the judges' picks and applies the registered rule.

These are model judgments. Human votes collected with judge.py override them.
"""

import argparse
import json
import random
from pathlib import Path

PROMPTS = Path("eval/conversations.tsv")
OUT = Path("results/blind")
PAIR = ("project-sft3", "project-sft4")
SEED = 20261128


def replies(tag):
    data = json.loads(Path(f"results/eval/replies-{tag}.json").read_text(encoding="utf-8"))
    return {row["prompt"]: row["text"] for row in data["replies"]}


def build(key_path):
    turns = [line.split("\t") for line in PROMPTS.read_text(encoding="utf-8").splitlines() if line.strip()]
    first, second = replies(PAIR[0]), replies(PAIR[1])
    assert len(turns) == len(first) == len(second) == 150
    rng = random.Random(SEED)
    sheet, key = [], {}
    for n, conversation in enumerate(turns, 1):
        swap = rng.random() < 0.5
        a, b = (second[n], first[n]) if swap else (first[n], second[n])
        sheet.append(dict(n=n, conversation=conversation, A=a, B=b))
        key[str(n)] = dict(A=PAIR[1] if swap else PAIR[0], B=PAIR[0] if swap else PAIR[1])
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "sheet.json").write_text(json.dumps(sheet, ensure_ascii=False, indent=1) + "\n", encoding="utf-8")
    key_path.write_text(json.dumps(key, indent=1) + "\n", encoding="utf-8")
    print(len(sheet), "pairs;", sum(v["A"] == PAIR[1] for v in key.values()), "with the second model shown as A")


def kappa(x, y):
    labels = sorted(set(x) | set(y))
    n = len(x)
    observed = sum(a == b for a, b in zip(x, y)) / n
    expected = sum((x.count(l) / n) * (y.count(l) / n) for l in labels)
    return (observed - expected) / (1 - expected) if expected < 1 else 1.0


def score(key_path):
    result = summarize(json.loads(key_path.read_text(encoding="utf-8")))
    (OUT / "summary.json").write_text(json.dumps(result, indent=1) + "\n", encoding="utf-8")
    print(json.dumps({k: v for k, v in result.items() if k != "key"}, indent=1))


def summarize(key):
    """The registered D3 computation from the judge files and the key; check.py reruns it."""
    judges = {}
    for path in sorted(OUT.glob("judge-*.json")):
        picks = {str(row["n"]): row["pick"] for row in json.loads(path.read_text(encoding="utf-8"))}
        assert set(picks) == set(key) and set(picks.values()) <= {"A", "B", "tie"}, path
        judges[path.stem] = {n: ("tie" if p == "tie" else key[n][p]) for n, p in picks.items()}
    assert len(judges) >= 2, "two judges are required"
    result = dict(pair=PAIR, seed=SEED, prompts=len(key), judges={})
    for name, votes in judges.items():
        wins = sum(v == PAIR[1] for v in votes.values())
        losses = sum(v == PAIR[0] for v in votes.values())
        result["judges"][name] = dict(second=wins, first=losses, ties=len(votes) - wins - losses,
                                      second_share_of_decided=wins / (wins + losses) if wins + losses else None)
    names = sorted(judges)
    order = sorted(key, key=int)
    result["kappa_first_two_judges"] = kappa([judges[names[0]][n] for n in order], [judges[names[1]][n] for n in order])
    # Pooled share for the second model: a tie counts half. Resample prompts, keeping judges together.
    value = {PAIR[1]: 1.0, PAIR[0]: 0.0, "tie": 0.5}
    per_prompt = [sum(value[judges[j][n]] for j in names) / len(names) for n in order]
    rng = random.Random(SEED + 1)
    means = sorted(sum(rng.choices(per_prompt, k=len(per_prompt))) / len(per_prompt) for _ in range(2000))
    result["pooled_second_share"] = sum(per_prompt) / len(per_prompt)
    result["pooled_interval95"] = [means[49], means[1949]]
    every = all(j["second_share_of_decided"] is not None and j["second_share_of_decided"] >= 0.60
                for j in result["judges"].values())
    result["rule"] = "each judge prefers the second model in at least 60% of decided pairs, and the pooled 95% interval lies above 0.5"
    result["default_chat_model"] = PAIR[1] if every and means[49] > 0.5 else PAIR[0]
    result["key"] = key
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("action", choices=("build", "score"))
    parser.add_argument("key", type=Path, help="where the key is kept; outside the repository while judging")
    args = parser.parse_args()
    (build if args.action == "build" else score)(args.key)
