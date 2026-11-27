"""Summarize the fixed validation readout and the provider-metered training costs."""

import csv
import json
from decimal import Decimal
from pathlib import Path

from check import LEDGER


def router(valid):
    kinds = list(valid)
    layers = []
    for layer in range(len(valid[kinds[0]]["counts"])):
        counts = {k: valid[k]["counts"][layer] for k in kinds}
        totals = list(map(sum, zip(*counts.values())))
        shares = {k: [v / sum(row) for v in row] for k, row in counts.items()}
        distances = {
            (a, b): sum(abs(x - y) for x, y in zip(shares[a], shares[b])) / 2
            for i, a in enumerate(kinds)
            for b in kinds[i + 1 :]
        }
        pair = max(distances, key=distances.get)
        layers.append(
            dict(
                layer=layer + 1,
                assignments=totals,
                dead=[i for i, n in enumerate(totals) if not n],
                fractions_by_kind=shares,
                largest_tv=distances[pair],
                most_different_kinds=list(pair),
            )
        )
    return layers


def main():
    arms = json.loads(Path("results/ablation.json").read_text())["runs"]
    m = arms["moe"]
    assert all(r["tokens"] == m["tokens"] for r in arms.values())
    for control in ("active", "total"):
        assert arms[control]["parameters"]["total"] == m["parameters"][control]
    report = {
        "ablation": {
            k: {
                "parameters": v["parameters"],
                "tokens": v["tokens"],
                "tokens_per_second": v["tokens_per_second"],
                "macro_valid_ce": sum(x["ce_nats"] for x in v["valid"].values()) / len(v["valid"]),
            }
            for k, v in arms.items()
        },
        "ablation_router": router(m["valid"]),
    }
    with LEDGER.open(encoding="utf-8-sig", newline="") as f:
        rows = [r for r in csv.DictReader(f) if r["project"] == "chat-moe" and r["status"] == "actual"]
    report["pilot_all_in"] = {}
    for path in Path("results/modal").glob("pilot-*.json"):
        receipt = json.loads(path.read_text())
        if receipt.get("outcome") != "completed" or receipt.get("protocol") != 2:
            continue
        gpu = receipt["gpu"]
        cells = json.loads(Path(f"results/pilot-{gpu}.json").read_text())["runs"]
        tokens = sum(cell["tokens"] for cell in cells.values())
        usd = sum(Decimal(r["usd_estimate"]) for r in rows if r["purpose"] == receipt["purpose"])
        report["pilot_all_in"][gpu] = dict(tokens=tokens, usd=str(usd),
             tokens_per_dollar=tokens/float(usd) if usd else None)
    main_rows = [r for r in rows if r["purpose"].split("-")[0] in ("pretrain", "sft")]
    report["metered_main_usd"] = str(sum((Decimal(r["usd_estimate"]) for r in main_rows), Decimal(0)))
    report["metered_main_gpu_hours"] = str(sum((Decimal(r["seconds"]) for r in main_rows), Decimal(0)) / 3600)
    report["metered_project_usd"] = str(sum((Decimal(r["usd_estimate"]) for r in rows), Decimal(0)))
    for stage in ("pretrain", "sft"):
        path = Path(f"results/{stage}.json")
        if not path.exists():
            continue
        run = json.loads(path.read_text())["training"]
        report[stage + "_router"] = router(run["valid"])
        billed = [r for r in main_rows if r["purpose"].startswith(stage + "-")]
        dollars = sum((Decimal(r["usd_estimate"]) for r in billed), Decimal(0))
        seconds = sum((Decimal(r["seconds"]) for r in billed), Decimal(0))
        report[stage + "_cost"] = dict(
            input_tokens=run["tokens"],
            supervised_tokens=run["supervised_tokens"],
            usd=str(dollars),
            gpu_hours=str(seconds / 3600),
            input_tokens_per_metered_dollar=run["tokens"] / float(dollars) if dollars else None,
        )
    output = json.dumps(report, indent=2) + "\n"
    Path("results/analysis.json").write_bytes(output.encode())
    print(output)


if __name__ == "__main__":
    main()
