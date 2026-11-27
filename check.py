"""Run from the repository root. Save the same report that goes to stdout."""
import csv
import hashlib
import json
from decimal import Decimal
from pathlib import Path

ROOT = Path(__file__).resolve().parent
LEDGER = ROOT.parent / "_orchestrator" / "modal-ledger.csv"
FROZEN = "22ea58ce37dd62729aff0ea5e64b0cf3c39a26e5a765e8a15c13e7fabf2b9a2e"


def check():
    raw = (ROOT / "eval/conversations.tsv").read_bytes()
    digest = hashlib.sha256(raw).hexdigest()
    assert digest == FROZEN, "Frozen conversation bytes changed"
    prompts = [line.split("\t") for line in raw.decode().splitlines()]
    assert len(prompts) >= 150 and len({p[-1] for p in prompts}) == len(prompts)
    assert all(len(p) % 2 and all(t.strip() for t in p) for p in prompts)
    with LEDGER.open(encoding="utf-8-sig", newline="") as ledger:
        rows = [r for r in csv.DictReader(ledger) if r["project"] == "chat-moe"]
    totals = {}
    for row in rows:
        status = row["status"]
        totals[status] = totals.get(status, Decimal(0)) + Decimal(row["usd_estimate"])
    return {"prompts": len(prompts), "single_turn": sum(len(p) == 1 for p in prompts),
            "multi_turn": sum(len(p) > 1 for p in prompts), "sha256": digest,
            "modal_rows": len(rows), "ledger_usd_by_status": {k: str(v) for k, v in totals.items()},
            "modal_actual_usd": str(totals.get("actual", Decimal(0)))}


if __name__ == "__main__":
    report = json.dumps(check(), indent=2) + "\n"
    target = ROOT / "results/check.json"
    target.parent.mkdir(exist_ok=True)
    target.write_bytes(report.encode())
    print(report, end="")
