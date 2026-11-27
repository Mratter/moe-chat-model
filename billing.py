"""Append metered cost deltas from Modal's per-app report after a run ends."""
import csv
import json
import os
import subprocess
from datetime import datetime, timedelta, timezone
from decimal import Decimal
from pathlib import Path

from check import LEDGER, ROOT


def reconcile():
    os.environ.setdefault("UV_CACHE_DIR", str(ROOT / ".cache/uv"))
    records = [(p, json.loads(p.read_text())) for p in sorted((ROOT / "results/modal").glob("*.json"))]
    if not records:
        return
    with LEDGER.open(encoding="utf-8-sig", newline="") as f:
        ledger = [r for r in csv.DictReader(f) if r["project"] == "chat-moe"]
    start = min(r["date"][:10] for r in ledger)
    end = str(datetime.now(timezone.utc).date() + timedelta(days=1))
    report = json.loads(subprocess.check_output(["uv", "run", "--with", "modal", "python", "-m", "modal",
        "billing", "report", "--start", start, "--end", end, "--show-resources", "--json"], text=True))
    for path, job in records:
        if "outcome" not in job:
            continue
        items = [row for row in report if row["object_id"] == job["app_id"]]
        if not items:
            print(job["purpose"], "awaiting provider rows")
            continue
        cost = sum(Decimal(r["cost"]) for r in items)
        gpu_cost = sum(Decimal(r["cost"]) for r in items if "L4" in r["resource"].upper())
        gpu_seconds = gpu_cost * 3600 / Decimal(job["rates"]["gpu_hour_cost_l4"])
        prior = [r for r in ledger if r["purpose"] == job["purpose"] and r["status"] == "actual"]
        delta = cost - sum(Decimal(r["usd_estimate"]) for r in prior)
        seconds = gpu_seconds - sum(Decimal(r["seconds"]) for r in prior)
        if delta or seconds or not prior:
            with LEDGER.open("a", encoding="utf-8", newline="") as f:
                csv.writer(f).writerow([datetime.now(timezone.utc).isoformat(), "chat-moe", job["purpose"],
                                        "CPU" if job["stage"] == "data" else "L4", seconds, delta, "actual"])
        job.update(billing="metered", actual_usd=str(cost), metered_gpu_seconds=str(gpu_seconds), provider_rows=items)
        tmp = path.with_suffix(".tmp")
        tmp.write_bytes((json.dumps(job, indent=2) + "\n").encode())
        tmp.replace(path)
        print(job["purpose"], "USD", cost, "GPU seconds", gpu_seconds)


if __name__ == "__main__":
    reconcile()
