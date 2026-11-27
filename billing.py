"""Append metered cost deltas from Modal's per-app report after a run ends."""
import csv
import json
import os
import subprocess
from contextlib import contextmanager
from datetime import datetime, timedelta, timezone
from decimal import Decimal

from check import LEDGER, ROOT


def exposure(rows):
    """One amount per job. Keep its full reservation until the provider meters it."""
    actual, reserved = {}, {}
    for row in rows:
        dest = actual if row["status"] == "actual" else reserved
        key = row["purpose"]
        dest[key] = dest.get(key, Decimal(0)) + Decimal(row["usd_estimate"])
    # A zero actual means no meter row yet for a stopped app. Retain the bound for late charges.
    return sum((actual.get(k, 0) or reserved.get(k, 0) for k in actual.keys() | reserved.keys()), Decimal(0))


@contextmanager
def ledger_lock(name="reservations"):
    import msvcrt
    with (ROOT / f"work/{name}.lock").open("a+b") as lock:
        lock.seek(0)
        msvcrt.locking(lock.fileno(), msvcrt.LK_LOCK, 1)
        yield


def project_rows():
    with LEDGER.open(encoding="utf-8-sig", newline="") as f:
        return [row for row in csv.DictReader(f) if row["project"] == "chat-moe"]


def append(purpose, gpu, seconds, cost, status):
    with LEDGER.open("a", encoding="utf8", newline="") as f:
        csv.writer(f).writerow([datetime.now(timezone.utc).isoformat(), "chat-moe", purpose,
                                gpu or "CPU", seconds, cost, status])
        f.flush()
        os.fsync(f.fileno())


def reserve_cost(purpose, gpu, seconds, bound):
    with ledger_lock():
        committed = exposure(project_rows())
        if committed + bound > Decimal("9.90"):
            raise ValueError(f"Project cap: exposure {committed}, job bound {bound}")
        append(purpose, gpu, seconds, bound, "reserved")


def reconcile():
    os.environ["UV_CACHE_DIR"] = "E:/Flagships/_cache/uv"
    records = [(p, json.loads(p.read_text())) for p in sorted((ROOT / "results/modal").glob("*.json"))]
    if not records:
        return
    ledger = project_rows()
    start = min(r["date"][:10] for r in ledger)
    end = str(datetime.now(timezone.utc).date() + timedelta(days=1))
    report = json.loads(subprocess.check_output(["uv", "run", "--with", "modal", "python", "-m", "modal",
        "billing", "report", "--start", start, "--end", end, "--show-resources", "--json"], text=True))
    inventory = ROOT / "results/storage.json"
    if inventory.exists():
        volumes = json.loads(inventory.read_text())["volumes"]
        ids = {v["object_id"] for v in volumes}
        items = [r for r in report if r["object_id"] in ids]
        if items:
            cost = sum(Decimal(r["cost"]) for r in items)
            with ledger_lock():
                prior = sum(Decimal(r["usd_estimate"]) for r in project_rows()
                            if r["purpose"] == "volume-storage" and r["status"] == "actual")
                if cost != prior:
                    append("volume-storage", "storage", 0, cost-prior, "actual")
            (ROOT/"results/storage-billing.json").write_bytes((json.dumps(items,indent=2)+"\n").encode())
    apps = json.loads(subprocess.check_output(["uv", "run", "--with", "modal", "python", "-m", "modal",
                                              "app", "list", "--json"], text=True))
    stopped = {r["app_id"]:r for r in apps if r["state"] == "stopped" and int(r["tasks"]) == 0}
    for path, job in records:
        if "outcome" not in job:
            continue
        items = [row for row in report if row["object_id"] == job["app_id"]]
        provisional = not items and job["app_id"] in stopped and job.get("outcome") != "completed"
        if not items and not provisional:
            print(job["purpose"], "awaiting provider rows")
            continue
        cost = sum(Decimal(r["cost"]) for r in items)
        gpu = job.get("gpu", None if job["stage"] == "data" else "L4")
        gpu = None if gpu == "CPU" else gpu
        from size_run import RATE_KEYS
        gpu_cost = sum(Decimal(r["cost"]) for r in items if gpu and gpu in r["resource"].upper())
        if gpu and not gpu_cost and job.get("outcome") == "completed":
            print(job["purpose"], "awaiting GPU meter")
            continue
        gpu_seconds = gpu_cost * 3600 / Decimal(job["rates"][RATE_KEYS[gpu]]) if gpu else Decimal(0)
        with ledger_lock():
            prior = [r for r in project_rows() if r["purpose"] == job["purpose"] and r["status"] == "actual"]
            delta = cost - sum(Decimal(r["usd_estimate"]) for r in prior)
            seconds = gpu_seconds - sum(Decimal(r["seconds"]) for r in prior)
            if delta or seconds or not prior:
                append(job["purpose"], gpu, seconds, delta, "actual")
        job.update(billing="no charge reported; full bound held" if provisional else "metered",
                   actual_usd=str(cost), metered_gpu_seconds=str(gpu_seconds), provider_rows=items)
        if provisional:
            job["stopped_at"] = stopped[job["app_id"]]["stopped_at"]
            job["app_state"] = "stopped"
        tmp = path.with_suffix(".tmp")
        tmp.write_bytes((json.dumps(job, indent=2) + "\n").encode())
        tmp.replace(path)
        print(job["purpose"], "USD", cost, "GPU seconds", gpu_seconds)


if __name__ == "__main__":
    with ledger_lock("reconciliation"):
        reconcile()
