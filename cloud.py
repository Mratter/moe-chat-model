"""Launch one bounded private job. Invoke via uv run --with modal python -m modal run cloud.py."""
import asyncio
import csv
import hashlib
import json
import math
import os
import subprocess
import sys
import time
import uuid
from datetime import datetime, timezone
from decimal import Decimal
from pathlib import Path

import modal

app = modal.App("chat-moe-experiment")
volume = modal.Volume.from_name("chat-moe-training-v1", create_if_missing=True, version=2)
IMAGE = "docker.io/pytorch/pytorch@sha256:28fb54912f51b59d80f696da9e551ac1da601ce761195f5ff8dd59dccdcd1516"
LEDGER = Path("../_orchestrator/modal-ledger.csv")
REPORTS = Path("results/modal")
LIMITS = {"data": 360, "pilot": 560, "ablation": 900, "pretrain": 3600, "sft": 600}


def cli(*args):
    return json.loads(subprocess.check_output([sys.executable, "-m", "modal", *args, "--json"], text=True))


def append(purpose, gpu, seconds, cost, status):
    with LEDGER.open("a", encoding="utf-8", newline="") as f:
        csv.writer(f).writerow([datetime.now(timezone.utc).isoformat(), "chat-moe", purpose,
                                gpu or "CPU", seconds, str(cost), status])
        f.flush()
        os.fsync(f.fileno())


def save(record, path):
    tmp = path.with_suffix(".tmp")
    tmp.write_bytes((json.dumps(record, indent=2) + "\n").encode())
    tmp.replace(path)


def reserve(stage, gpu, seconds, memory_gib, rates):
    with LEDGER.open(encoding="utf-8-sig", newline="") as f:
        rows = [r for r in csv.DictReader(f) if r["project"] == "chat-moe"]
    # Retain every worst case even after reconciliation, including interrupted jobs.
    reserved, actual = {}, {}
    for r in rows:
        key = r["purpose"]
        amounts = actual if r["status"] == "actual" else reserved
        amounts[key] = amounts.get(key, Decimal(0)) + Decimal(r["usd_estimate"])
    exposure = sum(max(reserved.get(k, 0), actual.get(k, 0)) for k in reserved.keys() | actual.keys())
    hourly = Decimal(rates["cpu_hour_cost_sandbox"]) + memory_gib * Decimal(rates["mem_gib_hour_cost_sandbox"])
    if gpu:
        hourly += Decimal(rates["gpu_hour_cost_l4"])
    bound = (hourly * (seconds + 240) / 3600 + Decimal("0.02")).quantize(Decimal(".01"), rounding="ROUND_UP")
    if exposure + bound > 7:
        raise ValueError("Project cap would be exceeded")
    purpose = stage + "-" + uuid.uuid4().hex[:10]
    append(purpose, gpu, seconds + 240, bound, "reserved")
    return purpose, bound


@app.local_entrypoint()
def run(stage: str):
    if stage not in LIMITS:
        raise ValueError(f"Choose one of {list(LIMITS)}")
    import msvcrt
    Path("work").mkdir(exist_ok=True)
    REPORTS.mkdir(parents=True, exist_ok=True)
    with Path("work/modal.lock").open("a+b") as lock:
        lock.seek(0)
        msvcrt.locking(lock.fileno(), msvcrt.LK_NBLCK, 1)
        gpu = None if stage == "data" else "L4"
        seconds = LIMITS[stage]
        memory = 6 if gpu else 2
        rates = cli("billing", "rates")
        purpose, bound = reserve(stage, gpu, seconds, memory, rates)
        path = REPORTS / (purpose + ".json")
        rec = {"stage": stage, "app_id": app.app_id, "purpose": purpose, "reserved_usd": str(bound),
               "hard_timeout_s": seconds, "rates": {k: rates[k] for k in
               ("cpu_hour_cost_sandbox", "mem_gib_hour_cost_sandbox", "gpu_hour_cost_l4", "egress_gib_cost")}}
        save(rec, path)
        sb = None
        before = time.time()
        try:
            create = modal.Sandbox.create.aio("sleep", str(seconds), app=app,
                name="chat-moe-" + stage, image=modal.Image.from_registry(IMAGE if gpu else "python:3.12-slim"),
                gpu=gpu, cpu=(.125, 1), memory=(256, memory * 1024), volumes={"/vol": volume},
                timeout=seconds, block_network=bool(gpu), env={"OMP_NUM_THREADS": "2", "RAYON_NUM_THREADS": "2",
                "OPENBLAS_NUM_THREADS": "1", "PYTHONUNBUFFERED": "1"})
            async def start():
                return await asyncio.wait_for(create, timeout=180)
            sb = asyncio.run(start())
            rec["sandbox_id"] = sb.object_id
            save(rec, path)
            sb.wait_until_ready(timeout=180)
            files = ["prepare.py", "results/data.json"] if not gpu else ["model.py", "train.py", "worker.py"]
            if stage in ("ablation", "pretrain", "sft"):
                files.append("results/sizing.json")
            if not gpu:
                frozen = {hashlib.sha256(s.strip().casefold().encode()).hexdigest()
                          for line in Path("eval/conversations.tsv").read_text().splitlines() for s in line.split("\t")}
                Path("work/frozen-hashes.json").write_text(json.dumps(sorted(frozen)))
                files.append("work/frozen-hashes.json")
            for file in files:
                sb.filesystem.copy_from_local(file, "/tmp/" + Path(file).name)
            if not gpu:
                command = ("set -eu\ncd /vol\nmkdir -p results\ncp /tmp/data.json results/data.json\n"
                           "python -m pip install -q --index-url https://pypi.org/simple numpy==2.2.6 tokenizers==0.22.2\n"
                           "PYTHONPATH=/tmp python -c \"import json,prepare; prepare.prepare(set(json.load(open('/tmp/frozen-hashes.json'))))\"\n"
                           "sync /vol")
            else:
                command = f"cd /tmp && python worker.py {stage}"
            proc = sb.exec("bash", "-c", command, timeout=seconds)
            for line in proc.stdout:
                print(line, end="", flush=True)
            proc.wait()
            if proc.returncode:
                raise RuntimeError(proc.stderr.read()[-2500:])
            if gpu:
                result = json.loads(sb.filesystem.read_text(f"/vol/{stage}/report.json"))
                save(result, Path(f"results/{stage}.json"))
            rec["outcome"] = "completed"
        except BaseException as exc:
            rec["outcome"] = type(exc).__name__
            raise
        finally:
            if sb is not None:
                sb.terminate(wait=True)
            rec["controller_seconds_including_startup"] = math.ceil(time.time() - before)
            rec["billing"] = "awaiting provider report"
            save(rec, path)
