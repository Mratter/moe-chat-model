"""Reserve a single GPU job before Modal builds its image or starts a worker."""

import argparse
import json
import math
import os
import subprocess
import time
import uuid
from decimal import Decimal, ROUND_UP
from pathlib import Path

from billing import reserve_cost
from size_run import DATA, DEVICES, PLAN, RATE_KEYS, authorize


def stage_seconds(cli, stage, plan, pilot_rate):
    target = plan["tokens"][stage]
    prior = list(Path("results/modal").glob(stage + "-*.json"))
    if not prior:
        return target / pilot_rate
    # The Volume sidecar is written only after the atomic optimizer checkpoint.
    remote = f"/{stage}/progress.json"
    reader = (
        "import modal,sys; v=modal.Volume.from_name('chat-moe-training-v2'); "
        "print(b''.join(v.read_file(sys.argv[1])).decode())"
    )
    try:
        progress = json.loads(
            subprocess.check_output(
                cli[:5] + ["-c", reader, remote], text=True, stderr=subprocess.PIPE, timeout=90
            )
        )
    except subprocess.CalledProcessError as exc:
        if "not found" in exc.stderr.lower() or "filenotfounderror" in exc.stderr.lower():
            return target / pilot_rate
        raise
    if progress["corpus"] != plan["corpus"] or progress["steps"] != plan["steps"][stage]:
        raise ValueError("Remote checkpoint belongs to a different training plan")
    if not 0 <= progress["tokens"] <= target:
        raise ValueError("Invalid checkpoint progress")
    elapsed = sum(json.loads(p.read_text()).get("controller_seconds_including_startup", 0) for p in prior)
    measured = progress["tokens"] / elapsed if elapsed and progress["tokens"] else pilot_rate
    return (target - progress["tokens"]) / min(measured, pilot_rate)


def run(stage, gpu):
    import msvcrt

    os.environ["UV_CACHE_DIR"] = "E:/Flagships/_cache/uv"
    os.environ["PYTHONUTF8"] = "1"
    cli = ["uv", "run", "--with", "modal", "python", "-m", "modal"]
    if not DATA.exists():
        raise ValueError("Finish v2 data preparation first")
    seconds = 600
    if (gpu == "CPU") != (stage in ("drift", "replies", "dialogue")):
        raise ValueError("Only the drift measurement and remote replies run without a GPU")
    if stage == "references":
        seconds = 1200
    elif stage in ("drift", "dialogue"):
        seconds = 1800
    elif stage == "replies":
        seconds = 2400
    elif stage in ("sft2", "sft3", "sft4"):
        # Deviation D1: further fine-tunes from the same pretrained master. See PROTOCOL.md.
        from drift import PLANS

        PLAN2 = PLANS[stage]

        authorize("sft", gpu)
        plan = json.loads(PLAN.read_text())
        rate = plan["pilot"][plan["chosen"]]["tokens_per_second"]
        seconds = math.ceil(PLAN2["steps"] * plan["batch"] * plan["length"] / rate * 1.3 + 420)
    elif stage != "pilot":
        authorize(stage, gpu)
        plan = json.loads(PLAN.read_text())
        rate = plan["pilot"][plan["chosen"]]["tokens_per_second"]
        if stage == "ablation":
            expected = plan["tokens"]["ablation_each"] * 6 / rate
        else:
            expected = stage_seconds(cli, stage, plan, rate)
        seconds = min(10800, math.ceil(expected * 1.3 + 180))
    Path("work").mkdir(exist_ok=True)
    purpose = stage + "-" + uuid.uuid4().hex[:10]
    receipt = Path("results/modal", purpose + ".json")
    with Path(f"work/{stage}-{gpu}.lock").open("a+b") as lock:
        lock.seek(0)
        msvcrt.locking(lock.fileno(), msvcrt.LK_NBLCK, 1)
        rates = json.loads(subprocess.check_output(cli + ["billing", "rates", "--json"], text=True))
        keys = ([RATE_KEYS[gpu]] if gpu in RATE_KEYS else []) + ["cpu_hour_cost", "mem_gib_hour_cost", "egress_gib_cost"]
        rates = {k: rates[k] for k in keys}
        cores = 2 if gpu == "CPU" else 1
        hourly = (
            (Decimal(rates[RATE_KEYS[gpu]]) if gpu in RATE_KEYS else 0)
            + cores * Decimal(rates["cpu_hour_cost"])
            + 6 * Decimal(rates["mem_gib_hour_cost"])
        )
        # Include a cold start, shutdown, and a CPU image build allowance.
        bound = (hourly * (seconds + 240) / 3600 + Decimal(".10")).quantize(Decimal(".01"), rounding=ROUND_UP)
        reserve_cost(purpose, gpu, seconds + 240, bound)
        rec = dict(
            stage=stage,
            purpose=purpose,
            app_id=None,
            protocol=2,
            gpu=gpu,
            backend="Function",
            cores=cores,
            memory_gib=6,
            rates=rates,
            hard_timeout_s=seconds,
            reserved_usd=str(bound),
        )

        def write(rec):
            tmp = receipt.with_suffix(".tmp")
            tmp.write_bytes((json.dumps(rec, indent=2) + "\n").encode())
            tmp.replace(receipt)

        write(rec)
        env = dict(
            os.environ,
            CHAT_MOE_STAGE=stage,
            CHAT_MOE_GPU=gpu,
            CHAT_MOE_PURPOSE=purpose,
            CHAT_MOE_TIMEOUT=str(seconds),
        )
        before = time.monotonic()
        outcome = "interrupted"
        try:
            subprocess.run(cli + ["run", "gpu_job.py"], env=env, check=True, timeout=seconds + 600)
            outcome = "completed"
        finally:
            rec = json.loads(receipt.read_text())
            rec.update(
                outcome=outcome, controller_seconds_including_startup=math.ceil(time.monotonic() - before)
            )
            write(rec)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("stage", choices=["pilot", "ablation", "pretrain", "sft", "references", "drift", "sft2", "sft3", "replies", "dialogue", "sft4"])
    p.add_argument("gpu", choices=[*DEVICES, "CPU"])
    a = p.parse_args()
    run(a.stage, a.gpu)
