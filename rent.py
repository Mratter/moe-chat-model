"""Reserve a single GPU job before Modal builds its image or starts a worker."""
import argparse
import csv
import json
import math
import os
import subprocess
import sys
import time
import uuid
from decimal import Decimal, ROUND_UP
from pathlib import Path

from billing import exposure
from check import LEDGER, ROOT
from size_run import DATA, DEVICES, PLAN, RATE_KEYS, authorize


def run(stage, gpu):
    import msvcrt
    import datetime
    os.environ.setdefault("UV_CACHE_DIR",str(ROOT/".cache/uv"))
    os.environ["PYTHONUTF8"]="1"
    cli = ["uv","run","--with","modal","python","-m","modal"]
    if not DATA.exists():
        raise ValueError("Finish v2 data preparation first")
    seconds = 600
    if stage == "references":
        seconds = 1200
    elif stage != "pilot":
        authorize(stage,gpu)
        plan=json.loads(PLAN.read_text())
        rate=plan["pilot"][plan["chosen"]]["tokens_per_second"]
        if stage == "ablation":
            expected=plan["tokens"]["ablation_each"] * 6 / rate
        else:
            expected=plan["tokens"][stage] / rate
        seconds=min(10800, math.ceil(expected*1.3+180))
    Path("work").mkdir(exist_ok=True)
    purpose=stage+"-"+uuid.uuid4().hex[:10]
    receipt=Path("results/modal",purpose+".json")
    with Path(f"work/{stage}-{gpu}.lock").open("a+b") as lock:
        lock.seek(0)
        msvcrt.locking(lock.fileno(),msvcrt.LK_NBLCK,1)
        rates=json.loads(subprocess.check_output(cli+["billing","rates","--json"],text=True))
        rates={k:rates[k] for k in (RATE_KEYS[gpu],"cpu_hour_cost","mem_gib_hour_cost","egress_gib_cost")}
        hourly=Decimal(rates[RATE_KEYS[gpu]])+Decimal(rates["cpu_hour_cost"])+6*Decimal(rates["mem_gib_hour_cost"])
        # Include a cold start, shutdown, and a CPU image build allowance.
        bound=(hourly*(seconds+240)/3600+Decimal(".10")).quantize(Decimal(".01"),rounding=ROUND_UP)
        with Path("work/reservations.lock").open("a+b") as ledger_lock:
            ledger_lock.seek(0)
            msvcrt.locking(ledger_lock.fileno(),msvcrt.LK_LOCK,1)
            with LEDGER.open(encoding="utf-8-sig",newline="") as f:
                rows=[r for r in csv.DictReader(f) if r["project"]=="chat-moe"]
            if exposure(rows)+bound>Decimal("9.90"):
                raise ValueError(f"Cap: exposure {exposure(rows)}, job bound {bound}")
            with LEDGER.open("a",encoding="utf8",newline="") as f:
                csv.writer(f).writerow([datetime.datetime.now(datetime.timezone.utc).isoformat(),"chat-moe",purpose,gpu,seconds+240,bound,"reserved"])
                f.flush()
                os.fsync(f.fileno())
        rec=dict(stage=stage,purpose=purpose,app_id=None,protocol=2,gpu=gpu,backend="Function",
                 cores=1,memory_gib=6,rates=rates,hard_timeout_s=seconds,reserved_usd=str(bound))
        def write(rec):
            tmp=receipt.with_suffix(".tmp")
            tmp.write_bytes((json.dumps(rec,indent=2)+"\n").encode())
            tmp.replace(receipt)
        write(rec)
        env=dict(os.environ,CHAT_MOE_STAGE=stage,CHAT_MOE_GPU=gpu,CHAT_MOE_PURPOSE=purpose,CHAT_MOE_TIMEOUT=str(seconds))
        before=time.monotonic()
        outcome="interrupted"
        try:
            proc=subprocess.run(cli+["run","gpu_job.py"],env=env,check=True,timeout=seconds+600)
            outcome="completed"
        finally:
            rec=json.loads(receipt.read_text())
            rec.update(outcome=outcome,controller_seconds_including_startup=math.ceil(time.monotonic()-before))
            write(rec)


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("stage",choices=["pilot","ablation","pretrain","sft","references"])
    p.add_argument("gpu",choices=DEVICES)
    a=p.parse_args()
    run(a.stage,a.gpu)
