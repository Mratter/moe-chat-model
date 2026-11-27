"""One bounded Modal Function per GPU reservation. Called by rent.py."""
import json
import os
from pathlib import Path

import modal

stage = os.environ["CHAT_MOE_STAGE"]
gpu = os.environ["CHAT_MOE_GPU"]
purpose = os.environ["CHAT_MOE_PURPOSE"]
budget_seconds = int(os.environ["CHAT_MOE_TIMEOUT"])
app = modal.App("chat-moe-" + purpose)
volume = modal.Volume.from_name("chat-moe-training-v2", version=2)
image = modal.Image.debian_slim(python_version="3.12").uv_pip_install(
    "torch==2.7.1", "numpy==2.2.6", index_url="https://pypi.org/simple")
for name in ("train.py","model.py","worker.py","size_run.py","sampling.py"):
    image = image.add_local_file(name, "/root/code/" + name)


@app.function(image=image, gpu=gpu, cpu=(.125,1), memory=(512,6144), volumes={"/vol":volume},
              timeout=budget_seconds, startup_timeout=180, scaledown_window=2, retries=0, max_containers=1,
              serialized=True, include_source=False, block_network=True)
def execute(stage, gpu, sizing):
    import sys
    sys.path.insert(0,"/root/code")
    from worker import worker
    suffix = "pilot-" + gpu if stage == "pilot" else stage
    if sizing:
        Path("/tmp/sizing.json").write_text(json.dumps(sizing))
    worker(stage, suffix)
    volume.commit()
    return json.loads(Path("/vol",suffix,"report.json").read_text())


@app.local_entrypoint()
def main():
    from cloud import save
    receipt = Path("results/modal",purpose+".json")
    rec = json.loads(receipt.read_text())
    rec["app_id"] = app.app_id
    save(rec, receipt)
    from size_run import PLAN, authorize
    plan = None
    if stage != "pilot":
        authorize(stage,gpu)
        plan = json.loads(PLAN.read_text())
    result = execute.remote(stage,gpu,plan)
    suffix = "pilot-" + gpu if stage == "pilot" else stage
    save(result, Path("results",suffix+".json"))
