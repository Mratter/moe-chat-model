"""One bounded Modal Function per GPU reservation. Called by rent.py."""

import json
import os
import time
from pathlib import Path

import modal

stage = os.environ["CHAT_MOE_STAGE"]
gpu = os.environ["CHAT_MOE_GPU"]
purpose = os.environ["CHAT_MOE_PURPOSE"]
budget_seconds = int(os.environ["CHAT_MOE_TIMEOUT"])
app = modal.App("chat-moe-" + purpose)
evaluation = stage == "references"
measuring = stage in ("drift", "dialogue")  # CPU only; downloads public dialogue files inside Modal
# CPU only: score a fine-tune kept on the Volume so only its replies and score cross the metered link.
replying = stage == "replies"
run = os.environ.get("CHAT_MOE_RUN", "sft2")
volume = modal.Volume.from_name(
    "chat-moe-evaluation" if evaluation else "chat-moe-training-v2", version=2, create_if_missing=evaluation
)
image = modal.Image.debian_slim(python_version="3.12").uv_pip_install(
    "torch==2.7.1", "numpy==2.2.6", index_url="https://pypi.org/simple"
)
if evaluation:
    image = image.uv_pip_install(
        "transformers==5.3.0",
        "pyarrow==20.0.0",
        "tokenizers==0.22.2",
        "pillow==11.3.0",
        index_url="https://pypi.org/simple",
    )
    files = ("evaluate.py", "references.py", "chat.py", "model.py", "prepare.py", "eval/conversations.tsv")
elif measuring:
    image = modal.Image.debian_slim(python_version="3.12").uv_pip_install(
        "numpy==2.2.6", "pyarrow==20.0.0", "tokenizers==0.22.2", "pyahocorasick==2.2.0",
        index_url="https://pypi.org/simple",
    )
    files = ("drift.py", "dialogue.py", "sampling.py", "eval/conversations.tsv", "results/sft.json")
    if Path("results/drift.json").exists():
        files += ("results/drift.json",)
elif replying:
    image = modal.Image.debian_slim(python_version="3.12").uv_pip_install(
        "numpy==2.2.6", "pyarrow==20.0.0", "tokenizers==0.22.2", "huggingface-hub==1.33.0",
        index_url="https://pypi.org/simple",
    ).uv_pip_install("torch==2.7.1", index_url="https://download.pytorch.org/whl/cpu")
    files = ("evaluate.py", "references.py", "chat.py", "check.py", "model.py", "prepare.py", "drift.py",
             "eval/conversations.tsv", "tokenizer-v2.json", "results/sizing.json")
else:
    files = ("train.py", "model.py", "worker.py", "size_run.py", "sampling.py", "drift.py")
for name in files:
    image = image.add_local_file(name, "/root/code/" + (Path(name).name if name.startswith("results/") else name))


@app.function(
    image=image,
    gpu=None if gpu == "CPU" else gpu,
    cpu=2.0 if measuring or replying else (0.125, 1),
    memory=(512, 6144),
    volumes={"/vol": volume},
    timeout=budget_seconds,
    startup_timeout=180,
    scaledown_window=2,
    retries=0,
    max_containers=1,
    serialized=True,
    include_source=False,
    block_network=not (evaluation or measuring or replying),
)
def execute(stage, gpu, sizing, expires):
    import sys

    if time.time() >= expires:
        raise TimeoutError("Reservation deadline reached")
    os.environ["CHAT_MOE_EXPIRES"] = str(expires)
    sys.path.insert(0, "/root/code")
    if stage == "references":
        os.environ["HF_HOME"] = "/tmp/hf"
        os.environ["HF_HUB_DISABLE_TELEMETRY"] = "1"
        os.chdir("/vol")
        import torch

        torch.set_num_threads(1)
        from evaluate import run

        for key in ("smol-base", "gpt2", "smol-instruct", "qwen"):
            run(key, "cuda")
            print(key, "saved", flush=True)
            volume.commit()
        return {p.name: json.loads(p.read_text()) for p in Path("results/eval").glob("*.json")}
    if stage == "replies":
        import shutil

        import torch

        work = Path("/tmp/eval")
        (work / "results").mkdir(parents=True, exist_ok=True)
        shutil.copyfile("/root/code/sizing.json", work / "results/sizing.json")
        shutil.copyfile("/root/code/tokenizer-v2.json", work / "tokenizer-v2.json")
        os.chdir(work)
        torch.set_num_threads(2)
        from evaluate import run as evaluate

        tag = "project-" + sizing
        evaluate("project", "cpu", f"/vol/{sizing}/inference-fp16.pt", tag)
        return {p.name: json.loads(p.read_text()) for p in Path("results/eval").glob("*.json")}
    if stage in ("drift", "dialogue"):
        from importlib import import_module

        cloud = import_module(stage).cloud

        report = cloud()
        volume.commit()
        return report
    from worker import worker

    suffix = "pilot-" + gpu if stage == "pilot" else stage
    if sizing:
        Path("/tmp/sizing.json").write_text(json.dumps(sizing))
    worker(stage, suffix)
    volume.commit()
    return json.loads(Path("/vol", suffix, "report.json").read_text())


@app.local_entrypoint()
def main():
    from cloud import save

    receipt = Path("results/modal", purpose + ".json")
    rec = json.loads(receipt.read_text())
    rec["app_id"] = app.app_id
    save(rec, receipt)
    from size_run import PLAN, authorize

    plan = None
    if stage not in ("pilot", "references", "drift", "replies", "dialogue"):
        authorize("sft" if stage in ("sft2", "sft3", "sft4") else stage, gpu)
        plan = json.loads(PLAN.read_text())
    if stage == "replies":
        plan = run
    result = execute.remote(stage, gpu, plan, time.time() + budget_seconds + 180)
    if stage == "replies":
        for name, obj in result.items():
            if name not in (f"bpb-project-{run}.json", f"replies-project-{run}.json"):
                raise ValueError("Unexpected evaluation file")
            save(obj, Path("results/eval") / name)
        return
    if stage == "references":
        target = Path("results/eval")
        target.mkdir(parents=True, exist_ok=True)
        for name, obj in result.items():
            if name not in (
                "bpb-smol-base.json",
                "bpb-gpt2.json",
                "replies-smol-instruct.json",
                "replies-qwen.json",
            ):
                raise ValueError("Unexpected evaluation file")
            save(obj, target / name)
        return
    suffix = "pilot-" + gpu if stage == "pilot" else stage
    save(result, Path("results", suffix + ".json"))
