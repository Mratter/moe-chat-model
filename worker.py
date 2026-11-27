"""Private Volume worker for the GPU pilot. Each candidate resumes independently."""
import hashlib
import json
import subprocess
import sys
from dataclasses import replace
from pathlib import Path

import torch

from model import Config
from train import Corpus, train

VOLUME = Path("/vol")


def commit():
    subprocess.run(["sync", str(VOLUME)], check=True)


def pilot(data, out):
    runs = {}
    for label, c in [("four", Config()), ("eight", replace(Config(), width=384, heads=6, hidden=1280, experts=8))]:
        for batch in (16, 48):
            key = f"{label}-b{batch}"
            path = out / key
            report_file = path / "report.json"
            if report_file.exists() and json.loads(report_file.read_text())["step"] == 160:
                report = json.loads(report_file.read_text())
            else:
                report = train(c, data, path, batch=batch, length=128, steps=160, device="cuda", commit=commit)
            runs[key] = report
            print(key, report["parameters"], report["tokens_per_second"], flush=True)
    return runs


def worker(stage):
    torch.set_num_threads(2)
    torch.set_float32_matmul_precision("high")
    data_dir = VOLUME / "work/data"
    manifest = json.loads((VOLUME / "results/data.json").read_text())
    for name, digest in manifest["packed_sha256"].items():
        if hashlib.sha256((data_dir / name).read_bytes()).hexdigest() != digest:
            raise ValueError(f"Damaged data shard: {name}")
    data = Corpus(data_dir)
    out = VOLUME / stage
    out.mkdir(exist_ok=True)
    details = {"device": torch.cuda.get_device_name(), "torch": str(torch.__version__)}
    if stage == "pilot":
        details["runs"] = pilot(data, out)
    else:
        plan = json.loads(Path("/tmp/sizing.json").read_text())
        c = Config(**plan["config"])
        args = dict(batch=plan["batch"], length=plan["length"], device="cuda", commit=commit)
        if stage == "ablation":
            details["runs"] = {}
            for key, hidden in [("moe", None), ("active", c.hidden), ("total", c.hidden * c.experts)]:
                model = c if hidden is None else replace(c, experts=1, hidden=hidden + c.experts // 2)
                report = train(model, data, out / key, steps=plan["steps"]["ablation_each"], **args)
                details["runs"][key] = report
                print(key, report["parameters"], report["tokens_per_second"], flush=True)
        elif stage in ("pretrain", "sft"):
            parent = VOLUME / "pretrain/weights.pt" if stage == "sft" else None
            details["training"] = train(c, data, out, steps=plan["steps"][stage],
                                        lr=.00015 if parent else .0006, sft_from=parent, **args)
        else:
            raise ValueError(stage)
    (out / "report.json").write_text(json.dumps(details, indent=2) + "\n")
    commit()


if __name__ == "__main__":
    worker(sys.argv[1])
