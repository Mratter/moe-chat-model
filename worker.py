"""Private Volume worker for the GPU pilot. Each candidate resumes independently."""
import hashlib
import json
import shutil
import subprocess
import sys
from dataclasses import replace
from pathlib import Path

import torch

from model import Config, Decoder
from train import KINDS, PackedCorpus, atomic_save, train
from size_run import coverage
from sampling import required

VOLUME = Path("/vol")


def commit():
    subprocess.run(["sync", str(VOLUME)], check=True)
    import modal
    modal.Volume.from_name("chat-moe-training-v2", version=2).commit()


@torch.inference_mode()
def inference_copy(out, config, corpus):
    master = torch.load(out / "weights.pt", map_location="cpu", weights_only=True)
    weights = {name: value.half() for name, value in master.items()}
    max_error = max((weights[k].float() - v).abs().max().item() for k, v in master.items())
    if not all(torch.isfinite(v).all() for v in weights.values()):
        raise ValueError("Nonfinite inference weight")
    path = out / "inference-fp16.pt"
    atomic_save(weights, path)
    # Measure the release rounding on the same tokens in ordinary FP32 CPU inference.
    torch.set_float32_matmul_precision("highest")
    model = Decoder(config).eval()
    model.load_state_dict(master)
    batch = torch.cat([corpus.batch("valid", 1, 128, 4510, "cpu", kind=k)[0] for k in KINDS])
    reference = model(batch)[0]
    model.load_state_dict(weights)
    released = model(batch)[0]
    if not released.isfinite().all():
        raise ValueError("Nonfinite release logits")
    with path.open("rb") as f:
        digest = hashlib.file_digest(f, "sha256").hexdigest()
    return dict(file=path.name, bytes=path.stat().st_size, sha256=digest, max_weight_error=max_error,
                max_logit_error=(reference-released).abs().max().item(), positions=batch.numel(),
                agreeing_argmax=(reference.argmax(-1)==released.argmax(-1)).sum().item())


def pilot(data, out):
    runs = {}
    for label, c in [("four", Config()), ("eight", replace(Config(), width=384, heads=6, hidden=1280, experts=8))]:
        for batch in (16, 48):
            key = f"{label}-b{batch}"
            path = out / key
            report_file = path / "report.json"
            if report_file.exists() and json.loads(report_file.read_text())["step"] == 96:
                report = json.loads(report_file.read_text())
            else:
                report = train(c, data, path, batch=batch, length=128, steps=96, device="cuda", commit=commit, keep_weights=False)
            runs[key] = report
            print(key, report["parameters"], report["tokens_per_second"], flush=True)
    return runs


def tune(run):
    """Deviation D1: fine-tune the pretrained master again on turn-aligned rows (drift.build)."""
    from drift import PLANS

    PLAN2 = PLANS[run]
    from train import RowCorpus, evaluate

    rows = VOLUME / "sft2/data"
    raw = (rows / "manifest.json").read_bytes()
    for name, digest in json.loads(raw)["files"].items():
        with (rows / name).open("rb") as f:
            if hashlib.file_digest(f, "sha256").hexdigest() != digest:
                raise ValueError(f"Damaged row file: {name}")
    plan = json.loads(Path("/tmp/sizing.json").read_text())
    data = RowCorpus(VOLUME / "work/data", rows, hashlib.sha256(raw).hexdigest(), PLAN2["mix"])
    c = Config(**plan["config"])
    out = VOLUME / run
    details = {"rows": data.identity, "plan": PLAN2, "device": torch.cuda.get_device_name(),
               "torch": str(torch.__version__), "parents": {}}
    # The same validation readout for the starting point and for the first fine-tune.
    for name, path in (("pretrained", VOLUME / "pretrain/weights.pt"), ("sft1", VOLUME / "sft/weights.pt")):
        model = Decoder(c).cuda()
        model.load_state_dict(torch.load(path, map_location="cuda", weights_only=True))
        details["parents"][name] = evaluate(model, data, "cuda", plan["length"])
        del model
    details["training"] = train(c, data, out, batch=plan["batch"], length=plan["length"], steps=PLAN2["steps"],
                                lr=PLAN2["lr"], sft_from=VOLUME / "pretrain/weights.pt", device="cuda", commit=commit)
    with (out / "weights.pt").open("rb") as f:
        details["weights_sha256"] = hashlib.file_digest(f, "sha256").hexdigest()
    details["inference"] = inference_copy(out, c, data)
    (out / "report.json").write_text(json.dumps(details, indent=2) + "\n")
    commit()


def worker(stage, suffix):
    torch.set_num_threads(2)
    torch.set_float32_matmul_precision("high")
    if stage in ("sft2", "sft3"):
        return tune(stage)
    data_dir = VOLUME / "work/data"
    manifest_path = VOLUME / "data.json"
    manifest = json.loads(manifest_path.read_text())
    if manifest["version"] != 2:
        raise ValueError("Requires protocol v2 data")
    identity = hashlib.sha256(manifest_path.read_bytes()).hexdigest()
    local = Path("/tmp/data")
    local.mkdir(exist_ok=True)
    for name, digest in manifest["packed_sha256"].items():
        if Path(name).name != name:
            raise ValueError("Invalid shard name")
        shutil.copyfile(data_dir / name, local / name)
        with (local / name).open("rb") as f:
            observed = hashlib.file_digest(f, "sha256").hexdigest()
        if observed != digest:
            raise ValueError(f"Damaged data shard: {name}")
    data = PackedCorpus(local, identity, main=stage != "pilot")
    out = VOLUME / suffix
    out.mkdir(exist_ok=True)
    details = {"corpus": identity, "device": torch.cuda.get_device_name(), "torch": str(torch.__version__)}
    if stage == "pilot":
        details["runs"] = pilot(data, out)
    else:
        plan = json.loads(Path("/tmp/sizing.json").read_text())
        coverage(manifest, plan)
        if plan["corpus"] != identity:
            raise ValueError("Corpus changed after sizing")
        if stage == "sft":
            data.offset = required(plan["batch"] * plan["steps"]["pretrain"], main=True)
        c = Config(**plan["config"])
        args = dict(batch=plan["batch"], length=plan["length"], device="cuda", commit=commit)
        if stage == "ablation":
            details["runs"] = {}
            for key, hidden in [("moe", None), ("active", c.hidden), ("total", c.hidden * c.experts)]:
                model = c if hidden is None else replace(c, experts=1, hidden=hidden + c.experts // 2)
                saved = out / key / "report.json"
                report = json.loads(saved.read_text()) if saved.exists() else {}
                if report.get("step") != plan["steps"]["ablation_each"] or report.get("settings", {}).get("corpus") != identity:
                    report = train(model, data, out / key, steps=plan["steps"]["ablation_each"], keep_weights=False, **args)
                details["runs"][key] = report
                print(key, report["parameters"], report["tokens_per_second"], flush=True)
        elif stage in ("pretrain", "sft"):
            parent = VOLUME / "pretrain/weights.pt" if stage == "sft" else None
            details["training"] = train(c, data, out, steps=plan["steps"][stage],
                                        lr=.00015 if parent else .0006, sft_from=parent, **args)
            with (out / "weights.pt").open("rb") as f:
                details["weights_sha256"] = hashlib.file_digest(f, "sha256").hexdigest()
            if stage == "sft":
                details["inference"] = inference_copy(out, c, data)
        else:
            raise ValueError(stage)
    (out / "report.json").write_text(json.dumps(details, indent=2) + "\n")
    commit()


if __name__ == "__main__":
    worker(*sys.argv[1:])
