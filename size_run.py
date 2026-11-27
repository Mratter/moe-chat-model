"""Price measured pilot cells and check every planned window before any paid training."""

import hashlib
import json
from pathlib import Path

from sampling import KINDS, required

DEVICES = ("L4", "L40S", "A100", "H100")
RATE_KEYS = {
    "L4": "gpu_hour_cost_l4",
    "L40S": "gpu_hour_cost_l40s",
    "A100": "gpu_hour_cost_a100_40gb",
    "H100": "gpu_hour_cost_h100",
}
DATA = Path("results/data-v2.json")
PLAN = Path("results/sizing.json")


def coverage(manifest, plan):
    if manifest.get("version") != 2:
        raise ValueError("Only v2 packed data is eligible")
    sizes = {k: manifest["splits"]["train-" + k]["tokens"] for k in KINDS}
    if sizes["general"] < 1_000_000_000 or min(sizes["conversation"], sizes["questions"]) < 20_000_000:
        raise ValueError("Corpus below the v2 minimum")
    batch, length = plan["batch"], plan["length"]
    windows = {}
    for stage, steps in plan["steps"].items():
        if not isinstance(steps, int) or steps < 1:
            raise ValueError("Invalid step count")
        windows[stage] = required(batch * steps, sft=stage == "sft", main=True)
    main = {k: windows["pretrain"][k] + windows["sft"][k] for k in KINDS}
    for k, tokens in sizes.items():
        if max(main[k], windows["ablation_each"][k]) > (tokens - 1) // length:
            raise ValueError(f"Plan would repeat {k} windows")
    return {
        "available_tokens": sizes,
        "windows": windows,
        "main_fraction_by_kind": {k: main[k] * length / sizes[k] for k in KINDS},
    }


def authorize(stage, gpu):
    plan = json.loads(PLAN.read_text())
    manifest = json.loads(DATA.read_text())
    if plan["gpu"] != gpu or hashlib.sha256(DATA.read_bytes()).hexdigest() != plan["corpus"]:
        raise ValueError("Device or corpus differs from the sized plan")
    protocol = Path("PROTOCOL.md").read_text(encoding="utf8")
    if hashlib.sha256(PLAN.read_bytes()).hexdigest() not in protocol or plan["chosen"] not in protocol:
        raise ValueError("Record the sizing decision in PROTOCOL.md first")
    if stage == "sft":
        parent = json.loads(Path("results/pretrain.json").read_text())
        if parent["corpus"] != plan["corpus"] or parent["training"]["step"] != plan["steps"]["pretrain"]:
            raise ValueError("Conversational fine-tuning requires the completed pretraining checkpoint")
    return coverage(manifest, plan)


def choose():
    manifest = json.loads(DATA.read_text())
    identity = hashlib.sha256(DATA.read_bytes()).hexdigest()
    devices = [gpu for gpu in DEVICES if Path(f"results/pilot-{gpu}.json").exists()]
    if len(devices) < 3:
        raise ValueError("Three complete GPU pilots required")
    if any(
        json.loads(Path(f"results/pilot-{gpu}.json").read_text())["corpus"] != identity for gpu in devices
    ):
        raise ValueError("Pilot ran on a different corpus")
    rows = {}
    for gpu in devices:
        report = json.loads(Path(f"results/pilot-{gpu}.json").read_text())
        receipts = [json.loads(p.read_text()) for p in Path("results/modal").glob("pilot-*.json")]
        receipt = next(
            r for r in reversed(receipts) if r.get("gpu") == gpu and r.get("outcome") == "completed"
        )
        rates = receipt["rates"]
        hourly = (
            float(rates[RATE_KEYS[gpu]])
            + float(rates["cpu_hour_cost"])
            + 6 * float(rates["mem_gib_hour_cost"])
        )
        for key, run in report["runs"].items():
            if run["step"] != 96 or run["timed_steps"] != 92:
                raise ValueError("Incomplete pilot")
            name = gpu + "/" + key
            rows[name] = {
                "gpu": gpu,
                "hourly_usd": hourly,
                "tokens_per_second": run["tokens_per_second"],
                "tokens_per_dollar": 3600 * run["tokens_per_second"] / hourly,
                "valid_ce": sum(r["ce_nats"] for r in run["valid"].values()) / len(KINDS),
                "parameters": run["parameters"],
                "batch": run["settings"]["batch"],
                "config": run["settings"]["config"],
            }
    eligible = [
        key
        for key, r in rows.items()
        if r["valid_ce"]
        <= 0.15
        + min(v["valid_ce"] for v in rows.values() if v["batch"] == r["batch"] and v["gpu"] == r["gpu"])
    ]
    chosen = max(eligible, key=lambda key: rows[key]["tokens_per_dollar"])
    r = rows[chosen]
    if not 50_000_000 <= r["parameters"]["total"] <= 150_000_000:
        raise ValueError("Model outside brief")
    import csv

    with Path("../_orchestrator/modal-ledger.csv").open(encoding="utf-8-sig", newline="") as f:
        records = [row for row in csv.DictReader(f) if row["project"] == "chat-moe"]
    from billing import exposure

    remaining = 10 - float(exposure(records))
    # Budget an additional 30% time for checkpoints and rate variation. Keep $1 for recovery.
    main_usd = min(6.5, remaining - 1.8)
    if main_usd <= 0:
        raise ValueError("Insufficient credit for comparison and main training")
    unit = 128 * r["batch"]
    target = int(main_usd * r["tokens_per_dollar"] / 1.3)
    sizes = {k: manifest["splits"]["train-" + k]["tokens"] for k in KINDS}
    pre = min(
        int(target * 0.9),
        int(
            0.99
            * min(
                sizes["stories"] / 0.00025,
                sizes["general"] / 0.98275,
                sizes["conversation"] / 0.009,
                sizes["questions"] / 0.008,
            )
        ),
    )
    sft = min(
        target - pre,
        int(pre / 9),
        int(
            0.99
            * min((sizes["conversation"] - pre * 0.009) / 0.85, (sizes["questions"] - pre * 0.008) / 0.15)
        ),
    )
    steps = {
        "ablation_each": max(1, min(int(0.065 * r["tokens_per_dollar"]), pre // 10) // unit),
        "pretrain": pre // unit,
        "sft": sft // unit,
    }
    tokens = {k: v * unit for k, v in steps.items()}
    plan = {
        "corpus": identity,
        "pilot": rows,
        "chosen": chosen,
        "gpu": r["gpu"],
        "config": r["config"],
        "batch": r["batch"],
        "length": 128,
        "steps": steps,
        "tokens": tokens,
        "available_usd_before_training": remaining,
        "expected_main_usd": (tokens["pretrain"] + tokens["sft"]) * 1.3 / r["tokens_per_dollar"],
    }
    plan["coverage"] = coverage(manifest, plan)
    return plan


if __name__ == "__main__":
    if not PLAN.exists():
        plan = choose()
        PLAN.write_bytes((json.dumps(plan, indent=2) + "\n").encode())
    print(PLAN.read_text())
