"""Choose the pilot winner by the preregistered rule and cost the token plan."""
import json
import math
from pathlib import Path


def choose(pilot):
    rows = {}
    for name, run in pilot["runs"].items():
        mean = sum(record["ce_nats"] for record in run["valid"].values()) / len(run["valid"])
        rows[name] = {"tokens_per_second": run["tokens_per_second"], "valid_ce": mean,
                      "parameters": run["parameters"], "batch": run["settings"]["batch"]}
    fastest = max(rows, key=lambda key: rows[key]["tokens_per_second"])
    same_batch = [key for key in rows if rows[key]["batch"] == rows[fastest]["batch"]]
    best_loss = min(same_batch, key=lambda key: rows[key]["valid_ce"])
    choice = best_loss if rows[fastest]["valid_ce"] > rows[best_loss]["valid_ce"] + .15 else fastest
    return choice, rows


if __name__ == "__main__":
    pilot = json.loads(Path("results/pilot.json").read_text())
    choice, rows = choose(pilot)
    run = pilot["runs"][choice]
    settings = run["settings"]
    batch_tokens = settings["batch"] * settings["length"]
    # Limit repeat exposure to a small dialogue corpus, regardless of remaining credit.
    targets = {"ablation_each": 1_000_000, "pretrain": 24_000_000, "sft": 1_400_000}
    steps = {name: math.ceil(tokens / batch_tokens) for name, tokens in targets.items()}
    tokens = {name: n * batch_tokens for name, n in steps.items()}
    receipts = [json.loads(p.read_text()) for p in Path("results/modal").glob("pilot-*.json")]
    receipt = next(r for r in receipts if r.get("outcome") == "completed")
    rates = {k: float(v) for k, v in receipt["rates"].items()}
    hourly = rates["gpu_hour_cost_l4"] + rates["cpu_hour_cost_sandbox"] + 6 * rates["mem_gib_hour_cost_sandbox"]
    seconds = (tokens["pretrain"] + tokens["sft"]) / rows[choice]["tokens_per_second"]
    report = {"pilot": rows, "chosen": choice, "config": settings["config"], "batch": settings["batch"],
              "length": settings["length"], "steps": steps, "tokens": tokens, "main_compute_seconds": seconds,
              "max_resource_hourly_usd": hourly, "main_expected_usd_including_margin": hourly * (seconds * 1.3 + 240) / 3600}
    assert 50_000_000 <= rows[choice]["parameters"]["total"] <= 150_000_000
    output = json.dumps(report, indent=2) + "\n"
    Path("results/sizing.json").write_bytes(output.encode())
    print(output, end="")
