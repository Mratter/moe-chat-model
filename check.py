"""Run from the repository root. Save the same report that goes to stdout."""
import csv
import hashlib
import json
import subprocess
import sys
from decimal import Decimal
from pathlib import Path

ROOT = Path(__file__).resolve().parent
LEDGER = ROOT.parent / "_orchestrator" / "modal-ledger.csv"
FROZEN = "22ea58ce37dd62729aff0ea5e64b0cf3c39a26e5a765e8a15c13e7fabf2b9a2e"


# Every fine-tune with a reply set. Weights stay on Modal unless fetched with fetch_final.py.
FINE_TUNES = {
    "project": dict(weights="work/final-weights.pt", receipt="results/sft.json", label="sft1"),
    "project-sft2": dict(weights="work/sft2-weights.pt", receipt="results/sft2.json", label="sft2"),
    "project-sft3": dict(weights="work/sft3-weights.pt", receipt="results/sft3.json", label="sft3"),
    "project-sft4": dict(weights="work/sft4-weights.pt", receipt="results/sft4.json", label="sft4"),
}


def final():
    """The fine-tune kept by the D1 and D2 rules (compare.py writes results/final.json)."""
    path = ROOT / "results/final.json"
    if path.exists():
        return json.loads(path.read_text())
    return {"tag": "project", "weights": "work/final-weights.pt", "receipt": "results/sft.json"}


def default():
    """The chat and judging default chosen by the D3 blind comparison; the D1/D2 kept model otherwise."""
    path = ROOT / "results/blind/summary.json"
    tag = json.loads(path.read_text())["default_chat_model"] if path.exists() else final()["tag"]
    return {"tag": tag, **FINE_TUNES[tag]}


def chat_models():
    """The page and chat.py offer the default first, then the D1/D2 kept model if it differs."""
    tags = list(dict.fromkeys([default()["tag"], final()["tag"]]))
    return [{"tag": t, **FINE_TUNES[t]} for t in tags]


def check():
    raw = (ROOT / "eval/conversations.tsv").read_bytes()
    digest = hashlib.sha256(raw).hexdigest()
    assert digest == FROZEN, "Frozen conversation bytes changed"
    prompts = [line.split("\t") for line in raw.decode().splitlines()]
    assert len(prompts) >= 150 and len({p[-1] for p in prompts}) == len(prompts)
    assert all(len(p) % 2 and all(t.strip() for t in p) for p in prompts)
    with LEDGER.open(encoding="utf-8-sig", newline="") as ledger:
        rows = [r for r in csv.DictReader(ledger) if r["project"] == "chat-moe"]
    totals = {}
    for row in rows:
        status = row["status"]
        totals[status] = totals.get(status, Decimal(0)) + Decimal(row["usd_estimate"])
    data = json.loads((ROOT / "results/data.json").read_text())
    assert hashlib.sha256((ROOT / "tokenizer.json").read_bytes()).hexdigest() == data["tokenizer_sha256"]
    for name, expected in data["packed_sha256"].items():
        path = ROOT / "work/data" / name
        assert hashlib.sha256(path.read_bytes()).hexdigest() == expected, name
    train = [v for k, v in data["splits"].items() if k.startswith("train-")]
    local = json.loads(subprocess.check_output([sys.executable, str(ROOT / "verify_model.py")], cwd=ROOT))
    report = {"prompts": len(prompts), "single_turn": sum(len(p) == 1 for p in prompts),
            "multi_turn": sum(len(p) > 1 for p in prompts), "sha256": digest,
            "train_tokens": sum(v["tokens"] for v in train), "train_examples": sum(v["examples"] for v in train),
            "vocabulary": data["vocab_size"], "verified_packed_files": len(data["packed_sha256"]),
            "overfit_ce": [local["one_batch_ce_start"], local["one_batch_ce_end"]],
            "resumed_weights_exact": local["resumed_weights_exact"],
            "local_smoke_tokens": local["local_training"]["tokens"],
            "modal_rows": len(rows), "ledger_usd_by_status": {k: str(v) for k, v in totals.items()},
            "modal_actual_usd": str(totals.get("actual", Decimal(0)))}
    from billing import exposure
    report["usd_including_open_reservations"] = str(exposure(rows))
    manifest = ROOT / "results/data-v2.json"
    if manifest.exists():
        v2 = json.loads(manifest.read_text())
        assert v2["version"] == 2 and v2["frozen_sha256"] == digest
        assert hashlib.sha256((ROOT / "tokenizer-v2.json").read_bytes()).hexdigest() == v2["tokenizer_sha256"] != data["tokenizer_sha256"]
        split = {k[6:]: n["tokens"] for k,n in v2["splits"].items() if k.startswith("train-")}
        assert split["general"] >= 1_000_000_000 and min(split["conversation"], split["questions"]) >= 20_000_000
        report["v1_fixture_tokens"] = report.pop("train_tokens")
        report["v1_fixture_examples"] = report.pop("train_examples")
        report["v2_train_tokens"] = sum(split.values())
        report["v2_tokens_by_kind"] = split
        report["v2_tokenizer_sha256"] = v2["tokenizer_sha256"]
        from sampling import window, required
        caps = {k: 2500 for k in split}
        for is_sft, main in ((False,False),(False,True),(True,True)):
            draws = [window(i, caps, is_sft, main=main) for i in range(2000)]
            assert len(set(draws)) == len(draws)
            assert required(len(draws), is_sft, main) == {k: sum(a == k for a,b in draws) for k in split}
        first = [window(i,caps,main=True) for i in range(1900)]
        offset = required(len(first),main=True)
        second = [window(i,caps,sft=True,offset=offset,main=True) for i in range(500)]
        assert set(first).isdisjoint(second)
        if (ROOT / "results/sizing.json").exists():
            from size_run import authorize, coverage
            plan = json.loads((ROOT / "results/sizing.json").read_text())
            report["coverage"] = authorize("pretrain", plan["gpu"])["main_fraction_by_kind"]
            report["pilot_choice"] = plan["chosen"]
            report["chosen_tokens_per_dollar"] = plan["pilot"][plan["chosen"]]["tokens_per_dollar"]
            bad = {**plan, "steps": {**plan["steps"], "sft": plan["steps"]["sft"] * 10}}
            for corpus, request in ((data, plan), (v2, bad)):
                try:
                    coverage(corpus, request)
                except ValueError:
                    continue
                raise AssertionError("Paid-run guard accepted an ineligible corpus or repeated windows")
            report["rejected_v1_and_oversized_sft"] = True
        for name in ("ablation", "pretrain", "sft"):
            path = ROOT / f"results/{name}.json"
            if path.exists():
                result = json.loads(path.read_text())
                assert result["corpus"] == plan["corpus"]
                if name == "ablation":
                    assert all(r["tokens"] == plan["tokens"]["ablation_each"] for r in result["runs"].values())
                    report[name] = {k:{"tokens": r["tokens"], "parameters": r["parameters"],
                        "ce_nats_by_kind": {a:v["ce_nats"] for a,v in r["valid"].items()}} for k,r in result["runs"].items()}
                else:
                    run = result["training"]
                    assert run["tokens"] == plan["tokens"][name]
                    report[name] = {k:run[k] for k in ("tokens","supervised_tokens","parameters","tokens_per_second")}
        byte_counts = set()
        for path in sorted((ROOT / "results/eval").glob("bpb-*.json")):
            result = json.loads(path.read_text())
            byte_counts.add((result["bytes"], result["parquet_sha256"], result["context"], result["stride"]))
            report[path.stem] = result["bpb"]
        assert len(byte_counts) <= 1
        report["replies"] = {}
        for path in sorted((ROOT / "results/eval").glob("replies-*.json")):
            r = json.loads(path.read_text(encoding="utf8"))
            assert r["prompts_sha256"] == digest and all(
                row["prompt"] == i and row["seed"] == 1729+i for i,row in enumerate(r["replies"],1))
            report["replies"][r["model"]] = len(r["replies"])
        kept = final()
        report["kept_fine_tune"] = kept
        chosen = default()
        report["chat_default"] = chosen["tag"]
        # D3: recompute the blind model-judged summary from the judge files and its stored key.
        blind = ROOT / "results/blind/summary.json"
        if blind.exists():
            import blind_models
            stored = json.loads(blind.read_text())
            assert json.loads(json.dumps(blind_models.summarize(stored["key"]))) == stored, "Blind summary differs"
            sheet = json.loads((ROOT / "results/blind/sheet.json").read_text(encoding="utf8"))
            texts = {t: {r["prompt"]: r["text"] for r in json.loads(
                (ROOT / f"results/eval/replies-{t}.json").read_text(encoding="utf8"))["replies"]} for t in stored["pair"]}
            assert len(sheet) == len(prompts) and all(
                row["conversation"] == prompts[row["n"] - 1]
                and row[side] == texts[stored["key"][str(row["n"])][side]][row["n"]]
                for row in sheet for side in ("A", "B")), "Blind sheet does not match the recorded replies"
            assert chosen["tag"] == stored["default_chat_model"]
            report["blind_d3"] = {k: stored[k] for k in ("judges", "kappa_first_two_judges",
                                                         "pooled_second_share", "pooled_interval95", "default_chat_model")}
        from judge import REFS
        report["judging_page"] = {"project": chosen["tag"], "against": list(REFS)}
        report["ready_blind_pairs"] = sum(min(report["replies"].get(chosen["tag"],0), report["replies"].get(k,0))
                                          for k in REFS)
        votes = ROOT / "work/judging.sqlite"
        report["human_votes"] = 0
        if votes.exists():
            import sqlite3
            with sqlite3.connect(votes.as_uri()+"?mode=ro", uri=True) as db:
                report["human_votes"] = db.execute("select count(*) from votes").fetchone()[0]
        for entry in {e["tag"]: e for e in (kept, chosen)}.values():
            path = ROOT / entry["weights"]
            if path.exists():
                with path.open("rb") as f:
                    actual = hashlib.file_digest(f, "sha256").hexdigest()
                assert actual == json.loads((ROOT / entry["receipt"]).read_text())["inference"]["sha256"]
                report.setdefault("weights_sha256", {})[entry["tag"]] = actual
        # Both page models: the file on disk, its export record, the six PyTorch comparisons, and models.json.
        from check import chat_models as listed
        site = ROOT / "work/site"
        if (site / "models.json").exists():
            listing = json.loads((site / "models.json").read_text())
            assert [m["label"] for m in listing] == [m["label"] for m in listed()], "Page models out of date"
            for m, entry in zip(listing, listed()):
                record = json.loads((ROOT / f"results/onnx-{m['label']}.json").read_text())
                with (site / m["file"]).open("rb") as f:
                    actual = hashlib.file_digest(f, "sha256").hexdigest()
                with (ROOT / entry["weights"]).open("rb") as f:
                    weights = hashlib.file_digest(f, "sha256").hexdigest()
                assert actual == record["sha256"] == m["sha256"] and record["weights_sha256"] == weights
                assert len(record["checks"]) == 6 and all(
                    c["max_abs_error"] < 1e-3 and c["argmax_agrees"] for c in record["checks"])
                report.setdefault("onnx", {})[m["label"]] = dict(
                    sha256=actual, max_abs_error=max(c["max_abs_error"] for c in record["checks"]))
            report["page_default"] = listing[0]["label"]
        readme = ROOT/"README.md"
        if readme.exists():
            from samples import MARKER, examples
            contents = readme.read_text(encoding="utf8")
            if MARKER in contents:
                assert contents.split(MARKER,1)[1] == "\n\n"+examples()
                assert report["ready_blind_pairs"] == len(REFS)*len(prompts)
                report["verified_readme_samples"] = 20
    return report


if __name__ == "__main__":
    report = json.dumps(check(), indent=2) + "\n"
    target = ROOT / "results/check.json"
    target.parent.mkdir(exist_ok=True)
    target.write_bytes(report.encode())
    print(report, end="")
