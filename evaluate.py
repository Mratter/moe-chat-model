"""Read-only comparison models and common byte-normalized evaluation."""

import argparse
import hashlib
import json
import math
import re
import urllib.request
from pathlib import Path

import torch
import torch.nn.functional as F

from references import MODELS, fetch

ROOT = Path(".")
RESULTS = ROOT / "results/eval"
PROMPTS = Path(__file__).resolve().parent / "eval/conversations.tsv"
WIKI = "https://huggingface.co/datasets/Salesforce/wikitext/resolve/b08601e04326c79dfdd32d625aee71d232d685c3/wikitext-2-raw-v1/test-00000-of-00001.parquet"


def save(path, obj):
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".partial")
    tmp.write_bytes((json.dumps(obj, indent=2, ensure_ascii=False) + "\n").encode())
    tmp.replace(path)


def documents():
    import pyarrow.parquet as pq

    path = ROOT / "work/wiki-test.parquet"
    path.parent.mkdir(exist_ok=True, parents=True)
    if not path.exists():
        tmp = path.with_suffix(".part")
        urllib.request.urlretrieve(WIKI, tmp)
        tmp.replace(path)
    docs, lines = [], []
    for s in pq.read_table(path, columns=["text"])["text"].to_pylist():
        if re.fullmatch(r" = [^=].* = \n?", s) and lines:
            docs.append("\n".join(lines))
            lines = []
        lines.append(s)
    if lines:
        docs.append("\n".join(lines))
    return [s for s in docs if s]


def score(model, encode, decode, bos, project=False):
    docs = documents()
    byte_count = sum(len(s.encode()) for s in docs)
    nll = 0.0
    positions = 0
    batch = []
    device = next(model.parameters()).device

    def loss(rows):
        # Right padding is outside every scored causal prefix.
        width = max(len(x) for x, y in rows)
        inputs = torch.tensor([x + [bos] * (width - len(x)) for x, y in rows], device=device)
        target = torch.tensor([y + [-100] * (width - len(y)) for x, y in rows], device=device)
        logits = model(inputs)[0] if project else model(inputs, use_cache=False).logits
        terms = F.cross_entropy(logits.flatten(0, 1).float(), target.flatten(), reduction="none")
        return terms.double().sum().item()

    for doc in docs:
        ids = encode(doc)
        if decode(ids) != doc:
            raise ValueError("Tokenizer changed the evaluated bytes")
        seq = [bos] + ids
        for i in range(0, len(ids), 64):
            end = min(i + 64, len(ids))
            start = max(0, end - 128)
            batch.append((seq[start:end], [-100] * (i - start) + seq[i + 1 : end + 1]))
            positions += end - i
            if len(batch) == 8:
                nll += loss(batch)
                batch.clear()
    if batch:
        nll += loss(batch)
    return dict(
        bpb=nll / (math.log(2) * byte_count),
        nll_nats=nll,
        bytes=byte_count,
        tokens=positions,
        documents=len(docs),
        context=128,
        stride=64,
        source=WIKI,
        parquet_sha256=hashlib.sha256((ROOT / "work/wiki-test.parquet").read_bytes()).hexdigest(),
    )


def reference(key, device):
    from transformers import AutoModelForCausalLM, AutoTokenizer

    path = fetch(key)
    tok = AutoTokenizer.from_pretrained(path, local_files_only=True)
    if key == "qwen":
        from transformers import Qwen3_5ForConditionalGeneration

        cls = Qwen3_5ForConditionalGeneration
    else:
        cls = AutoModelForCausalLM
    dtype = torch.bfloat16 if device == "cuda" and key not in ("smol-base", "gpt2") else torch.float32
    model, info = cls.from_pretrained(path, local_files_only=True, dtype=dtype, output_loading_info=True)
    if any(info.get(k) for k in ("missing_keys", "mismatched_keys", "error_msgs")):
        raise RuntimeError(f"Incomplete weights for {key}: {info}")
    return model.to(device).eval(), tok


@torch.inference_mode()
def run(key, device, weights=None, tag=None):
    from chat import load, reply
    from check import final

    project = key == "project"
    model, tok = load(weights or final()["weights"]) if project else reference(key, device)
    if project:
        with open(weights or final()["weights"], "rb") as f:
            revision = hashlib.file_digest(f, "sha256").hexdigest()
        key = tag or "project"
    else:
        revision = MODELS[key][1]
    if project or key in ("smol-base", "gpt2"):
        target = RESULTS / f"bpb-{key}.json"
        if target.exists():
            if json.loads(target.read_text())["revision"] != revision:
                raise ValueError("BPB checkpoint identity mismatch")
        else:
            encode = (
                (lambda s: tok.encode(s).ids)
                if project
                else (lambda s: tok.encode(s, add_special_tokens=False))
            )
            decode = (
                (lambda ids: tok.decode(ids, skip_special_tokens=False))
                if project
                else (lambda ids: tok.decode(ids, clean_up_tokenization_spaces=False))
            )
            save(
                target,
                dict(
                    model=key,
                    revision=revision,
                    **score(model, encode, decode, 0 if project else tok.eos_token_id, project),
                ),
            )
        if not project:
            return
    prompts = PROMPTS.read_bytes()
    digest = hashlib.sha256(prompts).hexdigest()
    if digest != "22ea58ce37dd62729aff0ea5e64b0cf3c39a26e5a765e8a15c13e7fabf2b9a2e":
        raise ValueError("Frozen prompts changed")
    target = RESULTS / f"replies-{key}.json"
    result = (
        json.loads(target.read_text(encoding="utf8"))
        if target.exists()
        else dict(
            model=key,
            revision=revision,
            prompts_sha256=digest,
            temperature=0.8,
            top_k=40,
            max_new_tokens=64,
            torch=str(torch.__version__),
            device=str(next(model.parameters()).device),
            dtype=str(next(model.parameters()).dtype),
            replies=[],
        )
    )
    if (result["revision"], result["prompts_sha256"]) != (revision, digest):
        raise ValueError("Reply checkpoint identity mismatch")
    for i, line in enumerate(prompts.decode().splitlines(), 1):
        if i <= len(result["replies"]):
            continue
        turns = line.split("\t")
        seed = 1729 + i
        if project:
            answer = reply(model, tok, turns, seed)
        else:
            if key == "dialogpt":
                ids = [j for t in turns for j in tok.encode(t, add_special_tokens=False) + [tok.eos_token_id]]
            else:
                messages = [
                    dict(role="assistant" if j % 2 else "user", content=t) for j, t in enumerate(turns)
                ]
                ids = tok.apply_chat_template(
                    messages,
                    tokenize=True,
                    add_generation_prompt=True,
                    enable_thinking=False,
                    return_dict=False,
                )
            inputs = torch.tensor([ids], device=device)
            torch.manual_seed(seed)
            end = model.generate(
                inputs,
                attention_mask=torch.ones_like(inputs),
                max_new_tokens=64,
                do_sample=True,
                top_k=40,
                temperature=0.8,
                top_p=1.0,
                repetition_penalty=1.0,
                pad_token_id=tok.eos_token_id,
            )
            answer = tok.decode(
                end[0, len(ids) :], skip_special_tokens=True, clean_up_tokenization_spaces=False
            )
        result["replies"].append(dict(prompt=i, seed=seed, text=answer))
        save(target, result)
    print(key, "complete", flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("key", choices=[*MODELS, "project"], nargs="+")
    p.add_argument("--device", choices=["cpu", "cuda"], default="cpu")
    p.add_argument("--weights", help="project only: another fine-tune's inference file")
    p.add_argument("--tag", help="project only: result name, for example project-sft2")
    args = p.parse_args()
    torch.set_num_threads(2)
    for key in args.key:
        run(key, args.device, args.weights, args.tag)
