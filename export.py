"""Export next-token logits using standard ONNX ops and check against the routed PyTorch model."""

import argparse
import copy
import hashlib
import json
import shutil
import subprocess
import tarfile
from pathlib import Path

import numpy as np
import onnx
import onnxruntime as ort
import torch
from torch import nn

from model import Config, Decoder, Routed


class ExportRouter(Routed):
    def forward(self, x):
        probabilities = self.router(x).float().softmax(-1)
        gates, choices = probabilities.max(-1)
        out = torch.zeros_like(x)
        # Dense evaluation of experts avoids dynamic NonZero and scatter on browser backends.
        for index, expert in enumerate(self.experts):
            out = out + expert(x) * ((choices == index) * gates).unsqueeze(-1)
        return out, x.new_zeros(()), None


class LastLogits(nn.Module):
    def __init__(self, model):
        super().__init__()
        self.model = copy.deepcopy(model)
        for block in self.model.blocks:
            block.ff.__class__ = ExportRouter

    def forward(self, input_ids):
        return self.model(input_ids)[0][:, -1]


def assets(dest):
    packages = {
        "huggingface-tokenizers-0.2.0.tgz": ["tokenizers.mjs"],
        "onnxruntime-web-1.22.0.tgz": [
            "ort.wasm.min.mjs",
            "ort-wasm-simd-threaded.mjs",
            "ort-wasm-simd-threaded.wasm",
        ],
    }
    for archive, names in packages.items():
        with tarfile.open(Path("work") / archive) as tar:
            for name in names:
                with tar.extractfile("package/dist/" + name) as source, (dest / name).open("wb") as out:
                    shutil.copyfileobj(source, out)
    shutil.copyfile("web/index.html", dest / "index.html")
    shutil.copyfile("tokenizer-v2.json", dest / "tokenizer.json")
    from tokenizers import Tokenizer

    samples = ["Hi!", "Hi  there\n", "café ☕ 世界", "It's 10:30.", "  trailing space  "]
    native = Tokenizer.from_file(str(dest / "tokenizer.json"))
    browser = """
import fs from 'node:fs';
import {Tokenizer} from './tokenizers.mjs';
const tok = new Tokenizer(JSON.parse(fs.readFileSync('tokenizer.json','utf8')), {});
const texts = JSON.parse(fs.readFileSync(0,'utf8'));
console.log(JSON.stringify(texts.map(text => tok.encode(text).ids)));
"""
    ids = json.loads(subprocess.check_output(["node","--input-type=module","-e",browser],
                                             cwd=dest,input=json.dumps(samples),text=True))
    assert ids == [native.encode(s).ids for s in samples], "Browser tokenizer disagrees with native BPE"
    return {"texts": samples, "ids": ids}


@torch.inference_mode()
def export(model, dest, smoke=False, name="model.onnx"):
    dest.mkdir(parents=True, exist_ok=True)
    net = LastLogits(model).eval()
    path = dest / name
    g = torch.Generator().manual_seed(1729)
    sample = torch.randint(model.c.vocab, (1, 13), generator=g)
    torch.onnx.export(
        net,
        (sample,),
        path,
        input_names=["input_ids"],
        output_names=["logits"],
        opset_version=17,
        dynamic_axes={"input_ids": {1: "sequence"}},
        dynamo=False,
    )
    graph = onnx.load(path)
    onnx.checker.check_model(graph)
    if any(node.domain not in ("", "ai.onnx") for node in graph.graph.node):
        raise ValueError("Custom operator in export")
    ops = sorted({n.op_type for n in graph.graph.node})
    del graph
    opts = ort.SessionOptions()
    opts.intra_op_num_threads = 2
    opts.inter_op_num_threads = 1
    session = ort.InferenceSession(str(path), opts, providers=["CPUExecutionProvider"])
    checks = []
    for length in sorted(set([1, 7, 13, 32, min(128, model.c.context), model.c.context])):
        ids = torch.randint(model.c.vocab, (1, length), generator=g)
        expected = model(ids)[0][:, -1].numpy()
        (output,) = session.run(None, {"input_ids": ids.numpy()})
        np.testing.assert_allclose(output, expected, atol=1e-3, rtol=2e-4)
        checks.append(
            dict(
                length=length,
                max_abs_error=float(abs(output - expected).max()),
                argmax_agrees=bool(output.argmax() == expected.argmax()),
            )
        )
    with path.open("rb") as f:
        digest = hashlib.file_digest(f, "sha256").hexdigest()
    return dict(
        fixture=smoke, file=name, sha256=digest, bytes=path.stat().st_size, opset=17, operators=ops, checks=checks
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--smoke", action="store_true")
    args = p.parse_args()
    torch.set_num_threads(2)
    torch.manual_seed(1729)
    if args.smoke:
        model = Decoder(Config(width=32, heads=4, hidden=64, layers=2, context=128)).eval()
        dest = Path("work/site-smoke")
        report = export(model, dest, args.smoke)
        report["browser_tokenizer_check"] = assets(dest)
        Path("results/onnx-smoke.json").write_bytes((json.dumps(report, indent=2) + "\n").encode())
    else:
        # One ONNX file per chat model; the page lists them in models.json with the D3 default first.
        from chat import load
        from check import chat_models

        dest = Path("work/site")
        tokenizer_check = assets(dest)
        listing = []
        for entry in chat_models():
            with open(entry["weights"], "rb") as f:
                weights = hashlib.file_digest(f, "sha256").hexdigest()
            torch.manual_seed(1729)
            model, _ = load(entry["weights"])
            report = export(model, dest, name=entry["label"] + ".onnx")
            report.update(tag=entry["tag"], weights_sha256=weights, browser_tokenizer_check=tokenizer_check)
            target = Path(f"results/onnx-{entry['label']}.json")
            target.write_bytes((json.dumps(report, indent=2) + "\n").encode())
            print(target, report["checks"])
            listing.append(dict(label=entry["label"], file=report["file"], sha256=report["sha256"]))
            del model
        (dest / "models.json").write_text(json.dumps(listing, indent=2) + "\n")
