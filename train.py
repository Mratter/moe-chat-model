"""Train one arm. The step number determines every sampled token window."""
import json
import math
import os
import time
from dataclasses import asdict
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

from model import Config, Decoder

KINDS = ("conversation", "general", "questions", "stories")


class Corpus:
    def __init__(self, root):
        self.tokens, self.masks = {}, {}
        for part in ("train", "valid"):
            for kind in KINDS:
                base = root / f"{part}-{kind}"
                self.tokens[part, kind] = np.memmap(base.with_suffix(".tokens"), mode="r", dtype="<u2")
                self.masks[part, kind] = np.memmap(base.with_suffix(".mask"), mode="r", dtype="u1")

    def batch(self, part, batch, length, seed, device, sft=False, kind=None):
        rng = np.random.default_rng(seed)
        kinds = [kind] * batch if kind else rng.choice(KINDS, batch, p=[1, 0, 0, 0] if sft else [.4, .4, .1, .1])
        x, y = [], []
        for k in kinds:
            tokens = self.tokens[part, k]
            while True:
                i = rng.integers(len(tokens) - length)
                ids = tokens[i:i + length + 1].astype(np.int64)
                target = ids[1:].copy()
                if sft:
                    target[self.masks[part, k][i + 1:i + length + 1] == 0] = -100
                if (target != -100).any():
                    break
            x.append(ids[:-1])
            y.append(target)
        return tuple(torch.from_numpy(np.stack(rows)).to(device) for rows in (x, y))


def objective(model, x, y):
    with torch.autocast("cuda", dtype=torch.bfloat16, enabled=x.is_cuda):
        logits, aux, loads = model(x)
        ce = F.cross_entropy(logits.flatten(0, 1), y.flatten())
    return ce, aux, loads


@torch.no_grad()
def evaluate(model, data, device, length):
    model.eval()
    report = {}
    for kind in KINDS:
        losses, loads = [], []
        for i in range(4):
            x, y = data.batch("valid", 4, length, 4510 + i, device, kind=kind)
            ce, _, counts = objective(model, x, y)
            losses.append(ce.item())
            if counts:
                loads.append(torch.stack(counts).cpu())
        report[kind] = {"ce_nats": sum(losses) / len(losses),
                        "counts": torch.stack(loads).sum(0).tolist() if loads else []}
    model.train()
    return report


def atomic_save(obj, path):
    tmp = path.with_suffix(".partial")
    torch.save(obj, tmp)
    os.replace(tmp, path)


def train(c, data, out, *, device, batch, length, steps, seed=1729, lr=0.0006,
          sft_from=None, commit=lambda: None, checkpoint_seconds=60, stop_after=None):
    if length > c.context or min(batch, steps, length) < 1:
        raise ValueError("Invalid training dimensions")
    out.mkdir(parents=True, exist_ok=True)
    torch.manual_seed(seed)
    model = Decoder(c).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=lr, betas=(0.9, 0.95), fused=device == "cuda")
    settings = dict(config=asdict(c), batch=batch, length=length, steps=steps, seed=seed,
                    lr=lr, sft_from=str(sft_from) if sft_from else None)
    checkpoint = out / "latest.pt"
    start, log, elapsed, supervised = 0, [], 0., 0
    timed, timed_steps = 0., 0
    if checkpoint.exists():
        state = torch.load(checkpoint, map_location=device, weights_only=True)
        if state["settings"] != settings:
            raise ValueError("Checkpoint settings differ")
        model.load_state_dict(state["model"])
        opt.load_state_dict(state["optimizer"])
        start, log, elapsed, supervised = (state[k] for k in ("step", "log", "seconds", "supervised"))
        timed, timed_steps = state["timed"], state["timed_steps"]
        del state
    elif sft_from:
        model.load_state_dict(torch.load(sft_from, map_location=device, weights_only=True))
    t0 = last_save = time.monotonic()
    end = min(steps, stop_after or steps)
    for step in range(start, end):
        tick = time.perf_counter()
        x, y = data.batch("train", batch, length, seed + step, device, sft=sft_from is not None)
        rate = lr * min(1., (step + 1) / max(1, steps * .03)) * (0.1 + .9 * (1 + math.cos(math.pi * step / steps)) / 2)
        opt.param_groups[0]["lr"] = rate
        opt.zero_grad(set_to_none=True)
        ce, aux, _ = objective(model, x, y)
        (ce + aux).backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1., error_if_nonfinite=True)
        opt.step()
        if device == "cuda":
            torch.cuda.synchronize()
        if step >= 4:
            timed += time.perf_counter() - tick
            timed_steps += 1
        supervised += int((y != -100).sum()) if sft_from else y.numel()
        done = step + 1
        if done == 1 or done % 25 == 0 or done == steps:
            log.append({"step": done, "ce": ce.item(), "aux": aux.item()})
        if time.monotonic() - last_save >= checkpoint_seconds or done == end:
            atomic_save(dict(model=model.state_dict(), optimizer=opt.state_dict(), settings=settings,
                             step=done, log=log, seconds=elapsed + time.monotonic() - t0,
                             timed=timed, timed_steps=timed_steps, supervised=supervised), checkpoint)
            commit()
            last_save = time.monotonic()
    report = dict(settings=settings, parameters=model.parameter_counts(), step=max(end, start),
                  tokens=max(end, start) * batch * length, supervised_tokens=supervised, log=log,
                  train_seconds=elapsed + time.monotonic() - t0, timed_steps=timed_steps, timed_seconds=timed,
                  tokens_per_second=timed_steps * batch * length / timed if timed else None)
    if end == steps:
        report["valid"] = evaluate(model, data, device, length)
        atomic_save(model.state_dict(), out / "weights.pt")
    (out / "report.json").write_text(json.dumps(report, indent=2) + "\n")
    commit()
    return report
