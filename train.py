"""Train one arm. The step number determines every sampled token window."""
import json
import math
import os
import time
from dataclasses import asdict

import numpy as np
import torch
import torch.nn.functional as F

from model import Decoder
from sampling import window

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


class PackedCorpus(Corpus):
    def __init__(self, root, identity, offset=None, main=False):
        super().__init__(root)
        self.main = main
        self.identity = identity
        self.offset = offset

    def batch(self, part, batch, length, seed, device, sft=False, kind=None):
        if part != "train":
            return super().batch(part, batch, length, seed, device, sft, kind)
        capacities = {k: (len(self.tokens[part, k]) - 1) // length for k in KINDS}
        x, y = [], []
        for j in range(batch):
            k, slot = window((seed - 1729) * batch + j, capacities, sft, self.offset if sft else None, self.main)
            i = slot * length
            seq = self.tokens[part, k][i:i + length + 1].astype(np.int64)
            target = seq[1:].copy()
            if sft:
                target[self.masks[part, k][i + 1:i + length + 1] == 0] = -100
            x.append(seq[:-1])
            y.append(target)
        return tuple(torch.from_numpy(np.stack(rows)).to(device) for rows in (x, y))


class RowCorpus(PackedCorpus):
    """Deviation D1: each fine-tuning row starts at a turn boundary and supervises one reply.

    Rows come from drift.build. Packed validation kinds remain available for the same readout as before.
    """

    def __init__(self, packed_root, rows_root, identity, mix):
        super().__init__(packed_root, identity)
        self.mix = dict(mix)
        self.kinds = KINDS + tuple(self.mix)
        self.rows = {(p, s): (np.load(rows_root / f"{p}-{s}.tokens.npy"), np.load(rows_root / f"{p}-{s}.mask.npy"))
                     for p in ("train", "valid") for s in self.mix}

    def batch(self, part, batch, length, seed, device, sft=False, kind=None):
        if kind in KINDS:
            return Corpus.batch(self, part, batch, length, seed, device, sft, kind)
        rng = np.random.default_rng(seed)
        names = list(self.mix)
        weights = np.array([self.mix[n] for n in names], dtype=float)
        sources = [kind] * batch if kind else rng.choice(names, batch, p=weights / weights.sum())
        x, y = [], []
        for s in sources:
            tokens, masks = self.rows[part, s]
            i = rng.integers(len(tokens))
            seq = tokens[i, :length + 1].astype(np.int64)
            target = seq[1:].copy()
            target[masks[i, 1:length + 1] == 0] = -100
            x.append(seq[:-1])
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
    for kind in getattr(data, "kinds", KINDS):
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
          sft_from=None, commit=lambda: None, checkpoint_seconds=60, stop_after=None, keep_weights=True,
          eval_every=0, on_eval=None):
    if length > c.context or min(batch, steps, length) < 1:
        raise ValueError("Invalid training dimensions")
    out.mkdir(parents=True, exist_ok=True)
    torch.manual_seed(seed)
    model = Decoder(c).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=lr, betas=(0.9, 0.95), fused=device == "cuda")
    settings = dict(config=asdict(c), batch=batch, length=length, steps=steps, seed=seed,
                    lr=lr, sft_from=str(sft_from) if sft_from else None)
    if isinstance(data, PackedCorpus):
        settings.update(corpus=data.identity, offset=data.offset, main=data.main)
    if isinstance(data, RowCorpus):
        settings.update(mix=data.mix)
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
    expires = float(os.environ.get("CHAT_MOE_EXPIRES", "inf"))
    for step in range(start, end):
        if time.time() >= expires:
            raise TimeoutError("Reservation deadline reached")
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
        if on_eval and eval_every and (done % eval_every == 0 or done == steps):
            on_eval(model, done)
        if time.monotonic() - last_save >= checkpoint_seconds or (done == end and keep_weights):
            atomic_save(dict(model=model.state_dict(), optimizer=opt.state_dict(), settings=settings,
                             step=done, log=log, seconds=elapsed + time.monotonic() - t0,
                             timed=timed, timed_steps=timed_steps, supervised=supervised), checkpoint)
            if device == "cuda":
                progress = out / "progress.tmp"
                progress.write_text(json.dumps({"step": done, "steps": steps, "tokens": done * batch * length,
                                                "corpus": data.identity, "ce": ce.item()}))
                progress.replace(out / "progress.json")
            commit()
            if device == "cuda":
                print(out.name, "checkpoint", done, "/", steps, "CE", round(ce.item(), 4), flush=True)
            last_save = time.monotonic()
    report = dict(settings=settings, parameters=model.parameter_counts(), step=max(end, start),
                  tokens=max(end, start) * batch * length, supervised_tokens=supervised, log=log,
                  train_seconds=elapsed + time.monotonic() - t0, timed_steps=timed_steps, timed_seconds=timed,
                  tokens_per_second=timed_steps * batch * length / timed if timed else None)
    if end == steps:
        report["valid"] = evaluate(model, data, device, length)
        if keep_weights:
            atomic_save(model.state_dict(), out / "weights.pt")
    tmp_report = out / "report.tmp"
    tmp_report.write_text(json.dumps(report, indent=2) + "\n")
    tmp_report.replace(out / "report.json")
    commit()
    return report
