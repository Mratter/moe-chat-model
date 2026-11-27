"""CPU correctness checks plus a small real-corpus training and resume test."""
import json
from dataclasses import replace
from pathlib import Path
from tempfile import TemporaryDirectory

import torch
from torch.nn import functional as F

from model import Config, Decoder, Routed
from train import Corpus, train


def verify():
    torch.set_num_threads(2)
    torch.manual_seed(440)
    c = Config(vocab=64, width=32, layers=2, heads=4, hidden=64, experts=3, context=32)
    model = Decoder(c)
    x = torch.randint(c.vocab, (3, 24))
    changed = x.clone()
    changed[:, 12:] = (x[:, 12:] + 1) % c.vocab
    embeddings = []
    hook = model.token.register_forward_hook(lambda _module, _ids, output: embeddings.append(output))
    logits, _, loads = model(x)
    hook.remove()
    grad, = torch.autograd.grad(logits[:, :12].square().sum(), embeddings[0])
    assert grad[:, :12].abs().sum() > 0 and grad[:, 12:].count_nonzero() == 0
    prefix_error = (logits[:, :12] - model(changed)[0][:, :12]).abs().max().item()
    assert prefix_error < 1e-6
    assert all(load.sum().item() == x.numel() for load in loads)
    for hidden, key in [(c.hidden, "active"), (c.hidden * 4, "total")]:
        even = replace(c, experts=4)
        dense = Decoder(replace(even, experts=1, hidden=hidden + 2))
        assert dense.parameter_counts()["total"] == Decoder(even).parameter_counts()[key]

    route = Routed(c)
    v = torch.randn(2, 16, c.width, requires_grad=True)
    out, aux, counts = route(v)
    probs = route.router(v).softmax(-1)
    gates, chosen = probs.max(-1)
    stack = torch.stack([expert(v) for expert in route.experts], dim=-2)
    selected = stack.gather(-2, chosen[..., None, None].expand(-1, -1, 1, c.width)).squeeze(-2)
    torch.testing.assert_close(out, selected * gates[..., None])
    assert counts.min() > 0
    (out.square().mean() + aux).backward()
    assert all(p.grad is not None and torch.isfinite(p.grad).all() and p.grad.abs().sum() > 0
               for p in route.parameters())
    # Stay inside one top-one assignment region for the central difference.
    weight = route.router.weight
    index = tuple(torch.unravel_index(weight.grad.abs().argmax(), weight.shape))
    analytic = weight.grad[index].item()
    with torch.no_grad():
        old = weight[index].clone()
        values = []
        for sign in (1, -1):
            weight[index] = old + sign * 0.0001
            delta, aux2, _ = route(v)
            values.append((delta.square().mean() + aux2).item())
        weight[index] = old
    numeric = (values[0] - values[1]) / .0002
    assert abs(analytic - numeric) < 0.0001
    # Every token goes to expert zero on an exact tie.
    with torch.no_grad():
        weight.zero_()
    assert route(v)[2].tolist() == [32, 0, 0]

    y = (x + 1) % c.vocab
    opt = torch.optim.AdamW(model.parameters(), lr=.01)
    for step in range(80):
        pred, aux, _ = model(x)
        loss = F.cross_entropy(pred.flatten(0, 1), y.flatten())
        if step == 0:
            first = loss.item()
        opt.zero_grad()
        (loss + aux).backward()
        opt.step()
    assert loss.item() < .1
    data = Corpus(Path("work/data"))
    cfg = replace(c, vocab=8192)
    args = dict(device="cpu", batch=4, length=32, steps=12)
    with TemporaryDirectory(dir="work") as tmp:
        full, resumed = Path(tmp) / "full", Path(tmp) / "resumed"
        real = train(cfg, data, full, **args)
        train(cfg, data, resumed, stop_after=5, **args)
        replay = train(cfg, data, resumed, **args)
        assert replay["valid"] == real["valid"] and replay["log"] == real["log"]
        recovered = torch.load(resumed / "weights.pt", weights_only=True)
        for key, p in torch.load(full / "weights.pt", weights_only=True).items():
            assert torch.equal(p, recovered[key])
        sft = train(cfg, data, Path(tmp) / "sft", **args, sft_from=full / "weights.pt")
        assert 0 < sft["supervised_tokens"] < sft["tokens"]
    return {"device": "cpu", "torch": str(torch.__version__), "causal_future_gradient_zero": True,
            "causal_prefix_max_abs_error": prefix_error,
            "routed_matches_reference": True, "router_grad_analytic": analytic, "router_grad_numeric": numeric,
            "one_batch_ce_start": first, "one_batch_ce_end": loss.item(), "one_batch_steps": 80,
            "resumed_weights_exact": True, "masked_sft_targets": sft["supervised_tokens"],
            "local_training": real}


if __name__ == "__main__":
    report = json.dumps(verify(), indent=2) + "\n"
    Path("results/model-check.json").write_bytes(report.encode())
    print(report, end="")
