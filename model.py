"""Causal decoder with top-one feed-forward routing."""
from dataclasses import dataclass

import torch
from torch import nn
from torch.nn import functional as F


@dataclass(frozen=True)
class Config:
    vocab: int = 8192
    width: int = 512
    layers: int = 6
    heads: int = 8
    hidden: int = 2048
    experts: int = 4
    context: int = 256


def expert(c):
    return nn.Sequential(nn.Linear(c.width, c.hidden, bias=False), nn.GELU(approximate="tanh"),
                         nn.Linear(c.hidden, c.width, bias=False))


class Routed(nn.Module):
    def __init__(self, c):
        super().__init__()
        self.router = nn.Linear(c.width, c.experts, bias=False)
        self.experts = nn.ModuleList(expert(c) for _ in range(c.experts))

    def forward(self, x):
        flat = x.reshape(-1, x.shape[-1])
        logits = self.router(flat).float()
        probs = logits.softmax(-1)
        gates, choices = probs.max(-1)
        out = torch.zeros_like(flat)
        for i, network in enumerate(self.experts):
            idx = torch.where(choices == i)[0]
            values = network(flat.index_select(0, idx)) * gates[idx, None].to(flat.dtype)
            out.index_copy_(0, idx, values.to(out.dtype))
        counts = F.one_hot(choices, len(self.experts)).sum(0)
        balance = len(self.experts) * (counts / len(flat) * probs.mean(0)).sum()
        z_loss = logits.logsumexp(-1).square().mean()
        return out.view_as(x), 0.01 * balance + 0.001 * z_loss, counts


class Block(nn.Module):
    def __init__(self, c):
        super().__init__()
        self.heads = c.heads
        self.norm1 = nn.LayerNorm(c.width)
        self.norm2 = nn.LayerNorm(c.width)
        self.qkv = nn.Linear(c.width, 3 * c.width, bias=False)
        self.proj = nn.Linear(c.width, c.width, bias=False)
        self.ff = Routed(c) if c.experts > 1 else expert(c)

    def forward(self, x):
        b, t, d = x.shape
        q, k, v = self.qkv(self.norm1(x)).view(b, t, 3, self.heads, d // self.heads).permute(2, 0, 3, 1, 4)
        attended = F.scaled_dot_product_attention(q, k, v, is_causal=True)
        x = x + self.proj(attended.transpose(1, 2).reshape(b, t, d))
        if isinstance(self.ff, Routed):
            delta, aux, counts = self.ff(self.norm2(x))
            return x + delta, aux, counts
        return x + self.ff(self.norm2(x)), x.new_zeros(()), None


class Decoder(nn.Module):
    def __init__(self, c):
        super().__init__()
        assert c.width % c.heads == 0 and min(vars(c).values()) > 0
        self.c = c
        self.token = nn.Embedding(c.vocab, c.width)
        self.pos = nn.Embedding(c.context, c.width)
        self.blocks = nn.ModuleList(Block(c) for _ in range(c.layers))
        self.norm = nn.LayerNorm(c.width)
        for layer in self.modules():
            if isinstance(layer, (nn.Embedding, nn.Linear)):
                nn.init.normal_(layer.weight, std=0.02)

    def forward(self, ids):
        x = self.token(ids) + self.pos(torch.arange(ids.shape[1], device=ids.device))
        losses, loads = [], []
        for block in self.blocks:
            x, loss, counts = block(x)
            losses.append(loss)
            if counts is not None:
                loads.append(counts)
        return F.linear(self.norm(x), self.token.weight), torch.stack(losses).mean(), loads

    def parameter_counts(self):
        total = sum(p.numel() for p in self.parameters())
        inactive = self.c.layers * (self.c.experts - 1) * 2 * self.c.width * self.c.hidden
        return {"total": total, "active": total - inactive}
