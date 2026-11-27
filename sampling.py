"""Paid runs visit nonoverlapping target windows in a deterministic order."""

import math
import random
from collections import Counter
from functools import lru_cache


KINDS = ("conversation", "general", "questions", "stories")


@lru_cache(None)
def cycle(sft, main=False):
    counts = (85, 0, 15, 0) if sft else (80, 899, 20, 1)
    if main and not sft:
        counts = (36, 3931, 32, 1)
    order = [k for k, count in enumerate(counts) for _ in range(count)]
    random.Random(1729).shuffle(order)
    seen = Counter()
    slots = []
    for kind in order:
        slots.append((int(kind), seen[kind]))
        seen[kind] += 1
    return counts, slots


def required(windows, sft=False, main=False):
    counts, slots = cycle(sft, main)
    full, tail = divmod(windows, len(slots))
    extra = Counter(k for k, _ in slots[:tail])
    return {name: full * counts[i] + extra[i] for i, name in enumerate(KINDS)}


@lru_cache(32)
def stride(capacity):
    n = max(1, int(capacity * 0.61803398875))
    while math.gcd(n, capacity) != 1:
        n += 1
    return n


def window(index, capacities, sft=False, offset=None, main=False):
    counts, slots = cycle(sft, main)
    full, pos = divmod(index, len(slots))
    kind, earlier = slots[pos]
    name = KINDS[kind]
    ordinal = full * counts[kind] + earlier + (offset[name] if offset else 0)
    capacity = capacities[name]
    if ordinal >= capacity:
        raise ValueError(f"{name} would repeat a training window")
    return name, (1729 + ordinal * stride(capacity)) % capacity
