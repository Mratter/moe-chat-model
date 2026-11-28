"""Measure why replies drift into advice, and build the rows for the reweighted fine-tune.

Local:  .venv/Scripts/python drift.py replies   -> results/drift-replies.json
Modal:  rent.py drift CPU (calls cloud() below)  -> results/drift.json, rows in /vol/sft2/data
"""

import hashlib
import json
import re
import statistics
import sys
import urllib.request
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np

# Same values as prepare.py; repeated so the GPU image does not need the tokenizers package.
SPECIAL = ["<|end|>", "<|user|>", "<|assistant|>"]
END, USER, ASSISTANT = range(3)

TALK = "https://huggingface.co/datasets/HuggingFaceTB/smoltalk/resolve/5feaf2fd3ffca7c237fc38d1861bc30365d48ffa/data/"
EVERYDAY = TALK + "everyday-conversations/train-00000-of-00001.parquet"
MAGPIE = {i: TALK + f"smol-magpie-ultra/train-{i:05}-of-00006.parquet" for i in (0, 1, 2)}
LENGTH = 128
SHORT = 48  # token limit for a cut Magpie reply and for its user turn
# Deviation D1 fine-tune, set after reading results/drift.json. Weights are per-row sampling probabilities.
PLANS = {
    "sft2": dict(steps=1500, lr=0.00015, mix={"everyday": 0.65, "magpie": 0.35}),
    # Same rows and mix with 40% of the updates: sft2 reached 1.03 nats on training rows, 2.15 held out.
    "sft3": dict(steps=600, lr=0.00015, mix={"everyday": 0.65, "magpie": 0.35}),
    # Deviation D2: SODA and DailyDialog rows from dialogue.py. The kept step is the one with the lowest
    # mean held-out reply loss over soda, dailydialog and everyday, read every 500 updates.
    "sft4": dict(steps=8000, lr=0.00015, rows="sft4/data", eval_every=500,
                 select=("soda", "dailydialog", "everyday"),
                 mix={"soda": 0.70, "dailydialog": 0.12, "everyday": 0.12, "magpie": 0.06}),
}
# Magpie categories kept for short everyday replies. Coding, math, data analysis, editing, reasoning,
# planning and role-play together carry most of the first fine-tune's assistant tokens (results/drift.json).
KEEP = ("information-seeking", "advice-seeking", "brainstorming", "creative-writing")

# Word lists for a crude, reproducible topic readout. They are not a classifier.
LEXICON = {
    "business_or_planning": r"\b(business(es)?|market(ing)?|customers?|clients?|brand(ing)?|budget|strateg(y|ies)|compan(y|ies)"
    r"|projects?|audience|niche|revenue|sales|employees?|career|stakeholders?|startup|entrepreneur\w*|productivity"
    r"|goals?|plan(s|ning)?|steps?)\b",
    "code": r"```|\bpython\b|\bfunction\b|\bdef \w+\(|\bclass \w+",
    "markdown_list": r"\*\*|(^|\n)\s*(\d+\.|-) ",
}
STOP = set("""about after again also another around because been before being could does doing each from have having
here into just like make more most much need only other over really should some something such than that their them
then there these they thing things this those through very want what when where which while will with would your
you're today""".split())


def norm(text):
    return " ".join(text.casefold().split())


def topics(text):
    return {k: bool(re.search(p, text, re.I)) for k, p in LEXICON.items()}


def content(text):
    return {w[:5] for w in re.findall(r"[a-z']+", text.casefold()) if len(w) >= 4 and w not in STOP}


def replies_report(path, prompts, tok, limit=None):
    rows = json.loads(Path(path).read_text(encoding="utf8"))["replies"][:limit]
    stats = Counter()
    lengths = []
    for row, line in zip(rows, prompts):
        text = row["text"]
        n = len(tok.encode(text).ids)
        lengths.append(n)
        stats["at_least_60_tokens"] += n >= 60
        stats["shares_a_content_word_with_last_user_turn"] += bool(content(text) & content(line.split("\t")[-1]))
        for k, hit in topics(text).items():
            stats[k] += hit
    return dict(file=str(path), replies=len(rows), median_tokens=statistics.median(lengths),
                counts=dict(stats), rates={k: v / len(rows) for k, v in stats.items()})


def local(paths):
    from tokenizers import Tokenizer

    tok = Tokenizer.from_file("tokenizer-v2.json")
    prompts = Path("eval/conversations.tsv").read_text(encoding="utf8").splitlines()
    out = {"lexicon": LEXICON, "note": "Heuristic word lists; a hit is a word match, not a judgment of the reply.",
           "sets": [replies_report(p, prompts, tok) for p in paths]}
    Path("results/drift-replies.json").write_bytes((json.dumps(out, indent=2) + "\n").encode())
    print(json.dumps(out, indent=2))


# ---------------------------------------------------------------- Modal side


def get(url, raw):
    raw.mkdir(parents=True, exist_ok=True)
    path = raw / (hashlib.sha256(url.encode()).hexdigest()[:12] + "-" + url.rsplit("/", 1)[1])
    if not path.exists():
        tmp = path.with_suffix(".part")
        with urllib.request.urlopen(url, timeout=120) as r, tmp.open("wb") as f:
            while chunk := r.read(2**20):
                f.write(chunk)
        tmp.replace(path)
    return path


def examples(path, first_exchange=False):
    """Yield (turns, split, extra columns) with the same filters as corpus_v2.batches, per row group."""
    import pyarrow.parquet as pq

    with pq.ParquetFile(path) as f:
        extra = [c for c in ("category", "difficulty", "quality") if c in f.schema_arrow.names]
        for group in range(f.num_row_groups):
            rows = []
            table = f.read_row_group(group, columns=["messages", *extra]).to_pylist()
            for record in table:
                value = record["messages"]
                messages = value[1:] if value and value[0]["role"] == "system" else value
                if first_exchange:
                    messages = messages[:2]
                if len(messages) < 2 or len(messages) % 2 or any(
                        m["role"] != ("assistant" if i % 2 else "user") for i, m in enumerate(messages)):
                    continue
                turns = [m["content"].strip() for m in messages]
                if not all(turns):
                    continue
                valid = int.from_bytes(hashlib.blake2s(turns[0].casefold().encode(), digest_size=4).digest(),
                                       "big") % 100 == 0
                rows.append((turns, "valid" if valid else "train", {c: record[c] for c in extra}))
            yield group, rows


def frozen_filter(tsv):
    words = {norm(t) for line in Path(tsv).read_text().splitlines() for t in line.split("\t")} | set(SPECIAL)
    return lambda turns: any(w in norm(t) for t in turns for w in words)


def encode(tok, turns):
    ids, mask, lengths = [], [], []
    for i, enc in enumerate(tok.encode_batch_fast(turns, add_special_tokens=False)):
        seq = enc.ids
        lengths.append(len(seq))
        ids += [ASSISTANT if i % 2 else USER] + seq + [END]
        mask += [0] + [i % 2] * (len(seq) + 1)
    return ids, mask, lengths


def profile(tok, skip, path, target, first_exchange=False):
    """Re-derive one packed source exactly as the corpus worker did and describe it."""
    out = dict(examples=0, tokens=0, assistant_tokens=0, excluded=0)
    turn_counts, reply_tokens, user_tokens = [], [], []
    cats, cat_tokens = Counter(), Counter()
    lex = Counter()
    stream = []
    for _, rows in examples(path, first_exchange):
        for turns, part, extra in rows:
            if skip(turns):
                out["excluded"] += 1
                continue
            if part != "train":
                continue
            ids, mask, lengths = encode(tok, turns)
            stream.append(np.asarray(ids, dtype="<u2"))
            out["examples"] += 1
            out["tokens"] += len(ids)
            out["assistant_tokens"] += sum(mask)
            turn_counts.append(len(turns) // 2)
            for i, (t, n) in enumerate(zip(turns, lengths)):
                if i % 2:
                    reply_tokens.append(n)
                    for k, hit in topics(t).items():
                        lex[k] += hit
                else:
                    user_tokens.append(n)
            c = extra.get("category", "none")
            cats[c] += 1
            cat_tokens[c] += sum(mask)
        if target and out["tokens"] >= target:
            break
    q = lambda xs, p: float(np.percentile(xs, p))
    out.update(
        exchanges_median=statistics.median(turn_counts),
        reply_tokens=dict(median=statistics.median(reply_tokens), p90=q(reply_tokens, 90), mean=statistics.mean(reply_tokens)),
        user_tokens=dict(median=statistics.median(user_tokens), p90=q(user_tokens, 90)),
        replies=len(reply_tokens),
        reply_lexicon_rates={k: v / len(reply_tokens) for k, v in lex.items()},
        category_share_of_assistant_tokens={k: v / out["assistant_tokens"] for k, v in cat_tokens.most_common()},
        category_examples=dict(cats.most_common()),
    )
    return out, stream


def audit_sft1(data, everyday_tokens, offset, steps, batch):
    """Replay the exact SFT-1 windows and count where their supervised targets came from."""
    from sampling import window, KINDS

    tokens = {k: np.memmap(data / f"train-{k}.tokens", mode="r", dtype="<u2") for k in KINDS}
    masks = {k: np.memmap(data / f"train-{k}.mask", mode="r", dtype="u1") for k in KINDS}
    caps = {k: (len(tokens[k]) - 1) // LENGTH for k in KINDS}
    c = Counter()
    for index in range(steps * batch):
        k, slot = window(index, caps, True, offset, True)
        i = slot * LENGTH
        seq = np.asarray(tokens[k][i:i + LENGTH + 1])
        sup = np.asarray(masks[k][i + 1:i + LENGTH + 1]) == 1
        users = np.flatnonzero(seq[:LENGTH] == USER)
        first_user = users[0] if len(users) else LENGTH
        n = int(sup.sum())
        c[k + "_windows"] += 1
        c[k + "_targets"] += n
        c[k + "_targets_without_user_turn_in_view"] += int(sup[:first_user].sum())
        c[k + "_windows_starting_inside_reply"] += int(masks[k][i] == 1)
        if k == "conversation":
            c["everyday_targets"] += int(sup[:max(0, everyday_tokens - i - 1)].sum())
    total = c["conversation_targets"] + c["questions_targets"]
    return dict(counts=dict(c), supervised_targets=total,
                share_everyday=c["everyday_targets"] / total,
                share_magpie_conversation=(c["conversation_targets"] - c["everyday_targets"]) / total,
                share_magpie_first_exchange=c["questions_targets"] / total,
                share_without_user_turn_in_view=(c["conversation_targets_without_user_turn_in_view"]
                                                 + c["questions_targets_without_user_turn_in_view"]) / total)


def sentences(text, limit, tok):
    """Keep whole sentences from the first paragraph while they fit within the token limit."""
    para = text.split("\n")[0].strip()
    kept = ""
    for s in re.split(r"(?<=[.!?])\s+", para):
        trial = (kept + " " + s).strip()
        if len(tok.encode(trial, add_special_tokens=False).ids) > limit:
            break
        kept = trial
    return kept if kept and kept[-1] in ".!?" else ""


def rows_from(turns_ids, only_last=False):
    """One row per assistant turn: whole earlier turns that fit, the reply supervised, END padding."""
    out = []
    for k in range(1, len(turns_ids), 2):
        if only_last and k != len(turns_ids) - 1:
            continue
        reply = turns_ids[k]
        ctx = []
        for t in reversed(turns_ids[:k]):
            if len(ctx) + len(t) + len(reply) > LENGTH + 1:
                break
            ctx = t + ctx
        if not ctx:
            continue
        seq = ctx + reply
        mask = [0] * (len(ctx) + 1) + [1] * (len(reply) - 1)
        pad = LENGTH + 1 - len(seq)
        out.append((seq + [END] * pad, mask + [0] * pad))
    return out


def turn_ids(tok, turns):
    return [[ASSISTANT if i % 2 else USER] + tok.encode(t, add_special_tokens=False).ids + [END]
            for i, t in enumerate(turns)]


def build(tok, skip, raw, dest):
    """Everyday Conversations: every reply. Unused Magpie shard 2: short first exchanges, cut to whole sentences."""
    dest.mkdir(parents=True, exist_ok=True)
    rows = defaultdict(list)
    cats = defaultdict(list)
    skipped = Counter()
    for _, group in examples(get(EVERYDAY, raw)):
        for turns, part, _ in group:
            # Most openings are a bare greeting, so the opening-turn hash puts none in validation.
            # Hold out about 5% of whole conversations instead.
            whole = hashlib.blake2s("\t".join(turns).casefold().encode(), digest_size=4).digest()
            part = "valid" if int.from_bytes(whole, "big") % 20 == 0 else "train"
            if skip(turns):
                skipped["everyday_frozen"] += 1
                continue
            made = rows_from(turn_ids(tok, turns))
            skipped["everyday_replies_too_long"] += len(turns) // 2 - len(made)
            rows["everyday", part] += made
    names = []
    for _, group in examples(get(MAGPIE[2], raw), first_exchange=True):
        for turns, part, extra in group:
            if skip(turns):
                skipped["magpie_frozen"] += 1
                continue
            if extra.get("category") not in KEEP:
                skipped["magpie_other_category"] += 1
                continue
            if len(tok.encode(turns[0], add_special_tokens=False).ids) > SHORT:
                skipped["magpie_long_user_turn"] += 1
                continue
            cut = sentences(turns[1], SHORT, tok)
            if not cut:
                skipped["magpie_no_short_sentence"] += 1
                continue
            made = rows_from(turn_ids(tok, [turns[0], cut]))
            rows["magpie", part] += made
            c = extra.get("category", "none")
            if c not in names:
                names.append(c)
            cats["magpie", part] += [names.index(c)] * len(made)
    manifest = dict(length=LENGTH, short=SHORT, skipped=dict(skipped), categories=names, files={}, rows={})
    for (source, part), items in sorted(rows.items()):
        base = dest / f"{part}-{source}"
        arrays = {"tokens": np.array([r[0] for r in items], dtype="<u2"),
                  "mask": np.array([r[1] for r in items], dtype="u1")}
        if source == "magpie":
            arrays["category"] = np.array(cats[source, part], dtype="u1")
        for name, a in arrays.items():
            path = base.with_suffix(f".{name}.npy")
            np.save(path, a)
            manifest["files"][path.name] = hashlib.sha256(path.read_bytes()).hexdigest()
        t, m = arrays["tokens"], arrays["mask"]
        manifest["rows"][f"{part}-{source}"] = dict(
            rows=len(t), supervised_tokens=int(m.sum()), median_reply_tokens=float(np.median(m.sum(1))),
            by_category=dict(Counter(names[i] for i in arrays["category"]).most_common()) if source == "magpie" else None)
    (dest / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
    return manifest


def cloud(volume=Path("/vol"), code=Path("/root/code")):
    from tokenizers import Tokenizer

    tok = Tokenizer.from_file(str(volume / "tokenizer.json"))
    skip = frozen_filter(code / "eval/conversations.tsv")
    raw = Path("/tmp/raw")
    cache = code / "drift.json"  # the committed audit; the source measurements do not change
    if cache.exists():  # rebuild only the rows
        report = json.loads(cache.read_text())
        report["sft2_rows"] = build(tok, skip, raw, volume / "sft2/data")
        return report
    packed = json.loads((volume / "data.json").read_text())["splits"]
    everyday, s_every = profile(tok, skip, get(EVERYDAY, raw), 0)
    magpie0, s_mag = profile(tok, skip, get(MAGPIE[0], raw), 60_000_000 - everyday["tokens"])
    magpie1, _ = profile(tok, skip, get(MAGPIE[1], raw), 24_000_000, first_exchange=True)
    stream = np.concatenate(s_every + s_mag)
    del s_every, s_mag
    packed_conv = np.memmap(volume / "work/data/train-conversation.tokens", mode="r", dtype="<u2")
    sft =json.loads((code / "sft.json").read_text())["training"]["settings"]
    report = dict(
        reconstruction=dict(
            conversation_tokens=int(len(stream)), packed_conversation_tokens=packed["train-conversation"]["tokens"],
            identical_to_packed_stream=bool(len(stream) == len(packed_conv) and np.array_equal(stream, packed_conv)),
            questions_tokens=magpie1["tokens"], packed_questions_tokens=packed["train-questions"]["tokens"]),
        sources={"everyday_conversations": everyday, "magpie_shard0_conversation": magpie0,
                 "magpie_shard1_first_exchange": magpie1},
        sft1_windows=audit_sft1(volume / "work/data", everyday["tokens"], sft["offset"], sft["steps"], sft["batch"]),
    )
    report["sft2_rows"] = build(tok, skip, raw, volume / "sft2/data")
    return report


if __name__ == "__main__":
    if sys.argv[1:2] == ["replies"]:
        local(sys.argv[2:] or ["results/eval/replies-project.json"])
