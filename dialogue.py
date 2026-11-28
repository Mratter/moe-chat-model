"""Deviation D2: add published everyday dialogue as turn-aligned fine-tuning rows, built on Modal.

Run by `rent.py dialogue CPU`. Sources are fetched inside Modal; only the manifest returns to the PC.
SODA (CC BY 4.0) and DailyDialog (CC BY-NC-SA 4.0, used here privately and noncommercially).
"""

import hashlib
import json
import re
import shutil
import zipfile
from collections import Counter
from pathlib import Path

import numpy as np

from drift import END, LENGTH, SPECIAL, USER, ASSISTANT, get, norm, rows_from

SODA = "https://huggingface.co/datasets/allenai/soda/resolve/fdc848ab0183208ea7808206c91c724414d0a071/train.parquet"
DAILY = "https://huggingface.co/datasets/roskoN/dailydialog/resolve/5214b2a66405abf87fd229e5c1007985501ffe3e/train.zip"
SODA_DIALOGUES = 250_000  # first training dialogues kept, in file order
REPLY = 64  # longest supervised reply in tokens, end marker excluded
HOLD = {"soda": 50, "dailydialog": 20}  # one in N whole dialogues held out


def frozen_matcher(tsv):
    """Same rule as corpus_v2.excluded: any normalized frozen utterance or role marker inside any turn."""
    import ahocorasick

    automaton = ahocorasick.Automaton()
    for line in Path(tsv).read_text().splitlines():
        for t in line.split("\t"):
            automaton.add_word(norm(t), True)
    for t in SPECIAL:
        automaton.add_word(t, True)
    automaton.make_automaton()
    # A separator that no utterance contains keeps matches inside single turns.
    return lambda turns: next(automaton.iter("\x00".join(norm(t) for t in turns)), None) is not None


def held_out(turns, n):
    digest = hashlib.blake2s("\t".join(turns).casefold().encode(), digest_size=4).digest()
    return "valid" if int.from_bytes(digest, "big") % n == 0 else "train"


def soda(path, skipped):
    import pyarrow.parquet as pq

    with pq.ParquetFile(path) as f:
        for group in range(f.num_row_groups):
            for record in f.read_row_group(group, columns=["dialogue", "speakers"]).to_pylist():
                turns = [t.strip() for t in record["dialogue"]]
                who = record["speakers"]
                # Two alternating speakers map to user and assistant; the first speaker is the user.
                if (len(turns) < 2 or len(who) != len(turns) or len(set(who)) != 2 or not all(turns)
                        or any(a == b for a, b in zip(who, who[1:]))):
                    skipped["soda_not_two_alternating_speakers"] += 1
                    continue
                yield turns


def daily(path, skipped):
    with zipfile.ZipFile(path) as z:
        lines = z.read("train/dialogues_train.txt").decode("utf-8-sig").splitlines()
    seen = set()
    for line in lines:  # the v1 parser in prepare.py
        turns = [re.sub(r"\s+([,.!?;:])", r"\1", t.strip()) for t in line.split("__eou__") if t.strip()]
        key = "\n".join(turns).casefold()
        if key in seen or len(turns) < 2:
            skipped["dailydialog_duplicate_or_short"] += 1
            continue
        seen.add(key)
        yield turns


def rows(tok, dialogues, source, skip, skipped, limit=None):
    out = {"train": [], "valid": []}
    kept = Counter()
    batch = []

    def flush():
        flat = tok.encode_batch_fast([t for _, turns in batch for t in turns], add_special_tokens=False)
        i = 0
        for part, turns in batch:
            ids = []
            for j in range(len(turns)):
                ids.append([ASSISTANT if j % 2 else USER] + flat[i].ids + [END])
                i += 1
            made = [r for r in rows_from(ids) if sum(r[1]) <= REPLY + 1]
            skipped[source + "_replies_dropped_long"] += len(turns) // 2 - len(made)
            out[part] += made
        batch.clear()

    for turns in dialogues:
        if skip(turns):
            skipped[source + "_frozen"] += 1
            continue
        part = held_out(turns, HOLD[source])
        kept[part] += 1
        batch.append((part, turns))
        if len(batch) == 2048:
            flush()
        if limit and kept["train"] >= limit:
            break
    if batch:
        flush()
    return out, dict(kept)


def save(dest, name, items, manifest):
    arrays = {"tokens": np.array([r[0] for r in items], dtype="<u2"), "mask": np.array([r[1] for r in items], dtype="u1")}
    for kind, a in arrays.items():
        path = dest / f"{name}.{kind}.npy"
        np.save(path, a)
        manifest["files"][path.name] = hashlib.sha256(path.read_bytes()).hexdigest()
    m = arrays["mask"]
    manifest["rows"][name] = dict(rows=len(m), supervised_tokens=int(m.sum()),
                                  median_reply_tokens=float(np.median(m.sum(1))))


def cloud(volume=Path("/vol"), code=Path("/root/code")):
    from tokenizers import Tokenizer

    tok = Tokenizer.from_file(str(volume / "tokenizer.json"))
    skip = frozen_matcher(code / "eval/conversations.tsv")
    raw = Path("/tmp/raw")
    dest = volume / "sft4/data"
    dest.mkdir(parents=True, exist_ok=True)
    skipped = Counter()
    manifest = dict(length=LENGTH, reply_limit=REPLY, held_out_one_in=HOLD, sources={}, files={}, rows={},
                    dialogues={})
    for source, url, reader, limit in (("soda", SODA, soda, SODA_DIALOGUES), ("dailydialog", DAILY, daily, None)):
        path = get(url, raw)
        manifest["sources"][url] = path.stat().st_size
        made, kept = rows(tok, reader(path, skipped), source, skip, skipped, limit)
        manifest["dialogues"][source] = kept
        for part, items in made.items():
            save(dest, f"{part}-{source}", items, manifest)
    # Keep the D1 rows (Everyday Conversations and short Magpie replies) unchanged.
    d1 = json.loads((volume / "sft2/data/manifest.json").read_text())
    for name, digest in d1["files"].items():
        if name.endswith((".tokens.npy", ".mask.npy")):
            shutil.copyfile(volume / "sft2/data" / name, dest / name)
            manifest["files"][name] = digest
    manifest["rows"].update({k: v for k, v in d1["rows"].items()})
    manifest["skipped"] = dict(skipped)
    (dest / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
    return manifest
