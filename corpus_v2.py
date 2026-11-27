"""Build the v2 corpus inside the private Volume. Source rows are never sent to the PC."""

import hashlib
import json
import os
import shutil
import urllib.request
import zipfile
from contextlib import ExitStack
from pathlib import Path

import ahocorasick
import numpy as np
import pyarrow.parquet as pq
from tokenizers import Tokenizer, models, decoders, pre_tokenizers, trainers

from prepare import SPECIAL, KINDS, END, USER, ASSISTANT, SOURCES

ROOT = Path("/vol")
FINE = "https://huggingface.co/datasets/HuggingFaceFW/fineweb-edu/resolve/87f09149ef4734204d70ed1d046ddc9ca3f2b8f9/sample/10BT/"
TALK = "https://huggingface.co/datasets/HuggingFaceTB/smoltalk/resolve/5feaf2fd3ffca7c237fc38d1861bc30365d48ffa/data/"
TARGET = dict(general=1_000_000_000, conversation=60_000_000, questions=24_000_000, stories=0)
FILES = {
    "general": [FINE + f"{i:03}_00000.parquet" for i in range(4)],
    "conversation": [TALK + "everyday-conversations/train-00000-of-00001.parquet"]
    + [TALK + f"smol-magpie-ultra/train-{i:05}-of-00006.parquet" for i in (0, 2, 4)],
    "questions": [TALK + f"smol-magpie-ultra/train-{i:05}-of-00006.parquet" for i in (1, 3, 5)],
    "stories": [SOURCES["gutenberg.zip"]],
}


def digest(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def save(path, data):
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(data, indent=2) + "\n")
    tmp.replace(path)


def get(url):
    raw = ROOT / "raw"
    raw.mkdir(exist_ok=True)
    path = raw / (hashlib.sha256(url.encode()).hexdigest()[:12] + "-" + url.rsplit("/", 1)[1])
    if not path.exists():
        print("Downloading", path.name, flush=True)
        tmp = path.with_suffix(".part")
        with urllib.request.urlopen(url, timeout=120) as r, tmp.open("wb") as f:
            shutil.copyfileobj(r, f, 2**20)
        if path.suffix == ".parquet":
            pq.ParquetFile(tmp).close()
        tmp.replace(path)
    return path


def batches(kind, url, start):
    path = get(url)
    if kind == "stories":
        import re

        with zipfile.ZipFile(path) as z:
            names = [
                "austen-emma",
                "bryant-stories",
                "burgess-busterbrown",
                "carroll-alice",
                "austen-persuasion",
            ]
            for i, name in enumerate(names):
                if i >= start:
                    paras = re.split(r"\n\s*\n", z.read(f"gutenberg/{name}.txt").decode("latin-1"))
                    yield (
                        i,
                        [
                            ([" ".join(p.split())], "valid" if i == 4 else "train")
                            for p in paras
                            if len(p.strip()) >= 40
                        ],
                    )
        return
    col = "text" if kind == "general" else "messages"
    with pq.ParquetFile(path) as f:
        for group in range(start, f.num_row_groups):
            # An upstream row group is the recoverable unit. Read at most 128 rows at once.
            def rows():
                for batch in f.iter_batches(
                    batch_size=128, row_groups=[group], columns=[col], use_threads=False
                ):
                    for value in batch.column(0).to_pylist():
                        if col == "text":
                            turns = [value]
                        else:
                            messages = value[1:] if value and value[0]["role"] == "system" else value
                            if kind == "questions":
                                messages = messages[:2]
                            if (
                                len(messages) < 2
                                or len(messages) % 2
                                or any(
                                    m["role"] != ("assistant" if i % 2 else "user")
                                    for i, m in enumerate(messages)
                                )
                            ):
                                continue
                            turns = [m["content"].strip() for m in messages]
                        if all(turns):
                            # Keep identical openings on the same side of the split.
                            valid = (
                                int.from_bytes(
                                    hashlib.blake2s(turns[0].casefold().encode(), digest_size=4).digest(),
                                    "big",
                                )
                                % 100
                                == 0
                            )
                            yield turns, "valid" if valid else "train"

            yield group, rows()


def excluded():
    matcher = ahocorasick.Automaton()
    for turn in Path("/tmp/conversations.tsv").read_text().splitlines():
        for t in turn.split("\t"):
            matcher.add_word(" ".join(t.casefold().split()), True)
    for t in SPECIAL:
        matcher.add_word(t, True)
    matcher.make_automaton()
    return lambda turns: any(
        next(matcher.iter(" ".join(t.casefold().split())), None) is not None for t in turns
    )


def tokenizer(skip):
    path = ROOT / "tokenizer.json"
    if path.exists():
        return Tokenizer.from_file(str(path))

    def sample():
        for kind in KINDS:
            url = FILES[kind][1 if kind == "conversation" else 0]
            chars = 0
            for _, rows in batches(kind, url, 0):
                for turns, part in rows:
                    if part == "train" and not skip(turns):
                        yield from turns
                        chars += sum(map(len, turns))
                    if chars >= 3_000_000:
                        break
                if chars >= 3_000_000:
                    break

    tok = Tokenizer(models.BPE())
    tok.pre_tokenizer = pre_tokenizers.ByteLevel(add_prefix_space=False)
    tok.decoder = decoders.ByteLevel()
    tok.train_from_iterator(
        sample(),
        trainers.BpeTrainer(
            vocab_size=8192,
            min_frequency=2,
            special_tokens=SPECIAL,
            initial_alphabet=pre_tokenizers.ByteLevel.alphabet(),
            show_progress=False,
        ),
    )
    assert [tok.token_to_id(s) for s in SPECIAL] == [END, USER, ASSISTANT]
    assert tok.decode(tok.encode("Hi! café ☕\n世界").ids) == "Hi! café ☕\n世界"
    tok.save(str(path.with_suffix(".tmp")))
    path.with_suffix(".tmp").replace(path)
    return tok


def pack(kind, tok, skip, data):
    state_path = ROOT / (kind + ".json")
    state = (
        json.loads(state_path.read_text())
        if state_path.exists()
        else {
            "file": 0,
            "group": 0,
            "excluded": 0,
            "sources": {},
            "splits": {p: dict(examples=0, tokens=0, assistant_tokens=0) for p in ("train", "valid")},
        }
    )
    if state.get("complete"):
        return state
    with ExitStack() as stack:
        handles = {}
        for p, counts in state["splits"].items():
            for ext, size in (("tokens", 2), ("mask", 1)):
                h = stack.enter_context((data / f"{p}-{kind}.{ext}").open("a+b"))
                offset = counts["tokens"] * size
                if h.tell() < offset:
                    raise ValueError("Checkpoint refers to missing packed bytes")
                h.truncate(offset)
                handles[p, ext] = h

        def flush(buf):
            encoded = iter(
                tok.encode_batch_fast([t for turns, _ in buf for t in turns], add_special_tokens=False)
            )
            for turns, part in buf:
                ids, mask = [], bytearray()
                for i in range(len(turns)):
                    if kind in ("conversation", "questions"):
                        ids.append(ASSISTANT if i % 2 else USER)
                        mask.append(0)
                    seq = next(encoded).ids
                    ids.extend(seq)
                    ids.append(END)
                    mask.extend(bytes([i % 2]) * (len(seq) + 1))
                handles[part, "tokens"].write(np.asarray(ids, dtype="<u2").tobytes())
                handles[part, "mask"].write(mask)
                counts = state["splits"][part]
                counts["examples"] += 1
                counts["tokens"] += len(ids)
                counts["assistant_tokens"] += sum(mask)
            buf.clear()

        for index in range(state["file"], len(FILES[kind])):
            url = FILES[kind][index]
            path = get(url)
            state["sources"][url] = path.stat().st_size
            for group, rows in batches(kind, url, state["group"]):
                buf = []
                for turns, part in rows:
                    if skip(turns):
                        state["excluded"] += 1
                    else:
                        buf.append((turns, part))
                    if len(buf) == 128:
                        flush(buf)
                if buf:
                    flush(buf)
                for h in handles.values():
                    h.flush()
                    os.fsync(h.fileno())
                state.update(file=index, group=group + 1)
                save(state_path, state)
                if TARGET[kind] and state["splits"]["train"]["tokens"] >= TARGET[kind]:
                    break
            if TARGET[kind] and state["splits"]["train"]["tokens"] >= TARGET[kind]:
                break
            state.update(file=index + 1, group=0)
            save(state_path, state)
    if state["splits"]["train"]["tokens"] < TARGET[kind] or state["splits"]["valid"]["tokens"] < 256:
        raise ValueError(f"Insufficient {kind} data: {state}")
    state["complete"] = True
    save(state_path, state)
    print(kind, state["splits"], flush=True)
    return state


def main():
    data = ROOT / "work/data"
    data.mkdir(parents=True, exist_ok=True)
    skip = excluded()
    tok = tokenizer(skip)
    states = {k: pack(k, tok, skip, data) for k in ("stories", "conversation", "questions", "general")}
    save(
        ROOT / "data.json",
        {
            "version": 2,
            "vocab_size": tok.get_vocab_size(),
            "tokenizer_sha256": digest(ROOT / "tokenizer.json"),
            "sources": {k: s["sources"] for k, s in states.items()},
            "frozen_sha256": digest(Path("/tmp/conversations.tsv")),
            "excluded": {k: s["excluded"] for k, s in states.items()},
            "splits": {p + "-" + k: c for k, s in states.items() for p, c in s["splits"].items()},
            "packed_sha256": {p.name: digest(p) for p in sorted(data.iterdir())},
        },
    )


if __name__ == "__main__":
    main()
