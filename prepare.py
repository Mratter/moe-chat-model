"""Build packed, tagged splits from three small public downloads."""
import hashlib
import json
import os
import re
import urllib.request
import zipfile
from collections import Counter
from pathlib import Path

os.environ.setdefault("RAYON_NUM_THREADS", "3")
from tokenizers import Tokenizer, decoders, models, pre_tokenizers, trainers
import numpy as np

WORK = Path("work")
DATA = WORK / "data"
SOURCES = {
    "dialog.zip": "https://huggingface.co/datasets/roskoN/dailydialog/resolve/5214b2a66405abf87fd229e5c1007985501ffe3e/train.zip",
    "squad.json": "https://rajpurkar.github.io/SQuAD-explorer/dataset/train-v1.1.json",
    "gutenberg.zip": "https://raw.githubusercontent.com/nltk/nltk_data/550b6625bcef1f2abff2ff770a5a0d272c9c6b2a/packages/corpora/gutenberg.zip",
}
SPECIAL = ["<|end|>", "<|user|>", "<|assistant|>"]
END, USER, ASSISTANT = range(3)
KINDS = ("conversation", "general", "questions", "stories")


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def download():
    raw = WORK / "raw"
    raw.mkdir(parents=True, exist_ok=True)
    manifest = Path("results/data.json")
    expected = json.loads(manifest.read_text())["sources"] if manifest.exists() else {}
    result = {}
    for name, url in SOURCES.items():
        path = raw / name
        if not path.exists():
            tmp = path.with_suffix(".download")
            with urllib.request.urlopen(url, timeout=120) as response, tmp.open("wb") as out:
                while chunk := response.read(1024 * 1024):
                    out.write(chunk)
            if name in expected and sha(tmp) != expected[name]["sha256"]:
                raise ValueError(f"Source changed: {name}")
            tmp.replace(path)
        result[name] = {"bytes": path.stat().st_size, "sha256": sha(path)}
        if name in expected and result[name] != expected[name]:
            raise ValueError(f"Source checksum mismatch: {name}")
    return result


def split(group):
    return "valid" if int.from_bytes(hashlib.sha256(group.encode()).digest()[:4], "big") % 50 == 0 else "train"


def examples():
    raw = WORK / "raw"
    with zipfile.ZipFile(raw / "dialog.zip") as z:
        lines = z.read("train/dialogues_train.txt").decode("utf-8-sig").splitlines()
    seen = set()
    for line in lines:
        turns = [re.sub(r"\s+([,.!?;:])", r"\1", t.strip()) for t in line.split("__eou__") if t.strip()]
        key = "\n".join(turns).casefold()
        if key not in seen and len(turns) >= 2:
            seen.add(key)
            yield split(key), "conversation", turns
    articles = json.loads((raw / "squad.json").read_bytes())["data"]
    for article in articles:
        part = split(article["title"])
        for paragraph in article["paragraphs"]:
            yield part, "general", [paragraph["context"]]
            # One grounded question per passage bounds repetition of its context.
            qa = paragraph["qas"][0]
            yield part, "questions", [paragraph["context"] + "\n" + qa["question"], qa["answers"][0]["text"]]
    with zipfile.ZipFile(raw / "gutenberg.zip") as z:
        for title in ("austen-emma", "bryant-stories", "burgess-busterbrown", "carroll-alice", "austen-persuasion"):
            part = "valid" if title == "austen-persuasion" else "train"
            book = z.read(f"gutenberg/{title}.txt").decode("latin-1")
            for paragraph in re.split(r"\n\s*\n", book):
                text = " ".join(paragraph.split())
                if len(text) >= 40:
                    yield part, "stories", [text]


def prepare(frozen_hashes=None):
    sources = download()
    if frozen_hashes is None:
        frozen_hashes = {hashlib.sha256(s.strip().casefold().encode()).hexdigest()
                         for line in Path("eval/conversations.tsv").read_text().splitlines()
                         for s in line.split("\t")}
    rows = [(part, kind, turns) for part, kind, turns in examples()
            if not any(hashlib.sha256(t.casefold().encode()).hexdigest() in frozen_hashes for t in turns)]
    assert not any(marker in t for _, _, turns in rows for t in turns for marker in SPECIAL)
    DATA.mkdir(parents=True, exist_ok=True)
    model_path = Path("tokenizer.json")
    if model_path.exists():
        tok = Tokenizer.from_file(str(model_path))
    else:
        tok = Tokenizer(models.BPE())
        tok.pre_tokenizer = pre_tokenizers.ByteLevel(add_prefix_space=False)
        tok.decoder = decoders.ByteLevel()
        trainer = trainers.BpeTrainer(vocab_size=8192, min_frequency=2, special_tokens=SPECIAL,
                                      initial_alphabet=pre_tokenizers.ByteLevel.alphabet(), show_progress=False)
        tok.train_from_iterator((t for part, _, turns in rows if part == "train" for t in turns), trainer)
        tok.save(str(model_path))
    assert [tok.token_to_id(s) for s in SPECIAL] == [END, USER, ASSISTANT]
    sample = "Hi! café ☕\n世界"
    assert tok.decode(tok.encode(sample).ids) == sample
    counts = {}
    for part in ("train", "valid"):
        for kind in KINDS:
            prefix = DATA / f"{part}-{kind}"
            counts_here = Counter()
            with prefix.with_suffix(".tokens").open("wb") as ids, prefix.with_suffix(".mask").open("wb") as masks:
                for row_part, row_kind, turns in rows:
                    if (row_part, row_kind) != (part, kind):
                        continue
                    seq, mask = [], []
                    for i, turn in enumerate(turns):
                        if kind in ("conversation", "questions"):
                            seq.append(ASSISTANT if i % 2 else USER)
                            mask.append(0)
                        tokens = tok.encode(turn).ids + [END]
                        seq.extend(tokens)
                        mask.extend([i % 2] * len(tokens))
                    ids.write(np.asarray(seq, dtype="<u2").tobytes())
                    masks.write(bytes(mask))
                    counts_here.update(examples=1, tokens=len(seq), assistant_tokens=sum(mask))
            assert counts_here["tokens"] > 256
            counts[prefix.name] = dict(counts_here)
    report = {"sources": sources, "vocab_size": tok.get_vocab_size(), "tokenizer_sha256": sha(model_path),
              "splits": counts, "packed_sha256": {p.name: sha(p) for p in sorted(DATA.iterdir())}}
    output = json.dumps(report, indent=2) + "\n"
    manifest = Path("results/data.json")
    if manifest.exists() and report != json.loads(manifest.read_text()):
        raise ValueError("Rebuilt corpus differs from the frozen manifest")
    manifest.write_bytes(output.encode())
    print(output, end="")


if __name__ == "__main__":
    prepare()
