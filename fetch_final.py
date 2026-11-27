"""Recover the final private weights to ignored storage and verify the worker's checksum."""

import hashlib
import json
import os
import subprocess
from pathlib import Path


def digest(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


if __name__ == "__main__":
    os.environ["UV_CACHE_DIR"] = "E:/Flagships/_cache/uv"
    import sys

    # Default: the first fine-tune. "sft2": deviation D1, kept beside it until compare.py chooses.
    stage = sys.argv[1] if len(sys.argv) > 1 else "sft"
    copy = json.loads(Path(f"results/{stage}.json").read_text())["inference"]
    if copy["file"] != "inference-fp16.pt" or not 0 < copy["bytes"] <= 200_000_000:
        raise ValueError("Unsupported inference file or transfer exceeds the download limit")
    expected = copy["sha256"]
    target = Path("work/final-weights.pt" if stage == "sft" else f"work/{stage}-weights.pt")
    target.parent.mkdir(exist_ok=True)
    if not target.exists() or digest(target) != expected:
        tmp = target.with_suffix(".partial")
        subprocess.run(
            [
                "uv",
                "run",
                "--with",
                "modal",
                "python",
                "-m",
                "modal",
                "volume",
                "get",
                "chat-moe-training-v2",
                f"/{stage}/" + copy["file"],
                str(tmp),
                "--force",
            ],
            check=True,
        )
        if tmp.stat().st_size != copy["bytes"] or digest(tmp) != expected:
            raise ValueError("Final weight transfer checksum mismatch")
        tmp.replace(target)
    print(target, expected)
