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
    os.environ.setdefault("UV_CACHE_DIR", str(Path(".cache/uv").resolve()))
    expected = json.loads(Path("results/sft.json").read_text())["weights_sha256"]
    target = Path("work/final-weights.pt")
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
                "/sft/weights.pt",
                str(tmp),
                "--force",
            ],
            check=True,
        )
        if digest(tmp) != expected:
            raise ValueError("Final weight transfer checksum mismatch")
        tmp.replace(target)
    print(target, expected)
