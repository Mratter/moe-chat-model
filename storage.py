"""Measure retained private Volume bytes. Call via uv run --with modal python storage.py."""

import argparse
import hashlib
import json
import subprocess
import sys
from datetime import datetime, timezone
from decimal import Decimal
from pathlib import Path

import modal


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--release-downloads",
        action="store_true",
        help="Remove only reproducible raw source downloads after packing",
    )
    args = parser.parse_args()
    rates = json.loads(
        subprocess.check_output([sys.executable, "-m", "modal", "billing", "rates", "--json"], text=True)
    )
    rate = Decimal(rates["volume_storage_gib_month_cost"])
    volumes = []
    for name in ("chat-moe-training-v1", "chat-moe-training-v2", "chat-moe-evaluation"):
        v = modal.Volume.from_name(name)
        v.hydrate()
        if args.release_downloads and name == "chat-moe-training-v2":
            manifest = json.loads(b"".join(v.read_file("/data.json")))
            if manifest != json.loads(Path("results/data-v2.json").read_text()):
                raise ValueError("Remote pack differs from the finished local manifest")
            cache = {Path(e.path).name: e.size for e in v.listdir("/raw")}
            for sources in manifest["sources"].values():
                for url, size in sources.items():
                    filename = hashlib.sha256(url.encode()).hexdigest()[:12] + "-" + url.rsplit("/", 1)[1]
                    if cache.get(filename) == size:
                        v.remove_file("/raw/" + filename)
        files = v.listdir("/", recursive=True)
        size = sum(e.size for e in files if e.size is not None)
        volumes.append(dict(name=name, object_id=v.object_id, bytes=size))
    total = sum(v["bytes"] for v in volumes)
    report = dict(
        as_of=datetime.now(timezone.utc).isoformat(),
        volumes=volumes,
        bytes=total,
        usd_per_gib_month=str(rate),
        monthly_usd_at_current_sizes=str(Decimal(total) * rate / (1024**3)),
    )
    output = json.dumps(report, indent=2) + "\n"
    Path("results/storage.json").write_bytes(output.encode())
    print(output)
