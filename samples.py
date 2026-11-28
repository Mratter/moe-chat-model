"""Write the preregistered examples verbatim and verify their prompt order and seeds."""

import hashlib
import json
import re
from pathlib import Path

MARKER = "<!-- frozen-samples -->"


def examples():
    raw = Path("eval/conversations.tsv").read_bytes()
    prompts = raw.decode().splitlines()
    from check import default

    result = json.loads(Path(f"results/eval/replies-{default()['tag']}.json").read_text(encoding="utf8"))
    if result["prompts_sha256"] != hashlib.sha256(raw).hexdigest() or len(result["replies"]) != len(prompts):
        raise ValueError("Incomplete frozen reply set")
    out = []
    for i, record in enumerate(result["replies"][:20], 1):
        assert record["prompt"] == i and record["seed"] == 1729 + i
        turns = prompts[i - 1].split("\t")
        text = "\n".join(("Assistant" if j % 2 else "User") + "> " + t for j, t in enumerate(turns))
        text += "\nModel> " + record["text"]
        fence = "`" * max([3] + [len(t) + 1 for t in re.findall(r"`+", text)])
        out.append(f"### Prompt {i}\n\n{fence}text\n{text}\n{fence}")
    return "\n\n".join(out) + "\n"


if __name__ == "__main__":
    path = Path("README.md")
    before = path.read_text(encoding="utf8").split(MARKER)[0].rstrip()
    path.write_bytes((before + "\n\n" + MARKER + "\n\n" + examples()).encode())
