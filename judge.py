"""Serve blind pairs on loopback. Keep source labels and votes off the static page."""

import argparse
import hashlib
import hmac
import json
import random
import secrets
import sqlite3
from collections import defaultdict
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import urlsplit, parse_qs

from check import chat_models, default

RESULTS = Path("results/eval")
PROMPTS = Path("eval/conversations.tsv")
DB = Path("work/judging.sqlite")
# The blind set pits the chat default (sft4 under D3) against the three references and against
# the D1/D2 kept model (sft3). Human votes on the sft3 pairs override the model-judged D3 choice.
REFS = ("dialogpt", "smol-instruct", "qwen") + tuple(m["tag"] for m in chat_models()[1:])


def connect():
    DB.parent.mkdir(exist_ok=True)
    db = sqlite3.connect(DB)
    db.execute("create table if not exists secret (id integer primary key, value blob)")
    db.execute("insert or ignore into secret values (1, ?)", (secrets.token_bytes(32),))
    db.execute(
        "create table if not exists votes (rater text, prompt integer, ref text, score real, primary key(rater,prompt,ref))"
    )
    # Which project reply set each vote judged; older rows (none were recorded) predate the column.
    if "project" not in [row[1] for row in db.execute("pragma table_info(votes)")]:
        db.execute("alter table votes add column project text")
    db.commit()
    return db


def comparisons(db, rater):
    (secret,) = db.execute("select value from secret where id=1").fetchone()
    prompts = PROMPTS.read_text(encoding="utf8").splitlines()
    done = set(db.execute("select prompt, ref from votes where rater=?", (rater,)))
    pairs = []
    for i in range(1, len(prompts) + 1):
        for ref in REFS:
            if (i, ref) in done:
                continue
            digest = hmac.digest(secret, json.dumps([rater, i, ref]).encode(), "sha256")
            pairs.append((digest, i, ref))
    if not pairs:
        return None, {"done": len(done), "total": len(prompts) * len(REFS)}
    digest, i, ref = min(pairs)
    texts = []
    for key in (default()["tag"], ref):
        rows = json.loads((RESULTS / f"replies-{key}.json").read_text(encoding="utf8"))
        if (
            len(rows["replies"]) != len(prompts)
            or rows["prompts_sha256"] != hashlib.sha256(PROMPTS.read_bytes()).hexdigest()
        ):
            raise ValueError("Reply set does not match the freeze")
        texts.append(rows["replies"][i - 1]["text"])
    # Use a byte separate from the leading sort bytes to choose the side.
    right = digest[-1] % 2
    if right:
        texts.reverse()
    return (i, ref, right), dict(
        pair=digest.hex(),
        history=prompts[i - 1].split("\t"),
        replies=texts,
        done=len(done),
        total=len(prompts) * len(REFS),
    )


def summarize():
    db = connect()
    out = {}
    for ref in REFS:
        groups = defaultdict(list)
        raters = set()
        for i, rater, s in db.execute(
            "select prompt,rater,score from votes where ref=? order by prompt,rater", (ref,)
        ):
            groups[i].append(s)
            raters.add(rater)
        scores = list(groups.values())
        row = dict(project=default()["tag"], prompts=len(groups), raters=len(raters),
                   votes=sum(map(len, scores)), win_rate=None, ci95=None)
        if scores:
            means = [sum(v) / len(v) for v in scores]
            rng = random.Random(1729)
            boot = sorted(sum(rng.choices(means, k=len(means))) / len(means) for _ in range(5000))
            row.update(win_rate=sum(means) / len(means), ci95=[boot[124], boot[4874]])
        out[ref] = row
    return out


class Handler(BaseHTTPRequestHandler):
    def respond(self, status, obj):
        raw = json.dumps(obj, ensure_ascii=False).encode()
        self.send_response(status)
        self.send_header("Content-Type", "application/json; charset=utf-8")
        self.send_header("Cache-Control", "no-store")
        self.end_headers()
        self.wfile.write(raw)

    def do_GET(self):
        if self.path == "/":
            self.send_response(200)
            self.send_header("Content-Type", "text/html; charset=utf-8")
            self.end_headers()
            self.wfile.write(Path("web/judge.html").read_bytes())
            return
        if urlsplit(self.path).path != "/pair":
            return self.respond(404, {})
        self.handle_pair(parse_qs(urlsplit(self.path).query).get("rater", [""])[0])

    def do_POST(self):
        if self.path != "/vote" or self.headers.get_content_type() != "application/json":
            return self.respond(400, {"error": "Invalid vote request"})
        try:
            n = int(self.headers.get("Content-Length", "0"))
            if not 0 < n <= 2048:
                raise ValueError()
            body = json.loads(self.rfile.read(n))
            if not isinstance(body, dict) or body.get("choice") not in ("left", "tie", "right"):
                raise ValueError()
            self.handle_pair(body.get("rater"), body)
        except (TypeError, ValueError):
            self.respond(400, {"error": "Invalid choice"})

    def handle_pair(self, rater, vote=None):
        if not isinstance(rater, str) or not 1 <= len(rater.strip()) <= 80:
            return self.respond(400, {"error": "Enter a rater name of 1 to 80 characters."})
        with connect() as db:
            if vote:
                db.execute("begin immediate")
            try:
                key, row = comparisons(db, rater)
                if vote:
                    if key is None or vote.get("pair") != row.get("pair"):
                        return self.respond(409, {"error": "This pair has changed. Reload to continue."})
                    i, ref, right = key
                    choice = vote["choice"]
                    score = 0.5 if choice == "tie" else float((choice == "right") == bool(right))
                    db.execute("insert into votes (rater, prompt, ref, score, project) values (?,?,?,?,?)",
                               (rater, i, ref, score, default()["tag"]))
                    db.commit()
                    _, row = comparisons(db, rater)
            except (FileNotFoundError, ValueError):
                return self.respond(503, {"error": "The reply sets are being prepared."})
        self.respond(200, row)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--report", action="store_true")
    args = p.parse_args()
    if args.report:
        result = summarize()
        RESULTS.mkdir(parents=True, exist_ok=True)
        (RESULTS / "human.json").write_bytes((json.dumps(result, indent=2) + "\n").encode())
        print(json.dumps(result, indent=2))
    else:
        print("Open http://127.0.0.1:8072", flush=True)
        ThreadingHTTPServer(("127.0.0.1", 8072), Handler).serve_forever()
