# Progress

M0 protocol and prompt set frozen before any training. The project began with only AGENTS.md. Run `python check.py` from the project root to verify the freeze and read project spend from the shared ledger. The canonical bytes are tracked with LF line endings.

Next: prepare tagged data, train the byte-level tokenizer on training text, then test the decoder and run a short local training job. No runs are awaiting human votes. Pricing envelopes in PROTOCOL.md are planning limits.

M1 prepared. DATA.md identifies the three sources. DEPENDENCIES.md gives the rebuild commands. The check verifies every packed shard against its recorded hash. The local corpus fits comfortably on disk. DailyDialog limits reuse to noncommercial work. The shared RTX 3050 was busy, so the local correctness run will use CPU. Next are routing tests, a short training run, and the timed pilot.

The private Modal Volume is chat-moe-training-v1. Its CPU preparation job rebuilt the tokenizer and every packed shard from the source downloads. Matching hashes passed. The worker received the preparation code, expected hashes and one-way prompt fingerprints. The CLI command is `uv run --with modal python -m modal run cloud.py --stage data`. Run `.venv/Scripts/python billing.py` after a job to append the provider's actual charge to the shared ledger. Repeating the billing command records only later adjustments. results/modal contains each reservation and its matching provider rows.
