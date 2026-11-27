# Progress

M0 protocol and prompt set frozen before any training. The project began with only AGENTS.md. Run `python check.py` from the project root to verify the freeze and read project spend from the shared ledger. The canonical bytes are tracked with LF line endings.

Next: prepare tagged data, train the byte-level tokenizer on training text, then test the decoder and run a short local training job. No runs are awaiting human votes. Pricing envelopes in PROTOCOL.md are planning limits.

M1 prepared. DATA.md identifies the three sources. DEPENDENCIES.md gives the rebuild commands. The check verifies every packed shard against its recorded hash. The local corpus fits comfortably on disk. DailyDialog limits reuse to noncommercial work. The shared RTX 3050 was busy, so the local correctness run will use CPU. Next are routing tests, a short training run, and the timed pilot.

The private Modal Volume is chat-moe-training-v1. Its CPU preparation job rebuilt the tokenizer and every packed shard from the source downloads. Matching hashes passed. The worker received the preparation code, expected hashes and one-way prompt fingerprints. The CLI command is `uv run --with modal python -m modal run cloud.py --stage data`. Run `.venv/Scripts/python billing.py` after a job to append the provider's actual charge to the shared ledger. Repeating the billing command records only later adjustments. results/modal contains each reservation and its matching provider rows.

M2 passed on CPU. verify_model.py covers routing against a dense reference, exact parameter matching for dense controls, router finite differences, an empty expert, and future-token gradients. Changing a suffix changed prefix logits by at most 2.98e-8 because changing expert batch shapes changes floating-point rounding. The derivative with respect to future input embeddings was exactly zero. The local run trained on real packed windows and resumed to identical weights. check.py now runs this test as well as the corpus and ledger checks.

To start or resume M3, set UV_CACHE_DIR as in DEPENDENCIES.md and run `uv run --with modal python -m modal run cloud.py --stage pilot` from the project root. Each bounded launch reserves a new ledger row. Check the stage receipt and Volume before retrying. Completed trials and latest.pt survive worker shutdown. After all four cells complete, run `.venv/Scripts/python size_run.py` and record its choice in PROTOCOL.md before M5.
