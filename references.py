"""Pinned evaluation-only models. Fetch once into the owner's shared cache."""

import os
from pathlib import Path

os.environ.setdefault("HF_HOME", "E:/Flagships/_cache/hf")
os.environ.setdefault("HF_HUB_DISABLE_TELEMETRY", "1")
from huggingface_hub import snapshot_download

MODELS = {
    "dialogpt": ("microsoft/DialoGPT-small", "49c537161a457d5256512f9d2d38a87d81ae0f0e"),
    "smol-instruct": ("HuggingFaceTB/SmolLM2-135M-Instruct", "12fd25f77366fa6b3b4b768ec3050bf629380bac"),
    "qwen": ("Qwen/Qwen3.5-0.8B", "2fc06364715b967f1860aea9cf38778875588b17"),
    "smol-base": ("HuggingFaceTB/SmolLM2-135M", "93efa2f097d58c2a74874c7e644dbc9b0cee75a2"),
    "gpt2": ("openai-community/gpt2", "607a30d783dfa663caf39e06633721c8d4cfcd7e"),
}


def fetch(key):
    name, revision = MODELS[key]
    path = snapshot_download(
        name,
        revision=revision,
        max_workers=2,
        allow_patterns=[
            "config.json",
            "generation_config.json",
            "model*.safetensors",
            "model.safetensors.index.json",
            "tokenizer*.json",
            "special_tokens_map.json",
            "added_tokens.json",
            "chat_template.jinja",
            "merges.txt",
            "vocab.json",
        ],
    )
    return Path(path)


if __name__ == "__main__":
    for key in MODELS:
        print(key, fetch(key), flush=True)
