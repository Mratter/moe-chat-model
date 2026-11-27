# Dependencies

Use a project-local Python 3.12 environment. From PowerShell at the repository root:

```powershell
$env:UV_CACHE_DIR="$PWD/.cache/uv"
$env:HF_HOME="E:/Flagships/_cache/hf"
$env:UV_CONCURRENT_DOWNLOADS="2"
$env:RAYON_NUM_THREADS="3"
$env:OPENBLAS_NUM_THREADS="1"
uv venv --python 3.12
uv pip install --index-url https://pypi.org/simple numpy==2.2.6 tokenizers==0.22.2
uv pip install --index-url https://download.pytorch.org/whl/cpu torch==2.7.1
.venv/Scripts/python prepare.py
.venv/Scripts/python check.py
```

NumPy stores packed token IDs, masks and sampled windows. Hugging Face Tokenizers trains byte-level BPE and performs encoding and decoding. PyTorch supplies tensors, automatic differentiation, optimizer kernels and scaled dot-product attention. The decoder and training loop are project code. Python's standard library handles archives, downloads, hashes, JSON, tests and the spending ledger. Git records the freeze and measured outputs. uv installs packages and runs the Modal CLI in an isolated environment. Modal supplies rented compute and private checkpoint storage.

The local CPU environment also installs the dependencies below. The version list comes from `uv pip freeze --python .venv/Scripts/python.exe`.

| Packages | Why they are present |
| --- | --- |
| huggingface-hub, hf-xet, fsspec, filelock | Tokenizers' optional Hub client, transport, filesystem access and cache locking |
| httpx, httpcore, h11, anyio, certifi, idna | HTTP transport, async I/O, TLS trust roots and domain handling for that client |
| click, colorama, tqdm, PyYAML, packaging, typing-extensions | Command-line formatting, progress, metadata and compatibility support used by upstream packages |
| setuptools, sympy, mpmath, networkx | Packaging, symbolic shape arithmetic and graph operations used by PyTorch |
| jinja2, MarkupSafe | PyTorch code-generation templates and escaping |

The private remote data job uses official Python and PyPI packages. The GPU image is pinned by Docker digest in cloud.py. Each GPU result records the actual PyTorch version. The Modal SDK and CLI run in an isolated uv environment. Version 1.6.4 was used to launch the first jobs. The launcher sends source files to a private sandbox and obtains the data directly from its publishers. Subsequent GPU jobs run with network access disabled.

The v2 CPU worker installs PyArrow 20.0.0 to read Parquet in bounded batches and pyahocorasick 2.2.0 to match all frozen utterances in one scan. It uses the original NumPy and Tokenizers versions. `corpus_v2.py` runs in the private Modal Volume. Running `prepare.py` locally still builds the archived M2 test fixture.
