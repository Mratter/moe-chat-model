# Dependencies

Use a project-local Python 3.12 environment. From PowerShell at the repository root:

```powershell
$env:UV_CACHE_DIR="E:/Flagships/_cache/uv"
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

The private data sandbox uses the official Python image and PyPI packages. The Modal SDK and CLI run in an isolated uv environment. Version 1.6.4 launched the first jobs. The data worker downloads directly from the publishers. GPU training Functions run with network access disabled. The evaluation Function can download public reference weights into its own temporary directory.

The v2 CPU worker installs PyArrow 20.0.0 to read Parquet in bounded batches and pyahocorasick 2.2.0 to match all frozen utterances in one scan. It uses the original NumPy and Tokenizers versions. `corpus_v2.py` runs in the private Modal Volume. Running `prepare.py` locally still builds the archived M2 test fixture.

## Local evaluation and export

Use `uv pip install --python .venv/Scripts/python.exe --index-url https://pypi.org/simple transformers==5.3.0 pyarrow==20.0.0 onnx==1.18.0 onnxruntime==1.22.1 pyahocorasick==2.2.0`. Transformers loads only the evaluation references, at the revisions in references.py. Safetensors reads their weights. PyArrow reads WikiText Parquet. ONNX validates the export. ONNX Runtime executes it for numerical checks. The reference downloader uses Hugging Face Hub and the shared cache. Role formatting, project sampling, byte-normalized scoring and blind comparisons are project code. The judging server and SQLite database use the standard library.

For browser chat, set `$env:npm_config_cache="$PWD/.cache/npm"` and run `npm.cmd pack --registry https://registry.npmjs.org --silent --pack-destination work @huggingface/tokenizers@0.2.0 onnxruntime-web@1.22.0`. export.py extracts the browser tokenizer and ONNX Runtime WASM files into the local site. Serving the resulting directory needs no internet connection. Playwright CLI with Microsoft Edge checks the two interfaces.

The GPU Function image uses official PyPI torch 2.7.1 with CUDA 12.6, NumPy 2.2.6, and the Modal runtime. PyTorch installs NVIDIA CUDA runtime, CUPTI, NVRTC, cuDNN, cuBLAS, cuFFT, cuRAND, cuSOLVER, cuSPARSE, cuSPARSELt, cuFile, NCCL, NVTX, nvJitLink and Triton for GPU kernels and communication. Its other dependencies cover package metadata, file locking, symbolic shapes, templates and filesystem access.

The GPU reference run uses a separate private Volume. It downloads the pinned official reference weights into temporary worker storage and returns only test scores and replies. Pillow is an upstream image-processing dependency of the Qwen package. All Qwen inputs in this evaluation are text. The remaining local evaluation packages are listed with exact versions in results/local-packages.txt. Pydantic and its type helpers validate upstream configuration. Rich, Typer, shellingham, Pygments, Markdown-It and mdurl support upstream command-line interfaces. Regex implements tokenizer patterns. Protobuf and flatbuffers represent model/runtime data. Coloredlogs, humanfriendly and pyreadline3 support ONNX Runtime logging on Windows.

Ruff 0.14.6 formatted the new Python modules and checked imports. Prettier 3.6.2 formatted the two static pages. Neither tool is needed to train or run the model. `storage.py` reads object sizes and current storage rates using the same Modal SDK as the launcher. Its optional cache release matches only pinned, re-downloadable raw source files against the completed pack manifest.

On this machine the Python environment, npm archives, browser, WikiText file and evaluation results already exist. Reuse them. The environment and package setup commands above are for reconstruction. With the current shared uv cache, use `$env:UV_OFFLINE="true"` to prevent package downloads during Modal commands. Node runs the packaged browser tokenizer on five example strings during export and compares its IDs with native BPE.
