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
