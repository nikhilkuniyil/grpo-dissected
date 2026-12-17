#!/usr/bin/env bash
# Set up a fresh Linux GPU machine. NOT YET TESTED ON ONE. Run from the grpo-study directory.
# Needs: Python 3.11+, an NVIDIA driver reporting CUDA 13+ (torch 2.15.0 wheels require it), ~60 GB free disk.
set -euo pipefail
python3 -c 'import sys; assert sys.version_info >= (3, 11), f"need Python 3.11+, got {sys.version}"'
nvidia-smi --query-gpu=name,memory.total,driver_version --format=csv
CUDA=$(nvidia-smi | grep -oE 'CUDA Version: [0-9]+' | grep -oE '[0-9]+$' || echo 0)
[ "$CUDA" -eq 0 ] && echo "Could not read the CUDA version from nvidia-smi; continuing, torch is checked below."
[ "$CUDA" -eq 0 ] || [ "$CUDA" -ge 13 ] || { echo "Driver supports CUDA $CUDA; torch 2.15.0 needs 13+. Rent a host with a newer driver."; exit 1; }
df -h .
python3 -m venv .venv
.venv/bin/pip install -q torch==2.15.0 transformers==5.27.1 tokenizers==0.23.3 huggingface_hub==2.7.0 safetensors==0.8.0 numpy==2.4.6 pytest==9.2.0 pyarrow==26.0.1
.venv/bin/python -c "import torch; assert torch.cuda.is_available(), 'torch cannot see the GPU'; print(torch.__version__, torch.cuda.get_device_name(0))"
# Model: from Hugging Face; if that host is unreachable (happened once), from a mirror with SHA-256 checks.
if ! .venv/bin/python -c "from grpo import MODEL_REPO as r, MODEL_REV as v; from huggingface_hub import snapshot_download as s; s(r, revision=v)"; then
  echo "Hugging Face download failed; using the hash-checked mirror fallback."
  HF_HOME=$(.venv/bin/python -c "import grpo, os; print(os.environ['HF_HOME'])") bash scripts/fetch_model_mirror.sh
fi
export HF_HUB_OFFLINE=1      # from here on nothing needs the network
# Data: reuse the copied files if their hashes match the verified ones; otherwise rebuild from the pinned dataset.
if [ -f data/train.jsonl ] && (cd data && shasum -a 256 -c ../configs/data_sha256.txt >/dev/null 2>&1 || sha256sum -c ../configs/data_sha256.txt >/dev/null 2>&1); then
  echo "data/ files match configs/data_sha256.txt"
else
  HF_HUB_OFFLINE=0 .venv/bin/python -m scripts.prepare_data
fi
.venv/bin/python -m pytest -q -m "not model"      # includes the training smoke test on CUDA
