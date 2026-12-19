#!/usr/bin/env bash
# Run P2 component transplant screen (anchors + 256-q screen) on GPU.
# Expects checkpoints/R2_lr3e-6_seed0/step80/model.safetensors and
# checkpoints/R2_lr3e-6_seed1/step80/model.safetensors to be unpacked.
set -euo pipefail
export HF_HUB_OFFLINE=1

A0=checkpoints/R2_lr3e-6_seed0/step80
A1=checkpoints/R2_lr3e-6_seed1/step80
OUT=results/transplant

echo "=== P2 Screen: A0 (R2_lr3e-6_seed0) anchors + screen (n=256, batch=64) ==="
.venv/bin/python -m scripts.transplant \
  --src "$A0" --src-name R2_seed0 -n 256 --batch 64 --modes greedy,sample --out "$OUT" --tag A0_ \
  --cond base \
  --cond full \
  --cond add:q_proj --cond add:k_proj --cond add:v_proj --cond add:o_proj \
  --cond add:gate_proj --cond add:up_proj --cond add:down_proj \
  --cond add:norms --cond add:embed \
  --cond knock:q_proj --cond knock:k_proj --cond knock:v_proj --cond knock:o_proj \
  --cond knock:gate_proj --cond knock:up_proj --cond knock:down_proj \
  --cond knock:norms --cond knock:embed \
  --cond add:all@layers=0-4 --cond add:all@layers=5-9 --cond add:all@layers=10-15 \
  --cond knock:all@layers=0-4 --cond knock:all@layers=5-9 --cond knock:all@layers=10-15 \
  --cond add:attn --cond add:mlp --cond knock:attn --cond knock:mlp \
  --cond add:v_proj,o_proj --cond add:q_proj,k_proj \
  --cond add:all@alpha=0.25 --cond add:all@alpha=0.5 --cond add:all@alpha=0.75 --cond add:all@alpha=1.25 \
  --cond add:attn@random --cond add:mlp@random --cond add:v_proj,o_proj@random --cond add:all@random

echo "=== P2 Screen: noise-floor base re-run (n=256, batch=64) ==="
.venv/bin/python -m scripts.transplant \
  --src "$A0" --src-name R2_seed0 -n 256 --batch 64 --modes greedy,sample --out "$OUT" --tag A0_rerun_ \
  --cond base

echo "=== P2 Screen: A1 (R2_lr3e-6_seed1) cross-seed transfer (n=256, batch=64) ==="
.venv/bin/python -m scripts.transplant \
  --src "$A1" --src-name R2_seed1 -n 256 --batch 64 --modes greedy,sample --out "$OUT" --tag A1_ \
  --cond full \
  --cond add:attn --cond add:mlp --cond add:v_proj,o_proj

echo "=== P2_SCREEN_DONE ==="
