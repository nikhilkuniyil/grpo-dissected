"""Evaluate the base model or a saved snapshot on validation questions, saving every answer.

  python -m scripts.eval_snapshot --name base
  python -m scripts.eval_snapshot --name step80 --weights checkpoints/R_G8_seed0/step80/model.safetensors
Writes results/evals/<name>.json (per-question rewards, texts). Never touches the test split.
Snapshots are bf16-rounded copies of the trained weights, so a snapshot can differ very slightly from the same
model evaluated mid-training in fp32; that rounding is small next to the effects measured here.
"""
import argparse
import json
import time
from pathlib import Path

import grpo  # noqa: F401  -- sets HF_HOME and disables hub kernels; must precede transformers
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

from grpo import MODEL_REPO, MODEL_REV
from grpo.evaluate import evaluate
from grpo.reward import score
from grpo.runlog import environment


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--name", required=True)
    ap.add_argument("--weights", default=None, help="safetensors snapshot; omit for the untouched base model")
    ap.add_argument("-n", type=int, default=1024, help="validation questions (the first n of data/val.jsonl)")
    ap.add_argument("--batch", type=int, default=64)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", default="results/evals")
    a = ap.parse_args()
    if not torch.cuda.is_available():
        raise SystemExit("No CUDA GPU visible; this evaluates 2 x n generations and is only practical on a GPU.")
    rows = [json.loads(l) for l in open("data/val.jsonl")][: a.n]
    tok = AutoTokenizer.from_pretrained(MODEL_REPO, revision=MODEL_REV)
    model = AutoModelForCausalLM.from_pretrained(MODEL_REPO, revision=MODEL_REV, dtype=torch.float32)
    if a.weights:
        from safetensors.torch import load_file
        model.load_state_dict(load_file(a.weights), strict=True)   # bf16 values are cast up to fp32
    model.to("cuda").eval()
    out = {"name": a.name, "weights": a.weights, "n": len(rows), "env": environment(), "modes": {}}
    for mode in ("greedy", "sample"):
        t = time.time()
        with torch.autocast("cuda", dtype=torch.bfloat16), torch.no_grad():
            ev = evaluate(model, tok, rows, mode, 512, a.batch, seed=a.seed, reward_fn=score)
        out["modes"][mode] = ev
        print(f"{a.name} {mode}: accuracy {ev['accuracy']:.3f} format {ev['format_rate']:.3f} ({time.time() - t:.0f}s)", flush=True)
    Path(a.out).mkdir(parents=True, exist_ok=True)
    Path(a.out, f"{a.name}.json").write_text(json.dumps(out))


if __name__ == "__main__":
    main()
