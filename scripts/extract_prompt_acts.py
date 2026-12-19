"""P5: Extract last-prompt-token residual-stream activations across all layers for linear probing.

Runs pure forward passes (no generation) on validation prompts and saves float16 activations
of shape [N, n_layers + 1, hidden_size] to results/interp/prompt_acts_<name>_n<n>.npz.
Probe training (ridge/logistic + shuffled-label control) runs cheaply on CPU/Mac.
"""
import argparse
import json
import time
from pathlib import Path

import grpo  # noqa: F401
import numpy as np
import torch
from safetensors import safe_open
from transformers import AutoModelForCausalLM, AutoTokenizer

from grpo import MODEL_REPO, MODEL_REV
from grpo.prompts import build_prompt


def load_model(weights: str | None, device: str):
    model = AutoModelForCausalLM.from_pretrained(MODEL_REPO, revision=MODEL_REV, dtype=torch.bfloat16)
    if weights is not None:
        sd = {}
        with safe_open(str(Path(weights) / "model.safetensors"), "pt") as h:
            for k in h.keys():
                sd[k] = h.get_tensor(k).to(torch.bfloat16)
        model.load_state_dict(sd, strict=True)
    return model.to(device).eval()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--weights", default=None)
    ap.add_argument("--name", required=True)
    ap.add_argument("-n", type=int, default=1024)
    ap.add_argument("--batch", type=int, default=32)
    ap.add_argument("--data", default="data/val.jsonl")
    ap.add_argument("--out", default="results/interp")
    a = ap.parse_args()

    dev = "cuda" if torch.cuda.is_available() else "mps" if torch.backends.mps.is_available() else "cpu"
    rows = [json.loads(line) for line in open(a.data)][: a.n]
    tok = AutoTokenizer.from_pretrained(MODEL_REPO, revision=MODEL_REV)
    tok.padding_side = "left"
    model = load_model(a.weights, dev)

    t0 = time.time()
    chunks = []
    for s in range(0, len(rows), a.batch):
        prompts = [build_prompt(x["question"]) for x in rows[s : s + a.batch]]
        enc = tok(prompts, return_tensors="pt", padding=True, add_special_tokens=False)
        input_ids = enc["input_ids"].to(dev)
        attention_mask = enc["attention_mask"].to(dev)
        with torch.no_grad():
            out = model(input_ids=input_ids, attention_mask=attention_mask, output_hidden_states=True, use_cache=False)
        # Left-padded: index -1 is always the final prompt token.
        stacked = torch.stack([h[:, -1, :].float() for h in out.hidden_states], dim=1)  # [B, L+1, D]
        chunks.append(stacked.to(torch.float16).cpu().numpy())

    acts = np.concatenate(chunks, axis=0)
    out_dir = Path(a.out)
    out_dir.mkdir(parents=True, exist_ok=True)
    out_path = out_dir / f"prompt_acts_{a.name}_n{len(rows)}.npz"
    np.savez_compressed(out_path, acts=acts, name=a.name, weights=a.weights or "base")
    print(f"Saved {acts.shape} float16 -> {out_path} ({time.time() - t0:.1f}s)")


if __name__ == "__main__":
    main()
