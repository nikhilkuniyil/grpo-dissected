"""P7: Create vs. Elicit — unbiased pass@k evaluation on validation questions.

Samples K completions per prompt (T=1.0, max_new_tokens=512, stop at </answer>) using the exact
same prompt, rollout, and strict reward pipeline as training/eval. Saves per-question counts
(also used as empirical pass-rate labels for P5) and unbiased pass@k estimates.

Example:
  python -m scripts.eval_passk --name base -n 256 -k 32 --prompts-per-batch 2
  python -m scripts.eval_passk --weights checkpoints/R2_lr3e-6_seed0/step80 --name R2_seed0 -n 256 -k 32
"""
import argparse
import json
import math
import time
from pathlib import Path
from typing import Sequence

import grpo  # noqa: F401
import numpy as np
import torch
from safetensors import safe_open
from transformers import AutoModelForCausalLM, AutoTokenizer

from grpo import MODEL_REPO, MODEL_REV
from grpo.prompts import build_prompt
from grpo.reward import parse_gold, score
from grpo.rollout import generate_rollouts


def pass_at_k_single(n: int, c: int, k: int) -> float:
    """Unbiased estimator of pass@k for one problem with c correct out of n samples (Chen et al., 2021)."""
    if k > n:
        raise ValueError(f"k={k} > n={n}")
    if c == 0:
        return 0.0
    if n - c < k:
        return 1.0
    return 1.0 - math.comb(n - c, k) / math.comb(n, k)


def pass_at_k_curve(counts: Sequence[int], n_samples: int, ks: Sequence[int] = (1, 2, 4, 8, 16, 32)) -> dict:
    out = {}
    for k in ks:
        if k <= n_samples:
            vals = [pass_at_k_single(n_samples, int(c), k) for c in counts]
            out[str(k)] = float(np.mean(vals))
    return out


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
    ap.add_argument("--weights", default=None, help="snapshot dir with model.safetensors (omit for base)")
    ap.add_argument("--name", required=True)
    ap.add_argument("-n", type=int, default=256)
    ap.add_argument("-k", "--num-samples", type=int, default=32)
    ap.add_argument("--prompts-per-batch", type=int, default=2, help="prompts per generate call (batch = prompts * K)")
    ap.add_argument("--max-new-tokens", type=int, default=512)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--data", default="data/val.jsonl")
    ap.add_argument("--out", default="results/interp")
    a = ap.parse_args()

    dev = "cuda" if torch.cuda.is_available() else "mps" if torch.backends.mps.is_available() else "cpu"
    rows = [json.loads(line) for line in open(a.data)][: a.n]
    tok = AutoTokenizer.from_pretrained(MODEL_REPO, revision=MODEL_REV)
    model = load_model(a.weights, dev)

    correct_counts, format_counts, trunc_counts, mean_lengths = [], [], [], []
    t0 = time.time()
    K = a.num_samples
    for s in range(0, len(rows), a.prompts_per_batch):
        chunk = rows[s : s + a.prompts_per_batch]
        prompts = [build_prompt(x["question"]) for x in chunk]
        with torch.no_grad():
            r = generate_rollouts(model, tok, prompts, K, a.max_new_tokens, seed=a.seed + s, greedy=False)
        for i, x in enumerate(chunk):
            gold = parse_gold(x["answer"])
            c_ok, f_ok, t_ok, lens = 0, 0, 0, []
            for j in range(K):
                idx = i * K + j
                comp = r.completion_ids[idx]
                fin = r.finish[idx]
                res = score(tok.decode(comp), gold)
                c_ok += int(res.reward > 0.5)
                f_ok += int(res.format_ok)
                t_ok += int(fin == "length")
                lens.append(len(comp))
            correct_counts.append(c_ok)
            format_counts.append(f_ok)
            trunc_counts.append(t_ok)
            mean_lengths.append(float(np.mean(lens)))
        done = min(s + a.prompts_per_batch, len(rows))
        if done % max(16, a.prompts_per_batch * 8) == 0 or done == len(rows):
            curve = pass_at_k_curve(correct_counts, K)
            print(f"[{a.name}] {done}/{len(rows)} ({time.time() - t0:.0f}s) pass@k={curve}", flush=True)

    curve = pass_at_k_curve(correct_counts, K)
    out_dir = Path(a.out)
    out_dir.mkdir(parents=True, exist_ok=True)
    out_path = out_dir / f"passk_{a.name}_n{len(rows)}_K{K}.json"
    payload = {
        "name": a.name,
        "weights": a.weights or "base",
        "n": len(rows),
        "K": K,
        "seed": a.seed,
        "device": dev,
        "wall_s": time.time() - t0,
        "pass_at_k": curve,
        "correct_counts": correct_counts,
        "pass_rates": [c / K for c in correct_counts],
        "format_rates": [f / K for f in format_counts],
        "trunc_rates": [t / K for t in trunc_counts],
        "mean_lengths": mean_lengths,
    }
    out_path.write_text(json.dumps(payload, indent=2))
    print(f"Saved -> {out_path} ({time.time() - t0:.0f}s)")


if __name__ == "__main__":
    main()
