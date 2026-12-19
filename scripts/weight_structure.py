"""P1 with a control: is the weight change structured, or just Adam nudging every weight by about lr?
    python -m scripts.weight_structure
Compares four bf16 snapshots against the bf16-rounded base, for every attention/MLP weight matrix:
  A0, A1 = lr 3e-6 seeds 0 and 1 (R2);  B0, B1 = lr 1e-5 seeds 0 and 1 (R, the failed recipe).
Per matrix:
  rel      ||delta|| / ||W||
  cos_seed cosine(delta seed0, delta seed1) for the same recipe. If training only added independent noise this is
           about 0 (null SD about 1/sqrt(number of changed entries)); a shared learned direction shows up as > 0.
  null     the same cosine after giving seed 1 random signs with its own magnitudes (3 draws), the control.
  top1/top16  share of ||delta||^2 in the largest 1 / 16 singular values, and the same for the random-sign copy.
Caveat: snapshots are bf16, so deltas smaller than one rounding step are lost (changed fraction undercounts) and the
rest are quantised. Writes results/analysis/weight_structure.json."""
import json
import re
import sys
from pathlib import Path

import grpo  # noqa: F401
import torch
from huggingface_hub import snapshot_download
from safetensors import safe_open

from grpo import MODEL_REPO, MODEL_REV

SNAPS = {"A0": "checkpoints/R2_lr3e-6_seed0/step80", "A1": "checkpoints/R2_lr3e-6_seed1/step80",
         "B0": "checkpoints/R_G8_seed0/step80", "B1": "checkpoints/R_G8_seed1/step80"}
PAIRS = {"lr3e-6": ("A0", "A1"), "lr1e-5": ("B0", "B1")}
KEY = re.compile(r"layers\.(\d+)\.(self_attn|mlp)\.(\w+_proj)\.weight$")
torch.manual_seed(0)


def cos(a, b):
    return (torch.dot(a, b) / (a.norm() * b.norm()).clamp(min=1e-12)).item()


def spectrum_share(d, ks=(1, 16)):
    s = torch.linalg.svdvals(d)
    e = s.pow(2)
    tot = e.sum().clamp(min=1e-30)
    return {f"top{k}": (e[:k].sum() / tot).item() for k in ks}


def main():
    base_dir = Path(snapshot_download(MODEL_REPO, revision=MODEL_REV, local_files_only=True))
    index = {}
    for f in sorted(base_dir.glob("*.safetensors")):
        with safe_open(str(f), "pt") as h:
            index.update({k: f for k in h.keys()})
    handles = {n: safe_open(str(Path(p) / "model.safetensors"), "pt") for n, p in SNAPS.items()}
    keys = sorted(k for k in handles["A0"].keys() if KEY.search(k))
    out = {}
    for i, k in enumerate(keys):
        with safe_open(str(index[k]), "pt") as hb:
            base = hb.get_tensor(k).to(torch.bfloat16).float()
        d = {n: handles[n].get_tensor(k).float() - base for n in SNAPS}
        row = {"numel": base.numel()}
        for tag, (a, b) in PAIRS.items():
            da, db = d[a], d[b]
            fa, fb = da.flatten(), db.flatten()
            nulls = [cos(fa, (db.abs() * (torch.randint(0, 2, db.shape) * 2 - 1)).flatten()) for _ in range(3)]
            rnd = db.abs() * (torch.randint(0, 2, db.shape) * 2 - 1).float()
            row[tag] = {"rel_a": (da.norm() / base.norm()).item(), "rel_b": (db.norm() / base.norm()).item(),
                        "changed_a": (da != 0).float().mean().item(), "cos_seed": cos(fa, fb), "null": nulls,
                        "spec_obs": spectrum_share(da), "spec_rand": spectrum_share(rnd)}
        out[k] = row
        if i % 14 == 0:
            print(f"{i + 1}/{len(keys)} {k} cos3e-6={row['lr3e-6']['cos_seed']:.3f} cos1e-5={row['lr1e-5']['cos_seed']:.3f}", flush=True)
    Path("results/analysis").mkdir(parents=True, exist_ok=True)
    Path("results/analysis/weight_structure.json").write_text(json.dumps(out))
    print("saved")


if __name__ == "__main__":
    main()
