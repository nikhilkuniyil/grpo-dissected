"""Where did training change the weights?  (experiment P1)
    python -m scripts.weight_delta checkpoints/R_G8_seed0/step40 checkpoints/R_G8_seed0/step80
Streams tensors from the base shards and a bf16 snapshot, on CPU. Because snapshots are bf16, the base is rounded to
bf16 first, so a change shows up only where an update crossed a bf16 rounding step; small changes are undercounted.
Per tensor: relative change ||snap - base|| / ||base||, and the fraction of entries that changed at all.
Writes results/analysis/weight_delta_<run>_<step>.json and prints a layer x component table."""
import json
import re
import sys
from pathlib import Path

import grpo  # noqa: F401  -- sets HF_HOME
import torch
from huggingface_hub import snapshot_download
from safetensors import safe_open

from grpo import MODEL_REPO, MODEL_REV

LAYER = re.compile(r"layers\.(\d+)\.")
COMPS = ["self_attn.q_proj", "self_attn.k_proj", "self_attn.v_proj", "self_attn.o_proj",
         "mlp.gate_proj", "mlp.up_proj", "mlp.down_proj"]


def main():
    base_dir = Path(snapshot_download(MODEL_REPO, revision=MODEL_REV, local_files_only=True))
    index = {}
    for f in sorted(base_dir.glob("*.safetensors")):
        with safe_open(str(f), "pt") as h:
            index.update({k: f for k in h.keys()})
    deltas = {}
    for snap_dir in map(Path, sys.argv[1:]):
        rows, kept = {}, {}
        with safe_open(str(snap_dir / "model.safetensors"), "pt") as hs:
            for k in hs.keys():
                with safe_open(str(index[k]), "pt") as hb:
                    base = hb.get_tensor(k).to(torch.bfloat16).float()
                d = hs.get_tensor(k).float() - base
                rows[k] = {"rel": (d.norm() / base.norm().clamp(min=1e-12)).item(),
                           "changed": (d != 0).float().mean().item(), "numel": d.numel()}
                if LAYER.search(k) and k.endswith("_proj.weight"):
                    kept[k] = d.flatten().to(torch.float16)             # for the cosine between snapshots
        deltas[snap_dir.name] = kept
        out = Path("results/analysis")
        out.mkdir(parents=True, exist_ok=True)
        (out / f"weight_delta_{snap_dir.parent.name}_{snap_dir.name}.json").write_text(json.dumps(rows, indent=1))
        tot = sum(r["numel"] for r in rows.values())
        changed = sum(r["changed"] * r["numel"] for r in rows.values()) / tot
        print(f"\n== {snap_dir}: {changed:.1%} of {tot / 1e9:.2f}B entries changed (after bf16 rounding)")
        print("relative change x1000 (percent of entries changed)   " + "".join(c.split(".")[-1][:6].rjust(14) for c in COMPS))
        n_layers = 1 + max(int(LAYER.search(k).group(1)) for k in rows if LAYER.search(k))
        for l in range(n_layers):
            cells = []
            for c in COMPS:
                r = rows.get(f"model.layers.{l}.{c}.weight")
                cells.append(f"{r['rel'] * 1000:5.2f} ({r['changed'] * 100:3.0f}%)".rjust(14) if r else "-".rjust(14))
            print(f"  layer {l:2d}" + " " * 36 + "".join(cells))
        for k in ("model.embed_tokens.weight", "lm_head.weight", "model.norm.weight"):
            if k in rows:
                print(f"  {k}: relative change {rows[k]['rel'] * 1000:.2f}e-3, {rows[k]['changed']:.1%} changed")
    names = list(deltas)
    if len(names) == 2:
        a, b = deltas[names[0]], deltas[names[1]]
        dot = sum(torch.dot(a[k].float(), b[k].float()).item() for k in a)
        na = sum(a[k].float().pow(2).sum().item() for k in a) ** 0.5
        nb = sum(b[k].float().pow(2).sum().item() for k in b) ** 0.5
        print(f"\ncosine({names[0]} change, {names[1]} change) over attention and MLP weights: {dot / (na * nb):.3f}; "
              f"size ratio {nb / na:.2f}")


if __name__ == "__main__":
    main()
