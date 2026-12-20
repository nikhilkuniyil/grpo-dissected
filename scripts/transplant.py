"""P2: build models that are the base plus (part of) a trained model's weight change, and evaluate them.   (docs/P2_component_transplant.md)

  python -m scripts.transplant --src checkpoints/R2_lr3e-6_seed0/step80 -n 256 --modes greedy \
      --cond base --cond full --cond add:v_proj,o_proj --cond knock:norms --cond add:all@alpha=0.5 --cond add:v_proj@random

Condition syntax  <kind>:<what>[@option...]
  kind   base            the untouched base model (no <what>)
         full            the source model as is
         add             base + the source's change on <what>, base elsewhere
         knock           the source model with <what> reverted to the base
  what   comma list of: q_proj k_proj v_proj o_proj gate_proj up_proj down_proj norms embed, or `all`,
         `attn` (q,k,v,o), `mlp` (gate,up,down); optionally restricted by layers=A-B (inclusive; norms/embed/lm_head
         outside the layers are only touched when `layers=` is absent)
  @alpha=X   scale the change by X (add only)
  @random    replace the change by a sign-randomised copy (same magnitudes, seed 0)
All arithmetic is in float32 and rounded to bf16 at the end, so alpha=1 reproduces the source exactly.
Output: results/transplant/<name>.json with per-question rewards (texts only with --texts)."""
import argparse
import json
import re
import time
from pathlib import Path

import grpo  # noqa: F401  -- sets HF_HOME / disables hub kernels before transformers
import torch
from huggingface_hub import snapshot_download
from safetensors import safe_open

from grpo import MODEL_REPO, MODEL_REV

ATTN = ["q_proj", "k_proj", "v_proj", "o_proj"]
MLP = ["gate_proj", "up_proj", "down_proj"]
LAYER_KEY = re.compile(r"^model\.layers\.(\d+)\.(?:self_attn|mlp)\.(\w+_proj)\.weight$")


def key_group(key):
    """('proj', layer, type) for a layer projection, ('norms', layer|None), ('embed', None), or None."""
    m = LAYER_KEY.match(key)
    if m:
        return m.group(2), int(m.group(1))
    if "norm" in key:
        m2 = re.match(r"^model\.layers\.(\d+)\.", key)
        return "norms", int(m2.group(1)) if m2 else None
    if key in ("model.embed_tokens.weight", "lm_head.weight"):
        return "embed", None
    return None


def parse_condition(spec):
    head, *opts = spec.split("@")
    kind, _, what = head.partition(":")
    cond = {"spec": spec, "kind": kind, "types": set(), "layers": None, "alpha": 1.0, "random": False}
    for o in opts:
        if o == "random":
            cond["random"] = True
        elif o.startswith("alpha="):
            cond["alpha"] = float(o[6:])
        elif o.startswith("layers="):
            a, b = o[7:].split("-")
            cond["layers"] = (int(a), int(b))
        else:
            raise ValueError(f"unknown option {o!r} in {spec!r}")
    for w in filter(None, what.split(",")):
        cond["types"] |= {"all": set(ATTN + MLP + ["norms", "embed"]), "attn": set(ATTN), "mlp": set(MLP)}.get(w, {w})
    bad = cond["types"] - set(ATTN + MLP + ["norms", "embed"])
    if kind not in ("base", "full", "add", "knock") or bad:
        raise ValueError(f"bad condition {spec!r}")
    if kind in ("add", "knock") and not cond["types"]:
        raise ValueError(f"{spec!r} needs something to select")
    return cond


def selected(key, cond):
    g = key_group(key)
    if g is None:
        return False
    typ, layer = g
    if typ not in cond["types"]:
        return False
    if cond["layers"] is not None:
        return layer is not None and cond["layers"][0] <= layer <= cond["layers"][1]
    return True


def build_state(base, src, cond, seed=0):
    """base, src: dict name -> bf16 tensor (same keys). Returns a new dict of bf16 tensors."""
    gen = torch.Generator().manual_seed(seed)
    out = {}
    for k in base:
        b, s = base[k], src[k]
        if cond["kind"] == "base":
            out[k] = b.clone()
        elif cond["kind"] == "full":
            out[k] = s.clone()
        else:
            pick = selected(k, cond)
            use_change = pick if cond["kind"] == "add" else not pick       # knock: everything except the selection
            if not use_change:
                out[k] = b.clone()
                continue
            d = s.float() - b.float()
            if cond["random"] and pick:
                d = d.abs() * (torch.randint(0, 2, d.shape, generator=gen) * 2 - 1).float()
            alpha = cond["alpha"] if cond["kind"] == "add" else 1.0
            out[k] = (b.float() + alpha * d).to(torch.bfloat16)
    return out


def load_sd(path):
    sd = {}
    with safe_open(str(path), "pt") as h:
        for k in h.keys():
            sd[k] = h.get_tensor(k).to(torch.bfloat16)
    return sd


def load_base_sd():
    d = Path(snapshot_download(MODEL_REPO, revision=MODEL_REV, local_files_only=True))
    sd = {}
    for f in sorted(d.glob("*.safetensors")):
        sd.update(load_sd(f))
    return sd


def safe_name(spec):
    return re.sub(r"[^A-Za-z0-9_.=-]+", "_", spec.replace("@", "__").replace(":", "-").replace(",", "+"))


def main():
    from transformers import AutoModelForCausalLM, AutoTokenizer
    from grpo.evaluate import evaluate
    from grpo.reward import score
    ap = argparse.ArgumentParser()
    ap.add_argument("--src", required=True, help="snapshot dir containing model.safetensors")
    ap.add_argument("--src-name", default=None, help="label stored in the output (default: dir name)")
    ap.add_argument("--cond", action="append", required=True)
    ap.add_argument("-n", type=int, default=256)
    ap.add_argument("--data", default="data/val.jsonl")
    ap.add_argument("--modes", default="greedy,sample")
    ap.add_argument("--batch", type=int, default=32)
    ap.add_argument("--device", default="auto")
    ap.add_argument("--out", default="results/transplant")
    ap.add_argument("--tag", default="", help="prefix for output file names (e.g. the source label)")
    ap.add_argument("--texts", action="store_true")
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args()
    dev = a.device if a.device != "auto" else ("cuda" if torch.cuda.is_available() else "mps" if torch.backends.mps.is_available() else "cpu")
    rows = [json.loads(l) for l in open(a.data)][: a.n]
    tok = AutoTokenizer.from_pretrained(MODEL_REPO, revision=MODEL_REV)
    base, src = load_base_sd(), load_sd(Path(a.src) / "model.safetensors")
    model = AutoModelForCausalLM.from_pretrained(MODEL_REPO, revision=MODEL_REV, dtype=torch.bfloat16).to(dev).eval()
    Path(a.out).mkdir(parents=True, exist_ok=True)
    for spec in a.cond:
        cond = parse_condition(spec)
        t0 = time.time()
        model.load_state_dict(build_state(base, src, cond, seed=a.seed), strict=True)
        res = {"condition": spec, "src": a.src_name or Path(a.src).parent.name, "n": len(rows), "device": dev, "modes": {}}
        for mode in a.modes.split(","):
            t = time.time()
            with torch.no_grad():
                ev = evaluate(model, tok, rows, mode, 512, a.batch, seed=a.seed, reward_fn=score)
            if not a.texts:
                ev.pop("texts")
            res["modes"][mode] = ev
            print(f"{spec:40s} {mode:6s} acc {ev['accuracy']:.3f} fmt {ev['format_rate']:.3f} trunc {ev['truncated_rate']:.3f} ({time.time() - t:.0f}s)", flush=True)
        Path(a.out, f"{a.tag}{safe_name(spec)}_n{a.n}.json").write_text(json.dumps(res))
        print(f"  [{spec}] total {time.time() - t0:.0f}s", flush=True)


if __name__ == "__main__":
    main()
