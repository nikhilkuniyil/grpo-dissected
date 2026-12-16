"""Launch one run:  python -m scripts.train configs/stageR_G8_seed0.json   (needs data/ from scripts.prepare_data)
Continue a stopped run from its last resume checkpoint:  ... configs/stageR_G8_seed0.json --resume
"""
import json
import sys

import grpo  # noqa: F401  -- sets HF_HOME; must come before huggingface imports
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

from grpo import MODEL_REPO, MODEL_REV
from grpo.train import TrainConfig, train

if __name__ == "__main__":
    cfg = TrainConfig.from_json(sys.argv[1])
    resume = sys.argv[2:] == ["--resume"]
    assert resume or not sys.argv[2:], f"unknown arguments: {sys.argv[2:]}"
    if not torch.cuda.is_available():
        sys.exit("No CUDA GPU visible; refusing to start a real run on CPU.")
    tok = AutoTokenizer.from_pretrained(MODEL_REPO, revision=MODEL_REV)
    model = AutoModelForCausalLM.from_pretrained(MODEL_REPO, revision=MODEL_REV, dtype=torch.float32).to("cuda")
    assert all(p.dtype == torch.float32 for p in model.parameters()), "weights must be fp32 (master weights)"
    base = None
    if cfg.kl_sample:                                   # frozen starting weights, ~3 GB, for KL logging only
        base = AutoModelForCausalLM.from_pretrained(MODEL_REPO, revision=MODEL_REV, dtype=torch.bfloat16).to("cuda").eval()
        base.requires_grad_(False)
    rows = {s: [json.loads(l) for l in open(f"data/{s}.jsonl")] for s in ("train", "val")}
    print("run directory:", train(cfg, model, tok, rows["train"], rows["val"], base_model=base, resume=resume))
