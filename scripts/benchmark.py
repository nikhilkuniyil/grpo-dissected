"""Measure memory, speed and projected cost, using the SAME train_step as real training. Run on the rented GPU.

  .venv/bin/python -m scripts.benchmark --price 0.59 --out results/raw/bench.json              # realistic lengths
  .venv/bin/python -m scripts.benchmark --force-max-tokens --steps 3 --out results/raw/bench_worst.json   # worst-case memory
Options: --gen-batch --microbatch --no-grad-checkpointing; --tiny (tiny random model on CPU, script check only)
"""
import argparse
import json
import time
from pathlib import Path

import torch

from grpo import MODEL_REPO, MODEL_REV
from grpo.runlog import environment
from grpo.train import TrainConfig, prepare_model, train_step, validate
from grpo.reward import score


def load(tiny):
    from transformers import AutoModelForCausalLM, AutoTokenizer
    tok = AutoTokenizer.from_pretrained(MODEL_REPO, revision=MODEL_REV)
    if tiny:
        from transformers import Olmo2Config, Olmo2ForCausalLM
        torch.manual_seed(0)
        c = Olmo2Config(vocab_size=100352, hidden_size=32, intermediate_size=64, num_hidden_layers=2,
                        num_attention_heads=4, num_key_value_heads=4, max_position_embeddings=2048,
                        pad_token_id=tok.pad_token_id, eos_token_id=tok.eos_token_id)
        return tok, Olmo2ForCausalLM(c)
    if not torch.cuda.is_available():
        raise SystemExit("No CUDA GPU visible (use --tiny to check the script on CPU).")
    return tok, AutoModelForCausalLM.from_pretrained(MODEL_REPO, revision=MODEL_REV, dtype=torch.float32).to("cuda")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--steps", type=int, default=2)
    ap.add_argument("--rollouts", type=int, default=256)
    ap.add_argument("--group-size", type=int, default=8)
    ap.add_argument("--gen-batch", type=int, default=64)
    ap.add_argument("--microbatch", type=int, default=8)
    ap.add_argument("--max-new-tokens", type=int, default=512)
    ap.add_argument("--no-grad-checkpointing", action="store_true")
    ap.add_argument("--force-max-tokens", action="store_true")
    ap.add_argument("--eval-n", type=int, default=64, help="questions for timing validation (0 = skip)")
    ap.add_argument("--price", type=float, default=None, help="$/hour of the rented GPU")
    ap.add_argument("--tiny", action="store_true")
    ap.add_argument("--out", default=None)
    a = ap.parse_args()

    cfg = TrainConfig(run_id="bench", group_size=a.group_size, rollouts_per_step=a.rollouts, max_new_tokens=a.max_new_tokens,
                      gen_batch=a.gen_batch, microbatch_size=a.microbatch, grad_checkpointing=not a.no_grad_checkpointing,
                      eval_n=a.eval_n)
    tok, model = load(a.tiny)
    prepare_model(cfg, model)
    base = None
    if not a.tiny:                                    # same frozen copy as real training, so memory includes it
        from transformers import AutoModelForCausalLM
        base = AutoModelForCausalLM.from_pretrained(MODEL_REPO, revision=MODEL_REV, dtype=torch.bfloat16).to("cuda").eval()
        base.requires_grad_(False)
    opt = torch.optim.AdamW(model.parameters(), lr=cfg.lr, weight_decay=0.0)
    rows = [json.loads(l) for l in open("data/train.jsonl")]
    n = a.rollouts // a.group_size
    if a.force_max_tokens:                        # true worst case: longest prompts first
        rows.sort(key=lambda r: len(tok(r["question"]).input_ids), reverse=True)
    cuda = model.device.type == "cuda"
    result = {"args": vars(a), "env": environment(), "steps": []}

    def save():                      # written after every stage, so a crash keeps the earlier numbers
        if a.out:
            Path(a.out).parent.mkdir(parents=True, exist_ok=True)
            Path(a.out).write_text(json.dumps(result, indent=2))

    for step in range(a.steps):
        if cuda:
            torch.cuda.reset_peak_memory_stats()
        metrics, _ = train_step(cfg, model, opt, tok, rows[step * n : (step + 1) * n], seed=step, force_length=a.force_max_tokens, base_model=base)
        metrics["peak_gb"] = torch.cuda.max_memory_allocated() / 1e9 if cuda else None
        metrics["step_s"] = metrics["gen_s"] + metrics["train_s"]
        metrics["gen_tokens_per_s"] = metrics["gen_tokens"] / metrics["gen_s"]
        print(json.dumps(metrics))
        result["steps"].append(metrics); save()

    step_s = result["steps"][-1]["step_s"]                     # first step includes warm-up
    proj = {"step_s": step_s}
    eval_s = 0.0
    if a.eval_n:
        val = [json.loads(l) for l in open("data/val.jsonl")][: a.eval_n]
        t = time.time(); validate(cfg, model, tok, val, score); eval_s = time.time() - t
        proj[f"eval_s_for_{a.eval_n}_questions"] = eval_s
        eval_s *= 256 / a.eval_n                                # real runs use 256 questions, 9 evals per run
    proj["hours_per_80_step_run"] = (step_s * 80 + eval_s * 9) / 3600
    if a.price:
        proj["usd_per_run"] = proj["hours_per_80_step_run"] * a.price
        proj["usd_11_runs"] = proj["usd_per_run"] * 11
    result["projection"] = proj; save()
    print(json.dumps(proj, indent=2))


if __name__ == "__main__":
    main()
