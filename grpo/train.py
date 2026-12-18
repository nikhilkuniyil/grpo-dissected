"""GRPO training loop (single process, one GPU).

Precision: weights are fp32 (master) and forward/backward run under bf16 autocast, because lr~1e-5 updates are
lost in pure-bf16 weights (scripts/bf16_update_check.py). Memory: rollouts are generated in chunks of
cfg.gen_batch (the KV cache for 256 x ~960 tokens would be ~32 GB), gradients are freed right after the optimiser
step, and gradient checkpointing is on by default. train() and scripts/benchmark.py share train_step().
"""
import json
import math
import random
import time
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Callable, Optional, Sequence

import torch

from grpo import drift
from grpo.advantages import group_advantages
from grpo.checkpoint import load_resume, save_resume
from grpo.evaluate import evaluate
from grpo.loss import accumulate_policy_gradient
from grpo.prompts import build_prompt
from grpo.reward import parse_gold, score
from grpo.rollout import build_training_batch, generate_rollouts
from grpo.runlog import RunLogger


@dataclass
class TrainConfig:
    run_id: str
    seed: int = 0
    group_size: int = 8
    rollouts_per_step: int = 256
    steps: int = 80
    lr: float = 1e-5
    adam_betas: Sequence[float] = (0.9, 0.999)   # PyTorch default; the reference code uses (0.9, 0.95)
    grad_clip: float = 1.0
    max_new_tokens: int = 512
    advantage: str = "grpo"            # "grpo" (std-normalised) or "centred"
    loss_mode: str = "sequence"        # "sequence" or "constant"
    gen_batch: int = 64                # completions generated at once
    microbatch_size: int = 8
    grad_checkpointing: bool = True
    autocast_bf16: bool = True
    eval_every: int = 10
    eval_n: int = 256                  # validation questions used at each eval (and at step 0)
    eval_batch: int = 64
    out_dir: str = "results/raw"
    save_steps: Sequence[int] = field(default_factory=list)
    checkpoint_dir: Optional[str] = None
    resume_every: int = 0              # save an exact-resume checkpoint every N steps (0 = never)
    kl_sample: int = 8                 # completions per step used for entropy / KL / update ratio (0 = off)

    @staticmethod
    def from_json(path):
        return TrainConfig(**json.load(open(path)))


def save_checkpoint(model, path):
    """bf16 safetensors snapshot of the weights (about 3 GB). Weights only, for analysis; resuming uses grpo/checkpoint.py."""
    from safetensors.torch import save_file
    sd = {k: v.detach().to(torch.bfloat16).cpu().contiguous() for k, v in model.state_dict().items()}
    Path(path).mkdir(parents=True, exist_ok=True)
    save_file(sd, str(Path(path) / "model.safetensors"), metadata={"format": "pt"})


def autocast(cfg, model):
    return torch.autocast(device_type=model.device.type, dtype=torch.bfloat16, enabled=cfg.autocast_bf16)


def prepare_model(cfg, model):
    """OLMo-2 has no dropout, so train mode is safe and is required for HF gradient checkpointing."""
    assert getattr(model.config, "attention_dropout", 0.0) == 0.0
    if cfg.grad_checkpointing:
        model.gradient_checkpointing_enable()
        model.train()
    else:
        model.eval()


def train_step(cfg: TrainConfig, model, opt, tok, rows, seed: int, reward_fn: Callable = score,
               force_length: bool = False, base_model=None):
    """One GRPO update on the prompts in `rows`. Returns (metrics, per-completion records)."""
    G, n_prompts, dev = cfg.group_size, len(rows), model.device
    per_chunk = max(1, cfg.gen_batch // G)
    t0 = time.time()
    prompt_ids, completion_ids, finish = [], [], []
    for c, s in enumerate(range(0, n_prompts, per_chunk)):
        with autocast(cfg, model):
            ro = generate_rollouts(model, tok, [build_prompt(r["question"]) for r in rows[s : s + per_chunk]], G,
                                   cfg.max_new_tokens, seed=seed * 1009 + c, force_length=force_length)
        prompt_ids += ro.prompt_ids; completion_ids += ro.completion_ids; finish += ro.finish
    gen_s = time.time() - t0

    texts = [tok.decode(c) for c in completion_ids]
    golds = [parse_gold(r["answer"]) for r in rows for _ in range(G)]
    res = [reward_fn(t, g) for t, g in zip(texts, golds)]
    rewards = torch.tensor([x.reward for x in res]).view(n_prompts, G)
    adv = group_advantages(rewards, normalize_std=(cfg.advantage == "grpo")).view(-1)
    x, attn, y, m = build_training_batch(prompt_ids, completion_ids, tok.pad_token_id)

    t0 = time.time()
    drift_stats, sample = {}, None
    if cfg.kl_sample:
        rows_ = drift.sample_rows(x.shape[0], G, cfg.kl_sample)
        sample = [t[rows_].to(dev) for t in (x, attn, y, m)]
        with autocast(cfg, model):
            drift_stats, lp_before = drift.before_update(model, base_model, *sample)
    opt.zero_grad(set_to_none=True)
    with autocast(cfg, model):
        stats = accumulate_policy_gradient(model, x.to(dev), attn.to(dev), y.to(dev), m.to(dev), adv.to(dev),
                                           cfg.microbatch_size, mode=cfg.loss_mode, max_tokens=cfg.max_new_tokens,
                                           return_logprobs=True)
    gnorm = torch.nn.utils.clip_grad_norm_(model.parameters(), cfg.grad_clip).item()
    if not math.isfinite(gnorm):
        raise FloatingPointError(f"non-finite gradient norm {gnorm}")
    opt.step()
    opt.zero_grad(set_to_none=True)                # free ~6 GB before the next round of generation
    if sample is not None:
        with autocast(cfg, model):
            drift_stats.update(drift.after_update(model, *sample, lp_before))
    train_s = time.time() - t0

    lens = torch.tensor([len(c) for c in completion_ids], dtype=torch.float)
    correct = rewards.view(-1) > 0.5
    mixed = rewards.max(1).values != rewards.min(1).values
    metrics = {"reward_mean": rewards.mean().item(), "mixed_group_frac": mixed.float().mean().item(),
               "informative_groups": int(mixed.sum()), "len_mean": lens.mean().item(),
               "len_correct": lens[correct].mean().item() if correct.any() else None,
               "len_wrong": lens[~correct].mean().item() if (~correct).any() else None,
               "truncated_rate": sum(f == "length" for f in finish) / len(finish),
               "format_rate": sum(r.format_ok for r in res) / len(res), "grad_norm": gnorm, "loss": stats["loss"],
               "gen_tokens": int(lens.sum()), "gen_s": gen_s, "train_s": train_s}
    metrics.update(drift_stats)
    lp = stats["logprobs"]                          # CPU tensor
    records = [{"sample": i % G, "prompt_pos": i // G, "text": texts[i], "completion_ids": completion_ids[i],
                "reward": res[i].reward, "format_ok": res[i].format_ok, "finish": finish[i],
                "logprobs": lp[i][m[i]].tolist()} for i in range(len(texts))]
    return metrics, records


def validate(cfg, model, tok, val_rows, reward_fn, return_records=False):
    """Greedy and sampled accuracy, reported separately. With return_records, also every question's completion."""
    out, records = {}, []
    with autocast(cfg, model), torch.no_grad():
        for mode, key in (("greedy", "val_greedy"), ("sample", "val_sampled")):
            ev = evaluate(model, tok, val_rows[: cfg.eval_n], mode, cfg.max_new_tokens, cfg.eval_batch,
                          seed=cfg.seed, reward_fn=reward_fn)
            out.update({f"{key}_acc": ev["accuracy"], f"{key}_format_rate": ev["format_rate"], f"{key}_len": ev["mean_length"]})
            records += [{"mode": mode, "question_index": i, "text": ev["texts"][i], "reward": ev["reward"][i],
                         "format_ok": ev["format_ok"][i], "finish": ev["finish"][i]} for i in range(ev["n"])]
    return (out, records) if return_records else out


def train(cfg: TrainConfig, model, tok, train_rows, val_rows, reward_fn: Callable = score,
          base_model=None, resume: bool = False):
    """Run or resume training. base_model (frozen copy of the starting weights) enables KL logging."""
    G = cfg.group_size
    assert cfg.rollouts_per_step % G == 0
    n_prompts = cfg.rollouts_per_step // G
    if (cfg.resume_every or resume) and not cfg.checkpoint_dir:
        raise ValueError("checkpoint_dir is required for resume checkpoints")
    state_path = Path(cfg.checkpoint_dir) / cfg.run_id / "resume.pt" if cfg.checkpoint_dir else None
    prepare_model(cfg, model)
    opt = torch.optim.AdamW(model.parameters(), lr=cfg.lr, betas=tuple(cfg.adam_betas), weight_decay=0.0)
    rng = random.Random(cfg.seed)
    order, pos, seen, start = [], 0, 0, 0
    if resume:
        st = load_resume(state_path, model, opt)
        order, pos, seen, start = st["order"], st["pos"], st["seen"], st["step"]
        rng.setstate(st["rng"])
    log = RunLogger(cfg.out_dir, cfg.run_id, asdict(cfg), resume_step=start if resume else None)
    if cfg.eval_every and not resume:
        m0, v0 = validate(cfg, model, tok, val_rows, reward_fn, return_records=True)
        log.log_val_completions(0, v0)
        log.log({"step": 0, "rollouts_seen": 0, **m0})
    for step in range(start + 1, cfg.steps + 1):
        if pos + n_prompts > len(order):           # reshuffle at each epoch boundary
            order, pos = rng.sample(range(len(train_rows)), len(train_rows)), 0
        idx = order[pos : pos + n_prompts]; pos += n_prompts
        metrics, records = train_step(cfg, model, opt, tok, [train_rows[i] for i in idx],
                                      seed=cfg.seed * 100003 + step, reward_fn=reward_fn, base_model=base_model)
        seen += cfg.rollouts_per_step
        rec = {"step": step, "rollouts_seen": seen, **metrics}
        if model.device.type == "cuda":
            rec["gpu_mem_gb"] = torch.cuda.max_memory_allocated() / 1e9
        if cfg.eval_every and step % cfg.eval_every == 0:
            vm, vrec = validate(cfg, model, tok, val_rows, reward_fn, return_records=True)
            log.log_val_completions(step, vrec)
            rec.update(vm)
        log.log_completions([{"step": step, "prompt_index": idx[r.pop("prompt_pos")], **r} for r in records])
        log.log(rec)
        if cfg.checkpoint_dir and step in cfg.save_steps:
            save_checkpoint(model, f"{cfg.checkpoint_dir}/{cfg.run_id}/step{step}")
        if cfg.resume_every and step % cfg.resume_every == 0:
            save_resume(state_path, model, opt, step=step, order=order, pos=pos, seen=seen, rng=rng.getstate())
    log.close()
    return log.dir
