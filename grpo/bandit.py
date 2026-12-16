"""Tabular GRPO on a contextual bandit (CPU, seconds). For learning, not a result about LLMs.

Each 'prompt' j has A actions, exactly one correct, and its own softmax logits.
Per step we spend a fixed budget of rollouts: n_prompts = budget // G prompts, G samples each.
Loss = -sum_i A_i * logp(a_i) / budget  (mean over ALL completions, as in the plan).
Quality metric = exact mean probability of the correct action (no sampling noise).
"""
from dataclasses import dataclass

import torch

from grpo.advantages import group_advantages


@dataclass
class BanditConfig:
    n_prompts: int = 64         # prompt pool; small so each prompt is revisited (tabular logits do not generalise)
    n_actions: int = 10
    budget: int = 256           # rollouts per step
    steps: int = 80
    lr: float = 2.0             # plain SGD on logits
    G: int = 8
    normalize_std: bool = True
    init_scale: float = 1.5     # spread of initial logits -> spread of difficulty


def init_logits(cfg: BanditConfig, gen: torch.Generator):
    logits = cfg.init_scale * torch.randn(cfg.n_prompts, cfg.n_actions, generator=gen)
    logits[:, 0] -= 1.0          # action 0 is correct; start it a bit below average
    return logits


def run(cfg: BanditConfig, seed: int):
    gen = torch.Generator().manual_seed(seed)
    logits = init_logits(cfg, gen).requires_grad_(True)
    p0 = torch.softmax(logits.detach(), -1)[:, 0].clone()   # initial difficulty per prompt
    grad_share = torch.zeros(cfg.n_prompts)                  # sum |grad| per prompt over training
    curve = [p0.mean().item()]
    n_per_step = cfg.budget // cfg.G
    for _ in range(cfg.steps):
        idx = torch.randint(cfg.n_prompts, (n_per_step,), generator=gen)
        probs = torch.softmax(logits.detach()[idx], -1)
        acts = torch.multinomial(probs.repeat_interleave(cfg.G, 0), 1, generator=gen).view(n_per_step, cfg.G)
        rewards = (acts == 0).float()
        adv = group_advantages(rewards, cfg.normalize_std)
        logp = torch.log_softmax(logits[idx], -1).gather(1, acts)
        loss = -(adv * logp).sum() / (n_per_step * cfg.G)
        logits.grad = None
        loss.backward()
        grad_share += logits.grad.abs().sum(-1)
        with torch.no_grad():
            logits -= cfg.lr * logits.grad
        curve.append(torch.softmax(logits.detach(), -1)[:, 0].mean().item())
    return {"curve": curve, "p0": p0, "grad_share": grad_share}
