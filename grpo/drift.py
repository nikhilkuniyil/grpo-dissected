"""How far the policy has moved, measured on a small sample of completions. Logging only: no gradients, no
effect on training.

  entropy              mean next-token entropy of the current policy over sampled completion tokens (nats)
  kl_to_base           mean KL(current || base) over the same tokens (needs a frozen copy of the base model)
  update_ratio_*       p_after / p_before of the sampled tokens across ONE optimiser step. The on-policy ratio
                       inside the loss is always 1; this is the ratio PPO-style clipping would later see.
"""
from typing import Optional

import torch


@torch.no_grad()
def _logp(model, x, attn, keep):
    """Full next-token log-distribution at the positions selected by `keep` (B, T) -> (n_tokens, vocab), float32."""
    start = int(keep.int().argmax(1).min())
    kw = {} if start == 0 else {"logits_to_keep": x.shape[1] - start}
    logits = model(input_ids=x, attention_mask=attn, use_cache=False, **kw).logits
    return torch.log_softmax(logits[keep[:, start:]].float(), -1)


def before_update(model, base_model, x, attn, labels, mask):
    """Returns (stats, per-token log-probs of the sampled tokens under the pre-update policy)."""
    lp = _logp(model, x, attn, mask)
    stats = {"entropy": -(lp.exp() * lp).sum(-1).mean().item()}
    if base_model is not None:
        lp_base = _logp(base_model, x, attn, mask)
        stats["kl_to_base"] = (lp.exp() * (lp - lp_base)).sum(-1).mean().item()
    return stats, lp.gather(-1, labels[mask].unsqueeze(-1)).squeeze(-1)


def after_update(model, x, attn, labels, mask, lp_before: torch.Tensor, clip_eps: float = 0.2):
    lp = _logp(model, x, attn, mask).gather(-1, labels[mask].unsqueeze(-1)).squeeze(-1)
    ratio = torch.exp(lp - lp_before)
    outside = (ratio < 1 - clip_eps) | (ratio > 1 + clip_eps)
    return {"update_ratio_min": ratio.min().item(), "update_ratio_max": ratio.max().item(),
            "update_ratio_outside_clip": outside.float().mean().item()}


def sample_rows(n_completions: int, group_size: int, k: int) -> list:
    """First completion of each of the first k prompts, so the sample spans different questions."""
    return list(range(0, n_completions, group_size))[:k]
