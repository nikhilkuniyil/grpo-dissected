"""GRPO policy-gradient loss, aggregation and gradient accumulation.

Shapes: logprobs (B, T) float32, advantages (B,), mask (B, T) bool (True = completion token).
Sign: we MINIMISE, so loss = -surrogate.

Surrogate per token t of completion i:
  on-policy (old_logprobs=None):  rho = exp(lp - lp.detach()) == 1 in value, gradient = A_i * grad lp.
  off-policy:                     min(rho*A, clip(rho, 1-eps, 1+eps)*A),  rho = exp(lp - old_lp).
Aggregation over the WHOLE batch of B_total completions (zero-variance groups included, A=0 rows still count):
  "sequence": mean over a completion's tokens, then mean over completions     (plan / DeepSeekMath)
  "constant": sum over tokens / max_tokens, then mean over completions        (Dr. GRPO)
"""
from typing import Optional

import torch

from grpo.rollout import token_logprobs


def per_token_loss(logprobs: torch.Tensor, advantages: torch.Tensor, old_logprobs: Optional[torch.Tensor] = None,
                   clip_eps: float = 0.2):
    """Returns (loss_per_token (B,T), clipped_flag (B,T) bool)."""
    A = advantages.unsqueeze(1)
    if old_logprobs is None:
        ratio = torch.exp(logprobs - logprobs.detach())
        return -ratio * A, torch.zeros_like(logprobs, dtype=torch.bool)
    ratio = torch.exp(logprobs - old_logprobs)
    clipped_ratio = ratio.clamp(1 - clip_eps, 1 + clip_eps)
    surrogate = torch.minimum(ratio * A, clipped_ratio * A)
    clipped = ((A > 0) & (ratio > 1 + clip_eps)) | ((A < 0) & (ratio < 1 - clip_eps))
    return -surrogate, clipped


def aggregate(loss_tok: torch.Tensor, mask: torch.Tensor, total_sequences: int, mode: str = "sequence",
              max_tokens: Optional[int] = None) -> torch.Tensor:
    """Sum of this (micro)batch's contribution to the full-batch loss. total_sequences is the FULL batch size B_total."""
    m = mask.to(loss_tok.dtype)
    summed = (loss_tok * m).sum(1)
    if mode == "sequence":
        per_seq = summed / m.sum(1).clamp(min=1)
    elif mode == "constant":
        if max_tokens is None:
            raise ValueError("max_tokens required for constant normalisation")
        per_seq = summed / max_tokens
    else:
        raise ValueError(mode)
    return per_seq.sum() / total_sequences


def accumulate_policy_gradient(model, input_ids, attention_mask, labels, completion_mask, advantages,
                               microbatch_size: int, old_logprobs: Optional[torch.Tensor] = None,
                               clip_eps: float = 0.2, mode: str = "sequence", max_tokens: Optional[int] = None,
                               return_logprobs: bool = False):
    """Runs forward+backward over microbatches, leaving the full-batch gradient in .grad. Does not step.

    The model must be in eval() (dropout off). Returns float stats: loss, clip_fraction, mean_ratio.
    """
    B = input_ids.shape[0]
    total_loss, clipped_tok, ratio_sum, n_tok = 0.0, 0.0, 0.0, 0.0
    kept = []
    for s in range(0, B, microbatch_size):
        sl = slice(s, s + microbatch_size)
        lp = token_logprobs(model, input_ids[sl], attention_mask[sl], labels[sl], completion_mask[sl])
        old = None if old_logprobs is None else old_logprobs[sl]
        loss_tok, clipped = per_token_loss(lp, advantages[sl], old, clip_eps)
        loss = aggregate(loss_tok, completion_mask[sl], B, mode, max_tokens)
        loss.backward()
        m = completion_mask[sl]
        if return_logprobs:
            kept.append(lp.detach().cpu())
        total_loss += loss.item()
        clipped_tok += (clipped & m).sum().item()
        n_tok += m.sum().item()
        ratio_sum += (torch.exp(lp.detach() - (lp.detach() if old is None else old)) * m).sum().item()
    stats = {"loss": total_loss, "clip_fraction": clipped_tok / max(n_tok, 1), "mean_ratio": ratio_sum / max(n_tok, 1)}
    if return_logprobs:
        stats["logprobs"] = torch.cat(kept)      # (B, T-1), detached; valid where completion_mask
    return stats
