"""Group-relative advantages for GRPO.

Shapes: rewards is (num_prompts, G): row = one prompt, column = one of its G completions.
Returns a tensor of the same shape; the caller broadcasts each value to that completion's tokens.
"""
import torch


def group_advantages(rewards: torch.Tensor, normalize_std: bool = True, eps: float = 1e-8) -> torch.Tensor:
    """A_i = r_i - mean(r), divided by std(r) + eps if normalize_std.

    std is the POPULATION std (divide by G, unbiased=False), as in the plan.
    A group with identical rewards has zero centred advantage, so it gives zero advantage
    in both modes (0 / eps = 0) and contributes no gradient.
    """
    if rewards.ndim != 2:
        raise ValueError(f"rewards must be (num_prompts, G), got shape {tuple(rewards.shape)}")
    rewards = rewards.to(torch.float32)
    centred = rewards - rewards.mean(dim=1, keepdim=True)
    if not normalize_std:
        return centred
    std = rewards.std(dim=1, unbiased=False, keepdim=True)
    return centred / (std + eps)
