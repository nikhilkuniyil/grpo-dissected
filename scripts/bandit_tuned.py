"""Per-arm lr tuning, then evaluation on fresh seeds. Run: python -m scripts.bandit_tuned

Tune: lr grid, seeds 100-119, pick best mean final p. Evaluate: that lr, seeds 0-19.
Selecting and evaluating on different seeds avoids reporting the maximum of noisy estimates.
"""
import torch
from grpo.bandit import BanditConfig, run

LRS = [8, 32, 128, 256, 512, 1024, 2048, 4096]
TUNE, EVAL = range(100, 120), range(20)


def mean_final(cfg, seeds):
    f = torch.tensor([run(cfg, s)["curve"][-1] for s in seeds])
    return f.mean().item(), (f.std() / len(f) ** 0.5).item()


if __name__ == "__main__":
    print(f"{'G':>3} {'advantage':>9} {'best lr':>8} {'tune p':>7} {'eval p':>7} {'+-sem':>7}  tune curve (lr:p)")
    for norm in (True, False):
        for G in (2, 4, 8, 16):
            tune = {lr: mean_final(BanditConfig(G=G, normalize_std=norm, lr=float(lr)), TUNE)[0] for lr in LRS}
            best = max(tune, key=tune.get)
            m, se = mean_final(BanditConfig(G=G, normalize_std=norm, lr=float(best)), EVAL)
            curve = " ".join(f"{lr}:{p:.2f}" for lr, p in tune.items())
            edge = " (EDGE OF GRID)" if best in (LRS[0], LRS[-1]) else ""
            print(f"{G:>3} {'GRPO' if norm else 'centred':>9} {best:>8} {tune[best]:>7.3f} {m:>7.3f} {se:>7.3f}  {curve}{edge}")
