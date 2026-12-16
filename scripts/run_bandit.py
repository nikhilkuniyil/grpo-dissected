"""Compare group size G and std-normalisation at a fixed rollout budget. Run: python -m scripts.run_bandit"""
import torch
from grpo.bandit import BanditConfig, run

SEEDS = range(20)


def summarize(cfg):
    finals, shares = [], []
    for s in SEEDS:
        out = run(cfg, s)
        finals.append(out["curve"][-1])
        g, p0 = out["grad_share"], out["p0"]
        hard = g[p0 < 0.1].sum() / g.sum()   # fraction of gradient from hardest prompts
        shares.append(hard.item())
    f = torch.tensor(finals)
    return f.mean().item(), (f.std() / len(f) ** 0.5).item(), sum(shares) / len(shares)


if __name__ == "__main__":
    base = BanditConfig()
    print(f"initial mean p(correct) ~ {run(base, 0)['curve'][0]:.3f}; budget={base.budget}, steps={base.steps}, lr={base.lr}, {len(SEEDS)} seeds")
    print(f"{'G':>3} {'advantage':>9} {'final p':>8} {'+-sem':>7} {'grad share from hardest prompts':>32}")
    for norm in (True, False):
        for G in (2, 4, 8, 16):
            m, se, hs = summarize(BanditConfig(G=G, normalize_std=norm))
            print(f"{G:>3} {'GRPO' if norm else 'centred':>9} {m:>8.3f} {se:>7.3f} {hs:>32.3f}")
