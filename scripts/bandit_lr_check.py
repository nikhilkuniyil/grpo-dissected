"""Is GRPO > centred just a step-size effect? Sweep lr for both. Run: python -m scripts.bandit_lr_check"""
from grpo.bandit import BanditConfig
from scripts.run_bandit import summarize

print(f"{'G':>3} {'advantage':>9} {'lr':>5} {'final p':>8} {'+-sem':>7}")
for G in (2, 8, 16):
    for norm in (True, False):
        for lr in (2.0, 8.0, 32.0):
            m, se, _ = summarize(BanditConfig(G=G, normalize_std=norm, lr=lr))
            print(f"{G:>3} {'GRPO' if norm else 'centred':>9} {lr:>5} {m:>8.3f} {se:>7.3f}")
