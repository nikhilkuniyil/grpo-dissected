import torch
from grpo.bandit import BanditConfig, run


def test_deterministic_given_seed():
    cfg = BanditConfig(steps=5)
    assert run(cfg, 7)["curve"] == run(cfg, 7)["curve"]


def test_zero_lr_changes_nothing():
    c = run(BanditConfig(steps=5, lr=0.0), 0)["curve"]
    assert max(c) - min(c) < 1e-7      # float32 mean: summation order differs across CPUs


def test_curve_length_and_learning_with_tuned_lr():
    out = run(BanditConfig(steps=20, lr=64.0), 0)
    assert len(out["curve"]) == 21
    assert out["curve"][-1] > out["curve"][0] + 0.1


def test_g2_grpo_equals_centred_at_double_lr():
    """Identity check: at G=2, GRPO advantage = 2 x centred, so GRPO at lr equals centred at 2 lr (same RNG stream)."""
    a = run(BanditConfig(G=2, normalize_std=True, lr=4.0, steps=10), 3)["curve"]
    b = run(BanditConfig(G=2, normalize_std=False, lr=8.0, steps=10), 3)["curve"]
    assert torch.allclose(torch.tensor(a), torch.tensor(b), atol=1e-4)
