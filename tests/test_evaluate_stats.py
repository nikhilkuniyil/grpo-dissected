import math
import numpy as np
import pytest
from grpo.evaluate import mcnemar_exact, paired_bootstrap, wilson_interval


def test_wilson_known_values():
    lo, hi = wilson_interval(3, 32)       # computed earlier for Tiny-GRPO v1: about (0.032, 0.243)
    assert (lo, hi) == pytest.approx((0.0323, 0.2429), abs=2e-3)
    lo, hi = wilson_interval(50, 100)
    assert lo < 0.5 < hi and hi - lo == pytest.approx(0.19, abs=0.01)


def test_mcnemar_exact_known():
    a = [0] * 3 + [1] * 5 + [0] * 24             # b wins 5 flips... construct 5 vs 3 discordant
    b = [1] * 3 + [0] * 5 + [0] * 24
    assert mcnemar_exact(a, b) == pytest.approx(0.7266, abs=1e-3)    # n=8, k=3: 2*P(X<=3)=0.7266
    assert mcnemar_exact([1, 0], [1, 0]) == 1.0


def test_paired_bootstrap_detects_and_does_not_invent_effects():
    rng = np.random.default_rng(0)
    base = rng.integers(0, 2, 500).astype(float)
    better = base.copy(); better[rng.choice(500, 60, replace=False)] = 1.0   # >= +0 .. a real gain
    d, lo, hi = paired_bootstrap(base, better)
    assert lo > 0 and d == pytest.approx((better - base).mean())
    d, lo, hi = paired_bootstrap(base, base.copy())
    assert (d, lo, hi) == (0.0, 0.0, 0.0)
    noise = base.copy(); flip = rng.choice(500, 100, replace=False); noise[flip] = 1 - noise[flip]
    _, lo, hi = paired_bootstrap(base, noise)
    assert lo < 0.0 < hi


def test_compare_evals_counts_fixed_and_broken():
    from scripts.compare_evals import compare
    mk = lambda r: {"name": "x", "n": len(r), "modes": {"greedy": {"reward": r, "accuracy": sum(r) / len(r)}}}
    a, b = mk([0, 0, 1, 1, 0, 1]), mk([1, 0, 1, 0, 1, 1])
    c = compare(a, b, "greedy")
    assert (c["fixed"], c["broken"]) == (2, 1) and c["diff"] == pytest.approx(1 / 6) and c["acc"] == pytest.approx(4 / 6)
    with pytest.raises(AssertionError):
        compare(a, mk([1, 0]), "greedy")
