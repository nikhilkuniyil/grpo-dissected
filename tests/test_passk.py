"""Unit tests for P7 unbiased pass@k estimator."""
import math
import pytest

from scripts.eval_passk import pass_at_k_curve, pass_at_k_single


def test_pass_at_k_edge_cases():
    assert pass_at_k_single(32, 0, 1) == 0.0
    assert pass_at_k_single(32, 0, 32) == 0.0
    assert pass_at_k_single(32, 32, 1) == 1.0
    assert pass_at_k_single(32, 1, 32) == 1.0
    assert math.isclose(pass_at_k_single(32, 8, 1), 0.25)
    # 1 correct out of 4 samples, pass@2 = 2/4 = 0.5
    assert math.isclose(pass_at_k_single(4, 1, 2), 0.5)
    # 2 correct out of 4 samples, pass@2 = 1 - C(2,2)/C(4,2) = 5/6
    assert math.isclose(pass_at_k_single(4, 2, 2), 5 / 6)


def test_pass_at_k_curve_monotone_and_bounded():
    curve = pass_at_k_curve([0, 1, 4, 16, 32], n_samples=32, ks=(1, 2, 4, 8, 16, 32))
    vals = [curve[str(k)] for k in (1, 2, 4, 8, 16, 32)]
    assert all(0.0 <= v <= 1.0 for v in vals)
    assert vals == sorted(vals)
    # 4 out of 5 problems have c >= 1, so pass@32 == 0.8
    assert math.isclose(curve["32"], 0.8)


def test_pass_at_k_k_gt_n_raises():
    with pytest.raises(ValueError):
        pass_at_k_single(4, 2, 5)
