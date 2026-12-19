"""Unit tests for P5 linear probe (ridge regression + shuffled control)."""
import numpy as np

from scripts.probe_passrate import probe_all_layers


def test_probe_recovers_linear_signal_and_rejects_shuffled():
    rng = np.random.default_rng(0)
    n, d = 120, 32
    X_signal = rng.normal(size=(n, d))
    w = rng.normal(size=d)
    y = 1.0 / (1.0 + np.exp(-(X_signal @ w) / np.sqrt(d)))
    X_noise = rng.normal(size=(n, d))
    acts = np.stack([X_noise, X_signal], axis=1)  # [N, 2, D]

    res = probe_all_layers(acts, y, n_folds=5, n_shuffles=2, seed=0)
    noise_layer, sig_layer = res["layers"]
    assert sig_layer["r2"] > 0.75
    assert sig_layer["pearson_r"] > 0.85
    assert sig_layer["shuf_r2_mean"] < 0.15
    assert noise_layer["r2"] < 0.15
