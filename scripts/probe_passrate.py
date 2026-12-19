"""P5: Train cross-validated linear probes (ridge regression) from prompt-end residual activations
to empirical pass rates (from P7 pass@k), with a shuffled-label control.

Pure numpy (no sklearn dependency). Evaluates every layer 0..L via K-fold CV, reporting
held-out R^2, Pearson r, and MAE for real labels vs shuffled-label controls.

Example:
  python -m scripts.probe_passrate \
    --acts results/interp/prompt_acts_R2_seed0_n256.npz \
    --passk results/interp/passk_R2_seed0_n256_K32.json \
    --out results/interp/probe_R2_seed0_n256.json
"""
import argparse
import json
from pathlib import Path

import numpy as np


def ridge_fit_predict(X_tr: np.ndarray, y_tr: np.ndarray, X_te: np.ndarray, alpha: float) -> np.ndarray:
    """Standardized ridge regression via SVD (fast when n < d)."""
    mu = X_tr.mean(axis=0, keepdims=True)
    sd = X_tr.std(axis=0, keepdims=True)
    sd = np.where(sd < 1e-8, 1.0, sd)
    Z_tr = (X_tr - mu) / sd
    Z_te = (X_te - mu) / sd
    y_mu = float(y_tr.mean())
    yc = y_tr - y_mu

    U, s, Vt = np.linalg.svd(Z_tr, full_matrices=False)
    # w = V diag(s / (s^2 + alpha)) U^T yc
    coef = (s / (s * s + alpha)) * (U.T @ yc)
    w = Vt.T @ coef
    return y_mu + Z_te @ w


def cv_ridge(X: np.ndarray, y: np.ndarray, alphas=(1.0, 10.0, 100.0, 1000.0, 10000.0), n_folds: int = 5, seed: int = 0) -> dict:
    """K-fold CV selecting ridge alpha via inner-fold-free grid? Better: nested or report best alpha cleanly."""
    n = len(y)
    rng = np.random.default_rng(seed)
    perm = rng.permutation(n)
    folds = np.array_split(perm, n_folds)

    # Nested-free single-alpha CV for each alpha, plus nested CV (select alpha on training folds only).
    nested_preds = np.zeros(n, dtype=np.float64)
    chosen_alphas = []
    for f in range(n_folds):
        te = folds[f]
        tr = np.concatenate([folds[j] for j in range(n_folds) if j != f])
        # Pick alpha via simple 4-fold inner CV on tr
        inner_folds = np.array_split(tr, max(2, n_folds - 1))
        best_alpha, best_mse = alphas[0], float("inf")
        for a in alphas:
            preds = np.zeros(len(tr), dtype=np.float64)
            pos = 0
            for j in range(len(inner_folds)):
                val_idx = inner_folds[j]
                sub_tr = np.concatenate([inner_folds[k] for k in range(len(inner_folds)) if k != j])
                p = ridge_fit_predict(X[sub_tr], y[sub_tr], X[val_idx], a)
                preds[pos : pos + len(val_idx)] = p
                pos += len(val_idx)
            y_ordered = np.concatenate([y[idx] for idx in inner_folds])
            mse = float(np.mean((preds - y_ordered) ** 2))
            if mse < best_mse:
                best_mse = mse
                best_alpha = a
        chosen_alphas.append(best_alpha)
        nested_preds[te] = ridge_fit_predict(X[tr], y[tr], X[te], best_alpha)

    preds_clip = np.clip(nested_preds, 0.0, 1.0)
    ss_res = float(np.sum((y - nested_preds) ** 2))
    ss_tot = float(np.sum((y - y.mean()) ** 2))
    r2 = 1.0 - ss_res / ss_tot if ss_tot > 0 else 0.0
    r = float(np.corrcoef(y, nested_preds)[0, 1]) if np.std(nested_preds) > 1e-12 and np.std(y) > 1e-12 else 0.0
    mae = float(np.mean(np.abs(y - preds_clip)))
    return {"r2": r2, "pearson_r": r, "mae": mae, "chosen_alphas": chosen_alphas}


def probe_all_layers(acts: np.ndarray, y: np.ndarray, n_folds: int = 5, n_shuffles: int = 3, seed: int = 0) -> dict:
    """acts: [N, L+1, D], y: [N] pass rates in [0, 1]."""
    assert acts.shape[0] == len(y), (acts.shape, len(y))
    n_layers = acts.shape[1]
    layers = []
    rng = np.random.default_rng(seed + 999)
    shuffled_ys = [rng.permutation(y) for _ in range(n_shuffles)]

    for l in range(n_layers):
        X = acts[:, l, :].astype(np.float64)
        real = cv_ridge(X, y, n_folds=n_folds, seed=seed)
        shuf_r2s, shuf_rs = [], []
        for ys in shuffled_ys:
            sh = cv_ridge(X, ys, n_folds=n_folds, seed=seed)
            shuf_r2s.append(sh["r2"])
            shuf_rs.append(sh["pearson_r"])
        layers.append({
            "layer": l,
            "r2": real["r2"],
            "pearson_r": real["pearson_r"],
            "mae": real["mae"],
            "shuf_r2_mean": float(np.mean(shuf_r2s)),
            "shuf_r_mean": float(np.mean(shuf_rs)),
        })
    return {"n": len(y), "n_layers": n_layers, "y_mean": float(y.mean()), "y_std": float(y.std()), "layers": layers}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--acts", required=True)
    ap.add_argument("--passk", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--folds", type=int, default=5)
    ap.add_argument("--shuffles", type=int, default=3)
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args()

    z = np.load(a.acts)
    pk = json.loads(Path(a.passk).read_text())
    y = np.asarray(pk["pass_rates"], dtype=np.float64)
    acts = z["acts"][: len(y)]
    res = probe_all_layers(acts, y, n_folds=a.folds, n_shuffles=a.shuffles, seed=a.seed)
    res["acts_file"] = a.acts
    res["passk_file"] = a.passk
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    Path(a.out).write_text(json.dumps(res, indent=2))
    print(f"Layer  R^2     r      MAE    (shuf R^2 / r)")
    for row in res["layers"]:
        print(f"  {row['layer']:2d}  {row['r2']:+6.3f}  {row['pearson_r']:+6.3f}  {row['mae']:.3f}  ({row['shuf_r2_mean']:+6.3f} / {row['shuf_r_mean']:+6.3f})")
    print(f"Saved -> {a.out}")


if __name__ == "__main__":
    main()
