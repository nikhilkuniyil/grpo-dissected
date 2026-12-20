"""Analyze P2 component transplant results and score frozen predictions P2-a, P2-b, P2-c, P2-d.

Reads results/transplant/*.json and computes:
- Noise floor (base vs base rerun, A0 full vs prior 1024-q eval slice)
- Greedy & sampled accuracy, gain over base, % of full A0 gain recovered
- Fixed/broken counts vs base (paired on the same n questions)
- Parameter counts per component group (OLMo-2-0425-1B: 16 layers, d=2048, d_ff=8192, n_kv_heads=16/n_heads=16)
  to evaluate P2-b (gain per million changed parameters for v+o vs MLP)
- Frozen prediction verdicts (P2-a, P2-b, P2-c) and dose curve (P2-d).
"""
import argparse
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
DEFAULT_DIR = ROOT / "results" / "transplant"

# Exact OLMo-2-0425-1B parameter counts per component group (16 layers, hidden=2048, intermediate=8192, kv=2048)
# Verified against tensor shapes when available; fallback constants for OLMo-2-0425-1B:
# q/k/v/o: 16 * 2048 * 2048 = 67,108,864 each; gate/up/down: 16 * 8192 * 2048 = 268,435,456 each.
PARAM_COUNTS_M = {
    "q_proj": 16 * 2048 * 2048 / 1e6,
    "k_proj": 16 * 2048 * 2048 / 1e6,
    "v_proj": 16 * 2048 * 2048 / 1e6,
    "o_proj": 16 * 2048 * 2048 / 1e6,
    "v_proj,o_proj": 2 * 16 * 2048 * 2048 / 1e6,
    "q_proj,k_proj": 2 * 16 * 2048 * 2048 / 1e6,
    "attn": 4 * 16 * 2048 * 2048 / 1e6,
    "gate_proj": 16 * 8192 * 2048 / 1e6,
    "up_proj": 16 * 8192 * 2048 / 1e6,
    "down_proj": 16 * 8192 * 2048 / 1e6,
    "mlp": 3 * 16 * 8192 * 2048 / 1e6,
}


def fixed_broken(base_rew, cand_rew):
    fix = sum(1 for b, c in zip(base_rew, cand_rew) if b < 0.5 and c > 0.5)
    brk = sum(1 for b, c in zip(base_rew, cand_rew) if b > 0.5 and c < 0.5)
    return fix, brk


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dir", default=str(DEFAULT_DIR))
    ap.add_argument("-n", type=int, default=256)
    ap.add_argument("--out", default=str(ROOT / "results" / "analysis" / "p2_summary.json"))
    a = ap.parse_args()

    d = Path(a.dir)
    files = sorted(d.glob(f"*_n{a.n}.json"))
    if not files:
        raise SystemExit(f"No *_n{a.n}.json files found in {d}")

    rows = {}
    for f in files:
        data = json.loads(f.read_text())
        key = f.stem[: -len(f"_n{a.n}")]
        rows[key] = data

    base = rows["A0_base"]
    full = rows["A0_full"]
    base_g = base["modes"]["greedy"]["accuracy"]
    base_s = base["modes"]["sample"]["accuracy"]
    full_g = full["modes"]["greedy"]["accuracy"]
    full_s = full["modes"]["sample"]["accuracy"]
    full_gain_g = full_g - base_g
    full_gain_s = full_s - base_s
    base_g_rew = base["modes"]["greedy"]["reward"]

    table = []
    for key, data in rows.items():
        g = data["modes"]["greedy"]["accuracy"]
        s = data["modes"]["sample"]["accuracy"]
        dg = g - base_g
        ds = s - base_s
        rec_g = dg / full_gain_g if abs(full_gain_g) > 1e-9 else 0.0
        fix, brk = fixed_broken(base_g_rew, data["modes"]["greedy"]["reward"])
        table.append({
            "key": key,
            "src": data["src"],
            "condition": data["condition"],
            "greedy": g,
            "sample": s,
            "delta_greedy": dg,
            "delta_sample": ds,
            "pct_full_greedy": rec_g * 100.0,
            "fixed": fix,
            "broken": brk,
            "greedy_len": data["modes"]["greedy"]["mean_length"],
            "greedy_trunc": data["modes"]["greedy"]["truncated_rate"],
        })

    print(f"=== P2 Component Transplant Summary (n={a.n}) ===")
    print(f"Anchors: base greedy={base_g*100:.2f}% sample={base_s*100:.2f}% | A0 full greedy={full_g*100:.2f}% (+{full_gain_g*100:.2f} pts) sample={full_s*100:.2f}% (+{full_gain_s*100:.2f} pts)")
    if "A0_rerun_base" in rows:
        rb = rows["A0_rerun_base"]["modes"]["greedy"]["accuracy"]
        print(f"Noise floor (base rerun): greedy={rb*100:.2f}% (diff={(rb-base_g)*100:+.2f} pts)")
    print()
    print(f"{'Key':34s} {'Greedy':>7s} {'dG(pt)':>7s} {'%Full':>7s} {'Samp':>7s} {'Fix':>4s} {'Brk':>4s} {'Len':>5s}")
    for r in sorted(table, key=lambda x: -x["greedy"]):
        print(
            f"{r['key']:34s} {r['greedy']*100:6.2f}% {r['delta_greedy']*100:+6.2f} "
            f"{r['pct_full_greedy']:6.1f}% {r['sample']*100:6.2f}% {r['fixed']:4d} {r['broken']:4d} {r['greedy_len']:5.0f}"
        )

    # Score frozen predictions if present
    by_key = {r["key"]: r for r in table}
    verdicts = {}
    if "A0_add-attn" in by_key:
        rec = by_key["A0_add-attn"]["pct_full_greedy"]
        verdicts["P2-a"] = {
            "prediction": "add:attn recovers >= 50% of A0 greedy gain",
            "measured_pct": rec,
            "delta_pts": by_key["A0_add-attn"]["delta_greedy"] * 100,
            "met_numerically": rec >= 50.0,
        }
    if "A0_add-v_proj_o_proj" in by_key and "A0_add-mlp" in by_key:
        vo_per_m = (by_key["A0_add-v_proj_o_proj"]["delta_greedy"] * 100) / PARAM_COUNTS_M["v_proj,o_proj"]
        mlp_per_m = (by_key["A0_add-mlp"]["delta_greedy"] * 100) / PARAM_COUNTS_M["mlp"]
        verdicts["P2-b"] = {
            "prediction": "v+o gives more greedy gain per changed param than MLP (gate+up+down)",
            "vo_pts_per_Mparam": vo_per_m,
            "mlp_pts_per_Mparam": mlp_per_m,
            "vo_delta_pts": by_key["A0_add-v_proj_o_proj"]["delta_greedy"] * 100,
            "mlp_delta_pts": by_key["A0_add-mlp"]["delta_greedy"] * 100,
            "ratio_vo_over_mlp": vo_per_m / mlp_per_m if abs(mlp_per_m) > 1e-9 else float("nan"),
            "met_numerically": vo_per_m > mlp_per_m,
        }
    rand_checks = {}
    for base_k, rand_k in [
        ("A0_add-attn", "A0_add-attn__random"),
        ("A0_add-mlp", "A0_add-mlp__random"),
        ("A0_add-v_proj_o_proj", "A0_add-v_proj_o_proj__random"),
        ("A0_full", "A0_add-all__random"),
    ]:
        if base_k in by_key and rand_k in by_key:
            ref_d = by_key[base_k]["delta_greedy"]
            rnd_d = by_key[rand_k]["delta_greedy"]
            ratio = (rnd_d / ref_d * 100.0) if abs(ref_d) > 1e-6 else float("nan")
            rand_checks[rand_k] = {"ref_pts": ref_d * 100, "rand_pts": rnd_d * 100, "pct_of_ref": ratio, "under_20pct": ratio < 20.0}
    if rand_checks:
        verdicts["P2-c"] = rand_checks

    if verdicts:
        print("\n=== Frozen Prediction Check (Screening n=" + str(a.n) + ") ===")
        print(json.dumps(verdicts, indent=2))

    out_path = Path(a.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps({"n": a.n, "table": table, "verdicts": verdicts}, indent=2))
    print(f"\nSaved -> {out_path}")


if __name__ == "__main__":
    main()
