"""Experiment F: free log and evaluation analyses on existing runs (results/raw and results/evals).

Produces results/analysis/exp_f_summary.json and prints human-readable tables:
1. Training diagnostics across R (lr=1e-5), R2 (lr=3e-6, G=8), and Stage A (G=2,4,16):
   total generated tokens, mixed-group fraction, entropy, KL-to-base, response length (correct vs wrong), truncation.
2. Per-question 1024-val flip analysis:
   - Fixed / broken counts vs base (greedy & sampled)
   - Cross-seed and cross-G overlap of fixed/broken questions (are the same questions being fixed?)
   - Breakdown by base model outcome (base greedy right vs wrong, base sampled right vs wrong — "elicit vs create" proxy)
   - Response length shifts on fixed vs broken vs unchanged questions.
"""
import json
import math
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
RAW = ROOT / "results" / "raw"
EVALS = ROOT / "results" / "evals"
OUT = ROOT / "results" / "analysis" / "exp_f_summary.json"

RUNS = [
    ("R_lr1e-5_s0", "R_G8_seed0"),
    ("R_lr1e-5_s1", "R_G8_seed1"),
    ("R2_G8_s0", "R2_lr3e-6_seed0"),
    ("R2_G8_s1", "R2_lr3e-6_seed1"),
    ("A_G2_s0", "A_G2_seed0"),
    ("A_G2_s1", "A_G2_seed1"),
    ("A_G4_s0", "A_G4_seed0"),
    ("A_G4_s1", "A_G4_seed1"),
    ("A_G16_s0", "A_G16_seed0"),
    ("A_G16_s1", "A_G16_seed1"),
]

EVAL_FILES = {
    "base": "base.json",
    "R_lr1e-5_s0": "seed0_step80.json",
    "R_lr1e-5_s1": "seed1_step80.json",
    "R2_G8_s0": "R2_seed0_step80.json",
    "R2_G8_s1": "R2_seed1_step80.json",
    "A_G2_s0": "A_G2_seed0_step80.json",
    "A_G2_s1": "A_G2_seed1_step80.json",
    "A_G4_s0": "A_G4_seed0_step80.json",
    "A_G4_s1": "A_G4_seed1_step80.json",
    "A_G16_s0": "A_G16_seed0_step80.json",
    "A_G16_s1": "A_G16_seed1_step80.json",
}


def mean(xs):
    xs = [x for x in xs if x is not None and not math.isnan(x)]
    return sum(xs) / len(xs) if xs else float("nan")


def analyze_training_logs():
    summary = {}
    for label, dirname in RUNS:
        p = RAW / dirname / "metrics.jsonl"
        if not p.exists():
            continue
        rows = [json.loads(line) for line in p.open()]
        train_rows = [r for r in rows if "reward_mean" in r]
        by_step = {r["step"]: r for r in train_rows}

        def at(step, key):
            return by_step.get(step, {}).get(key)

        summary[label] = {
            "run_dir": dirname,
            "n_steps": len(train_rows),
            "total_gen_tokens": sum(r.get("gen_tokens", 0) for r in train_rows),
            "mean_gen_tokens_per_step": mean([r.get("gen_tokens") for r in train_rows]),
            "mean_mixed_group_frac": mean([r.get("mixed_group_frac") for r in train_rows]),
            "mean_reward_first10": mean([r.get("reward_mean") for r in train_rows[:10]]),
            "mean_reward_last10": mean([r.get("reward_mean") for r in train_rows[-10:]]),
            "len_mean_all": mean([r.get("len_mean") for r in train_rows]),
            "len_correct_mean": mean([r.get("len_correct") for r in train_rows]),
            "len_wrong_mean": mean([r.get("len_wrong") for r in train_rows]),
            "trunc_mean": mean([r.get("truncated_rate") for r in train_rows]),
            "trunc_max": max((r.get("truncated_rate", 0.0) for r in train_rows), default=0.0),
            "entropy_s1": at(1, "entropy"),
            "entropy_s2": at(2, "entropy"),
            "entropy_s10": at(10, "entropy"),
            "entropy_s40": at(40, "entropy"),
            "entropy_s80": at(80, "entropy"),
            "kl_s10": at(10, "kl_to_base"),
            "kl_s40": at(40, "kl_to_base"),
            "kl_s80": at(80, "kl_to_base"),
            "ratio_outside_clip_mean": mean([r.get("update_ratio_outside_clip") for r in train_rows]),
            "wall_gen_s": sum(r.get("gen_s", 0.0) for r in train_rows),
            "wall_train_s": sum(r.get("train_s", 0.0) for r in train_rows),
        }
    return summary


def analyze_evals():
    evs = {}
    for label, fname in EVAL_FILES.items():
        p = EVALS / fname
        if p.exists():
            evs[label] = json.loads(p.read_text())

    base_g = evs["base"]["modes"]["greedy"]["reward"]
    base_s = evs["base"]["modes"]["sample"]["reward"]
    base_g_len = evs["base"]["modes"]["greedy"]["length"]
    n = len(base_g)

    # Stratify questions by base model's (greedy, sample) outcome:
    # HH: both right, HL: greedy right & sample wrong, LH: greedy wrong & sample right, LL: both wrong
    strata = {"HH": [], "HL": [], "LH": [], "LL": []}
    for i in range(n):
        key = ("H" if base_g[i] else "L") + ("H" if base_s[i] else "L")
        strata[key].append(i)

    per_model = {}
    fixed_sets = {}
    broken_sets = {}
    for label, d in evs.items():
        g = d["modes"]["greedy"]["reward"]
        s = d["modes"]["sample"]["reward"]
        gl = d["modes"]["greedy"]["length"]
        fixed = [i for i in range(n) if base_g[i] == 0 and g[i] == 1]
        broken = [i for i in range(n) if base_g[i] == 1 and g[i] == 0]
        both_right = [i for i in range(n) if base_g[i] == 1 and g[i] == 1]
        both_wrong = [i for i in range(n) if base_g[i] == 0 and g[i] == 0]
        fixed_sets[label] = set(fixed)
        broken_sets[label] = set(broken)

        strata_acc = {k: mean([g[i] for i in idxs]) for k, idxs in strata.items()}
        per_model[label] = {
            "greedy_acc": d["modes"]["greedy"]["accuracy"],
            "sample_acc": d["modes"]["sample"]["accuracy"],
            "greedy_len": d["modes"]["greedy"]["mean_length"],
            "greedy_trunc": d["modes"]["greedy"]["truncated_rate"],
            "fixed_vs_base": len(fixed),
            "broken_vs_base": len(broken),
            "net_vs_base": len(fixed) - len(broken),
            "strata_greedy_acc": strata_acc,
            "len_fixed_base_vs_model": [mean([base_g_len[i] for i in fixed]), mean([gl[i] for i in fixed])],
            "len_broken_base_vs_model": [mean([base_g_len[i] for i in broken]), mean([gl[i] for i in broken])],
            "len_both_right_base_vs_model": [mean([base_g_len[i] for i in both_right]), mean([gl[i] for i in both_right])],
            "len_both_wrong_base_vs_model": [mean([base_g_len[i] for i in both_wrong]), mean([gl[i] for i in both_wrong])],
        }

    # Overlap of fixed questions across healthy lr=3e-6 models
    healthy = ["R2_G8_s0", "R2_G8_s1", "A_G2_s0", "A_G2_s1", "A_G4_s0", "A_G4_s1", "A_G16_s0", "A_G16_s1"]
    healthy = [m for m in healthy if m in fixed_sets]
    fix_counts = {}
    for i in range(n):
        if base_g[i] == 0:
            c = sum(1 for m in healthy if i in fixed_sets[m])
            fix_counts[c] = fix_counts.get(c, 0) + 1

    # Pairwise Jaccard of fixed sets for R2 seeds and G=2/4/8/16 seed0
    def jaccard(a, b):
        return len(a & b) / len(a | b) if (a | b) else 0.0

    pairwise_fixed_jaccard = {
        "R2_s0_vs_R2_s1": jaccard(fixed_sets["R2_G8_s0"], fixed_sets["R2_G8_s1"]),
        "A_G2_s0_vs_s1": jaccard(fixed_sets["A_G2_s0"], fixed_sets["A_G2_s1"]),
        "A_G4_s0_vs_s1": jaccard(fixed_sets["A_G4_s0"], fixed_sets["A_G4_s1"]),
        "A_G16_s0_vs_s1": jaccard(fixed_sets["A_G16_s0"], fixed_sets["A_G16_s1"]),
        "R2_s0_vs_A_G2_s0": jaccard(fixed_sets["R2_G8_s0"], fixed_sets["A_G2_s0"]),
        "R2_s0_vs_A_G16_s0": jaccard(fixed_sets["R2_G8_s0"], fixed_sets["A_G16_s0"]),
        "R2_s0_vs_R_lr1e-5_s0": jaccard(fixed_sets["R2_G8_s0"], fixed_sets["R_lr1e-5_s0"]),
    }

    # Among 560 base-greedy-wrong questions, how many are fixed by >=4 of 8 healthy models vs 0 of 8?
    return {
        "n_val": n,
        "strata_counts": {k: len(v) for k, v in strata.items()},
        "per_model": per_model,
        "healthy_models": healthy,
        "base_wrong_fixed_by_k_of_8_healthy": dict(sorted(fix_counts.items())),
        "pairwise_fixed_jaccard": pairwise_fixed_jaccard,
    }


def main():
    train_summary = analyze_training_logs()
    eval_summary = analyze_evals()
    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text(json.dumps({"training": train_summary, "evals": eval_summary}, indent=2))

    print("=== Training Diagnostics (80 steps, 256 rollouts/step) ===")
    print(f"{'Run':13s} {'Tok(M)':>6s} {'MixGrp':>6s} {'H@1':>5s} {'H@2':>5s} {'H@80':>5s} {'KL@10':>6s} {'KL@80':>6s} {'LenC':>5s} {'LenW':>5s} {'Trunc':>5s}")
    for label, s in train_summary.items():
        def fmt(v, f=".2f"):
            return f"{v:{f}}" if isinstance(v, (int, float)) and not math.isnan(v) else "  nan"
        print(
            f"{label:13s} {s['total_gen_tokens']/1e6:6.2f} {s['mean_mixed_group_frac']:6.3f} "
            f"{fmt(s['entropy_s1']):>5s} {fmt(s['entropy_s2']):>5s} {fmt(s['entropy_s80']):>5s} "
            f"{fmt(s['kl_s10'], '.3f'):>6s} {fmt(s['kl_s80'], '.3f'):>6s} "
            f"{s['len_correct_mean']:5.0f} {s['len_wrong_mean']:5.0f} {s['trunc_mean']*100:4.1f}%"
        )

    print("\n=== 1024-Val Stratified Greedy Accuracy by Base Outcome ===")
    sc = eval_summary["strata_counts"]
    print(f"Base strata counts: HH(g=1,s=1)={sc['HH']}, HL(g=1,s=0)={sc['HL']}, LH(g=0,s=1)={sc['LH']}, LL(g=0,s=0)={sc['LL']}")
    print(f"{'Model':13s} {'Greedy':>6s} {'Samp':>6s} {'Fix':>4s} {'Brk':>4s} {'HH':>6s} {'HL':>6s} {'LH':>6s} {'LL':>6s}")
    for label, m in eval_summary["per_model"].items():
        st = m["strata_greedy_acc"]
        print(
            f"{label:13s} {m['greedy_acc']*100:5.1f}% {m['sample_acc']*100:5.1f}% "
            f"{m['fixed_vs_base']:4d} {m['broken_vs_base']:4d} "
            f"{st['HH']*100:5.1f}% {st['HL']*100:5.1f}% {st['LH']*100:5.1f}% {st['LL']*100:5.1f}%"
        )

    print("\n=== Base-Greedy-Wrong Questions (n=560) Fixed by k of 8 Healthy Models ===")
    print(eval_summary["base_wrong_fixed_by_k_of_8_healthy"])
    print("\n=== Pairwise Jaccard of Fixed-Question Sets ===")
    for k, v in eval_summary["pairwise_fixed_jaccard"].items():
        print(f"  {k:24s}: {v:.3f}")
    print(f"\nSaved -> {OUT}")


if __name__ == "__main__":
    main()
