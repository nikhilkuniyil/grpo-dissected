# `grpo-dissected`

A from-scratch empirical and mechanistic interpretability study of Group Relative Policy Optimization (GRPO) on `allenai/OLMo-2-0425-1B` + GSM8K, built under a \$50 GPU budget.

[![Python 3.11+](https://img.shields.io/badge/python-3.11+-blue.svg)](#quick-start)
[![PyTorch](https://img.shields.io/badge/PyTorch-2.15-ee4c2c.svg)](#quick-start)
[![Tests](https://img.shields.io/badge/tests-100%2B%20passing-brightgreen.svg)](#quick-start)
[![Writeups](https://img.shields.io/badge/writeups-nikhilkuniyil.com-111827.svg)](https://nikhilkuniyil.com)

[Part 1: Empirical Study](docs/article1_grpo_study.md) · [Part 2: Mechanistic Dissection](docs/article2_grpo_interp.md) · [Companion Router (`tiny-dynamo-grpo`)](https://github.com/nikhilkuniyil/tiny-dynamo-grpo)

<p align="center">
  <img src="results/figures/fig5_p2_transplants_1024.svg" alt="Causal component transplants (n=1,024) and dose phase transition" width="92%"/>
</p>

## What This Repo Studies

- **Precision & step-size failure diagnosis** — why copying `lr=1e-5` from a pure-bf16 recipe breaks greedy reasoning under fp32 master weights while lifting sampled accuracy, and how `lr=3e-6` fixes it (`40.6% → 53.3% / 55.0%` on the untouched 1,319-question GSM8K test split).
- **Group size vs. seed/KL variance** — controlled sweep of $G \in \{2, 4, 8, 16\}$ at fixed 256 rollouts/step, showing unconstrained KL drift swamps group-size differences at 2 seeds.
- **Create vs. elicit (`pass@32`)** — unbiased `pass@k` frontier showing GRPO lifts both `pass@1` and `pass@32` (`77.0% → 88.3%`).
- **Weight geometry & causal component transplants** — cross-seed weight-delta cosine (`0.32` vs. `≤ 0.005` control), `4.4×` `v/o` parameter efficiency over MLP, a sharp `α = 0.25 → 0.50` dose phase transition, and early-layer localization where reverting late layers `10–15` to base *beats* full GRPO on both validation and the untouched test split.
- **Confound-controlled linear solvability probes** — prompt-end residual-stream probes peaking at Layer 10 ($r = 0.57$) and showing GRPO preserves solvability representations through the final layers.

<details>
<summary><b>More figures (LR diagnosis, Group size & KL drift, pass@32, Weight cosine, Solvability probes)</b></summary>

![LR diagnosis](results/figures/fig1_lr_diagnosis.svg)
![Group size and KL drift](results/figures/fig2_group_size_kl.svg)
![pass@k frontier](results/figures/fig3_passk_frontier.svg)
![Weight-delta geometry](results/figures/fig4_p1_weight_structure.svg)
![Solvability probes](results/figures/fig6_p5_solvability_probes.svg)

</details>

## Quick Start

```bash
python3 -m venv .venv && source .venv/bin/activate
pip install -r requirements-lock.txt

# Run unit tests (~2s, no GPU)
pytest -q -m "not model"

# Reproduce log analysis, transplant scoring, and all 6 SVG figures
python3 -m scripts.analyze_logs
python3 -m scripts.analyze_p2 -n 1024
python3 -m scripts.make_figures

# Train GRPO on a Linux GPU (>=48 GB VRAM)
bash scripts/setup_pod.sh
.venv/bin/python -m scripts.train configs/stageR2_lr3e-6_seed0.json
```

## Layout

```text
grpo/          advantages.py, loss.py, rollout.py, reward.py, train.py, evaluate.py, checkpoint.py, drift.py
configs/       pinned JSON run configs + SHA-256 checksums for model & dataset splits
scripts/       train, eval_snapshot, delta_pack, weight_structure, transplant, eval_passk, probe_passrate, make_figures
tests/         100+ unit tests
results/       raw training logs, val/test/transplant/interp JSONs, SVG figures
docs/          article1_grpo_study.md, article2_grpo_interp.md, STATUS.md, EXPERIMENTS.md, HYPOTHESES.md
```

## Citation

```bibtex
@misc{kuniyil2026grpodissected,
  author       = {Nikhil Kuniyil},
  title        = {GRPO Dissected: Precision Traps, Seed Variance, and Mechanistic Localization on OLMo-2-1B},
  year         = {2026},
  howpublished = {\url{https://github.com/nikhilkuniyil/grpo-dissected}}
}
```
