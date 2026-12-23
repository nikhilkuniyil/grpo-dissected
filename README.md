# `grpo-dissected`

**An empirical and mechanistic dissection of Group Relative Policy Optimization (GRPO) on `OLMo-2-0425-1B` + GSM8K — built from scratch under a \$50 GPU budget.**

[![Python 3.11+](https://img.shields.io/badge/python-3.11+-blue.svg)](#quick-start)
[![PyTorch](https://img.shields.io/badge/PyTorch-2.15-ee4c2c.svg)](#quick-start)
[![Tests](https://img.shields.io/badge/tests-100%2B%20passing-brightgreen.svg)](#verification--tests)
[![Writeups](https://img.shields.io/badge/writeups-nikhilkuniyil.com-111827.svg)](https://nikhilkuniyil.com)

> **Companion Writeups** (drafts in `docs/`):
> - **Part 1 — Empirical Study:** [*What Actually Breaks (and What Matters) When You Train GRPO From Scratch*](docs/article1_grpo_study.md)
> - **Part 2 — Mechanistic Dissection:** [*Inside a GRPO Checkpoint: Early-Layer Reasoning, Late-Layer Sharpening, and Solvability Probes*](docs/article2_grpo_interp.md)
> - **Related Systems Repo:** [`tiny-dynamo-grpo`](https://github.com/nikhilkuniyil/tiny-dynamo-grpo) — minimal KV-aware rollout router replaying this repo's real rollout traces.

<p align="center">
  <img src="results/figures/fig5_p2_transplants_1024.svg" alt="Causal component transplants (n=1,024) and dose phase transition" width="96%"/>
</p>

---

## Highlights

1. **Precision / learning-rate trap:** Running `lr=1e-5` (from a pure-bf16 reference recipe) with fp32 master weights *broke* greedy accuracy (**-4.3 to -5.6 pts**) while lifting sampled accuracy (**+13–16 pts**) because pure bf16 drops `81–99%` of `1e-5` updates. Lowering to `lr=3e-6` fixed it cleanly: **`40.6% → 53.3% / 55.0%` greedy** on the untouched `1,319`-question GSM8K test split.
2. **Seed-level KL drift swamps group size $G$:** Across $G \in \{2, 4, 8, 16\}$ at a fixed `256` rollouts/step, every $G$ yields `+11` to `+16` pts greedy over base, but two seeds of `G=4` swung by **5.9 pts** (`56.9%` vs. `62.8%`) due to unconstrained KL drift (`0.488` vs. `0.158` nats).
3. **`pass@32` frontier expansion:** On `n=256` validation questions (`K=32, T=1.0`), GRPO lifts `pass@1` (`22.0% → 54.7%`, `+32.6` pts) *and* holds a **+11.3 pt lead at `pass@32`** (`77.0% → 88.3%`).
4. **Early-layer reasoning vs. late-layer sharpening:** Transplanting *only* layers `0–4` recovers **`107.6%`** of the greedy gain (`n=1,024`). Reverting late layers `10–15` to base **beats full GRPO** by `+3.71` pts on validation ($p=0.0057$) and generalizes on **both seeds on the untouched `n=1,319` test split** (`+2.35` / `+1.90` pts greedy; `-2.7` / `-1.6` pts sampled).
5. **Directional specificity & phase transition:** Attention `v_proj + o_proj` delivers **`4.40×`** more greedy gain per changed parameter than the MLP; random-sign controls recover only `5.5%` ($p=0.28$); scaling `base + α · ΔW` jumps **`+12.5` pts between `α=0.25` and `α=0.50`** ($p = 8 \times 10^{-17}$).
6. **Linear solvability probes (confound-controlled):** A nested-CV ridge probe on the last prompt token peaks at Layer 10 ($R^2 = 0.31, r = 0.57$). Controlling for identical target labels, GRPO preserves this signal through Layers `14–16` (**`3×` higher $R^2$ at Layer 16**: `0.207` vs. `0.069`).

---

## Main Results

### Held-Out GSM8K Test Split (`n = 1,319`, evaluated once)

| Model | Test Greedy | Paired Δ vs. Base / Full (95% CI, McNemar $p$) | Test Sampled (`T=1`) | Trunc / Mean Len |
|---|---:|---|---:|---:|
| Base `OLMo-2-0425-1B` | **40.64%** | — | 21.38% | 1.9% / 99.8 |
| GRPO (`lr=3e-6, G=8`, seed 0) | **53.30%** | `+12.66` vs. base (`[+10.08, +15.39]`, $p=9.5\times 10^{-20}$) | 48.98% | 2.7% / 126.9 |
| GRPO seed 0 (`knock: layers 10–15`) | **55.65%** | **`+2.35` vs. full** (`[+0.08, +4.62]`, $p=0.051$) | 46.25% | 2.6% / 128.3 |
| GRPO (`lr=3e-6, G=8`, seed 1) | **55.04%** | `+14.40` vs. base (`[+11.68, +17.29]`, $p=1.1\times 10^{-22}$) | 51.02% | 4.3% / 187.8 |
| GRPO seed 1 (`knock: layers 10–15`) | **56.94%** | **`+1.90` vs. full** (`[-0.38, +4.17]`, $p=0.125$) | 49.43% | 2.9% / 176.2 |

### Key Figures

<details>
<summary><b>Click to expand additional figures (LR diagnosis, Group size & KL drift, pass@32, P1 weight cosine, P5 probes)</b></summary>

![LR diagnosis](results/figures/fig1_lr_diagnosis.svg)
![Group size and KL drift](results/figures/fig2_group_size_kl.svg)
![pass@k frontier](results/figures/fig3_passk_frontier.svg)
![P1 weight-delta geometry](results/figures/fig4_p1_weight_structure.svg)
![P5 linear solvability probes](results/figures/fig6_p5_solvability_probes.svg)

</details>

---

## Repository Structure

```text
grpo-dissected/
├── grpo/                  # Core GRPO library (advantages, loss, rollout, reward, train, evaluate, checkpoint, drift)
├── configs/               # Pinned JSON run configs + SHA-256 checksums for model & dataset splits
├── scripts/               # Training, snapshot eval, delta_pack, weight_structure, transplant, eval_passk,
│                          # extract_prompt_acts, probe_passrate, analyze_logs, analyze_p2, make_figures
├── tests/                 # 100+ unit tests (loss, advantages, padding, resume, transplant, pass@k, probes)
├── results/
│   ├── raw/               # Per-step training metrics & run configs (immutable logs)
│   ├── evals/             # Per-question validation evaluations (n=1,024)
│   ├── test_evals/        # One-time held-out GSM8K test evaluations (n=1,319)
│   ├── transplant/        # Per-condition P2 causal transplant evaluations (n=256 & n=1,024)
│   ├── interp/            # P7 pass@32 counts & P5 nested-CV probe results
│   ├── analysis/          # Aggregated summaries (weight_structure, exp_f, p2_summary)
│   └── figures/           # Publication vector SVGs generated directly from raw results
└── docs/                  # STATUS.md, EXPERIMENTS.md, HYPOTHESES.md, P2 plan, and article drafts
```

---

## Quick Start

### 1. Local Analysis, Probes & Figures (CPU, No GPU Required)

```bash
python3 -m venv .venv && source .venv/bin/activate
pip install -r requirements-lock.txt

# Run non-model unit tests (~2s)
pytest -q -m "not model"

# Reproduce log analysis, P2 scoring, and all 6 SVG figures from tracked results
python3 -m scripts.analyze_logs
python3 -m scripts.analyze_p2 -n 1024
python3 -m scripts.make_figures
```

### 2. Full GRPO Training & Causal Transplants (Linux GPU, ≥48 GB VRAM)

```bash
bash scripts/setup_pod.sh
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True

# Train GRPO (lr=3e-6, G=8, 256 rollouts/step, 80 steps; ~1.5h on 64 GB CMP 170HX)
.venv/bin/python -m scripts.train configs/stageR2_lr3e-6_seed0.json

# Run causal component transplants on a trained snapshot
.venv/bin/python -m scripts.transplant \
  --src checkpoints/R2_lr3e-6_seed0/step80 -n 1024 --batch 64 \
  --cond base --cond full --cond add:all@layers=0-4 --cond knock:all@layers=10-15
```

---

## Experimental Guardrails & Reproducibility

- **Pinned artifacts:** `allenai/OLMo-2-0425-1B` (`a1847dff35000b4271fa70afc5db10fd29fedbdf`, Apache-2.0) and `openai/gsm8k` (`740312add88f781978c0658806c59bc2815b9866`), verified by SHA-256 in `configs/{model,data}_sha256.txt`.
- **Pre-registered hypotheses:** Frozen before GPU runs in [`docs/HYPOTHESES.md`](docs/HYPOTHESES.md) and [`docs/P2_component_transplant.md`](docs/P2_component_transplant.md); inconclusive results are reported as inconclusive.
- **Verification & tests:** Every core component (`advantages.py`, `loss.py`, `rollout.py`, `reward.py`, `checkpoint.py`, `transplant.py`, `eval_passk.py`, `probe_passrate.py`) has deterministic unit tests in `tests/`.
- **Compute record:** All GPU runs executed on rented Vast.ai NVIDIA CMP 170HX 64 GB instances under an approved \$50 cap; full run logs and commit hashes are tracked in [`docs/STATUS.md`](docs/STATUS.md).

---

## Citation

If you build on this code or empirical findings:

```bibtex
@misc{kuniyil2026grpodissected,
  author       = {Nikhil Kuniyil},
  title        = {GRPO Dissected: Precision Traps, Seed Variance, and Mechanistic Localization on OLMo-2-1B},
  year         = {2026},
  howpublished = {\url{https://github.com/nikhilkuniyil/grpo-dissected}}
}
```
