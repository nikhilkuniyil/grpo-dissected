# GRPO Empirical & Interpretability Study (`OLMo-2-0425-1B` + GSM8K)

A reproducible, from-scratch empirical and mechanistic interpretability study of **Group Relative Policy Optimization (GRPO)** on `allenai/OLMo-2-0425-1B` trained on `openai/gsm8k`, built under a strict \$50 rented-GPU budget.

## Key Results

1. **Precision / step-size trap:** With fp32 master weights + bf16 autocast, `lr=1e-5` overshot (greedy val `-4.3` to `-5.6` pts while sampled rose `+13–16` pts). Lowering to `lr=3e-6` fixed it cleanly:
   - **Validation (`n=1,024`):** `45.3% → 61.1% / 60.4%` greedy (`+15.8 / +15.1` pts), `23.2% → 53.5% / 56.6%` sampled.
   - **Held-out test (`n=1,319`, evaluated once):** `40.64% → 53.30% / 55.04%` greedy (`+12.7 / +14.4` pts), `21.38% → 48.98% / 51.02%` sampled.
2. **Group size $G \in \{2, 4, 8, 16\}$ (fixed `256` rollouts/step):** Every $G$ lifts greedy accuracy `+11` to `+16` pts, but seed-to-seed KL drift (up to `5.9` pts at `G=4`) swamps group-size differences at 2 seeds.
3. **Create vs. elicit (`pass@32`, `n=256` val):** `pass@1` `22.0% → 54.7%` (`+32.6` pts) and `pass@32` `77.0% → 88.3%` (`+11.3` pts).
4. **Mechanistic findings (`P1`, `P2`, `P5`):**
   - Independent seeds share a weight-delta direction (mean cosine `0.32` vs. `≤ 0.005` random-sign control).
   - **Early-layer localization (`n=1,024` confirmed):** Transplanting *only* layers `0–4` recovers `107.6%` of the greedy gain; reverting late layers `10–15` to base **beats full GRPO** by `+3.71` pts on val ($p=0.0057$) and generalizes on **both seeds on the untouched `n=1,319` test split** (`+2.35` / `+1.90` pts greedy; `-2.7` / `-1.6` pts sampled).
   - Attention `v_proj + o_proj` delivers `4.40×` more greedy gain per changed parameter than the MLP; random-sign controls recover only `5.5%` ($p=0.28$); dose scaling `base + α · ΔW` shows a sharp threshold jump between `α = 0.25` and `α = 0.50` (`+12.5` pts, $p = 8 \times 10^{-17}$).
   - Confound-controlled linear probes on the last prompt token peak at Layer 10 ($R^2 = 0.31, r = 0.57$) and show GRPO preserves the solvability representation through Layers `14–16` (`3×` higher $R^2$ at Layer 16 on identical targets).

## Repository Layout

- `grpo/` — core GRPO library (`advantages.py`, `loss.py`, `rollout.py`, `reward.py`, `train.py`, `evaluate.py`, `checkpoint.py`, `drift.py`)
- `configs/` — one pinned JSON config per run + SHA-256 checksums for model/data
- `scripts/` — training, snapshot eval, delta packing, weight geometry (`weight_structure.py`), causal transplants (`transplant.py`), `pass@k` (`eval_passk.py`), prompt activations (`extract_prompt_acts.py`), probes (`probe_passrate.py`), and SVG figure generation (`make_figures.py`)
- `tests/` — 100+ unit tests (run with `pytest -q -m "not model"`)
- `results/` — raw training logs (`raw/`), per-question evals (`evals/`, `test_evals/`), analysis summaries (`analysis/`, `interp/`), and vector SVG figures (`figures/`)
- `docs/` — [STATUS.md](docs/STATUS.md), [EXPERIMENTS.md](docs/EXPERIMENTS.md), [HYPOTHESES.md](docs/HYPOTHESES.md), [P2_component_transplant.md](docs/P2_component_transplant.md), and article drafts

## Reproducing

On a Linux GPU machine (≥48 GB VRAM, ≥80 GB disk):

```bash
bash scripts/setup_pod.sh
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
.venv/bin/python -m scripts.train configs/stageR2_lr3e-6_seed0.json
.venv/bin/python -m scripts.make_figures
```
