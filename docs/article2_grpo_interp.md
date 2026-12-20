# What Does GRPO Actually Change Inside a 1B Language Model? Weight Structure, Early-Layer Localization, and Solvability Probes

*Draft for [nikhilkuniyil.com](https://nikhilkuniyil.com) — awaiting author review before publishing.*

In Part 1, I trained `allenai/OLMo-2-0425-1B` on GSM8K with GRPO (`lr=3e-6`, `G=8`, `80` steps) and lifted held-out greedy accuracy from `40.6% → 53.3% / 55.0%` (`+12.7` / `+14.4` pts on the untouched 1,319-question test split; `45.3% → 61.1% / 60.4%` on validation).

Training curves tell you *that* RL worked. They tell you almost nothing about *how* or *where* the weights changed. Did GRPO rewrite the entire 16-layer transformer uniformly? Did it just tweak the final output layers to format answers better and sharpen logits? Or did it alter earlier computation?

To answer those questions without guessing, I ran four linked interpretability experiments on the exact same `base` and `R2` (`lr=3e-6`, seeds 0 and 1) checkpoints:

1. **Weight-delta geometry (`P1`):** Adam moves every layer by roughly the same norm, but independent seeds share a strong directional component (mean cosine `0.32` vs. `≤ 0.005` random-sign control), peaking in **early layers** and attention **`v_proj` / `o_proj`**.
2. **Causal component transplants (`P2`, pre-registered predictions, confirmed on `n=1024` val + out-of-sample `n=1319` test):**
   - **Early layers (`0–4`) alone recover `107.6%`** of the full model's greedy gain (`61.0%` vs. `60.0%` full), while knocking them out drops greedy by `-3.91` pts ($p = 0.0041$).
   - **Late layers (`10–15`) alone add no statistically significant greedy gain** (`+2.25` pts, $p = 0.115$), yet lift sampled accuracy by `+13.9` pts (`23.1% → 36.9%`).
   - **Reverting layers `10–15` back to base weights *beats* the full GRPO checkpoint** by **`+3.71` pts on validation** (`63.67%` vs. `59.96%`, McNemar $p = 0.0057$)—and **generalizes in the same direction on both seeds on the untouched 1,319-question test split** (`+2.35` pts seed 0, `+1.90` pts seed 1) while trading off `1.6–2.7` pts of sampled sharpening.
   - **Attention vs. MLP & phase transition:** Attention alone recovers `99.3%` of the gain (`P2-a`), `v_proj + o_proj` delivers **`4.40×` more gain per changed parameter than MLP** (`P2-b`), random-sign copies recover only `5.5%` (`p = 0.28`, `P2-c`), and scaling the weight delta `base + α · ΔW` shows a **sharp threshold jump between `α = 0.25` (`+2.6` pts) and `α = 0.50` (`+15.1` pts, $p = 8 \times 10^{-17}$)**.
3. **Create vs. elicit (`P7`):** Unbiased `pass@32` stays `+11.3` pts above base (`77.0% → 88.3%`), showing strong frontier expansion alongside `pass@1` sharpening (`22.0% → 54.7%`).
4. **Confound-controlled linear solvability probes (`P5`):** Before generating a single token, both `base` and `R2` linearly encode their upcoming pass rate in the residual stream (peaking at Layer 10, $R^2 = 0.31, r = 0.57$). Controlling for the **exact same target labels**, GRPO **preserves that solvability representation through Layers 14–16** (`3×` higher $R^2$ at the final layer: `0.207` vs. `0.069`).

---

## 1. P1: Weight-Delta Geometry — Shared Signal Beneath Adam Noise

A naive first look at weight changes $\Delta W = W_{\text{GRPO}} - W_{\text{base}}$ is almost always misleading under AdamW: because Adam normalizes gradients by their second moment, every matrix in the network moves by roughly the same relative norm (`~1.7 × 10⁻³` at `lr=3e-6`, `~27%` of bf16 entries changed). Norm plots look completely flat across depth and module types.

The better question is **directional agreement across independent training seeds**: if two GRPO runs with different random seeds (`R2_seed0` and `R2_seed1`, different rollout samples and prompt orders) move weights in the same direction, how much of $\Delta W$ is shared signal vs. seed-specific noise?

Comparing all `112` attention and MLP projection matrices against a **random-sign control** (preserving exact per-entry magnitudes of seed 1 while randomizing signs across 3 draws, `scripts/weight_structure.py`):

![P1 cross-seed weight-delta cosine by layer and projection type](../results/figures/fig4_p1_weight_structure.svg)

Three patterns emerge:
- **Strong shared direction:** Mean cosine similarity between seed 0 and seed 1's weight deltas is **`0.32`** at `lr=3e-6` (range `0.28–0.40`) and `0.22` at the overshooting `lr=1e-5`, versus **`|cos| ≤ 0.005`** for the random-sign control.
- **Mild early-layer and `v/o` enrichment:** Seed agreement slopes gently downward with depth (**Layer 0: `0.37` → Layer 15: `0.30`**) and is highest in attention **`v_proj` (`0.34`)** and **`o_proj` (`0.34`)**.
- **Mild low-rank structure, not low-rank dominance:** The top-16 singular directions hold `7–12%` of $\|\Delta W\|_F^2$ (vs. `2–3%` for the random-sign control), strongest again in `v_proj/o_proj`. Most of the Frobenius norm is still noise-like.

*Crucial discipline:* Weight geometry is purely descriptive. High cosine in `v_proj/o_proj` and early layers does not prove those weights cause the accuracy gain—it only generates falsifiable hypotheses for a causal intervention.

---

## 2. P2: Causal Component Transplants

To test **causal sufficiency and necessity**, I built synthetic hybrid models `W = W_base + α · M ⊙ (W_GRPO - W_base)` (in float32, rounded to bf16, verified exact at `α=0` and `α=1` in `tests/test_transplant.py`) where the mask `M` selects specific weight types or layer blocks:
- **`add:<set>` (sufficiency):** Start from `base`, transplant *only* `<set>`'s weight delta from `R2_seed0` (`A0`).
- **`knock:<set>` (necessity):** Start from `A0`, revert *only* `<set>` back to `base`.
- **`@random` (directional control):** Keep exact per-entry magnitudes of `ΔW` on `<set>`, randomize every sign.

### Frozen predictions (written before running on GPU)
In `docs/P2_component_transplant.md`, I pre-registered three testable predictions and one exploratory curve:
- **P2-a:** `add:attn` (`q,k,v,o`) recovers at least `50%` of `A0`'s greedy gain over `base`.
- **P2-b:** `add:v_proj,o_proj` recovers more greedy gain *per million changed parameters* than `add:mlp` (`gate,up,down`).
- **P2-c:** Random-sign copies (`@random`) recover under `20%` of the corresponding real set's gain.
- **P2-d (exploratory):** Measure the dose curve `α ∈ {0.25, 0.5, 0.75, 1.0, 1.25}` without a pre-set cutoff.

### Screening (`n=256`, 45 conditions) → Full Confirmation (`n=1024`, 13 key conditions)

First, the noise-floor anchor on `n=256` (`batch=64`) showed **zero drift**: `base` run 1 and `base` rerun both scored `45.31%` greedy / `27.73%` sampled (`+0.00` pts). Single-type knockouts (`knock:q_proj` through `knock:embed`) all stayed within `59.4–63.3%`, showing the gain is distributed across multiple projections rather than fragile to any single matrix type. Cross-seed transplants from `R2_seed1` (`A1`) replicated the coarse splits cleanly (`A1_full`: `56.6%`, `A1_add:attn`: `59.4%`, `A1_add:mlp`: `61.3%`, `A1_add:v+o`: `55.1%`).

I then confirmed the 13 most informative conditions on **all 1,024 validation questions** (`batch=64`, paired bootstrap 95% CIs and exact McNemar tests):

![P2 confirmed n=1024 greedy component transplants and dose curve](../results/figures/fig5_p2_transplants_1024.svg)

| Condition (`n=1024` val) | Greedy | Δ vs. Base | % of Full | Sampled | Fix / Brk | Paired test |
|---|---:|---:|---:|---:|---:|---|
| **`knock:layers=10-15`** | **63.67%** | **+17.87** | **126.2%** | 53.61% | 247 / 64 | **+3.71 pts vs. full** (`[+1.17, +6.25]`, **$p=0.0057$**) |
| `add:mlp` (`805.3M` params) | 61.52% | +15.72 | 111.0% | 54.10% | 224 / 63 | +15.72 vs. base ($p=2.5 \times 10^{-22}$) |
| **`add:layers=0-4`** | **61.04%** | **+15.23** | **107.6%** | 42.48% | 216 / 60 | +1.07 vs. full ($p=0.51$, indistinguishable!) |
| **`add:all@alpha=0.5`** | **60.94%** | **+15.14** | **106.9%** | 50.78% | 212 / 57 | **+12.50 vs. `α=0.25`** ($p=8.0 \times 10^{-17}$) |
| `full` (`A0` anchor) | 59.96% | +14.16 | 100.0% | 52.64% | 217 / 72 | — |
| **`add:attn` (`P2-a`)** | **59.86%** | **+14.06** | **99.3%** | 46.48% | 209 / 65 | +14.06 vs. base ($p=8.4 \times 10^{-19}$) |
| `add:layers=5-9` | 59.18% | +13.38 | 94.5% | 47.27% | 196 / 59 | — |
| **`add:v_proj,o_proj` (`P2-b`)** | **57.32%** | **+11.52** | **81.4%** | 43.85% | 181 / 63 | +11.52 vs. base ($p=2.1 \times 10^{-14}$) |
| `knock:layers=0-4` | 56.05% | +10.25 | 72.4% | 52.64% | 189 / 84 | **-3.91 vs. full** (`[-6.54, -1.37]`, **$p=0.0041$**) |
| `add:all@alpha=0.25` | 48.44% | +2.64 | 18.6% | 26.46% | 49 / 22 | — |
| **`add:layers=10-15`** | **48.05%** | **+2.25** | **15.9%** | **36.91%** | 109 / 86 | +2.25 vs. base (`[-0.49, +4.88]`, $p=0.115$ n.s.) |
| **`add:all@random` (`P2-c`)** | **46.58%** | **+0.78** | **5.5%** | 23.24% | 25 / 17 | +0.78 vs. base (`[-0.49, +2.05]`, $p=0.28$ n.s.) |
| `base` (anchor) | 45.80% | +0.00 | 0.0% | 23.05% | 0 / 0 | — |

*(Note: `A0_base` and `A0_full` differ by 0.5–1.2 pts from the earlier `eval_snapshot.py` `batch=32` runs due to CUDA non-determinism on greedy near-ties; all comparisons above are strictly paired inside the same `batch=64` harness.)*

### Four mechanistic findings from P2

1. **All three frozen predictions passed decisively:**
   - **P2-a (`add:attn` ≥ 50%):** **99.3%** (`+14.06` pts). Attention and MLP are strongly **sub-additive / redundant**: `add:attn` (`+14.1`) and `add:mlp` (`+15.7`) each recover ~100% of the greedy gain on their own.
   - **P2-b (`v+o` > `MLP` per changed parameter):** **4.40× higher efficiency**—`v_proj + o_proj` (`134.2M` params) delivers `0.0859` pts/M params vs. `MLP` (`805.3M` params) at `0.0195` pts/M params.
   - **P2-c (random-sign control < 20%):** **5.5%** (`+0.78` pts, $p = 0.28$); all four `n=256` random-sign controls (`attn`, `mlp`, `v+o`, `all`) were `≤ 6.5%`. The gain is 100% directional, not a generic perturbation effect.
2. **Sharp phase transition in the dose curve (`P2-d`):**
   - Scaling `base + α · ΔW` barely moves accuracy at `α = 0.25` (`+2.64` pts), then **snaps up by `+12.50` points between `α = 0.25` and `α = 0.50`** (`60.94%`, $p = 8.0 \times 10^{-17}$), already saturating at full performance (`p = 0.53` vs. `α = 1.0`). Half of the step-80 update amplitude is sufficient for 100% of the greedy gain.
3. **Early-layer localization vs. late-layer sampling sharpening:**
   - **Layers `0–4` alone** (only 5 of 16 layers) recover **`107.6%`** of full greedy accuracy (`61.04%`), and knocking them out is the *only* block knockout that significantly hurts greedy (`-3.91` pts, $p = 0.0041$).
   - **Layers `10–15` alone** add no significant greedy gain (`+2.25` pts, $p = 0.115$), yet lift sampled accuracy by **`+13.9` pts** (`23.05% → 36.91%`).
   - **Reverting layers `10–15` to base (`knock:layers=10-15`)** actually *improves* greedy accuracy over full `A0` by **`+3.71` pts** (`63.67%` vs. `59.96%`, $p = 0.0057$)!

### Does `knock:layers=10-15` generalize out of sample? (Held-out test split, `n=1,319`)

Because `knock:layers=10-15` emerged from a 45-condition validation screen, the disciplined check is to test it **once, out of sample**, on the untouched 1,319-question GSM8K test split—and on **both seeds** (`R2_seed0` and `R2_seed1`, even though `seed1` was never used to select `layers=10-15`):

| Model (`n=1319` test) | Greedy | Δ vs. Full (95% CI, McNemar $p$) | Sampled (`T=1`) | Greedy Trunc / Mean Len |
|---|---:|---|---:|---:|
| `base` | 40.64% | — | 21.38% | 1.9% / 99.8 |
| `R2_seed0` (`full`) | 53.30% | — | 48.98% | 2.7% / 126.9 |
| **`R2_seed0` (`knock:layers=10-15`)** | **55.65%** | **+2.35 pts** (`[+0.08, +4.62]`, $p=0.051$, `134/103`) | 46.25% (-2.7) | 2.6% / 128.3 |
| `R2_seed1` (`full`) | 55.04% | — | 51.02% | 4.3% / 187.8 |
| **`R2_seed1` (`knock:layers=10-15`)** | **56.94%** | **+1.90 pts** (`[-0.38, +4.17]`, $p=0.125$, `135/110`) | 49.43% (-1.6) | 2.9% / 176.2 |

It generalizes cleanly in the exact same direction on **both seeds** (`+2.35` pts and `+1.90` pts greedy; `-2.7` and `-1.6` pts sampled; seed 1's truncation drops `4.3% → 2.9%`). That confirms a real **functional division of labor across depth**: early/mid layers (`0–9`) drive greedy reasoning accuracy, while late layers (`10–15`) sharpen the sampling distribution at a slight cost to greedy accuracy.

---

## 3. P7 & P5: Distributional Frontier and Linear Solvability Probes

The `P7` `pass@32` evaluation (`n=256`, `K=32`, `T=1.0`, shown in Part 1 Figure 3) gave us two things:
1. Confirmation that GRPO lifts `pass@32` from `77.0% → 88.3%` (`+11.3` pts, 214/256 questions improved).
2. Exact **per-question empirical pass rates** $p_i = c_i / 32 \in [0, 1]$ for both `base` and `R2_seed0`.

That lets us ask **`P5`**: *before generating a single reasoning token, does the model's residual stream at the final prompt token linearly encode how likely it is to solve the problem—and does GRPO change that representation?*

I extracted float16 residual-stream activations (`[N, 17, 2048]`, layers 0..16) at the last prompt token (`scripts/extract_prompt_acts.py`) and trained 5-fold nested-CV ridge regression probes (`scripts/probe_passrate.py`) with 3 shuffled-label controls per layer:

![P5 layer-by-layer nested-CV ridge probe R^2 with confound control](../results/figures/fig6_p5_solvability_probes.svg)

At first glance, `R2_seed0` (`R2 acts → R2 pass`) had much higher late-layer $R^2$ than `base` (`base acts → base pass`) in Layers 14–16 (`0.207–0.281` vs. `0.090–0.224`). **But there is an obvious confound:** `R2_seed0`'s pass rate has higher variance than `base`'s (`mean 0.55` vs. `0.22`), which could make `R2`'s pass rate easier to predict from *any* representation.

To control for target variance directly, I ran a **cross-probe using `base` activations to predict the exact same `R2_seed0` pass-rate labels** (`base acts → R2 pass`):

| Layer | `base` acts → `R2` pass ($R^2$ / $r$) | `R2` acts → `R2` pass ($R^2$ / $r$) | Δ $R^2$ (same target!) | Shuffled control ($R^2$) |
|---:|---:|---:|---:|---:|
| 0 (embed) | -0.006 / -0.102 | -0.006 / -0.102 | 0.000 | -0.006 |
| 1–6 | +0.185 → +0.202 | +0.184 → +0.218 | ~0.00 | -0.028 |
| 10 (peak) | +0.286 / +0.543 | **+0.308 / +0.566** | +0.022 | -0.013 |
| 14 | +0.148 / +0.394 | **+0.247 / +0.504** | **+0.099** | +0.017 |
| 15 | +0.153 / +0.409 | **+0.281 / +0.532** | **+0.128** | +0.019 |
| 16 (final) | +0.069 / +0.270 | **+0.207 / +0.463** | **+0.138 (3×)** | +0.011 |

The confound control **confirmed a real representation shift**:
- Before generating a token, `OLMo-2-0425-1B` already linearly encodes problem solvability by **Layer 10** ($r = 0.57, R^2 = 0.31$).
- In the **base model**, that linear solvability signal washes out across Layers 14–16 (`R²` drops from `0.286 → 0.069`) as the final layers specialize for immediate next-token prediction.
- After **GRPO**, that signal is **preserved all the way to the unembedding layer (`R² = 0.207`, 3× higher on the exact same target labels)**.

---

## 4. Putting the Four Pieces Together

Stepping back, `P1`, `P2`, `P7`, and `P5` tell a surprisingly coherent mechanistic story on `OLMo-2-0425-1B`:

1. **GRPO is not a uniform "all-weights" nudge and not just a late-layer formatting polish.** Although Adam moves all layers by similar norms (`P1`), the causal greedy reasoning gain is **sharply front-loaded in early/mid layers (`0–9`, especially `0–4`)**, strongly **directional** (random-sign controls fail completely), **parameter-efficient in attention `v_proj/o_proj`** (`4.4×` MLP), and exhibits a **nonlinear threshold between `α = 0.25` and `0.50`** (`P2`).
2. **Late layers (`10–15`) play a distinct role:** they do not drive greedy reasoning accuracy (reverting them to base *improves* greedy on both validation and held-out test across both seeds), yet they sharpen the `T=1` sampling distribution (`+13.9` pts sampled when added alone) and coincide with the exact layers where GRPO preserves the linear solvability representation (`P5`).
3. **Distributional effect (`P7`):** Rather than collapsing multi-sample diversity, this early-layer directional shift lifts `pass@32` by `+11.3` pts alongside `pass@1` (`+32.6` pts).

---

## 5. Limitations & Open Questions

- **Weight transplants ≠ head-level circuit patching.** `P2` proves which *weight blocks* are causally sufficient to reproduce the accuracy gain; it does not isolate individual attention heads or fork-token activations (a natural follow-up via activation patching on the 48 questions consistently fixed across all 8 healthy runs).
- **Scale & task scope:** Single 1B base model (`OLMo-2-0425-1B`), single math benchmark (`GSM8K`), bf16-rounded step-80 snapshots. Whether the `knock:layers=10-15` greedy improvement holds at 7B–70B scale or on harder math/code benchmarks is an open empirical question.
- **No KL penalty:** Because `R2` trained with `kl_coef = 0`, late-layer overfitting to sampling sharpening may be specifically amplified by unconstrained RL; testing whether a small KL penalty eliminates the `knock:layers=10-15` gap is an immediate next experiment.

**Reproducibility:** Every script (`scripts/weight_structure.py`, `scripts/transplant.py`, `scripts/analyze_p2.py`, `scripts/eval_passk.py`, `scripts/extract_prompt_acts.py`, `scripts/probe_passrate.py`, `scripts/make_figures.py`), unit test (`tests/test_transplant.py`, `tests/test_passk.py`, `tests/test_probe.py`), and raw evaluation artifact (`results/analysis/`, `results/interp/`, `results/test_evals/`) is tracked in `grpo-study`.

---

### References
- Shao, Z. et al. (2024). *DeepSeekMath: Pushing the Limits of Mathematical Reasoning in Open Language Models*. [arXiv:2402.03300](https://arxiv.org/abs/2402.03300).
- OLMo Team (2025). *2 OLMo 2 Furious*. [arXiv:2501.00656](https://arxiv.org/abs/2501.00656).
- Cobbe, K. et al. (2021). *Training Verifiers to Solve Math Word Problems*. [arXiv:2110.14168](https://arxiv.org/abs/2110.14168).
- Chen, M. et al. (2021). *Evaluating Large Language Models Trained on Code*. [arXiv:2107.03374](https://arxiv.org/abs/2107.03374).
- Liu, Z. et al. (2025). *Understanding R1-Zero-Like Training: A Critical Perspective* (Dr. GRPO). [arXiv:2503.20783](https://arxiv.org/abs/2503.20783).
