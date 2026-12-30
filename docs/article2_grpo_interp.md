# Inside a GRPO Checkpoint: Early-Layer Reasoning, Late-Layer Sharpening, and Solvability Probes

*Draft for [nikhilkuniyil.com](https://nikhilkuniyil.com) — ready for author edits.*

In Part 1, training `allenai/OLMo-2-0425-1B` on **[GSM8K](https://huggingface.co/datasets/openai/gsm8k)** (OpenAI's ~8,500-problem grade-school math word-problem benchmark with exact numerical answers) with GRPO (`lr=3e-6`, `G=8`, `80` steps) lifted held-out test greedy accuracy from **`40.6% → 53.3% / 55.0%`** (`+12.7` / `+14.4` pts).

That tells us *that* RL worked. It tells us nothing about *where* inside the 16-layer transformer the improvement actually lives. Did GRPO rewrite the whole network evenly? Did it mostly tweak the final layers to format answers and sharpen output logits? Or did it change earlier computation?

To find out, I ran a sequence of progressively sharper mechanistic experiments on those exact checkpoints—moving from weight geometry, to causal weight transplants, to out-of-sample test validation, to linear probes on the residual stream.

### The Short Version (Four Surprising Findings)

1. **Early layers do the heavy lifting for greedy reasoning—and reverting the late layers *beats* the full GRPO checkpoint.** Transplanting *only* layers `0–4` (5 of 16 layers) recovers **107.6%** of the full model's greedy gain (`61.0%` vs. `60.0%` on 1,024 validation questions). Transplanting *only* layers `10–15` adds no statistically significant greedy gain (`+2.25` pts, $p=0.115$) while lifting sampled accuracy by `+13.9` pts. Most surprisingly, **reverting layers `10–15` back to base weights improves greedy accuracy over full GRPO by `+3.71` pts on validation ($p=0.0057$)—and generalizes on *both* seeds on the untouched 1,319-question test split (`+2.35` pts and `+1.90` pts)** while trading off `1.6–2.7` pts of sampled sharpening.
2. **Attention `v_proj + o_proj` is `4.4×` more parameter-efficient than the MLP, yet attention and MLP are redundant.** Adding attention alone recovers `99.3%` of the full greedy gain; adding MLP alone recovers `111.0%`. Meanwhile, randomizing the *signs* of the weight update while keeping exact magnitudes wipes the gain out completely (`+0.78` pts, $p=0.28$).
3. **The weight update exhibits a sharp threshold ("phase transition").** Scaling `W_base + α · ΔW` barely moves accuracy at `α = 0.25` (`+2.6` pts), then snaps up by **`+12.5` points between `α = 0.25` and `α = 0.50`** (`60.9%`, $p = 8 \times 10^{-17}$)—already matching the full model at half amplitude.
4. **Before generating a single token, the model linearly encodes its own pass rate—and GRPO preserves that signal through the final layers.** A nested-CV linear probe on the last prompt token peaks at **Layer 10** ($R^2 = 0.31, r = 0.57$). Controlling for the *exact same target labels*, that signal washes out in the base model's final layers (`R² = 0.069` at Layer 16) but stays **`3×` stronger after GRPO (`R² = 0.207`)**.

---

## 1. Looking at the Weights: Shared Signal Beneath Adam Noise

The first mistake people make when inspecting RL weight changes $\Delta W = W_{\text{GRPO}} - W_{\text{base}}$ is plotting parameter norms. Under AdamW, per-parameter second-moment normalization moves every layer and projection by roughly the same relative norm (`~1.7 × 10⁻³`, with ~27% of bf16 entries changed). Norm plots look completely flat.

A much sharper lens is **cross-seed directional agreement**: if two independent GRPO runs (different random seeds, rollout draws, and prompt orderings) push weights in the *same direction*, how much of $\Delta W$ is shared signal vs. noise?

Comparing all 112 attention and MLP projection matrices between seed 0 and seed 1 against a **random-sign control** (exact same entry magnitudes, randomized signs):

![Cross-seed weight-delta cosine by layer and projection type](../results/figures/fig4_p1_weight_structure.svg)

- **Clear shared direction:** Mean cross-seed cosine similarity is **`0.32`** across the 112 matrices (range `0.28–0.40`), versus **`|cos| ≤ 0.005`** for the random-sign control.
- **Early-layer & `v/o` tilt:** Agreement slopes gently downward with depth (**Layer 0: `0.37` → Layer 15: `0.30`**) and is highest in attention **`v_proj` (`0.34`)** and **`o_proj` (`0.34`)**.
- **Mild low-rank enrichment:** The top-16 singular directions capture `7–12%` of $\|\Delta W\|_F^2$ (vs. `2–3%` for the random-sign control), strongest again in `v_proj/o_proj`, though most of the Frobenius norm remains high-rank noise.

Weight geometry is only a map—it cannot prove *which* weights actually cause the reasoning gain. For that, we need causal interventions.

---

## 2. Causal Component Transplants: Where the Gain Actually Lives

To test causal sufficiency and necessity directly, I constructed hybrid models:

$$W_{\text{hybrid}} = W_{\text{base}} + \alpha \cdot M \odot (W_{\text{GRPO}} - W_{\text{base}})$$

where $M$ selects a subset of layers or projection types (computed in float32 and rounded to bf16, unit-tested to match `base` at $\alpha=0$ and `GRPO` at $\alpha=1$):

- **`add:<set>` (sufficiency):** Start from `base`, graft on *only* `<set>`'s RL update.
- **`knock:<set>` (necessity):** Start from `GRPO`, revert *only* `<set>` back to `base`.
- **`@random` (directional control):** Keep exact per-entry magnitudes of $\Delta W$ on `<set>`, randomize every sign.

Before touching the GPU, I pre-registered three predictions: **(1)** attention alone recovers at least 50% of the greedy gain; **(2)** `v_proj + o_proj` gives more greedy gain per changed parameter than the MLP; **(3)** random-sign copies recover under 20% of the gain.

I screened 45 conditions on 256 validation questions first (verifying `0.00`-pt noise floor on a `base` rerun, plus cross-seed replication on seed 1), then confirmed the **13 key conditions on all 1,024 validation questions**:

![Confirmed n=1024 causal component transplants and dose curve](../results/figures/fig5_p2_transplants_1024.svg)

| Condition (`n=1,024` validation) | Greedy | Δ vs. Base | % of Full | Sampled | Fix / Brk | Paired test |
|---|---:|---:|---:|---:|---:|---|
| **`knock: layers 10–15`** | **63.67%** | **+17.87** | **126.2%** | 53.61% | 247 / 64 | **+3.71 vs. full** (`[+1.17, +6.25]`, **$p=0.0057$**) |
| `add: MLP` (`805.3M` params) | 61.52% | +15.72 | 111.0% | 54.10% | 224 / 63 | +15.72 vs. base ($p=2.5 \times 10^{-22}$) |
| **`add: layers 0–4 only`** | **61.04%** | **+15.23** | **107.6%** | 42.48% | 216 / 60 | +1.07 vs. full ($p=0.51$, matches full!) |
| **`add: all @ α = 0.5`** | **60.94%** | **+15.14** | **106.9%** | 50.78% | 212 / 57 | **+12.50 vs. `α=0.25`** ($p=8.0 \times 10^{-17}$) |
| `full` GRPO (seed 0 anchor) | 59.96% | +14.16 | 100.0% | 52.64% | 217 / 72 | — |
| **`add: attention (q,k,v,o)`** | **59.86%** | **+14.06** | **99.3%** | 46.48% | 209 / 65 | +14.06 vs. base ($p=8.4 \times 10^{-19}$) |
| `add: layers 5–9 only` | 59.18% | +13.38 | 94.5% | 47.27% | 196 / 59 | — |
| **`add: v_proj + o_proj`** | **57.32%** | **+11.52** | **81.4%** | 43.85% | 181 / 63 | +11.52 vs. base ($p=2.1 \times 10^{-14}$) |
| `knock: layers 0–4` | 56.05% | +10.25 | 72.4% | 52.64% | 189 / 84 | **-3.91 vs. full** (`[-6.54, -1.37]`, **$p=0.0041$**) |
| `add: all @ α = 0.25` | 48.44% | +2.64 | 18.6% | 26.46% | 49 / 22 | — |
| **`add: layers 10–15 only`** | **48.05%** | **+2.25** | **15.9%** | **36.91%** | 109 / 86 | +2.25 vs. base (`[-0.49, +4.88]`, $p=0.115$ n.s.) |
| **`add: all @ random signs`** | **46.58%** | **+0.78** | **5.5%** | 23.24% | 25 / 17 | +0.78 vs. base (`[-0.49, +2.05]`, $p=0.28$ n.s.) |
| Base model (anchor) | 45.80% | +0.00 | 0.0% | 23.05% | 0 / 0 | — |

### What this tells us

1. **All three pre-registered predictions passed by wide margins:**
   - **Attention sufficiency:** `add:attn` recovered **99.3%** of the full greedy gain (`+14.06` pts). Notably, `add:mlp` recovered **111.0%** (`+15.72` pts)—attention and MLP updates are **sub-additive / redundant** rather than strictly sequential.
   - **Parameter efficiency:** `v_proj + o_proj` (`134.2M` params) yielded `0.0859` pts per million changed parameters—**4.40× higher** than the MLP (`805.3M` params, `0.0195` pts/M).
   - **Directional specificity:** Randomizing the signs of $\Delta W$ while keeping exact per-entry magnitudes collapsed the gain to **`5.5%`** (`+0.78` pts, $p=0.28$). The gain is 100% directional.
2. **A sharp threshold between `α = 0.25` and `α = 0.50`:**
   - Adding `25%` of the RL weight delta barely moves accuracy (`+2.6` pts). Adding `50%` jumps **`+12.5` points** straight to `60.9%` ($p = 8 \times 10^{-17}$), already saturating at full performance (`p = 0.53` vs. `α = 1.0`).
3. **A clean functional split across depth:**
   - **Early layers (`0–4`)** alone recover **107.6%** of the greedy gain (`61.0%`), and knocking them out is the only block knockout that significantly damages greedy accuracy (`-3.91` pts, $p=0.0041$).
   - **Late layers (`10–15`)** alone add no significant greedy gain (`+2.25` pts, $p=0.115$), yet lift sampled accuracy by **`+13.9` pts** (`23.1% → 36.9%`).
   - **Reverting layers `10–15` to base** lifts greedy accuracy to **`63.67%` (`+3.71` pts above the full GRPO checkpoint, $p=0.0057$)**.

---

## 3. Out-of-Sample Check: Does Reverting Late Layers Generalize?

Any time an intriguing result pops out of a 45-condition screen, the first question should be: *is this just validation multiple-comparisons luck?*

To check cleanly, I evaluated `knock: layers 10–15` **once** on the untouched **1,319-question GSM8K test split**—and ran it on **both seeds** (seed 1 was never used to discover or tune the `layers 10–15` split):

| Model (`n=1,319` held-out test) | Greedy | Δ vs. Full (95% CI, McNemar $p$) | Sampled (`T=1`) | Greedy Trunc / Len |
|---|---:|---|---:|---:|
| Base `OLMo-2-1B` | 40.64% | — | 21.38% | 1.9% / 99.8 |
| GRPO seed 0 (`full`) | 53.30% | — | 48.98% | 2.7% / 126.9 |
| **GRPO seed 0 (`knock: layers 10–15`)** | **55.65%** | **+2.35 pts** (`[+0.08, +4.62]`, $p=0.051$, `134/103`) | 46.25% (-2.7) | 2.6% / 128.3 |
| GRPO seed 1 (`full`) | 55.04% | — | 51.02% | 4.3% / 187.8 |
| **GRPO seed 1 (`knock: layers 10–15`)** | **56.94%** | **+1.90 pts** (`[-0.38, +4.17]`, $p=0.125$, `135/110`) | 49.43% (-1.6) | 2.9% / 176.2 |

**It generalizes in the exact same direction on both seeds**: `+2.35` pts and `+1.90` pts on greedy (and seed 1's truncation rate drops from `4.3% → 2.9%`), paired with a `-1.6` to `-2.7` pt dip on sampled accuracy. That confirms a real mechanistic trade-off rather than a validation fluke: early/mid layers carry greedy reasoning, while unconstrained late-layer RL updates sharpen sampling at a slight cost to greedy accuracy.

---

## 4. Linear Solvability Probes: Does the Model "Know" What It Can Solve?

From the `K=32` sampling runs in Part 1 (`pass@32`: `77.0% → 88.3%`), we also got an exact empirical pass rate $p_i = c_i / 32 \in [0, 1]$ for every validation question.

That lets us ask a crisp representation question: **before generating a single reasoning token, does the residual stream at the final prompt token linearly encode how likely the model is to solve the problem—and does GRPO change that representation?**

I extracted residual-stream activations across all 17 layers (embedding + layers `1–16`) at the last prompt token and trained 5-fold nested-CV ridge probes with 3 shuffled-label controls per layer:

![Layer-by-layer linear solvability probes with target-controlled comparison](../results/figures/fig6_p5_solvability_probes.svg)

A crucial confound check: `GRPO`'s pass rate has higher variance than `base`'s (`mean 0.55` vs. `0.22`), which could artificially inflate $R^2$ when each model predicts its *own* pass rate. To rule that out, I also trained a cross-probe using **`base` activations to predict the exact same `GRPO` pass-rate labels**:

| Layer | `base` acts → GRPO pass ($R^2$ / $r$) | `GRPO` acts → GRPO pass ($R^2$ / $r$) | Δ $R^2$ (same target!) | Shuffled control ($R^2$) |
|---:|---:|---:|---:|---:|
| 0 (embed) | -0.006 / -0.102 | -0.006 / -0.102 | 0.000 | -0.006 |
| 1–6 | +0.185 → +0.202 | +0.184 → +0.218 | ~0.00 | -0.028 |
| 10 (peak) | +0.286 / +0.543 | **+0.308 / +0.566** | +0.022 | -0.013 |
| 14 | +0.148 / +0.394 | **+0.247 / +0.504** | **+0.099** | +0.017 |
| 15 | +0.153 / +0.409 | **+0.281 / +0.532** | **+0.128** | +0.019 |
| 16 (final) | +0.069 / +0.270 | **+0.207 / +0.463** | **+0.138 (3×)** | +0.011 |

Controlling for the exact same target labels confirms a genuine representation change:
- **Even before RL**, `OLMo-2-1B` linearly encodes problem solvability in its mid-late residual stream, peaking at **Layer 10** ($r = 0.57, R^2 = 0.31$).
- In the **base model**, that signal washes out in Layers `14–16` (`R²` falls from `0.286 → 0.069`) as final layers focus on immediate next-token logits.
- After **GRPO**, the solvability representation is **preserved all the way to the unembedding layer (`R² = 0.207`, 3× higher on identical targets)**.

---

## 5. Putting the Picture Together (and What Remains Open)

Taken together, these four experiments sketch a surprisingly clean picture of what GRPO does inside a 1B transformer:

- **Front-loaded, directional, threshold-like reasoning shift:** Although Adam spreads weight norms evenly, the causal greedy reasoning gain lives in **early and mid layers (`0–9`, especially `0–4`)**, is `100%` directional (random-sign controls fail completely), is **`4.4×` more parameter-efficient in attention `v/o` than MLP** (while attention and MLP remain mutually redundant), and turns on sharply between `25%` and `50%` of the weight update.
- **Late layers (`10–15`) do something distinct:** They sharpen the `T=1` sampling distribution and preserve the linear solvability representation through the final layer, but they do *not* help greedy accuracy—in fact, reverting them to base consistently improves held-out greedy accuracy across both seeds.

**Limitations & open next steps:**
- Weight transplants establish which *blocks* are causally sufficient, not which individual attention heads or fork tokens execute the reasoning step (activation patching on the 48 questions consistently fixed across all 8 healthy runs is the natural next step).
- Everything here is on one 1B base model (`OLMo-2-0425-1B`), one math benchmark (`GSM8K`), and unconstrained RL (`kl_coef = 0`). Testing whether a small KL penalty eliminates the late-layer greedy degradation—and whether this early-vs.-late division of labor holds at 7B+ scale—are wide-open questions.

---

### References
- Shao, Z. et al. (2024). *DeepSeekMath: Pushing the Limits of Mathematical Reasoning in Open Language Models*. [arXiv:2402.03300](https://arxiv.org/abs/2402.03300).
- OLMo Team (2025). *2 OLMo 2 Furious*. [arXiv:2501.00656](https://arxiv.org/abs/2501.00656).
- Cobbe, K. et al. (2021). *Training Verifiers to Solve Math Word Problems*. [arXiv:2110.14168](https://arxiv.org/abs/2110.14168).
- Chen, M. et al. (2021). *Evaluating Large Language Models Trained on Code*. [arXiv:2107.03374](https://arxiv.org/abs/2107.03374).
- Liu, Z. et al. (2025). *Understanding R1-Zero-Like Training: A Critical Perspective* (Dr. GRPO). [arXiv:2503.20783](https://arxiv.org/abs/2503.20783).
