# When Does GRPO Actually Improve Reasoning? Precision Traps, Group Size, and Seed Variance on a 1B Model

*Draft for [nikhilkuniyil.com](https://nikhilkuniyil.com) — awaiting author review before publishing.*

Group Relative Policy Optimization (GRPO) has become the default entry point for reinforcement learning with verifiable rewards (RLVR). Compared to PPO, it drops the learned value network entirely: for each prompt, you sample a group of $G$ completions, score them with a deterministic verifier, normalize rewards within the group, and take a policy-gradient step. On paper, the implementation looks almost trivial.

In practice, getting a clean, reproducible GRPO result on a small open base model—and understanding *what actually moves the needle* under a fixed compute budget—is full of subtle traps.

This post documents a controlled, from-scratch empirical study of GRPO on **`allenai/OLMo-2-0425-1B`** trained on **GSM8K**, run under a strict budget cap (\$50 on rented Vast.ai GPUs) and a unit-tested PyTorch harness. Three findings stood out:

1. **A subtle precision trap broke my first replication.** Running the exact nominal learning rate (`1e-5`) from a published pure-bf16 reference implementation—but with standard fp32 master weights—*hurt* greedy validation accuracy by **-4.3 to -5.6 points** while lifting sampled accuracy by **+13 to +16 points**. Pure bf16 drops `81–99%` of `1e-5` updates; fp32 master weights take a roughly 4× larger effective step. Lowering the learning rate to `3e-6` fixed the failure cleanly (`45.3% → 61.1% / 60.4%` validation greedy; `40.6% → 53.3% / 55.0%` on the untouched 1,319-question GSM8K test split).
2. **Under a fixed rollout budget (`256` rollouts/step), seed-to-seed KL drift swamps group-size differences.** Testing $G \in \{2, 4, 8, 16\}$ across two seeds each, *every* group size worked (`+11` to `+16` points greedy over base), but the spread between two seeds of the same configuration reached **5.9 points** (`G=4`: `56.9%` vs. `62.8%`). Post-hoc log analysis showed why: without a KL penalty, individual seeds can drift into high-KL, long-answer regimes even at `lr=3e-6`. My pre-registered group-size hypotheses (`H1`, `H2`) ended up **inconclusive**.
3. **GRPO expands the `pass@32` frontier rather than merely sharpening `pass@1`.** On `n=256` validation questions with `K=32` samples per prompt, GRPO lifted `pass@1` from `22.0% → 54.7%` (`+32.6` pts) and still held a **+11.3-point lead at `pass@32`** (`77.0% → 88.3%`), solving 39 questions where the base model went `0/32` (vs. 10 lost).

*(A companion post dives inside these exact same checkpoints with weight-delta geometry, causal component transplants, and linear solvability probes to answer **where** the reasoning gain actually lives inside the 1B network.)*

---

## 1. Motivation & Mathematical Intuition

In PPO, estimating token-level advantages requires a critic network $V_\phi(s)$—typically another full copy of the policy in memory, plus its optimizer states. Shao et al. (2024, *DeepSeekMath*, arXiv:2402.03300) replace that critic with an empirical Monte Carlo baseline computed across a group of $G$ completions $\{o_1, \dots, o_G\}$ sampled from the current policy $\pi_{\theta_{\text{old}}}$ for the same prompt $q$:

$$A_i = \frac{r_i - \mu_G}{\sigma_G + \epsilon}, \qquad \mu_G = \frac{1}{G}\sum_{j=1}^G r_j, \qquad \sigma_G = \sqrt{\frac{1}{G}\sum_{j=1}^G (r_j - \mu_G)^2}$$

In the strictly on-policy setting (one optimizer update per rollout batch, no KL penalty, sequence-mean aggregation), the objective reduces to a variance-reduced REINFORCE update where every completion token $t$ in rollout $i$ shares the scalar advantage $A_i$:

$$\mathcal{L}_{\text{GRPO}}(\theta) = -\frac{1}{B}\sum_{i=1}^{B} \left( \frac{1}{|o_i|} \sum_{t=1}^{|o_i|} \log \pi_\theta(o_{i,t} \mid q, o_{i,<t}) \cdot A_i \right)$$

Notice two immediate structural properties that matter when you actually train a model:

- **Zero-variance groups contribute zero gradient.** If all $G$ completions for prompt $q$ get reward `0` (too hard) or all get reward `1` (too easy), then $r_i - \mu_G = 0$ for every rollout in the group. Under a fixed rollout budget of $N = 256$ rollouts per step, you face a sharp tradeoff:
  - Small $G$ (e.g. `G=2`) sees **128 distinct prompts/step**, but most groups have zero variance (all-wrong or all-right), wasting a large fraction of rollouts.
  - Large $G$ (e.g. `G=16`) sees only **16 distinct prompts/step**, which increases the fraction of mixed-reward groups (`0.67` vs. `0.24` at `G=2`) and lowers advantage variance, at the cost of much higher prompt-sampling variance per step.
- **Per-token normalization vs. length bias.** Liu et al. (2025, *Dr. GRPO*, arXiv:2503.20783) point out that dividing by $|o_i|$ makes negative-advantage (wrong) completions incur a *smaller* per-token penalty when they are longer, creating an incentive for wrong answers to ramble. In our logs we explicitly tracked `len_correct` vs. `len_wrong` and truncation rate across every step.

---

## 2. Experimental Setup & Engineering Guardrails

Before spending money on GPUs, I pinned every source of confound I could control:

- **Model & Dataset:** `allenai/OLMo-2-0425-1B` base (OLMo 2, arXiv:2501.00656; pinned revision `a1847dff...`, Apache-2.0) and `openai/gsm8k` (Cobbe et al., 2021, arXiv:2110.14168; pinned revision `740312ad...`).
- **Splits:** Carved `6,400` train / `1,024` validation from GSM8K's training split, verifying zero overlap with the 3 few-shot prompt examples. The official **`1,319`-question GSM8K test split was held out completely and evaluated exactly once at the very end.**
- **Prompt & Strict Reward:** 3-shot `<think>...</think><answer>...</answer>` prompt template (from the MIT-licensed `Helios-YQH/llm-from-scratch` replication). Generation stops at `</answer>` (max `512` new tokens) because the base model otherwise hallucinates a follow-up `User:` turn instead of emitting EOS. Reward is strictly binary: `1.0` if the last complete `<answer>` tag parses to the gold number, `0.0` otherwise, with format adherence logged separately.
- **Evaluation Protocol:** Always report **both greedy decoding (primary)** and **one sampled draw at $T=1.0$ (secondary)** on the same questions. During training, validate on the first 256 validation questions every 10 steps; evaluate final bf16 step-80 snapshots on all **1,024 validation questions** with paired bootstrap 95% CIs and exact McNemar tests.
- **Training Recipe:** On-policy GRPO (1 update/batch), `256` rollouts/step, `80` steps (`20,480` total rollouts), $T=1.0$, no KL penalty, AdamW (`betas=(0.9, 0.999)`, `wd=0`), grad clip `1.0`, **fp32 master weights + bf16 autocast + gradient checkpointing** on rented NVIDIA CMP 170HX 64 GB GPUs (~32–36 GB peak VRAM, ~1.1–1.7 min/step).
- **Correctness-first harness:** `102+` unit tests covering advantage normalization, zero-variance rows, gradient accumulation equivalence, left-padding invariants (OLMo-2's tokenizer defaults to right-padding, which silently corrupts batched `logits[:, -1]` if unchecked), and exact checkpoint resume.

---

## 3. Result 1: The `lr=1e-5` Failure & Precision Diagnosis

My first replication (`Stage R`, `G=8`, `lr=1e-5`, 2 seeds) aimed to match the reference replication's greedy validation trajectory (`~42% → ~53%` over 80 steps). Instead, it produced a striking failure mode:

| Model (`n=1024` val) | Greedy | vs. Base (95% CI, McNemar $p$) | Sampled (`T=1`) | vs. Base |
|---|---:|---|---:|---:|
| `base` | 45.3% | — | 23.2% | — |
| `R_G8_seed0` (`lr=1e-5`) | **39.7%** | **-5.6 pts** `[-9.0, -2.2]`, $p=0.0013$ | **39.6%** | **+16.3 pts** |
| `R_G8_seed1` (`lr=1e-5`) | **41.0%** | **-4.3 pts** `[-7.7, -0.9]`, $p=0.016$ | **36.5%** | **+13.3 pts** |
| `R2_G8_seed0` (`lr=3e-6`) | **61.1%** | **+15.8 pts** `[+12.7, +18.9]`, $p < 10^{-18}$ | **53.5%** | **+30.3 pts** |
| `R2_G8_seed1` (`lr=3e-6`) | **60.4%** | **+15.1 pts** `[+11.9, +18.4]`, $p < 10^{-18}$ | **56.6%** | **+33.4 pts** |

![Diagnosing the lr=1e-5 failure vs lr=3e-6 and lr=1e-6](../results/figures/fig1_lr_diagnosis.svg)

Look at what happened at `lr=1e-5`:
- **Sampled accuracy rose `+13–16` points**, which could easily fool someone who only logged training reward or sampled validation accuracy!
- **Greedy accuracy *dropped* `-4.3` to `-5.6` points** in both seeds (`181–182` questions broken vs. `124–138` fixed). That drop was *not* primarily truncation: `171` of `181` broken answers were well-formed wrong answers.
- **Policy drift exploded immediately:** entropy collapsed from `0.60 → 0.26` after a **single** optimizer update (step 2), KL-to-base jumped to `0.44` nats by step 10 (`0.50` by step 80), and mean wrong-answer length inflated past `220` tokens.

### Why did `lr=1e-5` work in the reference code but fail in mine?

Diffing my loop line by line against the reference implementation surfaced four differences: (1) weight precision, (2) AdamW `betas=(0.9, 0.95)` vs. `(0.9, 0.999)`, (3) sample vs. population std, and (4) lenient vs. strict grader. Free re-grading ruled out the grader (`<0.5` pt difference).

The primary suspect was **weight precision**: the reference loads pure bf16 weights (`torch_dtype=bfloat16`) and runs AdamW directly on them with no fp32 master copy. A standalone check (`scripts/bf16_update_check.py`) showed that **pure bf16 rounds away `81–99%` of `lr=1e-5` parameter updates** because bf16 has only 7 mantissa bits (ULP $\approx 2^{-7} |w|$). Running the exact same nominal `lr=1e-5` with fp32 master weights delivered a vastly larger effective step size.

Two cheap 20-step pilots (`P_lr3e-6` and `P_lr1e-6`) tested the step-size diagnosis directly: both immediately eliminated the step-10 greedy dip, kept response length flat at `100–120` tokens, kept step-2 entropy healthy (`0.45–0.49`), and pushed 256-question greedy accuracy to `53.5–57.0%` by step 20. Scaling `lr=3e-6` to 80 steps (`Stage R2`) yielded **61.1% and 60.4% greedy** on all 1,024 validation questions (`227/65` and `231/76` fixed/broken).

*Honest caveat:* Because I did not spend extra GPU hours running pure-bf16 or `betas=(0.9, 0.95)` isolation controls at `lr=1e-5`, the "pure-bf16 drops updates" explanation remains a well-supported diagnosis rather than a directly ablated proof. What *is* directly proved is that `lr=1e-5` overshoots with fp32 master weights and `lr=3e-6` fixes it cleanly.

---

## 4. Result 2: Group Size $G \in \{2, 4, 8, 16\}$ Under a Fixed Rollout Budget

With a working recipe (`lr=3e-6`), I froze two hypotheses in `docs/HYPOTHESES.md` **before running Stage A**, holding total rollouts fixed at `256/step` (`256/G` prompts/step, 80 steps, 2 seeds per $G$, evaluated on all 1,024 validation questions):

- **H1:** Mean greedy accuracy at `G=2` is at least 3 points below `G=8`.
- **H2:** Mean greedy accuracy across `G=4, 8, 16` lies within a 3-point band (`max - min <= 3`).

### Measured results (`n=1024` validation)

| Group size $G$ | Prompts/step | Mixed-group frac | Greedy (seed 0, seed 1) | Greedy mean | Sampled (seed 0, seed 1) | Sampled mean |
|---:|---:|---:|---|---:|---|---:|
| `base` | — | — | — | 45.3% | — | 23.2% |
| **G=2** | 128 | 0.23–0.24 | 59.2%, 56.0% | **57.6%** | 53.6%, 48.8% | 51.2% |
| **G=4** | 64 | 0.43–0.45 | 56.9%, 62.8% | **59.9%** | 53.7%, 55.6% | 54.6% |
| **G=8** (`R2`) | 32 | 0.55–0.57 | 61.1%, 60.4% | **60.8%** | 53.5%, 56.6% | 55.1% |
| **G=16** | 16 | 0.67–0.68 | 55.5%, 57.7% | **56.6%** | 49.6%, 54.1% | 51.9% |

![Stage A group size results and KL@80 vs final greedy accuracy](../results/figures/fig2_group_size_kl.svg)

### Verdict: honest inconclusive

- **H1 (`G=2` at least 3 pts below `G=8`):** Numerically met (`60.8 - 57.6 = 3.2` pts), but only `0.2` pts past the threshold—far inside the noise (single-model SE is ~1.5 pts and seed-to-seed spread reached **5.9 pts** at `G=4`). By the pre-registered judging rule, this is **inconclusive** (leaning in the predicted direction).
- **H2 (`G=4, 8, 16` within 3 pts):** Numerically **not met** (spread `4.2` pts, with `G=16` lowest at `56.6%`). Again, with 2 seeds and a 5.9-pt seed spread, this is **not supported, inconclusive** rather than a clean refutation.

### What actually drove the 5.9-point seed spread? (Experiment F)

Looking across all 10 training logs (`scripts/analyze_logs.py`) revealed a much more useful engineering lesson than the `G` ordering itself (Figure 2B):

- **`A_G4_s0` (`56.9%` greedy)** drifted to **`KL@80 = 0.488`**, generated **`3.86M` tokens**, and inflated response lengths (`LenC=157 / LenW=226`)—landing in the exact same high-KL / long-answer regime as the failed `lr=1e-5` runs (`KL@80 = 0.504`).
- **`A_G4_s1` (`62.8%` greedy, highest run overall)** stayed at **`KL@80 = 0.158`**, generated only **`2.68M` tokens**, and kept answers crisp (`LenC=104 / LenW=162`).
- Across all 10 runs, **wrong answers consistently averaged 50–70 tokens longer than correct answers**, matching Dr. GRPO's length-bias mechanism.

**Practical takeaway:** Without a KL penalty (or length-bias fix), even a healthy learning rate (`3e-6`) has non-trivial run-to-run KL drift. Comparing RL hyperparameters on 1–2 seeds without monitoring KL-to-base is an easy way to mistake seed drift for an algorithmic win.

---

## 5. Error Analysis & Create vs. Elicit (`pass@32`)

Stratifying the 1,024 validation questions by the base model's `(greedy, sampled)` outcomes clarifies *which* problems GRPO fixes:

| Base stratum | Count | `R_lr1e-5` greedy | `R2_G8` greedy (`s0 / s1`) | Interpretation |
|---|---:|---:|---:|---|
| `HH` (base greedy ✓, sample ✓) | 180 | 75.0–77.2% | **94.4% / 91.7%** | `1e-5` broke ~24% of easy questions; `3e-6` preserved them |
| `HL` (base greedy ✓, sample ✗) | 284 | 50.4–52.1% | **80.6% / 78.5%** | `1e-5` broke ~49%; `3e-6` preserved ~80% |
| `LH` (base greedy ✗, sample ✓) | 58 | 50.0–53.4% | **62.1% / 72.4%** | Classic sharpening: base could sample it, GRPO makes it greedy |
| `LL` (base greedy ✗, sample ✗) | 502 | 18.9–21.3% | **38.0% / 37.6%** | ~190 questions fixed where base failed both greedy & 1-shot sample |

Across all 8 healthy `lr=3e-6` runs, pairwise Jaccard overlap of fixed questions is **0.43–0.49** (across both seeds and different group sizes), compared to `0.33` against the failed `lr=1e-5` run; `48` of the `560` base-wrong questions are fixed by all 8 healthy runs.

To test whether GRPO merely sharpens `pass@1` onto paths the base model already visits—or actually expands the reachable frontier—I evaluated unbiased **`pass@k`** (Chen et al., 2021, arXiv:2107.03374) with `K=32` samples per question on the first `256` validation questions (`T=1.0`):

![P7 unbiased pass@k frontier for base vs R2_seed0](../results/figures/fig3_passk_frontier.svg)

- **`pass@1`:** `22.0% → 54.7%` (**+32.6 pts**)
- **`pass@8`:** `58.9% → 79.1%` (**+20.2 pts**)
- **`pass@32`:** `77.0% → 88.3%` (**+11.3 pts**)
- Per question: **214 / 256** improved in pass rate (only 16 worsened, 26 tied). **39 questions** where `base` went `0/32` were solved by `R2_seed0` (top counts: `29/32, 25/32, 18/32, 18/32`), vs. **10** lost (`base > 0, R2 = 0`).

*Proportional interpretation:* Going `0/32` on `base` only upper-bounds $p_{\text{base}} \lesssim 9\%$ at 95% confidence—it does not prove $p_{\text{base}} = 0$. So this is not a claim that GRPO invents brand-new mathematics out of thin air; it *is* clear evidence that on this 1B model, GRPO strongly amplifies low-probability reasoning paths and pushes the `pass@32` frontier up by `+11.3` points rather than sacrificing multi-sample diversity.

---

## 6. Final Held-Out Test Split Verification (`n=1,319`)

After freezing all analysis, I ran a **single, one-time evaluation** on the untouched `1,319`-question GSM8K test split (`batch=64`, strict `<answer>` grader):

| Model | Test Greedy (`n=1319`) | Paired Δ vs. Base (95% CI, McNemar $p$) | Test Sampled (`T=1`) | Greedy Trunc / Mean Len |
|---|---:|---|---:|---:|
| `base` | **40.64%** | — | 21.38% | 1.9% / 99.8 |
| `R2_seed0` (`lr=3e-6, G=8`) | **53.30%** | **+12.66 pts** `[+10.08, +15.39]`, $p = 9.5 \times 10^{-20}$ | **48.98%** | 2.7% / 126.9 |
| `R2_seed1` (`lr=3e-6, G=8`) | **55.04%** | **+14.40 pts** `[+11.68, +17.29]`, $p = 1.1 \times 10^{-22}$ | **51.02%** | 4.3% / 187.8 |

*(Note: The base test score of `40.64%` greedy / `21.38%` sampled aligns closely with the reference replication's `42.3% / 21.4%` once accounting for our stricter grader; the ~4.7-point offset between our validation split and the official test split is simply dataset split difficulty.)*

---

## 7. Limitations & Practical Takeaways for MLEs

**Limitations:**
- Single model family and scale (`OLMo-2-0425-1B`), single math benchmark (`GSM8K`), 80 training steps, strictly on-policy (1 update/batch).
- Two seeds per group size in Stage A were insufficient to resolve ~3-point differences given ~6-point seed variance.
- No KL-penalty sweep or Dr. GRPO length-normalization ablation was run; the pure-bf16 update-dropping diagnosis was verified via standalone weight-update checks rather than a full pure-bf16 GPU rerun.

**Practical takeaways:**
1. **Never copy a learning rate across weight precisions.** Pure-bf16 training silently acts as a massive effective learning-rate damper; switching to fp32 master weights requires scaling `lr` down (~3× here) and watching **both** greedy accuracy and step-2 entropy/KL.
2. **Always log greedy and sampled accuracy separately.** Overshooting `lr=1e-5` looked like a `+16`-point win on sampled accuracy while actively destroying greedy reasoning (`-5.6` pts).
3. **Track KL-to-base and `len_wrong` vs. `len_correct` on every run.** Even without a KL penalty, KL drift is the single cleanest early warning that a seed is going off the rails.
4. **Don't over-optimize $G$ on 1–2 seeds.** Under a fixed rollout budget, `G=4` and `G=8` are solid defaults, and stabilizing variance (KL regularization, Dr. GRPO length debiasing, or more seeds) matters more than tuning $G$.

**Reproducibility:** All configs, pinned revisions (`OLMo-2-0425-1B` rev `a1847dff...`, `GSM8K` rev `740312ad...`), raw training logs (`results/raw/`), per-question validation/test evaluations (`results/evals/`, `results/test_evals/`), and figure-generation code (`scripts/make_figures.py`) are tracked in the `grpo-study` repository.

**Next:** In Part 2 (*What Does GRPO Actually Change Inside a 1B Language Model?*), I dissect these exact `R2` checkpoints with weight-delta geometry, causal component transplants, and linear solvability probes—including a surprising finding where **reverting the last 6 layers to base weights *beats* the full GRPO checkpoint on both validation and the untouched test split**.

---

### References
- Shao, Z. et al. (2024). *DeepSeekMath: Pushing the Limits of Mathematical Reasoning in Open Language Models*. [arXiv:2402.03300](https://arxiv.org/abs/2402.03300).
- OLMo Team (2025). *2 OLMo 2 Furious*. [arXiv:2501.00656](https://arxiv.org/abs/2501.00656).
- Cobbe, K. et al. (2021). *Training Verifiers to Solve Math Word Problems*. [arXiv:2110.14168](https://arxiv.org/abs/2110.14168).
- Chen, M. et al. (2021). *Evaluating Large Language Models Trained on Code*. [arXiv:2107.03374](https://arxiv.org/abs/2107.03374).
- Liu, Z. et al. (2025). *Understanding R1-Zero-Like Training: A Critical Perspective* (Dr. GRPO). [arXiv:2503.20783](https://arxiv.org/abs/2503.20783).
