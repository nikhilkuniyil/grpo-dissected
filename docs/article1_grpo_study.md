# What Actually Breaks (and What Matters) When You Train GRPO From Scratch

*Draft for [nikhilkuniyil.com](https://nikhilkuniyil.com) — ready for author edits.*

If you read the GRPO paper (Shao et al., 2024), the algorithm feels almost suspiciously simple. Drop PPO's critic network. For every prompt, sample $G$ completions, check them with a deterministic verifier, normalize the rewards within each group, and take a policy-gradient step. You can write the core loss in thirty lines of PyTorch.

Then you actually run it on a 1B base model—and watch your greedy accuracy *drop* while your training reward climbs.

This post is a practical, from-scratch empirical study of **Group Relative Policy Optimization (GRPO)** on `allenai/OLMo-2-0425-1B` trained on **[GSM8K](https://huggingface.co/datasets/openai/gsm8k)** (OpenAI's benchmark of ~8,500 grade-school math word problems requiring 2–8 arithmetic steps and ending in a single verifiable number), built under a strict \$50 rented-GPU budget. Rather than presenting a sanitized "here is my winning curve" tutorial, I want to walk through the three things that actually surprised me when I ran controlled experiments—and the concrete rules of thumb I'd now follow on any GRPO run.

### The Short Version (Four Takeaways)

1. **Weight precision silently changes your effective learning rate—and sampled accuracy can hide a broken run.** Copying `lr=1e-5` from a pure-bf16 reference recipe into standard fp32-master-weight training *hurt* greedy accuracy by **-4.3 to -5.6 points** while lifting sampled accuracy by **+13 to +16 points**. Dropping to `lr=3e-6` fixed it cleanly: **`40.6% → 53.3% / 55.0%` greedy** (`+12.7` / `+14.4` pts) and **`21.4% → 49.0% / 51.0%` sampled** on the untouched 1,319-question GSM8K test set.
2. **Under a fixed rollout budget, seed-level KL drift swamps group size ($G$).** Testing $G \in \{2, 4, 8, 16\}$ at 256 rollouts/step, *every* group size lifted greedy accuracy by `+11` to `+16` points. Yet two seeds of the exact same `G=4` config swung by **5.9 points (`56.9%` vs. `62.8%`)**—driven by one seed drifting to high KL (`0.49` nats) and rambling completions.
3. **Wrong answers consistently ramble (+50–70 tokens longer than right answers in every single run).** Tracking the gap between correct and wrong completion lengths is a fast, free early-warning signal for policy drift.
4. **GRPO doesn't just sharpen `pass@1`—it lifts the `pass@32` frontier by +11.3 points (`77.0% → 88.3%`).** On this 1B model, RLVR expands multi-sample reach rather than collapsing diversity.

*(In Part 2, I open up these exact same checkpoints with weight-delta geometry, causal layer/component transplants, and linear probes—including a surprising result where reverting the last 6 layers to base weights actually **beats** the full GRPO checkpoint on the held-out test set.)*

---

## 1. How GRPO Works—and the Budget Tradeoff You Actually Face

In standard PPO, you maintain a separate value network $V_\phi(s)$ to estimate a baseline for advantage computation—doubling your model memory and optimizer states. GRPO replaces that learned critic with an empirical group baseline. For a prompt $q$, you sample $G$ completions $\{o_1, \dots, o_G\}$ from the current policy, score each with a verifier $r_i \in \{0, 1\}$, and compute a standardized group-relative advantage:

$$A_i = \frac{r_i - \mu_G}{\sigma_G + \epsilon}, \qquad \mu_G = \frac{1}{G}\sum_{j=1}^G r_j, \qquad \sigma_G = \sqrt{\frac{1}{G}\sum_{j=1}^G (r_j - \mu_G)^2}$$

When you train strictly on-policy (one optimizer step per rollout batch, no KL penalty, sequence-mean aggregation), the loss is just a variance-reduced policy gradient where every token $t$ in completion $i$ gets weighted by $A_i$:

$$\mathcal{L}(\theta) = -\frac{1}{B}\sum_{i=1}^{B} \left( \frac{1}{|o_i|} \sum_{t=1}^{|o_i|} \log \pi_\theta(o_{i,t} \mid q, o_{i,<t}) \cdot A_i \right)$$

Two subtle mechanics immediately matter once you start training:

- **Zero-variance groups produce zero gradient.** If all $G$ samples for a prompt are wrong (or all are right), $r_i - \mu_G = 0$, so that entire group contributes nothing to the update. Under a fixed rollout budget of `256` rollouts per step, you face a real tradeoff:
  - Small $G$ (`G=2`) shows the model **128 distinct prompts per step**, but only ~24% of groups have mixed rewards.
  - Large $G$ (`G=16`) raises the mixed-reward rate to ~67%, but shrinks each step to just **16 prompts**.
- **Dividing by $|o_i|$ creates a length bias on wrong answers.** As Liu et al. (2025, *Dr. GRPO*) showed, dividing by sequence length means longer *incorrect* rollouts (`A_i < 0`) receive a smaller per-token penalty than short incorrect ones—quietly encouraging the model to ramble when it's stuck.

---

## 2. The Experimental Setup (Kept Deliberately Strict)

To make sure any difference I measured was real and not an evaluation artifact, I pinned everything upfront:

- **Model & data:** `allenai/OLMo-2-0425-1B` base (OLMo 2, 2025) and `openai/gsm8k` (Cobbe et al., 2021), split into `6,400` train / `1,024` validation (carved from train, zero overlap with few-shot examples). The official **`1,319`-question GSM8K test split stayed completely untouched until the very end.**
- **Prompt & strict verifier:** 3-shot `<think>...</think><answer>...</answer>` prompt, stopping generation at `</answer>` (max `512` new tokens, since the base model otherwise hallucinates a follow-up `User:` turn instead of emitting EOS). Reward is strictly binary: `1.0` if the last complete `<answer>` tag parses to the gold number, `0.0` otherwise.
- **Two decoding modes, always reported together:** Greedy decoding (primary) and one sampled draw at $T=1.0$ (secondary).
- **Training harness:** On-policy GRPO, `256` rollouts/step, `80` steps (`20,480` total rollouts), $T=1.0$, no KL penalty, AdamW (`betas=(0.9, 0.999)`, `wd=0`), grad clip `1.0`, **fp32 master weights + bf16 autocast + gradient checkpointing** on rented 64 GB GPUs (~1.1–1.7 min/step), backed by 100+ unit tests (including left-padding invariants—OLMo-2 defaults to right-padding, which silently corrupts batched generation if you forget to override it).

---

## 3. Lesson 1: The Precision Learning-Rate Trap (and How Sampled Accuracy Lies)

My first goal was a clean baseline replication at `G=8, lr=1e-5`—matching the nominal learning rate of a published OLMo-2-1B GRPO recipe that reported greedy accuracy climbing from `~42% → ~53%`.

Instead, **both seeds failed on greedy accuracy—while looking like a huge success on sampled accuracy**:

| Model (`n=1,024` validation) | Greedy | vs. Base (95% CI, McNemar $p$) | Sampled (`T=1`) | vs. Base |
|---|---:|---|---:|---:|
| Base `OLMo-2-1B` | 45.3% | — | 23.2% | — |
| `lr=1e-5` (seed 0) | **39.7%** | **-5.6 pts** `[-9.0, -2.2]`, $p=0.0013$ | **39.6%** | **+16.3 pts** |
| `lr=1e-5` (seed 1) | **41.0%** | **-4.3 pts** `[-7.7, -0.9]`, $p=0.016$ | **36.5%** | **+13.3 pts** |
| `lr=3e-6` (seed 0) | **61.1%** | **+15.8 pts** `[+12.7, +18.9]`, $p < 10^{-18}$ | **53.5%** | **+30.3 pts** |
| `lr=3e-6` (seed 1) | **60.4%** | **+15.1 pts** `[+11.9, +18.4]`, $p < 10^{-18}$ | **56.6%** | **+33.4 pts** |

![Diagnosing the lr=1e-5 failure vs lr=3e-6 and lr=1e-6](../results/figures/fig1_lr_diagnosis.svg)

Look at Figure 1. At `lr=1e-5`, training reward and sampled accuracy climbed cleanly (`+13–16` pts). If I had only logged training reward or sampled eval—which many minimal RL scripts do—I would have shipped a broken model. Meanwhile, **greedy accuracy dropped 4–6 points**, breaking `181` questions the base model originally got right (`171` of them well-formed wrong answers, not truncations).

The diagnostics screamed overshoot immediately:
- Token entropy collapsed from **`0.60 → 0.26` after a single optimizer step** (step 2).
- KL divergence from the frozen base model shot to **`0.44` nats by step 10** (`0.50` by step 80).
- Wrong-answer lengths ballooned past `220` tokens.

### What caused it?

Diffing my training loop against the reference code revealed one huge mismatch: the reference loads **pure bf16 weights** (`torch_dtype=bfloat16`) and runs AdamW directly on them with no fp32 master copy.

Bfloat16 only has 7 mantissa bits (ULP $\approx 2^{-7} |w|$). When I ran a standalone weight-update check (`scripts/bf16_update_check.py`), **pure bf16 rounded away `81–99%` of `lr=1e-5` Adam updates to zero**. That means the reference's nominal `1e-5` was silently acting like a much smaller effective learning rate. When I ran the *same* `1e-5` with proper fp32 master weights, my policy took a roughly 4× larger effective step and blew past the stable region on step 1.

Two cheap 20-step pilots at `lr=3e-6` and `lr=1e-6` confirmed the diagnosis immediately: both erased the step-10 greedy dip, kept response length flat around `100–120` tokens, and kept step-2 entropy healthy (`0.45–0.49`). Running `lr=3e-6` to 80 steps delivered **61.1% and 60.4% greedy** on validation (`+15.8` / `+15.1` pts over base) and **53.5% / 56.6% sampled** (`+30–33` pts).

*(Honest caveat: I didn't spend extra GPU hours running a pure-bf16 rerun at `1e-5` or isolating `betas=(0.9, 0.95)`, so "bf16 update dropping" is a strongly supported diagnosis rather than a directly ablated proof. What is directly proved is that `1e-5` overshoots with fp32 master weights and `3e-6` fixes it.)*

---

## 4. Lesson 2: Group Size Matters Less Than Seed-Level KL Drift

With a working recipe (`lr=3e-6`), I ran the main controlled question: **holding total rollouts fixed at 256 per step, how does group size $G \in \{2, 4, 8, 16\}$ affect reasoning accuracy?**

Before launching any run, I pre-registered two hypotheses: that `G=2` would trail `G=8` by at least 3 points (too many zero-variance groups), and that `G=4, 8, 16` would all land within a 3-point band. Here are all 8 runs on the 1,024-question validation set:

| Group size $G$ | Prompts / step | Mixed-reward groups | Greedy (seed 0, seed 1) | Greedy mean | Sampled mean |
|---:|---:|---:|---|---:|---:|
| Base model | — | — | — | 45.3% | 23.2% |
| **G=2** | 128 | 23–24% | 59.2%, 56.0% | **57.6%** | 51.2% |
| **G=4** | 64 | 43–45% | 56.9%, 62.8% | **59.9%** | 54.6% |
| **G=8** | 32 | 55–57% | 61.1%, 60.4% | **60.8%** | 55.1% |
| **G=16** | 16 | 67–68% | 55.5%, 57.7% | **56.6%** | 51.9% |

![Group size G results and KL@80 vs final greedy accuracy](../results/figures/fig2_group_size_kl.svg)

At first glance, `G=8` (`60.8%`) edges out `G=2` (`57.6%`) and `G=16` (`56.6%`). **Look closer at `G=4`:** seed 0 scored `56.9%` while seed 1 scored `62.8%`—a **5.9-point gap between two seeds of the exact same configuration**, larger than the spread across all four group sizes! Both pre-registered hypotheses are therefore **inconclusive** with two seeds: every group size works (`+11` to `+16` pts over base), and the ordering between them is buried in seed variance.

### Why did two identical `G=4` runs differ by 5.9 points?

Plotting final step-80 KL-to-base against final greedy accuracy across all 10 runs (Figure 2B) explained the spread immediately:

- **`G=4` seed 0 (`56.9%`)** drifted to **`KL = 0.488` nats**, generated **`3.86M` tokens** over 80 steps, and inflated answer length (`157` tokens on correct answers, `226` on wrong ones)—essentially slipping into the same high-KL regime as the failed `lr=1e-5` runs (`KL = 0.504`).
- **`G=4` seed 1 (`62.8%`, best run overall)** stayed at **`KL = 0.158` nats**, generated **`2.68M` tokens**, and kept answers concise (`104` correct / `162` wrong).

And across **every single one of the 10 runs**, wrong completions averaged **50–70 tokens longer** than correct completions—matching the Dr. GRPO length-bias pathology in plain sight.

**The takeaway for practitioners:** Without a KL penalty (or length-bias correction), even a well-tuned learning rate has enough run-to-run KL drift to swing final accuracy by 5–6 points. If you run a 1-seed RL ablation and celebrate a 3-point win from tweaking $G$, you are very likely just measuring KL luck.

---

## 5. Lesson 3: GRPO Expands the `pass@32` Frontier (Not Just `pass@1`)

A common critique of RLVR is that it only sharpens `pass@1`—concentrating probability mass onto reasoning paths the base model already knew—while leaving `pass@k` flat or worse at larger $k$.

To test that directly, I sampled `K=32` independent completions per prompt (`T=1.0`, strict grader) on `256` validation questions for both the base model and our `lr=3e-6, G=8` (seed 0) checkpoint, and computed the unbiased `pass@k` estimator (Chen et al., 2021):

![Unbiased pass@k frontier for base vs GRPO](../results/figures/fig3_passk_frontier.svg)

- **`pass@1`:** `22.0% → 54.7%` (**+32.6 pts**)
- **`pass@8`:** `58.9% → 79.1%` (**+20.2 pts**)
- **`pass@32`:** `77.0% → 88.3%` (**+11.3 pts**)

Per question, **214 of 256** problems improved in pass rate (only 16 worsened, 26 tied). Even more striking: **39 questions** where the base model went **`0/32`** were solved by the GRPO model (with top counts of `29/32`, `25/32`, `18/32`, and `18/32`), versus only **10** questions going the other way.

*(Keep the conclusion proportional: `0/32` on the base model only bounds $p_{\text{base}} \lesssim 9\%$ at 95% confidence, not $p_{\text{base}} = 0$. This doesn't prove GRPO invents alien math concepts; it proves GRPO strongly amplifies very low-probability reasoning paths and pushes the `pass@32` frontier up by 11+ points without collapsing multi-sample diversity.)*

---

## 6. Final Check on the Untouched GSM8K Test Split (`n=1,319`)

After freezing all training and analysis, I evaluated the base model and both `lr=3e-6, G=8` checkpoints **once** on the official `1,319`-question GSM8K test split:

| Model (`n=1,319` test) | Greedy | Paired Δ vs. Base (95% CI, McNemar $p$) | Sampled (`T=1`) | Greedy Trunc / Mean Len |
|---|---:|---|---:|---:|
| Base `OLMo-2-1B` | **40.64%** | — | 21.38% | 1.9% / 99.8 |
| GRPO (`lr=3e-6, G=8`, seed 0) | **53.30%** | **+12.66 pts** `[+10.08, +15.39]`, $p = 9.5 \times 10^{-20}$ | **48.98%** | 2.7% / 126.9 |
| GRPO (`lr=3e-6, G=8`, seed 1) | **55.04%** | **+14.40 pts** `[+11.68, +17.29]`, $p = 1.1 \times 10^{-22}$ | **51.02%** | 4.3% / 187.8 |

The `+12.7` / `+14.4` point greedy gain and `+27.6` / `+29.6` point sampled gain hold up cleanly out of sample.

---

## 7. A Practitioner's Playbook for Running GRPO

If you are implementing or tuning GRPO on a small-to-medium model, here is the checklist I wish I'd had on day one:

1. **Re-tune `lr` whenever you change weight precision.** Pure bf16 silently drops most small Adam updates; moving to fp32 master weights requires cutting `lr` (3× lower here) and watching step-2 entropy and step-10 KL like a hawk.
2. **Always evaluate greedy and sampled accuracy side by side.** A policy that overshoots can post a `+15`-point sampled gain while quietly destroying greedy reasoning.
3. **Log KL-to-base and `len_wrong - len_correct` on every step.** Even when training with `kl_coef = 0`, KL drift is the cleanest indicator of whether a seed is staying healthy or slipping into length inflation.
4. **Pick `G=4` or `G=8` and invest your budget in stability, not micro-tuning `G`.** With 1–2 seeds, KL drift and seed variance easily overwhelm 2–3 point group-size differences.

**Limitations:** Single 1B base model (`OLMo-2-0425-1B`), single math dataset (`GSM8K`), 80 on-policy steps, two seeds per group size, and no KL-penalty or Dr. GRPO length-normalization sweep.

**Next up (Part 2):** Knowing *that* GRPO adds +13–14 points is only half the story. In Part 2, I dissect these exact checkpoints to find out *where* that gain lives—and discover that **reverting the last 6 layers back to base weights actually beats the full GRPO checkpoint on the held-out test set**.

---

### References
- Shao, Z. et al. (2024). *DeepSeekMath: Pushing the Limits of Mathematical Reasoning in Open Language Models*. [arXiv:2402.03300](https://arxiv.org/abs/2402.03300).
- OLMo Team (2025). *2 OLMo 2 Furious*. [arXiv:2501.00656](https://arxiv.org/abs/2501.00656).
- Cobbe, K. et al. (2021). *Training Verifiers to Solve Math Word Problems*. [arXiv:2110.14168](https://arxiv.org/abs/2110.14168).
- Chen, M. et al. (2021). *Evaluating Large Language Models Trained on Code*. [arXiv:2107.03374](https://arxiv.org/abs/2107.03374).
- Liu, Z. et al. (2025). *Understanding R1-Zero-Like Training: A Critical Perspective* (Dr. GRPO). [arXiv:2503.20783](https://arxiv.org/abs/2503.20783).
