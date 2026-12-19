# P2: component transplant plan (PLAN ONLY, nothing run)

Drafted 2026-12-19. Status: awaiting user approval of the design and of the predictions in section 4.

## 1. Question
P1 showed the weight change of two seeds shares a direction (cosine 0.32 vs 0.005 control), a bit more in attention v/o projections. That is about the weights, not the behaviour. P2 asks: **which parts of the change are causally responsible for the accuracy gain?** Primary outcome per condition: greedy accuracy on the validation questions; sampled accuracy reported next to it.

## 2. Model and weights used
Base = pinned OLMo-2-0425-1B (bf16-rounded). Trained = R2 lr 3e-6 step-80 snapshots, seed 0 (A0) and seed 1 (A1), bf16, verified. Delta D = A - base per tensor. Every condition builds a model as base + (selected tensors of D, scaled by alpha).
Only the lr 3e-6 (healthy) recipe is used; the lr 1e-5 models are a possible later contrast.

## 3. Conditions (all start from A0 unless said)
| Group | Conditions | What it tells us |
|---|---|---|
| Anchors | base; A0 full; A1 full; base re-run | noise floor and pipeline check (A0 must reproduce ~61% greedy on the 1024 set) |
| Add by type (base + D of only...) | q, k, v, o, gate, up, down, norms, embeddings+lm_head (9) | sufficiency of each weight type alone |
| Knock out by type (A0 with these reverted to base) | the same 9 | necessity |
| Add by layer block | layers 0-4, 5-9, 10-15 (all weight types) | where in depth |
| Attention-only / MLP-only | add q,k,v,o together; add gate,up,down together (+ knockouts) | the coarse split |
| Dose | base + alpha*D for alpha in 0.25, 0.5, 0.75, 1.0, 1.25 | is the effect linear / threshold-like |
| Random control | for the best 2 single-type conditions: same tensors with D replaced by sign-randomised D (same magnitudes) | the gain is not just "any perturbation of this size" |
| Cross-seed | base + A1's D on the same tensors as the best 2 conditions; and A0 full with A1's D for one type | shared direction is sufficient across seeds |
Roughly 45 conditions. Interaction check: compare gain(attn+mlp) with gain(attn)+gain(mlp).

## 4. Predictions, to be frozen before running (user to approve or edit)
- **P2-a**: adding only the attention matrices (q,k,v,o) recovers at least half of A0's greedy gain over base (gain = 61.1 - 45.3 = 15.8 points on the 1024 set).
- **P2-b**: v and o together recover more of the gain per changed parameter than gate/up/down together (compare gain per million changed entries).
- **P2-c**: random-sign copies of any selected set recover under 20% of that set's gain.
- **P2-d** (exploratory, no cutoff): the dose curve is reported as measured (linear, saturating or threshold-like); no prediction is scored on it.
A prediction that fails is reported as failed. Nothing is dropped after seeing results.

## 5. Evaluation protocol
- Questions: first 256 of data/val.jsonl for screening (SE about 3 points; a single condition is only informative if it moves by about 6+ points), greedy and one sampled draw (seed 0). The 8-10 most informative conditions are then re-evaluated on all 1024 (paired against base and A0) on a GPU, about 1 h, requires approval. The test split stays untouched.
- Paired comparison with the existing per-question results (compare_evals tooling); report fixed/broken counts, not just accuracy.
- Same prompt, grader, 512 max new tokens, stop rule as before.

## 6. Implementation and compute
- New `scripts/transplant.py`: loads base once, applies a named recipe (type list, layer range, alpha, control kind) from a snapshot, evaluates with the existing `grpo.evaluate`, writes `results/transplant/<condition>.json`. Unit tests: alpha=0 returns base exactly, alpha=1 with all tensors returns the snapshot exactly, knockouts and adds partition correctly, random control preserves per-tensor magnitudes.
- eval_snapshot.py is CUDA-only today. The laptop path needs MPS support (device argument), and MPS is not bit-deterministic (seen before, differences up to 5e-5), so greedy near-ties can flip. Step 0 therefore measures the noise floor (base twice, A0 vs the known GPU result).
- Time: unknown until benchmarked. Guess 5-10 min per 256-question greedy+sampled condition on the laptop, so roughly 4-7 h of laptop time for ~45 conditions, runnable in the background while the GPU runs stage A. If the laptop is too slow, the whole screening moves to a GPU for about 1.5 h (about $2), needing approval.

## 7. Risks and limits
- Weights are bf16 snapshots; transplants inherit that rounding.
- 256 questions cannot resolve small effects; additivity claims need the 1024 reruns.
- Single trained recipe, two seeds, one task; "causally sufficient" here means "sufficient to reproduce this accuracy gain when added to the base model", not a circuit-level explanation. That needs P3 (activation patching), planned separately.

## 8. First step if approved
Step 0 only (about 1 h): add the device argument, write transplant.py with tests, benchmark MPS speed on 64 questions, run the noise-floor anchors. Then report before launching the full screen.

## Step 0 result (2026-12-19): the laptop cannot run the screen
The MPS benchmark (base model, 64 validation questions, greedy, bf16, batch 32) had not finished after 27 minutes and was stopped. The GPU did all 1024 greedy questions in about 160-200 s. Extrapolating, one 256-question greedy+sampled condition would take hours on the Mac, so a 45-condition screen is infeasible there. Decision needed: run the screen on a GPU (estimated 1.5-2 h, about $2-3 at the $1.50/h ceiling; cost per condition on the GPU is about 2-3 min for 256 questions both modes plus a few seconds to rebuild weights) and needs a fresh instance and approval. Noise-floor anchors (base twice, A0 vs the existing GPU result on the same questions) would be run on that instance first. Predictions P2-a to P2-c remain frozen as written above. scripts/transplant.py and its 7 tests are done and device-agnostic (picks cuda when available).
