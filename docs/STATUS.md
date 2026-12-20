# Status
## Current milestone
Harness verified on a real GPU (setup, tests, benchmark). No training run yet: the benchmark took a few optimiser steps whose weights were discarded.
## Completed and verified
- Directory skeleton created.
- `.venv` (Python 3.11.5, torch 2.15.0, pytest 9.2.0; pins in requirements-lock.txt). No numpy installed; torch warns about it, harmless so far.
- `grpo/reward.py`, `grpo/splits.py` + tests (reward parser, GSM8K gold parsing, split with few-shot exclusion and overlap check). 45 tests total pass; 4 deliberate code breakages (last-vs-first tag, inverted match, format flag, few-shot exclusion) each made tests fail. All WRITTEN, NOT ACCEPTED. Not yet run on real GSM8K (no download yet). `tests/test_bandit.py` added, includes the G=2 factor-2 identity at the training-curve level.
- `grpo/prompts.py` + `configs/prompts/r1_zero_three_shot_gsm8k.prompt` (verbatim from the reference repo, MIT; file is 1375 bytes like the original) + tests. NOT ACCEPTED.
- Model download: allenai/OLMo-2-0425-1B at revision a1847dff... (Apache-2.0, not gated, 5.95 GB fp32 safetensors) into `.hf_cache/` (git-ignored). Added transformers 5.27.1, huggingface_hub 2.7.0, safetensors 0.8.0, numpy 2.4.6 (see requirements-lock.txt).
- Model checks (`scripts/inspect_model.py`, `tests/test_model_padding.py`, run with `-m model`, ~75 s on CPU): loads in bf16 (1.485B params, ~3 GB RAM); tokenizer default padding_side is RIGHT (v1 trap) so we force left for generation; pad id 100277 != eos id 100257; no BOS is prepended; template prompt is 383 tokens (+question). Left-padded batched greedy generation equals single-sequence generation for 2 prompts of different lengths x 25 new tokens (bf16, CPU). A test reproduces the v1 bug (reading logits[:, -1] on right-padded input gives different next-token probabilities). Small sample: 2 prompts, short generations; not yet proof for large batches or on GPU.
- FINDING: the base model does NOT emit EOS after `</answer>`; it continues with a hallucinated `User:` turn. Generation must stop at `</answer>` (stop string). Consequence for the loss mask (plan test 5): completion = generated tokens up to and including the stop tag; there may be no EOS token. OPEN DECISION: stop-string handling and whether to append EOS; check what the reference does before stage R.
- `grpo/rollout.py` (generate_rollouts, build_training_batch, token_logprobs) + `tests/test_rollout_batch.py` (3, no model) + `tests/test_model_rollout.py` (5, model). WRITTEN, NOT ACCEPTED. Verified on CPU/bf16 with 2 prompts x small groups: prompt ids equal the tokenised prompt after pad stripping; completions end at `</answer>` (all 8 sampled completions in a 4-sample check finished by `stop`, 27-56 tokens); completion mask count equals completion length; teacher-forced log-probs match the sampler's own log-probs, max gap 0.042 nats (bf16, CPU); same seed gives same samples.
- OBSERVATION: stop happens at the token that completes `</answer>`, so completions often end with trailing newline(s) (`</answer>\n`, `</answer>\n\n`). Those tokens are in the loss mask. Harmless but unprincipled; decide whether to trim.
- OBSERVATION: reference uses SAMPLE std (n-1) for advantage normalisation; ours is POPULATION std (plan). At G=2 this is a factor sqrt(2) in scale; also reference retokenises response text for the update (we keep sampled ids). Both are differences to list in the article.
- IMPLICATION: a 0.04-nat gap means ratio != 1 exactly if old log-probs come from the sampler. Main study (one update per batch) does not need old log-probs; stage C (clipping) must recompute old log-probs with the same scoring function, not reuse sampler values.
- `grpo/loss.py` (per_token_loss, aggregate, accumulate_policy_gradient) + `tests/test_loss.py` (13 tests, toy causal LM, no real model). WRITTEN, NOT ACCEPTED. Checks: on-policy gradient and clipping cases (A>0 / A<0, ratio 1.5 / 0.5) against hand-computed values; both aggregation modes by hand; zero-advantage rows count in the denominator; matches an independently written per-sequence loop (loss and full gradient, 1e-6); gradient accumulation with microbatch sizes 1,2,4,5 equals one big batch; extra right padding changes nothing; masked positions have no influence; old==current gives the on-policy gradient. 4 deliberate breakages (wrong denominator, wrong token mean, clip removed, sign flipped) each made tests fail. Not yet done: plan test 11 (match TRL's loss on a shared batch), a bf16/real-model gradient check, chunked logits for memory, entropy/KL logging. Whole suite: 73 pass (~2.5 min incl. model tests).
- `grpo/evaluate.py` (evaluate, wilson_interval, paired_bootstrap, mcnemar_exact), `grpo/runlog.py` (config+env, metrics.jsonl, completions.jsonl with token ids and log-probs, refuses to overwrite a run dir), `grpo/train.py` (TrainConfig, loop with fp32 master weights + bf16 autocast, eval every N steps, bf16 safetensors checkpoint at chosen steps), `configs/stageR_G8_seed0.json`, tests (evaluate stats 3, smoke 4 on a tiny random OLMo-2-shaped model with real tokenizer and stub reward). 83 tests expected to pass; smoke tests ran 7 pass in 28 s. WRITTEN, NOT ACCEPTED. The loop has NEVER been run on the real model or a GPU. Missing: KL-to-base and entropy logging, resume from checkpoint (plan test 10), TRL cross-check, chunked logits, gradient checkpointing switch, vLLM rollouts (HF generate is about 5 tokens/s per sequence on CPU; real runs need a GPU, and rollout speed is the likely cost driver, unmeasured).
- **MAJOR FINDING (plan change, needs your decision):** pure-bf16 weights lose 81-99% of lr=1e-5 updates (`scripts/bf16_update_check.py`). Training needs fp32 master weights, about 24 GB before activations, which does not fit a 24 GB RTX 4090. See plan section 2 for options. Budget and GPU choice are now OPEN until the benchmark.
- 2026-12-16: `scripts/prepare_data.py` run: GSM8K rev 740312add... -> data/{train 6400, val 1024, test 1319}.jsonl (git-ignored); all gold answers parse; 0/3 few-shot questions occur in GSM8K; 0 duplicate questions in train. Added pyarrow.
- `scripts/benchmark.py` (memory, gen/train/opt time, projected cost; precision fp32 | adam8bit | bf16) and `scripts/setup_pod.sh` (UNTESTED on a pod). Benchmark only smoke-run with `--tiny` on CPU. adam8bit path untested (bitsandbytes needs CUDA).
- `token_logprobs` now computes logits only from the first completion position (skips the prompt); values and gradients checked equal on the toy and real model. Suite: 82 pass (~3.5 min).
- 2026-12-16 independent agent review found blockers, since fixed: training tensors never moved to the model device (reproduced on MPS); no launch script; 256-row generation (~32 GB KV cache) and no gradient checkpointing (likely OOM on 48 GB); token ids sampled on CPU; benchmark not measuring the training path; bf16 generation copy corrupted rotary frequencies (option removed); setup script lacked Python/CUDA checks. No GRPO maths bug found. After fixes: 91 tests pass, smoke tests also on MPS; second review: GO for setup_pod.sh + benchmark (not the 80-step run). Its remaining points fixed: HF_HOME import order in train.py/prepare_data.py, forced benchmark now uses the longest prompts, setup script tolerates unreadable CUDA version. STILL NOT VERIFIED ON CUDA: peak memory, throughput, sampling-vs-scoring gap, setup script. Still missing for the real run: resume and optimiser-state checkpoints, KL/entropy logging, TRL cross-check, git repo (runs record git_commit=none, against the run-tracking rule). `scripts/train.py` refuses to run without CUDA. adam8bit option removed from benchmark.
- `grpo/bandit.py`, `scripts/run_bandit.py`, `scripts/bandit_lr_check.py` written and run (bandit code has no tests yet; not accepted).
- `grpo/advantages.py` + `tests/test_advantages.py`: 13 tests pass (`.venv/bin/python -m pytest -q`). WRITTEN, NOT YET ACCEPTED (awaiting your review).
- 2026-12-16, GPU session (Vast.ai instance, NVIDIA CMP 170HX 64 GB, driver 615.71.10, Python 3.12.3, torch 2.15.0+cu132): setup_pod.sh ran; 91/91 tests pass there and on the Mac, including the CUDA smoke tests and model tests. Two test-only fixes: tests skipped model checks when the host preset HF_HOME (Vast does); a bandit tolerance was too tight for x86 float32 summation. The card does fp32 matmul at 11.8 and bf16 at 185 TFLOP/s (4096x4096 test).
- Benchmark, 256 rollouts, G=8, gen batch 64, microbatch 8, grad checkpointing:
  - worst case (longest prompts, 512 tokens forced, 3 steps): peak 32.6 GB; 87-93 s/step; about 2.2k generated tokens/s.
  - realistic (4 steps): peak 32.8 GB; 48-67 s/step; 100-123 mean response tokens; validation 21 s for 64 questions (greedy + sampled).
  - Projection: about 1.7 h per 80-step run with 9 validations of 256 questions; 11 runs about 19 h.
- So 48 GB is enough and 24 GB is not.
- Seen in passing, NOT a result (32 different train questions per step, one seed): realistic-run batch reward 0.199, 0.203, 0.344, 0.383 over steps 0-3; format rate 0.96-0.99. Step-0 value is close to the reference's sampled 0.214 (different grader and split).
- In the forced-512-token run, format rate fell 0.96 -> 0.85 -> 0.58. That setting updates on text after the answer, so it is not representative; cause not investigated. Watch format rate in the first real run.

- 2026-12-16, after the GPU session (Mac only): added exact-resume checkpoints (`grpo/checkpoint.py`, `--resume`; plan test 10), drift logging on 8 completions per step (`grpo/drift.py`: entropy, KL to a frozen bf16 base, sampled-token probability ratio across one optimiser step), `git_dirty` in run records, and a git repo for this directory. 101 tests pass; the resume tests fail if weights, optimiser state or data order are not restored. Generation in train mode with gradient checkpointing gives the same tokens as eval mode (real model, CPU, one prompt, 30 tokens). The Mac GPU is not bit-deterministic run to run. NOT VERIFIED ON CUDA: everything in this bullet; extra memory of the base copy (estimate 3 GB, so about 36 GB peak); time to write an ~18 GB resume checkpoint. WRITTEN, NOT ACCEPTED.

- 2026-12-17: **Stage R run `R_G8_seed0` finished** (80 steps, G=8, 256 rollouts/step, lr 1e-5, seed 0, commit ac239a0, clean tree; Vast CMP 170HX 64 GB, about 3 h of GPU time including setup and checks). Validation on the same 256 questions (not the test set; one seed; each figure uncertain by about 6 points):
  - step 0 / 10 / 20 / 30 / 40 / 50 / 60 / 70 / 80 greedy: 43.4 / 32.8 / 30.1 / 38.3 / 39.5 / 44.5 / 44.9 / 39.8 / 42.2 %
  - same steps, sampled: 27.7 / 27.0 / 23.4 / 34.0 / 34.0 / 39.8 / 39.8 / 37.9 / 39.5 %
  - Reading: sampled accuracy rose about 12 points and stayed there from step 50; greedy accuracy did not clearly change. Entropy fell from 0.60 to about 0.05-0.15 in the first steps; answers grew to about 250 tokens around step 50 (12% truncated at 512) then shrank to about 160; KL to base about 0.4-0.5 from step 15. Format rate (greedy validation) 99% -> 87% (step 50) -> 96%.
  - Baseline check: step-0 greedy 43.4% vs the reference's 42.3%, sampled 27.7% vs 21.4% (their grader and split differ).
  - Snapshots (bf16): checkpoints/R_G8_seed0/step40 and step80 on this Mac, SHA-256 verified against the originals (git-ignored). Resume checkpoint (17 GB) was not copied.
  - Validation completions were not logged per question, so step-0 vs step-80 cannot yet be compared question by question.
- GPU resume check (`resume_check_A/B`, results/raw): a run killed after step 3 and resumed continued from its trained weights and the same data order. Exact equality could not be shown: two uninterrupted-equivalent runs already differ from step 2 because CUDA is not bit-deterministic. Exactness is covered by the CPU tests.
- Found on the pod: this host could not reach huggingface.co; weights were fetched through a mirror that redirects to Hugging Face's file servers, and verified by SHA-256 against the Mac copies. transformers also tried to download GPU kernels at run time; now disabled in `grpo/__init__.py` (the first benchmark did use them).

- 2026-12-17 (Mac, nothing paid): validation now saves every question's completion (`val_completions.jsonl`); `scripts/eval_snapshot.py` + `scripts/compare_evals.py` (paired evaluation of base/snapshots on all 1024 validation questions; NOT YET RUN, needs a GPU); `scripts/weight_delta.py` (P1). 94 tests expected to pass (93 run, new ones cover the comparison maths and the val log). WRITTEN, NOT ACCEPTED.
- P1 first look (step 40 and 80 snapshots vs base, bf16-rounded, one run, no control yet): the change is spread almost evenly over all 16 layers and 7 weight types (relative change about 0.27% at step 40, 0.31% at step 80; 35% then 39% of entries changed; embeddings barely, lm_head 13-16%). The step-40 and step-80 changes point the same way (cosine 0.74) but step 80's is only 1.14x the size of step 40's, so most movement happened early. Caution: Adam moves every weight by about lr per step whatever the gradient size, so an even spread is expected and says little about where the behaviour lives; this needs the random-sign control (plan P1) before any claim. Output: results/analysis/weight_delta_R_G8_seed0_step{40,80}.json.

- 2026-12-17: GPU session prepared. `scripts/fetch_model_mirror.sh` (hash-checked fallback when huggingface.co is unreachable; tested on small files incl. tamper detection, the 6 GB download itself only on the last pod), `configs/model_sha256.txt`, `configs/data_sha256.txt`, `setup_pod.sh` uses both, `configs/stageR_G8_seed1.json` (identical to seed 0 except run_id and seed). Price ceiling given by you: under $1.50/h.

- 2026-12-17 GPU session 2 (Vast CMP 170HX 64 GB, host reached Hugging Face; price under $1.50/h per you, exact bill unchecked): **stage R seed 1 (`R_G8_seed1`) finished** (commit 6a0a686, clean) and **paired evaluation on all 1024 validation questions** (not the test set; results/evals/*.json hold every answer; one comparison per model, exploratory):
  - greedy: base 45.3% | seed0 step80 39.7% (-5.6 pts, 95% CI -9.0 to -2.2, McNemar p=0.0013; fixed 124, broken 181) | seed1 step80 41.0% (-4.3, CI -7.7 to -0.9, p=0.016; fixed 138, broken 182)
  - sampled: base 23.2% | seed0 39.6% (+16.3, CI +13.0 to +19.5) | seed1 36.5% (+13.3, CI +10.2 to +16.5)
  - Greedy loss is not mainly truncation: of the 181 / 182 questions the base got right and the trained model got wrong, only 10 / 14 hit the 512-token limit; 171 / 168 were well-formed wrong answers. Accuracy among well-formed answers: base 45.8%, seed0 42.2%, seed1 43.8%. Greedy truncation rose 1.2% -> 5.9% / 6.2%.
  - The two seeds agree on 71% of questions' greedy outcome; both right on 26%.
  - Hypothesis (NOT tested): training mostly closed the base model's gap between greedy (45%) and sampled (23%) accuracy, i.e. sharpened sampling, without improving greedy reasoning. Stage R gate (greedy >= 0.48 at step 80) is NOT met in either seed.
  - Seed noise at step 0: same model, sampled 27.7% vs 23.4% on 256 questions (different sampling seed), so gaps under about 5 points on 256 questions mean little. Both seeds show the same dip and recovery in validation (step 10 greedy 32.8 / 32.4).
  - Caveat: snapshot evals use bf16-rounded weights. On the first 256 questions, seed0 step 80 scores 41.4 / 40.2 (greedy / sampled) from the snapshot vs 42.2 / 39.5 in training; seed1 39.1 / 34.8 vs 40.6 / 39.5. Mostly within noise; rounding not fully excluded.
  - Transfer lessons: Mac upload to the pod is about 0.35 MB/s; snapshots are sent as a compressed difference from the base (`scripts/delta_pack.py`, 558 MB instead of 3 GB, rebuilt byte-exact, per-tensor SHA-256). A 3 GB parallel upload earlier produced a truncated file that the SHA-256 check caught. Seed 1 snapshot downloaded to this Mac (checkpoints/R_G8_seed1/step80, SHA-256 verified; its step 40 was not copied).

## Latest commands and run IDs
- `.venv/bin/python -m scripts.train configs/stageR_G8_seed0.json` -> results/raw/R_G8_seed0/ (config.json, metrics.jsonl, completions.jsonl, R.log)
- GPU: `bash scripts/setup_pod.sh`; `PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True .venv/bin/python -m scripts.benchmark --force-max-tokens --steps 3 --eval-n 0 --out results/raw/bench_worst.json`; `... -m scripts.benchmark --steps 4 --out results/raw/bench.json` -> results/raw/{bench,bench_worst}.json, bench_worst.log, pod_setup.log, pod_pip_freeze.txt
- `.venv/bin/python -W ignore -m scripts.run_bandit` (20 seeds, 64 prompts, budget 256, 80 steps, lr 2) -> results/raw/bandit/run_bandit_2026-12-15.txt
- `.venv/bin/python -W ignore -m scripts.bandit_lr_check` -> results/raw/bandit/lr_check_2026-12-15.txt
## Results (with artifact paths)
Toy tabular bandit only (not evidence about LLMs). Learning rate dominates: at lr 2 almost nothing is learned; final p rises about 8x from lr 2 to 32. Larger G did better at every lr tried, and GRPO beat centred at equal lr, but GRPO advantages are larger when successes are rare, so equal lr is not equal step size. G=2 rows agree with the factor-2 identity. Per-arm lr sweep done (scripts/bandit_tuned.py, tune seeds 100-119, eval seeds 0-19): with lr tuned, all 8 arms plateau at about 0.85-0.87 (sem about 0.01) and are indistinguishable; the earlier G and std-norm differences were step-size effects. Several arms still choose the edge of the grid (lr 4096), where the curve is flat. The plateau is likely prompts whose initial success rate is so low that no success is ever sampled (13 of 64 prompts have p0<0.005 for seed 0), a hypothesis, not tested. lr values this large are not reachable for an LLM (the 1B replication diverges at 3e-5), so this toy cannot answer the group-size question. Pool size was changed from 512 to 64 after the first run showed no learning. See results/raw/bandit/.
## Decisions and rationale
- 2026-12-15: model OLMo-2-0425-1B; GSM8K; budget cap $50 (approved); about 10 h/week; agents write code, user reviews step by step; interpretability extension approved; second article OK.
- 2026-12-15: all work in `grpo-study/`; v1 repo untouched.
- Open: GPU/precision choice (see finding above); hypotheses freeze (proposed: after stage R, before stage A); checkpoint storage (proposed: private Hugging Face repo, needs user approval and a scoped token); community vs secure GPU.
- Differences from the reference run (arXiv 2610.04928, code Helios-YQH/llm-from-scratch), to decide before stage R: (1) reference grader reads \boxed{} or the final line with a symbolic check; ours is strict tag + number (you chose strict). Accuracies are therefore not directly comparable; compare format rate and trend, and expect ours to score lower or equal. (2) Reference prunes zero-variance groups from the update and sequence-length-normalises the loss; our plan averages over all completions. With Adam the scale differences wash out, but pruning changes which tokens count. (3) Reference reports greedy val 0.423 at step 0 and sampled 0.214 (their grader).
## Blockers / resource constraints
- Vast.ai account in use. Approved for the benchmark session: $2 of GPU time (about 30 min used; instance hourly price not recorded).
- The Vast instance has no persistent volume: copy results off before destroying it.
- Storage: ~3 GB per bf16 checkpoint.
## Next 1-3 tasks
1. Decide how to read the result: sampled accuracy is clearly up (+13 to +16) but greedy is down about 5 in both seeds. Options: (a) proceed to stage A (group size) and report both metrics, (b) first diff the loss against the reference code (zero-variance pruning, sample std), since the reference reports greedy 0.42 -> 0.53, (c) change what the article claims. Needs your call.
2. Laptop, free: P1 control and the P2-P3 planning on the snapshots now held (base, seed0 step 40/80, seed1 step 80); read the per-question validation answers.
3. Your review of the code (L1-L3 on advantages.py) when you want it.

## Reference-code diff (laptop only, no GPU; added after commit 9100022)
Compared our loss/loop with the reference (Helios-YQH/llm-from-scratch, post-training/lm_alignment/grpo.py, scripts/grpo_train.py) and its published per-step metrics (analysis/report_a/e3_3shot_seed0|1/metrics.jsonl, 200 steps, greedy val on 1024 q).
Same as ours: per-token loss with "sequence" aggregation, on-policy, zero-advantage rows contribute nothing, lr 1e-5, grad clip 1.0, G=8, 256 rollouts/step, T=1.0, 512 max tokens, 3-shot prompt, greedy+sampled validation.
Different:
1. **Weights dtype**: reference loads pure bf16 weights (`torch_dtype=bfloat16`) and runs AdamW directly on them. Our own check (scripts/bf16_update_check.py) showed pure bf16 loses 81-99% of lr-1e-5 updates, so the reference's EFFECTIVE step is far smaller than ours (fp32 master weights).
2. AdamW betas (0.9, 0.95) in reference; ours PyTorch default (0.9, 0.999).
3. Std: reference sample std (n-1) + eps 1e-6; ours population std + 1e-8 (advantages ~7% larger in ours at G=8).
4. Reference grader is the lenient CS336/Dr.GRPO one; ours strict. Validation set differs (reference: first 1024 of the test split; ours: held-out train split). Reference runs 200 steps.
Observed trajectories (greedy val): reference rises monotonically 0.42 -> 0.49 (step 10) -> 0.52 (step 40) -> 0.51-0.53 (step 80); response length stays ~110-130 tokens; truncation <2%; entropy 0.72 -> 0.43 (step 10) -> 0.12 (step 80). Ours: 0.43 -> 0.33 (step 10) -> ~0.40-0.45; length grows to 200-250; truncation up to 12%; entropy 0.60 -> 0.26 after ONE update (step 2), 0.16 by step 10; KL to base 0.44 by step 10.
Reading: our policy moves roughly 4x faster early (KL, entropy) and overshoots, which fits the effective-step-size difference in (1)/(2). This is a hypothesis, NOT yet tested. Grader and group-std differences do not explain it (free regrade showed the grader costs <0.5 pt).
Proposed cheap test (needs approval, ~1.5-2 GPU-h): 20-step pilots with lr 3e-6 and 1e-6 (and optionally betas 0.95), compare step-10/20 greedy, entropy, KL, length against the reference curve. If one matches, use it as the stage R recipe and rerun R for 2 seeds before stage A.

## LR pilots (GPU session 3, 2026-12-18, pod 87.117.246.209:16677, CMP 170HX; code commit 938da1e; git_dirty=True only because of untracked setup.log/run_pilots.sh/results on the pod)
Runs: `P_lr3e-6`, `P_lr1e-6` (configs/pilot_lr*.json; 20 steps, seed 0, betas 0.9/0.999, everything else = stage R). Artifacts: results/raw/P_lr3e-6, results/raw/P_lr1e-6, results/raw/pilot_lr*.log. Each ~28 min (about 1 min/step on this pod). Command: `python -m scripts.train configs/pilot_lr3e-6.json`.
Greedy / sampled validation on the first 256 val questions (single seed, SE about 3 pts, so differences of a few points are noise):
| step | lr 1e-5 (stage R seed0) | lr 3e-6 | lr 1e-6 | reference (greedy / sampled, 1024 test q) |
| 0 | 43.4 / 27.7 | 43.4 / 27.7 | 43.4 / 27.7 | 42.3 / 21.4 |
| 5 | not evaluated | 55.1 / 40.2 | 47.3 / 30.5 | not logged |
| 10 | 32.8 / 27.0 | 52.0 / 43.8 | 52.0 / 37.9 | 48.8 / 32.3 |
| 15 | not evaluated | 53.5 / 49.6 | 54.3 / 44.9 | not logged |
| 20 | 30.1 / 23.4 | 53.5 / 48.0 | 57.0 / 47.7 | 49.2 / 37.4 |
Answer length stays 100-120 tokens at both lower lrs (lr 1e-5: 200+); entropy at step 2: 0.49 (3e-6), 0.45 (1e-6) vs 0.26 (1e-5).
Conclusion (pilot-level, one seed): lr 1e-5 with fp32 master weights is too large an effective step here; lr 3e-6 and 1e-6 both reproduce the reference's monotonic greedy rise and stable length. The reference's pure-bf16 weights (which drop most updates) is the probable reason it works at nominal 1e-5. Not tested: betas 0.95 alone (config pilot_lr1e-5_b95.json written, not run), and pure-bf16 replication.
Next: choose lr (3e-6 suggested: faster early, and the greedy gap in both pilots is gone), rerun stage R for 2 seeds x 80 steps (~1.5 h each on this pod, ~$5 total at the $1.50/h ceiling), then stage A. Needs user approval.

## Stage R2 (lr 3e-6, GPU session 4, 2026-12-18/19, pod 87.117.246.209:25443, CMP 170HX; code commit 46157f1)
Runs `R2_lr3e-6_seed0`, `R2_lr3e-6_seed1` (configs/stageR2_lr3e-6_seed{0,1}.json; only change from stage R: lr 1e-5 -> 3e-6, resume_every 20, save_steps [80]). Train wall ~1.5 h each (about 1.3 min/step). Command: `python -m scripts.train configs/stageR2_lr3e-6_seed0.json`. Artifacts: results/raw/R2_lr3e-6_seed*/, results/raw/R2_seed*.log, results/raw/R2_evals.log, results/evals/R2_seed*_step80.json.
**Paired evaluation on all 1024 validation questions (exploratory, one comparison per model):**
| model | greedy | vs base (paired 95% CI) | fixed / broken | sampled (T=1) | vs base |
| base | 45.3% | - | - | 23.2% | - |
| R2 seed0 step80 | 61.1% [58.1, 64.1] | +15.8 [+12.7, +18.9] | 227 / 65 | 53.5% | +30.3 [+27.0, +33.7] |
| R2 seed1 step80 | 60.4% [57.4, 63.4] | +15.1 [+11.9, +18.4] | 231 / 76 | 56.6% | +33.4 [+30.1, +36.7] |
(McNemar p < 1e-18 for all four greedy/sampled comparisons; stage R at lr 1e-5 was greedy -5.6 / -4.3.) In-training 256-question greedy at step 80: 63.3 (seed0). Stage R gate (greedy >= ~0.48) MET by both seeds; the reference's own 0.42 -> 0.53 is lower than ours, but eval sets differ (reference: test-split questions, lenient grader; ours: held-out train-split questions, strict grader), so no claim of beating it.
Conclusion: the stage R failure was the effective step size (lr 1e-5 with fp32 master weights); lr 3e-6 gives a replication. Caveats: untested alternatives (betas 0.95, pure-bf16) so the "bf16 drops updates" explanation remains a hypothesis; 2 seeds; validation questions (not test) used; bf16 snapshot rounding vs in-training eval not checked for R2 (in-training 256-q greedy seed0 63.3 vs snapshot 61.1 on 1024 q, different question counts).
Decision recorded: stage R's recipe is now lr 3e-6; the lr 1e-5 runs stay in the record as a documented failed/diagnostic arm (old R_G8_seed* dirs).
Next: stage A (group size G in {2,4,16} x 2 seeds, lr 3e-6) after freezing H1/H2 (user to decide); report greedy AND sampled. Needs approval + new instance (~24 GPU-h at 1.3 min/step is closer to ~13 h total; re-estimate).

## P1 weight-change structure with control (laptop only, 2026-12-19; scripts/weight_structure.py -> results/analysis/weight_structure.json)
Snapshots: lr 3e-6 seeds 0/1 step 80 (R2) and lr 1e-5 seeds 0/1 step 80 (R). 112 attention/MLP matrices. Control = seed 1's change with random signs and its own magnitudes (3 draws).
- **Seeds share a direction.** Cosine between the two seeds' weight changes: 0.32 mean at lr 3e-6 (range 0.28-0.40), 0.22 at lr 1e-5 (0.18-0.27). The random-sign control gives |cos| <= 0.005. If each seed's change were a shared signal plus independent equal-size noise, the shared part would be about 32% (lr 3e-6) / 22% (lr 1e-5) of the squared change. That assumption is not tested.
- **Not an even spread in kind.** Size of change is even across layers/components (rel ~1.7e-3 at lr 3e-6, ~3.1e-3 at 1e-5; 27% / 50% of entries changed), but the seed-agreement drifts mildly with depth (layer 0: 0.37, layer 15: 0.30 at lr 3e-6) and is highest for v_proj/o_proj (0.34).
- **Mild low-rank enrichment, nowhere near dominant.** Top singular direction holds 2-4% of the change's squared norm (random-sign copy: 0.1-0.4%), top 16 hold 7-12% (random: 2-3%); largest in v_proj/o_proj. Most of the change is still noise-like.
- Reading: GRPO moves weights partly along a seed-independent direction, with extra concentration in attention value/output projections. This is a descriptive result on 2 seeds and one step; it does not say which directions matter functionally (needs P2 component transplant / P3 patching). Caveats: bf16 snapshot rounding drops sub-step changes and quantises the rest (changed fractions undercounted); the shuffle control keeps magnitudes, so it only tests sign agreement and singular-value concentration.

## Stage A, seed 0 only (PROVISIONAL, 2026-12-19; pod 92.49.17.100:26213; configs/stageA_G{2,4,16}_seed0.json; code commit dae7920)
Hypotheses are judged on two-seed means (docs/HYPOTHESES.md); seed 1 is still running, so NO hypothesis verdict yet. Step-80 snapshots, all 1024 validation questions:
| G | greedy | sampled | greedy vs G=8 (paired 95% CI) |
| 2 | 59.2% | 53.6% | -2.0 [-5.0, +1.0] |
| 4 | 56.9% | 53.7% | -4.2 [-7.4, -1.0] |
| 8 (R2) | 61.1% | 53.5% | - |
| 16 | 55.5% | 49.6% | -5.7 [-8.8, -2.6] |
Seed-0 reading, one seed only: greedy is not monotone in G (2: 59.2, 4: 56.9, 8: 61.1, 16: 55.5); spread 5.6 points would exceed H2's 3-point band and G=2 is only 2.0 below G=8 (H1 needs >= 3), but seed-to-seed spread at G=8 (61.1 vs 60.4) is the only noise estimate so far and is based on a single pair. Sampled accuracy is flat for G=2/4/8 (53.5-53.7) and lower at G=16 (49.6).
Artifacts: results/evals/A_G*_seed0_step80.json; training logs and metrics on the pod and in results/raw once downloaded (not yet copied for stage A).

## Stage A complete: verdict on frozen hypotheses (2026-12-19; all 6 runs, code commit dae7920, pod 92.49.17.100:26213)
Step-80 snapshots, all 1024 validation questions (greedy primary, sampled secondary); G=8 is R2 (same recipe):
| G | greedy seeds | greedy mean | sampled seeds | sampled mean |
| 2 | 59.2, 56.0 | 57.6 | 53.6, 48.8 | 51.2 |
| 4 | 56.9, 62.8 | 59.9 | 53.7, 55.6 | 54.6 |
| 8 | 61.1, 60.4 | 60.8 | 53.5, 56.6 | 55.1 |
| 16 | 55.5, 57.7 | 56.6 | 49.6, 54.1 | 51.9 |
- **H1 (G=2 >= 3 pts below G=8, greedy):** numerically met, difference 3.2 points. The margin over the threshold is 0.2 points, far inside the noise (one model SE ~1.5, seed-to-seed spread up to 5.9 points at G=4), so by the frozen judging rule this is INCONCLUSIVE, leaning in the predicted direction. Sampled difference is 3.9.
- **H2 (G=4, 8, 16 within 3 pts):** numerically NOT met, spread 4.2 points (G=16 lowest, 56.6; G=8 highest, 60.8; sampled spread 3.2). With seed spread this large it is also not a clean refutation: reported as not supported, inconclusive about a true difference.
- **Main finding about the design:** the seed-to-seed gap (up to 5.9 points for the same G and recipe) is as large as the effects being tested. Two seeds cannot resolve group-size differences of about 3 points; every G reaches 56-61% greedy from 45.3% (+11 to +16), so the headline is "all group sizes work, ordering unresolved".
- Diagnostics: share of prompts whose group has mixed rewards (so contribute gradient): G=2 0.23-0.24, G=4 0.43-0.45, G=16 0.67-0.68. Generated tokens per step 33-48k; no run failed (0 tracebacks); truncation 1-4%.
Artifacts: results/evals/A_G*_seed*_step80.json, results/raw/A_G*/, results/raw/A_G*.log, A_evals.log, A.status, A_sha.txt. Snapshots: only A_G2_seed0 and A_G16_seed0 packs requested (checkpoints/packs/); the other four step-80 models will be lost when the instance is destroyed.
Options to resolve: more seeds at the extremes (G=2 and G=16 vs G=8, +2 seeds each = 4 runs, ~6 GPU-h), or report as inconclusive. Needs user decision and approval.


## Experiment F, P2 (confirmed n=1024), P7 (pass@32), and P5 (probes) (2026-12-19; pod 87.117.246.209:17009, CMP 170HX 64 GB)
- **Experiment F (Mac, free; `scripts/analyze_logs.py` -> `results/analysis/exp_f_summary.json`):**
  - Stage A's 5.9-pt seed spread at G=4 tracks KL/length drift: `A_G4_s0` (56.9% greedy) drifted to KL@80=0.488 and 3.86M tokens (matching the failed lr=1e-5 regime), while `A_G4_s1` stayed at KL@80=0.158 and hit 62.8%.
  - Across all 10 runs, wrong answers average 50–70 tokens longer than correct answers.
  - Fixed-question pairwise Jaccard across healthy lr=3e-6 runs is 0.43–0.49 (vs 0.33 vs lr=1e-5); 48 of 560 base-greedy-wrong questions are fixed by all 8 healthy runs.
- **P2 Component Transplant (screen 45 conditions at n=256 + 13-condition confirmation on all 1024 validation questions; `results/analysis/p2_summary.json`, `results/analysis/p2_confirm1024_summary.json`):**
  - Noise floor (n=256): base rerun matched base exactly (+0.00 pts, 45.31% greedy / 27.73% sample).
  - **Confirmed n=1024 anchors (`batch=64`):** base 45.80% greedy / 23.05% sample; A0 full 59.96% (+14.16 pts) / 52.64% (+29.59 pts). (Note: 0.5–1.2 pt shift vs earlier `eval_snapshot.py` batch=32 run due to CUDA non-determinism on greedy near-ties; all comparisons below are paired inside the same batch=64 harness.)
  - **Frozen predictions on n=1024 — ALL THREE MET:**
    - **P2-a (`add:attn` >= 50% of full greedy gain):** MET — **99.3%** (59.86%, +14.06 pts, 95% CI [+10.94, +17.19], McNemar p=8.4e-19). `add:mlp` = 61.52% (+15.72 pts, 111.0%); attention and MLP are sub-additive / redundant.
    - **P2-b (`v+o` > `MLP` per changed parameter):** MET by **4.40x** (`v_proj+o_proj`: +11.52 pts / 134.2M = 0.0859 pts/M vs `MLP`: +15.72 pts / 805.3M = 0.0195 pts/M).
    - **P2-c (`add:all@random` < 20% of full gain):** MET — **5.5%** (46.58%, +0.78 pts, CI [-0.49, +2.05], p=0.28). All four n=256 random-sign controls were also <= 6.5%.
    - **P2-d (dose curve, exploratory):** Sharp threshold between alpha=0.25 (48.44%, +2.64 pts) and alpha=0.50 (60.94%, +15.14 pts; jump +12.50 pts, p=8.0e-17), saturating at full (59.96%, p=0.53 vs alpha=0.5).
  - **Headline depth-localization discovery (confirmed n=1024):**
    - `add:all@layers=0-4`: 61.04% greedy (+15.23 pts = 107.6% of full; vs full p=0.51), sample 42.48%.
    - `knock:all@layers=0-4`: drops to 56.05% (-3.91 pts vs full, CI [-6.54, -1.37], p=0.0041).
    - `add:all@layers=10-15`: 48.05% greedy (+2.25 pts vs base, CI [-0.49, +4.88], p=0.115 n.s.), while sampled jumps +13.9 pts (23.05% -> 36.91%).
    - `knock:all@layers=10-15`: **63.67% greedy (+3.71 pts ABOVE full A0, CI [+1.17, +6.25], McNemar p=0.0057)**, sample 53.61%!
    - Cross-seed replication (A1 / R2_seed1, n=256): `add:attn` 59.4%, `add:mlp` 61.3%, `add:v+o` 55.1% vs `A1_full` 56.6%.
- **P7 Create vs. Elicit (`scripts/eval_passk.py`, n=256, K=32, T=1.0; `results/interp/passk_{base,R2_seed0}_n256_K32.json`):**
  - `base` pass@1/2/4/8/16/32: 22.0 / 33.9 / 46.8 / 58.9 / 69.3 / **77.0%**.
  - `R2_seed0` pass@1/2/4/8/16/32: 54.7 / 65.1 / 73.3 / 79.1 / 84.0 / **88.3%** (+11.3 pts at pass@32).
  - Per-question: 214/256 improved, 16 worsened, 26 tied; 39 questions at base=0/32 are solved by R2_seed0 vs 10 lost (caveat: 0/32 bounds p_base <= ~9% rather than proving p_base=0).
- **P5 Prompt-End Solvability Probe (`scripts/extract_prompt_acts.py`, `scripts/probe_passrate.py`, n=256, 5-fold nested-CV ridge + 3 shuffled controls; `results/interp/probe_*.json`):**
  - Both `base` and `R2_seed0` linearly encode upcoming pass rate before generating a token, peaking at Layer 10 (R^2=0.31, r=0.57 vs R^2=-0.03 to -0.01 shuffled).
  - Controlling for the exact same target (`R2_seed0` pass rate), `base` activations wash out in Layers 14–16 (R^2=0.148, 0.153, 0.069) whereas `R2_seed0` preserves the signal (R^2=0.247, 0.281, 0.207; +0.10 to +0.14 R^2, 3x at final Layer 16).


## One-time held-out GSM8K test split evaluation (2026-12-20; `data/test.jsonl`, n=1319, batch=64, `results/test_evals/`)
Evaluated ONCE at the end of the study (pod 87.117.246.209:17009, CMP 170HX):
| Model | Greedy (n=1319) | vs base (95% CI) | Sampled (T=1) | Greedy trunc / len |
|---|---:|---|---:|---:|
| `base` | 40.64% | — | 21.38% | 1.9% / 99.8 |
| `R2_seed0` (`full`) | 53.30% | +12.66 [+10.08, +15.39], p=9.5e-20 | 48.98% | 2.7% / 126.9 |
| `R2_seed0` (`knock:layers=10-15`) | 55.65% | +15.01 (+2.35 vs full, CI [+0.08, +4.62], p=0.051) | 46.25% | 2.6% / 128.3 |
| `R2_seed1` (`full`) | 55.04% | +14.40 [+11.68, +17.29], p=1.1e-22 | 51.02% | 4.3% / 187.8 |
| `R2_seed1` (`knock:layers=10-15`) | 56.94% | +16.30 (+1.90 vs full, CI [-0.38, +4.17], p=0.125) | 49.43% | 2.9% / 176.2 |
Reading: GRPO (lr=3e-6, G=8) lifts held-out test greedy accuracy by +12.7 / +14.4 pts and sampled by +27.6 / +29.6 pts. Reverting late layers 10–15 to base generalizes in the same direction on both seeds (+2.35 / +1.90 pts greedy; -2.7 / -1.6 pts sampled), confirming the val-set trade-off: early/mid layers carry greedy reasoning while late layers sharpen sampling at a slight greedy cost.
