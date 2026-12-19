# Frozen hypotheses for stage A (group size)

Frozen 2026-12-19, before any stage A run. Approved by the user ("yes freeze the hypotheses"). Do not edit after the first stage A run starts; add dated amendments below instead.

Setup: lr 3e-6 (stage R2 recipe), 256 rollouts per step (so 256/G prompts per step), 80 steps, seeds 0 and 1, G in {2, 4, 16}. G=8 comes from the already-finished R2_lr3e-6_seed0/1 runs (same code except the config).

Primary metric: greedy accuracy of the step-80 bf16 snapshot on all 1024 validation questions (scripts/eval_snapshot.py), averaged over the two seeds. Secondary, always reported next to it: sampled (T=1) accuracy on the same questions. The test split is not used.

- **H1**: the mean primary metric at G=2 is at least 3 points below the G=8 mean.
- **H2**: the mean primary metrics at G=4, 8 and 16 lie within 3 points of each other (max minus min <= 3).

How they will be judged: as stated, on the two-seed means. I will also report each seed, the paired 95% interval against G=8, and the seed-to-seed spread. A single model's accuracy on 1024 questions has a standard error near 1.5 points, so a 3-point threshold sits close to the noise; a result inside that range is reported as inconclusive, not as support for or against either hypothesis.

Known confounds, reported not hidden: at fixed rollouts per step, small G sees more distinct prompts per step and has more zero-variance groups; G=16 sees fewer prompts. Compute (tokens generated) is similar by construction but not identical; generated-token totals will be tabulated.

Amendments: none.
