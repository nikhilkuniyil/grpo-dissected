# Experiment log

Status values: PROPOSED, FROZEN (prediction written before results), RUNNING, DONE, DROPPED. Predictions are guesses to test, not results. Do not edit a FROZEN prediction after the run; add a dated note.

## Core
| ID | Experiment | Status | Prediction | Cost |
|---|---|---|---|---|
| R | G=8 replication, 2 seeds | DONE (R at 1e-5 failed; R2 at 3e-6 met gate: 61.1/60.4% greedy) | Greedy val about 0.42 to about 0.53 over 80 steps (reference run) | ~6 GPU-h |
| A | G in {2,4,16} x 2 seeds | DONE (inconclusive; means 57.6/59.9/60.8/56.6%, seed spread 5.9 pts) | H1: G=2 at least 3 pts below G=8. H2: G=4/8/16 within 3 pts | ~18 GPU-h |
| B | Broken on purpose, 1 seed: (a) prompt mismatch, (b) right padding, (c) format-only reward | PROPOSED | Not yet written | ~9 GPU-h |
| C1 | Third seed for A | OPTIONAL | | |
| C2 | Centred advantage at G=2,4,8,16 | OPTIONAL | At G=2 identical to GRPO up to factor 2 | |
| C3 | Clipping: 8 updates per rollout batch | OPTIONAL | | |
| F | Free log analyses (gradient share by prompt difficulty, flips, length/entropy) | DONE (scripts/analyze_logs.py -> results/analysis/exp_f_summary.json) | | none |

## Interpretability (article 2). All PROPOSED/approved in scope; need Tier 0 logging from the first run
| ID | Question | Method | Controls | Needs | Cost |
|---|---|---|---|---|---|
| P1 | Where does the update land? (DONE: seed cos 0.32 vs <=0.005 control) | Per-layer/module/head weight deltas, cosine across runs | Random init-scale baseline | Checkpoints | Laptop |
| P2 | Which components are causally sufficient? (DONE, confirmed n=1024: P2-a 99.3%, P2-b 4.40x, P2-c 5.5% MET; knock layers 10-15 beats full by +3.71 pts p=0.0057) | Transplant components RL<->base | Same-norm random change; RFT model | Inference | 1-2 GPU-h |
| P3 | Which circuit makes fork-token choices? | Activation/attribution patching at high-Delta-logp tokens | Correct vs broken run | nnsight or TransformerLens | 2-4 GPU-h |
| P4 | Does credit land on tokens that matter? | Prefix resampling for token-level advantage vs Delta-logp vs gradient mass | Random token positions | Logged rollouts | 2-4 GPU-h |
| P5 | Does the model encode its own pass rate? (DONE n=256: Layer 10 peak R^2=0.31 r=0.57; R2 preserves signal in L14-16 vs base on same target, +0.10 to +0.14 R^2) | Linear probe on prompt activations | Shuffled labels; base model | Saved activations | Small |
| P5+ | Probe baseline replaces group mean (stretch) | Training run | GRPO at same budget | | ~1 run |
| P6 | Which components implement the reward hack? | P2/P3 on format-only run | | Stage B | Small |
| P7 | Create or elicit? (DONE n=256 K=32: pass@1 22.0->54.7%, pass@32 77.0->88.3% +11.3 pts; 39 newly reached vs 10 lost) | pass@k on problems RL fixes | | Sampling | ~1 GPU-h |
| SAE | One TopK SAE on a late layer (tier 3) | Only if money and a clear question remain | | | 5-8 GPU-h |

Ideas parking lot (unreviewed): KV-cache/prompt-position patching for full RL; probe for mixed groups; SAE feature contrast of correct vs incorrect within groups.
