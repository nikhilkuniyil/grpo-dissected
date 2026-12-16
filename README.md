# grpo-study

Everything for the GRPO + interpretability project lives here: code, configs, tests, run logs, results, status and the experiment log.

- Plan (source of truth for scope): [../projects/01-grpo-plan.md](../projects/01-grpo-plan.md)
- Status and handoff: [docs/STATUS.md](docs/STATUS.md)
- Experiment log (core + interpretability, with predictions): [docs/EXPERIMENTS.md](docs/EXPERIMENTS.md)
- Review protocol: [docs/REVIEW_PROTOCOL.md](docs/REVIEW_PROTOCOL.md)

Layout: `grpo/` training code, `configs/` one JSON per run, `tests/`, `scripts/`, `analysis/` (reads raw logs), `interp/` (interpretability code), `results/raw/` (logs, never edited) and `results/figures/` (generated).

Large files (checkpoints, activations) are never stored here; see the storage section in STATUS.md.
The earlier SmolLM2 project (`ml_projects/tiny-grpo`) is untouched and stays as v1.

## Running

On a GPU machine with at least 48 GB of GPU memory and 80 GB of disk:

```bash
bash scripts/setup_pod.sh
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
.venv/bin/python -m scripts.train configs/stageR_G8_seed0.json            # start
.venv/bin/python -m scripts.train configs/stageR_G8_seed0.json --resume   # continue after a crash or stop
```

Commit before a real run: each run records the commit and whether the code differed from it. Copy `.git` to the
machine along with the code. Resume checkpoints live on that machine, so they do not survive destroying it.
