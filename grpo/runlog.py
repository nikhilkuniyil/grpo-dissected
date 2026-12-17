"""Run logging. One directory per run; raw files are append-only and a run directory is never overwritten.

  config.json        full config + environment (versions, hardware, command, seed)
  metrics.jsonl      one JSON object per training step / eval
  completions.jsonl  one object per completion (Tier 0): step, prompt index, text, token ids, reward, format, log-probs
  val_completions.jsonl  every validation question's completion at each eval (step, mode, question_index, text, reward)
  resumes.jsonl      only if resumed: from which step, with what environment; lines logged past that step are moved
                     to discarded_*.jsonl rather than deleted
"""
import json
import platform
import subprocess
import sys
import time
from pathlib import Path


def environment() -> dict:
    import torch, transformers
    env = {"python": sys.version.split()[0], "torch": torch.__version__, "transformers": transformers.__version__,
           "platform": platform.platform(), "command": " ".join(sys.argv), "time": time.strftime("%Y-%m-%d %H:%M:%S")}
    if torch.cuda.is_available():
        env["gpu"] = torch.cuda.get_device_name(0)
        env["gpu_mem_gb"] = round(torch.cuda.get_device_properties(0).total_memory / 1e9, 1)
    env["git_commit"] = _git("rev-parse", "HEAD") or "none"
    env["git_dirty"] = bool(_git("status", "--porcelain"))      # True = code differed from that commit
    return env


def _git(*args) -> str:
    """Run git in this project (not the caller's directory); empty string if unavailable."""
    root = Path(__file__).resolve().parent.parent
    if not (root / ".git").exists():                             # never report an enclosing repository's commit
        return ""
    try:
        return subprocess.run(["git", "-C", str(root), *args], capture_output=True, text=True, timeout=10).stdout.strip()
    except Exception:
        return ""


class RunLogger:
    def __init__(self, root, run_id: str, config: dict, resume_step: int = None):
        self.dir = Path(root) / run_id
        if resume_step is None:
            self.dir.mkdir(parents=True, exist_ok=False)      # refuse to overwrite an existing run
            (self.dir / "config.json").write_text(json.dumps({"run_id": run_id, "config": config, "env": environment()}, indent=2))
        else:
            self._prepare_resume(config, resume_step)
        self._metrics = open(self.dir / "metrics.jsonl", "a")
        self._completions = open(self.dir / "completions.jsonl", "a")
        self._val = open(self.dir / "val_completions.jsonl", "a")

    def _prepare_resume(self, config: dict, step: int):
        """Check the config, then set aside lines logged after the checkpoint (they will be produced again)."""
        saved = json.loads((self.dir / "config.json").read_text())["config"]
        new = json.loads(json.dumps(config))
        changed = sorted(k for k in set(saved) | set(new) if k != "steps" and saved.get(k) != new.get(k))
        if changed:
            raise ValueError(f"cannot resume: config differs from the original run in {changed}")
        for name in ("metrics.jsonl", "completions.jsonl", "val_completions.jsonl"):
            if not (self.dir / name).exists():                 # runs started before val logging existed
                continue
            keep, drop = [], []
            for line in (self.dir / name).read_text().split("\n"):     # split on newline only: text may hold U+2028
                if not line:
                    continue
                try:
                    (keep if json.loads(line)["step"] <= step else drop).append(line)
                except json.JSONDecodeError:                  # half-written line from a crash
                    drop.append(line)
            if drop:
                with open(self.dir / f"discarded_{name}", "a") as fh:
                    fh.write("".join(l + "\n" for l in drop))
            (self.dir / name).write_text("".join(l + "\n" for l in keep))
        with open(self.dir / "resumes.jsonl", "a") as fh:
            fh.write(json.dumps({"from_step": step, "env": environment()}) + "\n")

    def log(self, record: dict):
        self._metrics.write(json.dumps(record) + "\n"); self._metrics.flush()

    def log_val_completions(self, step: int, records):
        """Every validation question's completion (greedy and sampled), so evals can be compared question by question."""
        for r in records:
            self._val.write(json.dumps({"step": step, **r}) + "\n")
        self._val.flush()

    def log_completions(self, records):
        for r in records:
            self._completions.write(json.dumps(r) + "\n")
        self._completions.flush()

    def close(self):
        self._metrics.close(); self._completions.close(); self._val.close()
