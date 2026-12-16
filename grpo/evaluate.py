"""Evaluation and statistics. Greedy and sampled decoding are reported separately, never mixed."""
import math
from typing import Callable, Dict, List, Sequence

import numpy as np

from grpo.prompts import build_prompt
from grpo.reward import parse_gold, score
from grpo.rollout import generate_rollouts


def evaluate(model, tok, rows: Sequence[dict], mode: str = "greedy", max_new_tokens: int = 512, batch_size: int = 8,
             seed: int = 0, reward_fn: Callable = score) -> Dict:
    """Per-question results for GSM8K-style rows (dicts with 'question' and 'answer')."""
    assert mode in ("greedy", "sample")
    reward, fmt, length, finish, texts = [], [], [], [], []
    for s in range(0, len(rows), batch_size):
        chunk = rows[s : s + batch_size]
        r = generate_rollouts(model, tok, [build_prompt(x["question"]) for x in chunk], 1, max_new_tokens,
                              seed=seed + s, greedy=(mode == "greedy"))
        for x, comp, fin in zip(chunk, r.completion_ids, r.finish):
            text = tok.decode(comp)
            res = reward_fn(text, parse_gold(x["answer"]))
            reward.append(res.reward); fmt.append(float(res.format_ok)); length.append(len(comp)); finish.append(fin); texts.append(text)
    return {"mode": mode, "accuracy": float(np.mean(reward)), "format_rate": float(np.mean(fmt)),
            "mean_length": float(np.mean(length)), "truncated_rate": float(np.mean([f == "length" for f in finish])),
            "n": len(rows), "reward": reward, "format_ok": fmt, "length": length, "finish": finish, "texts": texts}


def wilson_interval(k: int, n: int, z: float = 1.96):
    p = k / n
    d = 1 + z * z / n
    c = (p + z * z / (2 * n)) / d
    h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return c - h, c + h


def paired_bootstrap(a: Sequence[float], b: Sequence[float], n_boot: int = 10000, seed: int = 0):
    """Paired bootstrap over QUESTIONS for mean(b) - mean(a). a, b: per-question scores (seed-averaged if several).
    Returns (diff, ci_low, ci_high). Does NOT capture seed-to-seed variance (see plan: label as exploratory)."""
    d = np.asarray(b, dtype=float) - np.asarray(a, dtype=float)
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(d), size=(n_boot, len(d)))
    boots = d[idx].mean(1)
    return float(d.mean()), float(np.percentile(boots, 2.5)), float(np.percentile(boots, 97.5))


def mcnemar_exact(a: Sequence[float], b: Sequence[float]) -> float:
    """Two-sided exact McNemar p-value for paired binary outcomes."""
    a, b = np.asarray(a) > 0.5, np.asarray(b) > 0.5
    n01, n10 = int((~a & b).sum()), int((a & ~b).sum())
    n = n01 + n10
    if n == 0:
        return 1.0
    k = min(n01, n10)
    p = 2 * sum(math.comb(n, i) for i in range(k + 1)) / 2**n
    return min(1.0, p)
