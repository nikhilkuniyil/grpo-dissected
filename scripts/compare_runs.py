"""Compare two runs that should be the same (e.g. straight vs resumed):  python -m scripts.compare_runs DIR_A DIR_B"""
import json
import sys


def read(path):
    return [json.loads(l) for l in open(path).read().split("\n") if l]


a, b = sys.argv[1], sys.argv[2]
ma, mb = read(f"{a}/metrics.jsonl"), read(f"{b}/metrics.jsonl")
ca, cb = read(f"{a}/completions.jsonl"), read(f"{b}/completions.jsonl")
print("steps:", [m["step"] for m in ma], [m["step"] for m in mb])
for x, y in zip(ma, mb):
    s = x["step"]
    pa = [(c["prompt_index"], c["completion_ids"]) for c in ca if c["step"] == s]
    pb = [(c["prompt_index"], c["completion_ids"]) for c in cb if c["step"] == s]
    same = sum(i == j for i, j in zip(pa, pb))
    same_prompts = [i for i, _ in pa] == [i for i, _ in pb]
    print(f"step {s}: same prompts {same_prompts}; identical completions {same}/{len(pa)}; "
          + "; ".join(f"{k} {x.get(k):.5g} vs {y.get(k):.5g}" for k in ("reward_mean", "grad_norm", "kl_to_base", "entropy")))
