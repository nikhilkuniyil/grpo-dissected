"""Paired comparison of evaluations on the same questions:  python -m scripts.compare_evals results/evals/base.json results/evals/step80.json ...
Compares every later file with the first. Reports accuracy with Wilson interval, mean paired difference with a
bootstrap interval over questions, and an exact McNemar p-value (exploratory: one seed, many comparisons)."""
import json
import sys

from grpo.evaluate import mcnemar_exact, paired_bootstrap, wilson_interval


def load(path):
    return json.load(open(path))


def compare(base, other, mode):
    a, b = base["modes"][mode]["reward"], other["modes"][mode]["reward"]
    assert len(a) == len(b) and base["n"] == other["n"], "evaluations must cover the same questions"
    k, n = int(sum(b)), len(b)
    lo, hi = wilson_interval(k, n)
    d, dlo, dhi = paired_bootstrap(a, b)
    return {"acc": k / n, "ci": (lo, hi), "diff": d, "diff_ci": (dlo, dhi), "p": mcnemar_exact(a, b),
            "fixed": sum(x < 0.5 <= y for x, y in zip(a, b)), "broken": sum(y < 0.5 <= x for x, y in zip(a, b))}


if __name__ == "__main__":
    evals = [load(p) for p in sys.argv[1:]]
    ref = evals[0]
    for mode in ("greedy", "sample"):
        r = ref["modes"][mode]
        print(f"[{mode}] {ref['name']}: {r['accuracy']:.3f}  (n={ref['n']})")
        for e in evals[1:]:
            c = compare(ref, e, mode)
            print(f"  {e['name']}: {c['acc']:.3f} [{c['ci'][0]:.3f}, {c['ci'][1]:.3f}]  vs {ref['name']}: {c['diff']:+.3f} "
                  f"[{c['diff_ci'][0]:+.3f}, {c['diff_ci'][1]:+.3f}]  fixed {c['fixed']} broken {c['broken']}  McNemar p={c['p']:.3g}")
