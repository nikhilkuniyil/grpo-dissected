"""Deterministic train/validation split of GSM8K train rows, excluding few-shot examples.

Rows are dicts with 'question' and 'answer'. The official test set is never touched here.
"""
import random
from typing import Sequence


def make_splits(rows: Sequence[dict], fewshot_questions: Sequence[str], n_train: int, n_val: int, seed: int = 0):
    fewshot = set(fewshot_questions)
    seen, pool = set(), []
    for r in rows:
        q = r["question"]
        if q in fewshot or q in seen:      # drop few-shot examples and exact duplicate questions
            continue
        seen.add(q)
        pool.append(r)
    if len(pool) < n_train + n_val:
        raise ValueError(f"only {len(pool)} usable rows, need {n_train + n_val}")
    idx = list(range(len(pool)))
    random.Random(seed).shuffle(idx)
    train = [pool[i] for i in idx[:n_train]]
    val = [pool[i] for i in idx[n_train : n_train + n_val]]
    return train, val


def assert_disjoint(train, val, test, fewshot_questions):
    sets = {"train": {r["question"] for r in train}, "val": {r["question"] for r in val},
            "test": {r["question"] for r in test}, "fewshot": set(fewshot_questions)}
    names = list(sets)
    for i, a in enumerate(names):
        for b in names[i + 1 :]:
            common = sets[a] & sets[b]
            if common:
                raise AssertionError(f"{len(common)} questions overlap between {a} and {b}")
