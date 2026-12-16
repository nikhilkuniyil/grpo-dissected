"""Download GSM8K at a pinned revision and write the splits. Run: python -m scripts.prepare_data
Outputs data/{train,val,test}.jsonl (git-ignored; regenerate with this script). Uses the plan's sizes: 6400 / 1024 / 1319 test."""
import json
from pathlib import Path

import grpo  # noqa: F401  -- sets HF_HOME; must come before huggingface imports
import pyarrow.parquet as pq
from huggingface_hub import hf_hub_download

from grpo.prompts import FEWSHOT_QUESTIONS
from grpo.reward import parse_gold
from grpo.splits import assert_disjoint, make_splits

REPO, REV = "openai/gsm8k", "740312add88f781978c0658806c59bc2815b9866"
OUT = Path(__file__).resolve().parent.parent / "data"


def load(split):
    path = hf_hub_download(REPO, f"main/{split}-00000-of-00001.parquet", repo_type="dataset", revision=REV)
    return pq.read_table(path).to_pylist()


if __name__ == "__main__":
    train_all, test = load("train"), load("test")
    print("raw rows:", len(train_all), "train,", len(test), "test")
    in_train = [q for q in FEWSHOT_QUESTIONS if any(r["question"] == q for r in train_all)]
    in_test = [q for q in FEWSHOT_QUESTIONS if any(r["question"] == q for r in test)]
    print(f"few-shot questions found in GSM8K train: {len(in_train)}/3, in test: {len(in_test)}/3")
    dup = len(train_all) - len({r['question'] for r in train_all})
    print("duplicate questions inside train:", dup)
    train, val = make_splits(train_all, FEWSHOT_QUESTIONS, 6400, 1024, seed=0)
    assert_disjoint(train, val, test, FEWSHOT_QUESTIONS)
    for r in train_all + test:
        parse_gold(r["answer"])             # every gold answer must parse
    OUT.mkdir(exist_ok=True)
    for name, rows in [("train", train), ("val", val), ("test", test)]:
        with open(OUT / f"{name}.jsonl", "w") as f:
            for r in rows:
                f.write(json.dumps({"question": r["question"], "answer": r["answer"]}) + "\n")
    print("wrote", {n: len(r) for n, r in [("train", train), ("val", val), ("test", test)]}, "to", OUT)
