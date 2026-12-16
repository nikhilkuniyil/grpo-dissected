import pytest
from grpo.splits import make_splits, assert_disjoint


def rows(n):
    return [{"question": f"q{i}", "answer": f"#### {i}"} for i in range(n)]


def test_sizes_disjoint_and_fewshot_excluded():
    fs = ["q0", "q1", "q2"]
    train, val = make_splits(rows(100), fs, n_train=60, n_val=20, seed=1)
    assert len(train) == 60 and len(val) == 20
    assert_disjoint(train, val, [{"question": "test-only"}], fs)
    assert not ({r["question"] for r in train + val} & set(fs))


def test_deterministic_and_seed_sensitive():
    a = make_splits(rows(100), [], 50, 10, seed=3)
    b = make_splits(rows(100), [], 50, 10, seed=3)
    c = make_splits(rows(100), [], 50, 10, seed=4)
    assert a == b and a != c


def test_duplicates_removed():
    r = rows(10) + rows(10)
    train, val = make_splits(r, [], 5, 5)
    assert len({x["question"] for x in train + val}) == 10


def test_too_few_rows_raises():
    with pytest.raises(ValueError):
        make_splits(rows(10), ["q0"], 5, 5)


def test_overlap_detected():
    with pytest.raises(AssertionError):
        assert_disjoint([{"question": "a"}], [{"question": "b"}], [{"question": "a"}], [])
