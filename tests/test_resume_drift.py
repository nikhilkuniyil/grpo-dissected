"""Plan test 10 (checkpoint and resume) and checks on the drift logging. Tiny random model, real tokenizer."""
import copy
import json

import pytest
import torch

from grpo import drift
from grpo.train import TrainConfig, train
from test_train_smoke import ROWS, Alternating, tiny  # noqa: F401  -- fixture: tiny random model on cpu / mps / cuda


class CrashAt:
    """Alternating reward that raises on the first call of training step `step` (4 completions per step)."""
    def __init__(self, step): self.inner, self.at = Alternating(), 4 * (step - 1)
    def __call__(self, text, gold):
        if self.inner.n == self.at:
            raise KeyboardInterrupt
        return self.inner(text, gold)


def config(tmp_path, name, **kw):
    base = dict(run_id="r", group_size=2, rollouts_per_step=4, steps=5, max_new_tokens=6, microbatch_size=2, eval_every=0,
                out_dir=str(tmp_path / name / "out"), checkpoint_dir=str(tmp_path / name / "ck"), resume_every=2, lr=1e-2)
    return TrainConfig(**{**base, **kw})


def lines(path):
    return [json.loads(l) for l in open(path)]


def test_resume_reproduces_uninterrupted_run(tmp_path, tiny, tok):  # noqa: F811
    start = copy.deepcopy(tiny)
    full = train(config(tmp_path, "full"), tiny, tok, ROWS, ROWS, reward_fn=Alternating())

    cfg = config(tmp_path, "cut")
    with pytest.raises(KeyboardInterrupt):          # dies in step 4; checkpoint is from step 2, step 3 was logged
        train(cfg, copy.deepcopy(start), tok, ROWS, ROWS, reward_fn=CrashAt(4))
    resumed = copy.deepcopy(start)
    cut = train(cfg, resumed, tok, ROWS, ROWS, reward_fn=Alternating(), resume=True)

    assert all(m["informative_groups"] == 2 for m in lines(full / "metrics.jsonl"))
    for (k, a), b in zip(tiny.state_dict().items(), resumed.state_dict().values()):
        assert torch.allclose(a, b, atol=1e-6), k
    a, b = lines(full / "completions.jsonl"), lines(cut / "completions.jsonl")
    assert [(c["step"], c["prompt_index"], c["completion_ids"]) for c in a] == \
           [(c["step"], c["prompt_index"], c["completion_ids"]) for c in b]
    assert [m["step"] for m in lines(cut / "metrics.jsonl")] == [1, 2, 3, 4, 5]
    assert {m["step"] for m in lines(cut / "discarded_metrics.jsonl")} == {3}
    assert lines(cut / "resumes.jsonl")[0]["from_step"] == 2
    assert any(not torch.equal(x, y) for x, y in zip(start.state_dict().values(), resumed.state_dict().values()))


def test_resume_refuses_a_changed_config(tmp_path, tiny, tok):  # noqa: F811
    train(config(tmp_path, "a", steps=2), tiny, tok, ROWS, ROWS, reward_fn=Alternating())
    with pytest.raises(ValueError, match="lr"):
        train(config(tmp_path, "a", lr=2e-2), tiny, tok, ROWS, ROWS, reward_fn=Alternating(), resume=True)


def test_drift_logged_and_kl_is_zero_before_the_first_update(tmp_path, tiny, tok):  # noqa: F811
    base = copy.deepcopy(tiny).eval()
    d = train(config(tmp_path, "k", steps=3, resume_every=0), tiny, tok, ROWS, ROWS, reward_fn=Alternating(), base_model=base)
    m = lines(d / "metrics.jsonl")
    assert abs(m[0]["kl_to_base"]) < 1e-6 and m[-1]["kl_to_base"] > 1e-6          # lr 1e-2 moves the policy
    for r in m:
        assert 0 < r["entropy"] < 11.6 and r["update_ratio_min"] <= r["update_ratio_max"]
        assert 0 <= r["update_ratio_outside_clip"] <= 1


def test_drift_matches_hand_computation():
    class Fixed(torch.nn.Module):
        def __init__(self, logits): super().__init__(); self.l = logits
        def forward(self, input_ids, attention_mask=None, use_cache=False, logits_to_keep=0):
            from types import SimpleNamespace
            out = self.l.expand(*input_ids.shape, -1)
            return SimpleNamespace(logits=out[:, -logits_to_keep:] if logits_to_keep else out)

    p, q = torch.tensor([0.5, 0.25, 0.25]), torch.tensor([0.25, 0.5, 0.25])
    x = torch.zeros(2, 4, dtype=torch.long)
    mask = torch.tensor([[False, True, True, False], [False, False, True, True]])
    labels = torch.tensor([[0, 0, 1, 0], [0, 0, 0, 2]])
    stats, lp = drift.before_update(Fixed(p.log()), Fixed(q.log()), x, x, labels, mask)
    assert stats["entropy"] == pytest.approx(-(p * p.log()).sum().item())
    assert stats["kl_to_base"] == pytest.approx((p * (p / q).log()).sum().item())
    assert lp.exp().tolist() == pytest.approx([0.5, 0.25, 0.5, 0.25])          # tokens 0, 1, 0, 2
    r = drift.after_update(Fixed(q.log()), x, x, labels, mask, lp)              # ratios 0.5, 2, 0.5, 1
    assert r["update_ratio_min"] == pytest.approx(0.5) and r["update_ratio_max"] == pytest.approx(2.0)
    assert r["update_ratio_outside_clip"] == pytest.approx(0.75)


def test_drift_logging_does_not_change_training(tmp_path, tiny, tok):  # noqa: F811
    other = copy.deepcopy(tiny)
    train(config(tmp_path, "on", steps=2, resume_every=0, kl_sample=8), tiny, tok, ROWS, ROWS, reward_fn=Alternating())
    train(config(tmp_path, "off", steps=2, resume_every=0, kl_sample=0), other, tok, ROWS, ROWS, reward_fn=Alternating())
    tol = 0.0 if next(tiny.parameters()).device.type == "cpu" else 1e-6    # GPU kernels are not bit-deterministic
    for a, b in zip(tiny.state_dict().values(), other.state_dict().values()):
        assert (a - b).abs().max().item() <= tol


def test_sample_rows_spans_different_prompts():
    assert drift.sample_rows(32, 8, 8) == [0, 8, 16, 24] and drift.sample_rows(256, 8, 3) == [0, 8, 16]
