"""End-to-end smoke test of the loop on a tiny random OLMo-2-shaped model (real tokenizer, stub reward)."""
import json

import pytest
import torch
from transformers import Olmo2Config, Olmo2ForCausalLM

from grpo.reward import RewardResult
from grpo.train import TrainConfig, train

ROWS = [{"question": f"What is {i} plus 1?", "answer": f"#### {i + 1}"} for i in range(6)]


class Alternating:
    """Reward 1,0,1,0,... in call order, so every group of 2 is mixed (non-zero advantages)."""
    def __init__(self): self.n = 0
    def __call__(self, text, gold):
        self.n += 1
        return RewardResult(float(self.n % 2), True)


DEVICES = ["cpu"] + (["mps"] if torch.backends.mps.is_available() else []) + (["cuda"] if torch.cuda.is_available() else [])


@pytest.fixture(params=DEVICES)
def tiny(tok, request):
    torch.manual_seed(0)
    cfg = Olmo2Config(vocab_size=100352, hidden_size=32, intermediate_size=64, num_hidden_layers=2,
                      num_attention_heads=4, num_key_value_heads=4, max_position_embeddings=1024,
                      pad_token_id=tok.pad_token_id, eos_token_id=tok.eos_token_id)
    return Olmo2ForCausalLM(cfg).float().eval().to(request.param)


def run(tmp_path, tiny, tok, **kw):
    cfg = TrainConfig(run_id="smoke", group_size=2, rollouts_per_step=4, steps=2, max_new_tokens=6, microbatch_size=2,
                      eval_every=2, eval_n=2, out_dir=str(tmp_path), seed=0, **kw)
    return cfg, train(cfg, tiny, tok, ROWS, ROWS, reward_fn=Alternating())


def test_loop_runs_logs_and_updates_weights(tmp_path, tiny, tok):
    before = {k: v.clone() for k, v in tiny.state_dict().items()}
    cfg, d = run(tmp_path, tiny, tok)
    changed = sum(not torch.equal(before[k], v) for k, v in tiny.state_dict().items())
    assert changed > 0
    assert next(tiny.parameters()).dtype == torch.float32
    metrics = [json.loads(l) for l in open(d / "metrics.jsonl")]
    assert [m["step"] for m in metrics] == [0, 1, 2] and metrics[-1]["rollouts_seen"] == 8
    assert all(m["mixed_group_frac"] == 1.0 and m["informative_groups"] == 2 for m in metrics[1:])
    for k in ("val_greedy_acc", "val_sampled_acc"):
        assert k in metrics[0] and k in metrics[-1] and k not in metrics[1]      # step-0 baseline + every eval_every
    comps = [json.loads(l) for l in open(d / "completions.jsonl")]
    assert len(comps) == 8 and all(len(c["logprobs"]) == len(c["completion_ids"]) for c in comps)
    assert all(lp <= 0 for c in comps for lp in c["logprobs"])
    vals = [json.loads(l) for l in open(d / "val_completions.jsonl")]
    assert {v["step"] for v in vals} == {0, 2} and {v["mode"] for v in vals} == {"greedy", "sample"}
    assert len(vals) == 2 * 2 * cfg.eval_n and all({"question_index", "text", "reward", "format_ok"} <= set(v) for v in vals)
    env = json.load(open(d / "config.json"))
    assert env["config"]["group_size"] == 2 and "torch" in env["env"]


def test_run_directory_is_never_overwritten(tmp_path, tiny, tok):
    run(tmp_path, tiny, tok)
    with pytest.raises(FileExistsError):
        run(tmp_path, tiny, tok)


def test_zero_advantage_means_no_weight_change(tmp_path, tiny, tok):
    before = {k: v.clone() for k, v in tiny.state_dict().items()}
    cfg = TrainConfig(run_id="flat", group_size=2, rollouts_per_step=4, steps=1, max_new_tokens=4, microbatch_size=2,
                      eval_every=0, out_dir=str(tmp_path))
    train(cfg, tiny, tok, ROWS, ROWS, reward_fn=lambda t, g: RewardResult(0.0, False))   # all-wrong everywhere
    assert all(torch.equal(before[k], v) for k, v in tiny.state_dict().items())


def test_config_roundtrip(tmp_path):
    p = tmp_path / "c.json"
    json.dump({"run_id": "x", "group_size": 4}, open(p, "w"))
    c = TrainConfig.from_json(p)
    assert c.group_size == 4 and c.lr == 1e-5 and c.rollouts_per_step == 256


@pytest.mark.parametrize("gen_batch", [2, 100])
def test_chunked_generation_keeps_group_layout(tmp_path, tiny, tok, gen_batch):
    """3 prompts x G=2, generated in chunks of 1 prompt or all at once: rows must stay grouped by prompt."""
    from grpo.train import train_step
    cfg = TrainConfig(run_id="c", group_size=2, max_new_tokens=5, gen_batch=gen_batch, microbatch_size=2, grad_checkpointing=False)
    opt = torch.optim.AdamW(tiny.parameters(), lr=1e-5)
    metrics, recs = train_step(cfg, tiny, opt, tok, ROWS[:3], seed=0, reward_fn=Alternating())
    assert [r["prompt_pos"] for r in recs] == [0, 0, 1, 1, 2, 2] and [r["sample"] for r in recs] == [0, 1] * 3
    assert metrics["informative_groups"] == 3
    assert all(p.grad is None for p in tiny.parameters())          # gradients freed after the step


def test_force_length_generates_exactly_max_tokens(tiny, tok):
    from grpo.rollout import generate_rollouts
    r = generate_rollouts(tiny, tok, ["Hi"], 2, max_new_tokens=7, force_length=True)
    assert [len(c) for c in r.completion_ids] == [7, 7]
