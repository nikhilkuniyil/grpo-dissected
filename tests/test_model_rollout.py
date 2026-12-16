"""Model tests: stop handling, sampling-vs-scoring consistency, reproducibility."""
import pytest
import torch
from grpo.prompts import build_prompt
from grpo.rollout import STOP, build_training_batch, generate_rollouts, token_logprobs

pytestmark = pytest.mark.model
QS = ["Tom has 3 apples and buys 4 more. How many apples does he have?",
      "A shop sells pens for 2 dollars each. How much do 7 pens cost?"]


@pytest.fixture(scope="module")
def rollout(tok, model):
    return generate_rollouts(model, tok, [build_prompt(q) for q in QS], group_size=2, max_new_tokens=80,
                             seed=0, return_logprobs=True)


def test_group_layout_and_prompt_ids(tok, rollout):
    assert len(rollout.completion_ids) == 4
    assert rollout.prompt_ids[0] == rollout.prompt_ids[1] and rollout.prompt_ids[2] == rollout.prompt_ids[3]
    assert rollout.prompt_ids[0] == tok(build_prompt(QS[0]), add_special_tokens=False).input_ids  # padding fully stripped


def test_stop_at_answer_tag(tok, rollout):
    for comp, fin in zip(rollout.completion_ids, rollout.finish):
        text = tok.decode(comp)
        if fin == "stop":
            assert text.count(STOP) == 1
            assert text.rstrip().endswith(STOP)     # nothing generated after the tag
        assert tok.pad_token_id not in comp


def test_length_cap_marks_length(tok, model):
    r = generate_rollouts(model, tok, [build_prompt(QS[0])], group_size=1, max_new_tokens=3, seed=0)
    assert len(r.completion_ids[0]) <= 3 and r.finish[0] == "length"


def test_scored_logprobs_match_sampling_logprobs(tok, model, rollout):
    """Teacher-forced log-probs on the stored ids vs the sampler's own. Also prints the max gap (bf16 CPU)."""
    x, attn, y, m = build_training_batch(rollout.prompt_ids, rollout.completion_ids, tok.pad_token_id)
    with torch.no_grad():
        lp = token_logprobs(model, x, attn, y)
    gaps = []
    for b in range(len(rollout.completion_ids)):
        scored = lp[b][m[b]]
        sampled = torch.tensor(rollout.sample_logprobs[b])
        assert scored.shape == sampled.shape
        gaps.append((scored - sampled).abs().max().item())
    print("max |scored - sampled| logprob gap:", max(gaps))
    assert max(gaps) < 0.1                           # bf16 tolerance; the printed value is the evidence


def test_same_seed_same_samples(tok, model):
    a = generate_rollouts(model, tok, [build_prompt(QS[0])], 2, max_new_tokens=20, seed=5).completion_ids
    b = generate_rollouts(model, tok, [build_prompt(QS[0])], 2, max_new_tokens=20, seed=5).completion_ids
    assert a == b


def test_real_model_logits_to_keep_matches_full(tok, model, rollout):
    x, attn, y, m = build_training_batch(rollout.prompt_ids, rollout.completion_ids, tok.pad_token_id)
    assert int(m.int().argmax(1).min()) > 100          # the prompt really is skipped
    with torch.no_grad():
        full = token_logprobs(model, x, attn, y)
        part = token_logprobs(model, x, attn, y, m)
    assert torch.allclose(part[m], full[m], atol=1e-4)
