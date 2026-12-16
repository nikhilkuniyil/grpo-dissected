"""v1 bug check: with padding, generation and logits must match the unpadded single-sequence results."""
import pytest
import torch
from grpo.prompts import build_prompt

pytestmark = pytest.mark.model
QS = ["Tom has 3 apples and buys 4 more. How many apples does he have?",
      "A train travels 60 miles in 2 hours and then 90 miles in 3 hours. What is its average speed in miles per hour for the whole trip?"]


def test_prompts_have_different_lengths(tok):
    lens = [len(tok(build_prompt(q)).input_ids) for q in QS]
    assert lens[0] != lens[1]


def test_left_padded_batch_matches_single_greedy(tok, model):
    prompts = [build_prompt(q) for q in QS]
    singles = []
    for p in prompts:
        e = tok(p, return_tensors="pt")
        with torch.no_grad():
            out = model.generate(**e, max_new_tokens=25, do_sample=False, pad_token_id=tok.pad_token_id)
        singles.append(out[0, e.input_ids.shape[1]:].tolist())
    b = tok(prompts, return_tensors="pt", padding=True)
    assert (b.attention_mask[0] == 0).any() or (b.attention_mask[1] == 0).any()   # padding really present
    with torch.no_grad():
        out = model.generate(**b, max_new_tokens=25, do_sample=False, pad_token_id=tok.pad_token_id)
    batched = [out[i, b.input_ids.shape[1]:].tolist() for i in range(2)]
    assert batched == singles


def test_right_padding_changes_next_token_logits_when_read_at_last_position(tok, model):
    """Reproduces the v1 bug: reading logits[:, -1] on right-padded input reads a pad position."""
    prompts = [build_prompt(q) for q in QS]
    short = int(torch.tensor([len(tok(p).input_ids) for p in prompts]).argmin())
    tok.padding_side = "right"
    try:
        b = tok(prompts, return_tensors="pt", padding=True)
    finally:
        tok.padding_side = "left"
    with torch.no_grad():
        wrong = model(**b).logits[short, -1].float()
        n = int(b.attention_mask[short].sum())
        right = model(**b).logits[short, n - 1].float()
    assert not torch.allclose(wrong.softmax(-1), right.softmax(-1), atol=1e-3)
