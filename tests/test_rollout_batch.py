"""No-model tests for build_training_batch (shifting, masks, no retokenisation)."""
import torch
from grpo.rollout import build_training_batch

PAD = 99


def test_shift_and_mask_by_hand():
    prompts = [[1, 2, 3], [4, 5]]
    comps = [[10, 11], [20, 21, 22]]
    x, attn, y, m = build_training_batch(prompts, comps, PAD)
    # full[0] = 1 2 3 10 11 ; full[1] = 4 5 20 21 22 ; T = 5 -> shifted length 4
    assert x.tolist() == [[1, 2, 3, 10], [4, 5, 20, 21]]
    assert y.tolist() == [[2, 3, 10, 11], [5, 20, 21, 22]]
    assert m.tolist() == [[False, False, True, True], [False, True, True, True]]
    assert attn.tolist() == [[1, 1, 1, 1], [1, 1, 1, 1]]


def test_padding_not_in_mask_and_labels_of_masked_positions_are_completion_tokens():
    prompts = [[1, 2, 3, 4], [7]]
    comps = [[10], [20, 21]]
    x, attn, y, m = build_training_batch(prompts, comps, PAD)
    assert m.sum().item() == 3                      # exactly the 3 completion tokens
    assert y[m].tolist() == [10, 20, 21]            # identical ids to what was sampled
    assert attn[1].tolist() == [1, 1, 1, 0]         # trailing positions are padding
    assert not m[1, 3]


def test_mask_count_equals_completion_lengths_per_row():
    prompts = [[1] * 5, [2] * 3, [3] * 7]
    comps = [[9] * 4, [8] * 1, [7] * 6]
    _, _, _, m = build_training_batch(prompts, comps, PAD)
    assert m.sum(1).tolist() == [4, 1, 6]
