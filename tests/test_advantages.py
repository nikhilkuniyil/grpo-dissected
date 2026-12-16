import math
import pytest
import torch
from grpo.advantages import group_advantages


def binary_group(G, k):
    """One prompt, k correct of G."""
    return torch.tensor([[1.0] * k + [0.0] * (G - k)])


@pytest.mark.parametrize("r", [0.0, 1.0])
def test_constant_groups_give_zero(r):
    rewards = torch.full((3, 8), r)
    for norm in (True, False):
        assert torch.all(group_advantages(rewards, normalize_std=norm) == 0)


@pytest.mark.parametrize("G", [2, 4, 8, 16])
def test_std_identity(G):
    """k correct of G: correct gets sqrt((G-k)/k), wrong gets -sqrt(k/(G-k))."""
    for k in range(1, G):
        a = group_advantages(binary_group(G, k))[0]
        assert a[0].item() == pytest.approx(math.sqrt((G - k) / k), rel=1e-5)
        assert a[-1].item() == pytest.approx(-math.sqrt(k / (G - k)), rel=1e-5)


def test_one_correct_of_eight_by_hand():
    # mean 1/8, population var = (1/8)(7/8) = 7/64, std = sqrt(7)/8
    # correct: (7/8)/(sqrt7/8) = sqrt7 ; wrong: (-1/8)/(sqrt7/8) = -1/sqrt7
    a = group_advantages(binary_group(8, 1))[0]
    assert a[0].item() == pytest.approx(math.sqrt(7), rel=1e-5)
    assert a[1].item() == pytest.approx(-1 / math.sqrt(7), rel=1e-5)


def test_g2_mixed_group_is_factor_two():
    """With G=2 and one correct, std is 0.5, so GRPO advantage = 2 x centred."""
    rewards = binary_group(2, 1)
    grpo = group_advantages(rewards, normalize_std=True)
    centred = group_advantages(rewards, normalize_std=False)
    assert torch.allclose(grpo, 2 * centred, atol=1e-6)
    assert centred[0].tolist() == [0.5, -0.5]


def test_centred_sums_to_zero_per_group():
    rewards = torch.rand(5, 7)
    for norm in (True, False):
        assert torch.allclose(group_advantages(rewards, norm).sum(dim=1), torch.zeros(5), atol=1e-5)


def test_uses_population_not_sample_std():
    rewards = torch.tensor([[1.0, 0.0, 0.0, 0.0]])
    pop = rewards.std(unbiased=False).item()
    sample = rewards.std(unbiased=True).item()
    assert pop != pytest.approx(sample)
    got = group_advantages(rewards)[0, 0].item()
    assert got == pytest.approx(0.75 / pop, rel=1e-5)


def test_groups_are_independent_rows():
    rewards = torch.cat([binary_group(4, 1), binary_group(4, 3), binary_group(4, 0)])
    out = group_advantages(rewards)
    for i in range(3):
        assert torch.allclose(out[i : i + 1], group_advantages(rewards[i : i + 1]))


def test_non_binary_rewards():
    a = group_advantages(torch.tensor([[0.0, 0.5, 1.0]]))[0]
    std = math.sqrt(((0.5) ** 2 + 0 + 0.5**2) / 3)
    assert a.tolist() == pytest.approx([-0.5 / std, 0.0, 0.5 / std], rel=1e-5)


def test_rejects_wrong_shape():
    with pytest.raises(ValueError):
        group_advantages(torch.zeros(8))
