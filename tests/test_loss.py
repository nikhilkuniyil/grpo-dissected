import math
from types import SimpleNamespace

import pytest
import torch
from grpo.loss import accumulate_policy_gradient, aggregate, per_token_loss
from grpo.rollout import build_training_batch


def grad_wrt_logprobs(lp_vals, A, mask, old=None, mode="sequence", total=None, max_tokens=None):
    lp = torch.tensor(lp_vals, dtype=torch.float32, requires_grad=True)
    old_t = None if old is None else torch.tensor(old, dtype=torch.float32)
    lt, clipped = per_token_loss(lp, torch.tensor(A), old_t)
    out = aggregate(lt, torch.tensor(mask), total or len(A), mode, max_tokens)
    out.backward()
    return lp.grad, out.item(), clipped


def test_on_policy_gradient_by_hand():
    # row0: 2 completion tokens, A=+2 ; row1: 1 completion token, A=-1. B=2.
    # loss = (1/2) * [ (-A0*r)/2 per token (2 toks) , (-A1*r)/1 ]  => dL/dlp = -A/(n_tokens*B)
    g, val, _ = grad_wrt_logprobs([[-1.0, -2.0, -3.0], [-1.5, -0.5, -9.0]], [2.0, -1.0],
                                  [[True, True, False], [True, False, False]])
    expect = [[-2 / (2 * 2), -2 / (2 * 2), 0.0], [1 / (1 * 2), 0.0, 0.0]]
    assert torch.allclose(g, torch.tensor(expect))
    assert val == pytest.approx(0.5 * (-2.0 + 1.0))       # ratio is exactly 1: loss value = -mean_i(A_i)


def test_zero_advantage_row_counts_in_denominator_but_gives_no_gradient():
    g, val, _ = grad_wrt_logprobs([[-1.0, -1.0], [-1.0, -1.0]], [1.0, 0.0], [[True, True], [True, True]])
    assert g[1].abs().sum() == 0
    assert g[0].tolist() == pytest.approx([-1 / (2 * 2)] * 2)    # B=2 even though row1 has A=0
    assert val == pytest.approx(-0.5)


def test_clipping_cases_by_hand():
    eps = 0.2
    lp = [[0.0, 0.0, 0.0, 0.0]]
    old = [[-math.log(1.5), -math.log(0.5), -math.log(1.5), -math.log(0.5)]]   # ratios 1.5, 0.5, 1.5, 0.5
    # A=+1: ratio 1.5 -> clipped (grad 0); ratio 0.5 -> min(0.5, 0.8)=0.5 unclipped, grad = -A*rho = -0.5
    g, _, clipped = grad_wrt_logprobs(lp, [1.0], [[True] * 4], old=old)
    assert g[0, 0].item() == 0.0 and g[0, 1].item() == pytest.approx(-0.5 / 4)
    assert clipped[0, 0] and not clipped[0, 1]
    # A=-1: ratio 1.5 -> min(-1.5, -1.2) = -1.5 unclipped, grad = -A*rho = +1.5 ; ratio 0.5 -> min(-0.5,-0.8) = -0.8 clipped, grad 0
    g, _, clipped = grad_wrt_logprobs(lp, [-1.0], [[True] * 4], old=old)
    assert g[0, 0].item() == pytest.approx(1.5 / 4) and g[0, 1].item() == 0.0
    assert not clipped[0, 0] and clipped[0, 1]


def test_aggregation_modes_by_hand():
    lt = torch.tensor([[1.0, 3.0, 99.0], [2.0, 99.0, 99.0]])
    mask = torch.tensor([[True, True, False], [True, False, False]])
    assert aggregate(lt, mask, 2, "sequence").item() == pytest.approx(((1 + 3) / 2 + 2 / 1) / 2)
    assert aggregate(lt, mask, 2, "constant", max_tokens=4).item() == pytest.approx(((1 + 3) / 4 + 2 / 4) / 2)
    with pytest.raises(ValueError):
        aggregate(lt, mask, 2, "constant")


class TinyLM(torch.nn.Module):
    """Causal toy LM with the same call signature/outputs as the HF model: h_t = mean_{s<=t} emb(x_s)."""
    def __init__(self, vocab=23, dim=8):
        super().__init__()
        self.emb, self.out = torch.nn.Embedding(vocab, dim), torch.nn.Linear(dim, vocab)

    def forward(self, input_ids, attention_mask=None, logits_to_keep=0):
        e = self.emb(input_ids)
        h = e.cumsum(1) / torch.arange(1, e.shape[1] + 1).view(1, -1, 1)
        if logits_to_keep:
            h = h[:, -logits_to_keep:]
        return SimpleNamespace(logits=self.out(h))


def make_batch(seed=0, B=6):
    g = torch.Generator().manual_seed(seed)
    prompts = [torch.randint(0, 20, (int(torch.randint(3, 7, (1,), generator=g)),), generator=g).tolist() for _ in range(B)]
    comps = [torch.randint(0, 20, (int(torch.randint(1, 6, (1,), generator=g)),), generator=g).tolist() for _ in range(B)]
    A = torch.randn(B, generator=g)
    A[2] = 0.0                                             # a zero-variance-group completion
    return prompts, comps, A


def grads(model):
    return torch.cat([p.grad.flatten() for p in model.parameters()])


def reference_loss_and_grad(model, prompts, comps, A, mode="sequence", max_tokens=None):
    """Independent loop: one sequence at a time, plain log_softmax on that sequence's own tokens."""
    model.zero_grad()
    total = 0.0
    for p, c, a in zip(prompts, comps, A):
        x = torch.tensor([p + c])
        logits = model(x[:, :-1]).logits[0]
        lps = torch.log_softmax(logits, -1)
        idx = torch.arange(len(p) - 1, len(p) + len(c) - 1)       # positions whose label is a completion token
        tok_lp = lps[idx, x[0, idx + 1]]
        per_tok = -(torch.exp(tok_lp - tok_lp.detach()) * a)
        seq = per_tok.mean() if mode == "sequence" else per_tok.sum() / max_tokens
        (seq / len(A)).backward()
        total += seq.item() / len(A)
    return total, grads(model).clone()


@pytest.mark.parametrize("mode,mt", [("sequence", None), ("constant", 16)])
def test_matches_independent_loop(mode, mt):
    torch.manual_seed(0)
    model = TinyLM().eval()
    prompts, comps, A = make_batch()
    ref_loss, ref_grad = reference_loss_and_grad(model, prompts, comps, A, mode, mt)
    x, attn, y, m = build_training_batch(prompts, comps, 22)
    model.zero_grad()
    stats = accumulate_policy_gradient(model, x, attn, y, m, A, microbatch_size=6, mode=mode, max_tokens=mt)
    assert stats["loss"] == pytest.approx(ref_loss, abs=1e-6)
    assert torch.allclose(grads(model), ref_grad, atol=1e-6)


@pytest.mark.parametrize("mb", [1, 2, 4, 5])
def test_gradient_accumulation_equals_one_big_batch(mb):
    torch.manual_seed(0)
    model = TinyLM().eval()
    prompts, comps, A = make_batch()
    x, attn, y, m = build_training_batch(prompts, comps, 22)
    model.zero_grad(); accumulate_policy_gradient(model, x, attn, y, m, A, microbatch_size=6)
    big = grads(model).clone()
    model.zero_grad(); accumulate_policy_gradient(model, x, attn, y, m, A, microbatch_size=mb)
    assert torch.allclose(grads(model), big, atol=1e-6)


def test_extra_right_padding_does_not_change_gradient():
    torch.manual_seed(0)
    model = TinyLM().eval()
    prompts, comps, A = make_batch()
    x, attn, y, m = build_training_batch(prompts, comps, 22)
    model.zero_grad(); accumulate_policy_gradient(model, x, attn, y, m, A, microbatch_size=6)
    base = grads(model).clone()
    pad = lambda t, v: torch.cat([t, torch.full((t.shape[0], 5), v, dtype=t.dtype)], 1)
    model.zero_grad(); accumulate_policy_gradient(model, pad(x, 22), pad(attn, 0), pad(y, 22), pad(m, False), A, 6)
    assert torch.allclose(grads(model), base, atol=1e-6)


def test_masked_positions_have_no_influence_on_loss_or_gradient():
    """Garbage at prompt/pad positions must not change the aggregated loss; mask count = completion tokens."""
    prompts, comps, A = make_batch()
    x, attn, y, m = build_training_batch(prompts, comps, 22)
    lp = torch.randn(6, x.shape[1], requires_grad=True)
    lt, _ = per_token_loss(lp, A)
    base = aggregate(lt, m, 6)
    base.backward()
    g_base = lp.grad.clone()
    lp2 = lp.detach().clone()
    lp2[~m] = 1e6                                      # corrupt every prompt / pad position
    lp2.requires_grad_(True)
    lt2, _ = per_token_loss(lp2, A)
    corrupted = aggregate(lt2, m, 6)
    corrupted.backward()
    assert corrupted.item() == pytest.approx(base.item())
    assert torch.all(lp2.grad[~m] == 0) and torch.allclose(lp2.grad, g_base)
    assert m.sum().item() == sum(len(c) for c in comps)


def test_off_policy_with_old_equal_current_matches_on_policy_gradient():
    torch.manual_seed(0)
    model = TinyLM().eval()
    prompts, comps, A = make_batch()
    x, attn, y, m = build_training_batch(prompts, comps, 22)
    model.zero_grad(); accumulate_policy_gradient(model, x, attn, y, m, A, 3)
    g_on = grads(model).clone()
    from grpo.rollout import token_logprobs
    with torch.no_grad():
        old = token_logprobs(model, x, attn, y)
    model.zero_grad(); stats = accumulate_policy_gradient(model, x, attn, y, m, A, 3, old_logprobs=old)
    assert torch.allclose(grads(model), g_on, atol=1e-6)
    assert stats["clip_fraction"] == 0.0 and stats["mean_ratio"] == pytest.approx(1.0)


def test_skipping_prompt_logits_gives_same_values_and_gradients():
    from grpo.rollout import token_logprobs
    torch.manual_seed(0)
    model = TinyLM().eval()
    prompts, comps, _ = make_batch()
    x, attn, y, m = build_training_batch(prompts, comps, 22)
    assert int(m.int().argmax(1).min()) > 0           # otherwise nothing is skipped and the test proves nothing
    full = token_logprobs(model, x, attn, y)
    model.zero_grad(); (full * m).sum().backward(); g_full = grads(model).clone()
    part = token_logprobs(model, x, attn, y, m)
    model.zero_grad(); (part * m).sum().backward()
    assert torch.allclose(part[m], full[m], atol=1e-6)
    assert torch.allclose(grads(model), g_full, atol=1e-6)
