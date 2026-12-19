import torch

from scripts.transplant import build_state, key_group, parse_condition, safe_name


def toy():
    torch.manual_seed(0)
    keys = ["model.embed_tokens.weight", "lm_head.weight", "model.norm.weight",
            "model.layers.0.self_attn.q_proj.weight", "model.layers.0.self_attn.q_norm.weight",
            "model.layers.0.mlp.down_proj.weight", "model.layers.0.post_attention_layernorm.weight",
            "model.layers.1.self_attn.v_proj.weight", "model.layers.1.mlp.up_proj.weight"]
    base = {k: torch.randn(6, 4).to(torch.bfloat16) for k in keys}
    src = {k: (v.float() + 0.1 * torch.randn(6, 4)).to(torch.bfloat16) for k, v in base.items()}
    return base, src


def same(a, b):
    return torch.equal(a, b)


def test_alpha_zero_is_base_and_alpha_one_all_is_source():
    base, src = toy()
    z = build_state(base, src, parse_condition("add:all@alpha=0"))
    one = build_state(base, src, parse_condition("add:all"))
    for k in base:
        assert same(z[k], base[k]) and same(one[k], src[k]), k


def test_base_and_full():
    base, src = toy()
    b, f = build_state(base, src, parse_condition("base")), build_state(base, src, parse_condition("full"))
    assert all(same(b[k], base[k]) and same(f[k], src[k]) for k in base)


def test_add_and_knock_partition_by_type():
    base, src = toy()
    cond = "v_proj,norms"
    add, knock = build_state(base, src, parse_condition("add:" + cond)), build_state(base, src, parse_condition("knock:" + cond))
    chosen = {"model.layers.1.self_attn.v_proj.weight", "model.norm.weight", "model.layers.0.self_attn.q_norm.weight",
              "model.layers.0.post_attention_layernorm.weight"}
    for k in base:
        assert same(add[k], src[k] if k in chosen else base[k]), k
        assert same(knock[k], base[k] if k in chosen else src[k]), k


def test_layer_restriction():
    base, src = toy()
    add = build_state(base, src, parse_condition("add:attn,mlp@layers=1-1"))
    assert same(add["model.layers.1.self_attn.v_proj.weight"], src["model.layers.1.self_attn.v_proj.weight"])
    assert same(add["model.layers.1.mlp.up_proj.weight"], src["model.layers.1.mlp.up_proj.weight"])
    assert same(add["model.layers.0.mlp.down_proj.weight"], base["model.layers.0.mlp.down_proj.weight"])
    assert same(add["model.norm.weight"], base["model.norm.weight"])       # outside every layer: untouched under layers=


def test_random_control_keeps_magnitudes_and_zeros():
    base, src = toy()
    k = "model.layers.1.self_attn.v_proj.weight"
    rnd = build_state(base, src, parse_condition("add:v_proj@random"))
    d, r = src[k].float() - base[k].float(), rnd[k].float() - base[k].float()
    assert torch.allclose(d.abs(), r.abs(), atol=1e-2) and not torch.equal(torch.sign(d), torch.sign(r))
    assert same(rnd["model.layers.0.mlp.down_proj.weight"], base["model.layers.0.mlp.down_proj.weight"])


def test_dose_is_linear_in_float():
    base, src = toy()
    k = "model.layers.0.mlp.down_proj.weight"
    half = build_state(base, src, parse_condition("add:down_proj@alpha=0.5"))[k].float()
    expect = (base[k].float() + 0.5 * (src[k].float() - base[k].float())).to(torch.bfloat16).float()
    assert torch.equal(half, expect)


def test_parsing_and_names():
    assert key_group("model.layers.3.mlp.gate_proj.weight") == ("gate_proj", 3)
    assert key_group("model.layers.3.post_feedforward_layernorm.weight") == ("norms", 3)
    assert key_group("model.rotary.inv_freq") is None
    for bad in ("add:", "add:foo", "zap:v_proj", "add:v_proj@what"):
        try:
            parse_condition(bad)
        except ValueError:
            continue
        raise AssertionError(bad)
    assert "/" not in safe_name("add:v_proj,o_proj@layers=0-4@alpha=0.5")
