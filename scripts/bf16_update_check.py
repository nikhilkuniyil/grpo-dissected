"""Do lr=1e-5 Adam-sized updates survive in bf16 weights? Uses real OLMo-2 1B weights. An Adam step is ~ lr*sign(g)."""
import torch
from transformers import AutoModelForCausalLM

REPO, REV = "allenai/OLMo-2-0425-1B", "a1847dff35000b4271fa70afc5db10fd29fedbdf"
m = AutoModelForCausalLM.from_pretrained(REPO, revision=REV, dtype=torch.float32)
torch.manual_seed(0)
lr = 1e-5
print(f"{'tensor':45s} {'|w| median':>10s} {'bf16 weights changed':>22s} {'fp32 weights changed':>21s}")
for name in ["model.layers.0.self_attn.q_proj.weight", "model.layers.8.mlp.up_proj.weight", "model.layers.15.mlp.down_proj.weight", "model.embed_tokens.weight"]:
    w = dict(m.named_parameters())[name].detach()
    upd = lr * torch.sign(torch.randn_like(w))          # first-step Adam update magnitude
    wb = w.to(torch.bfloat16)
    changed_bf16 = ((wb - upd.to(torch.bfloat16)) != wb).float().mean().item()   # bf16 weight - bf16 update, rounded to bf16
    changed_bf16_f32upd = ((wb.float() - upd).to(torch.bfloat16) != wb).float().mean().item()   # exact update then round
    changed_fp32 = ((w - upd) != w).float().mean().item()
    print(f"{name:45s} {w.abs().median().item():10.4f} {changed_bf16_f32upd*100:20.1f}% {changed_fp32*100:20.1f}%")
