"""Sanity checks on the pinned OLMo-2 1B: tokenizer settings, prompt tokenization, one greedy generation."""
import time, torch
from transformers import AutoModelForCausalLM, AutoTokenizer
from grpo.prompts import build_prompt

REPO, REV = "allenai/OLMo-2-0425-1B", "a1847dff35000b4271fa70afc5db10fd29fedbdf"
tok = AutoTokenizer.from_pretrained(REPO, revision=REV)
print("padding_side:", tok.padding_side, "| pad:", tok.pad_token, tok.pad_token_id, "| eos:", tok.eos_token, tok.eos_token_id, "| bos:", tok.bos_token, tok.bos_token_id)
p = build_prompt("Tom has 3 apples and buys 4 more. How many apples does he have?")
ids = tok(p, return_tensors="pt")
print("prompt tokens:", ids.input_ids.shape[1], "| first 5:", ids.input_ids[0, :5].tolist(), "| last 5:", tok.convert_ids_to_tokens(ids.input_ids[0, -5:]))
t = time.time()
model = AutoModelForCausalLM.from_pretrained(REPO, revision=REV, torch_dtype=torch.bfloat16).eval()
print(f"loaded in {time.time()-t:.0f}s; params {sum(x.numel() for x in model.parameters())/1e9:.3f}B; dtype {next(model.parameters()).dtype}")
print("generation_config:", model.generation_config.to_dict())
t = time.time()
with torch.no_grad():
    out = model.generate(**ids, max_new_tokens=60, do_sample=False, pad_token_id=tok.pad_token_id)
print(f"gen {time.time()-t:.0f}s")
print(repr(tok.decode(out[0, ids.input_ids.shape[1]:])))
