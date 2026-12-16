"""Sampling completions and scoring them, with ONE set of token ids used for both.

Design rules (each fixes a v1 bug):
  1. The prompt is tokenised once. The very same ids are used for sampling and for the update.
  2. Completion ids come straight from the sampler. Nothing is decoded to text and re-tokenised.
  3. Prompts are LEFT padded for generation. Scoring uses right padding plus an explicit mask and
     reads each position's own logits, never logits[:, -1].
  4. Sampling is at temperature 1.0 with no top-k/top-p, so the sampling distribution is exactly the
     distribution we score (v1 sampled at T=0.7/top-p 0.9 but scored the full T=0.7 distribution).
Groups: row i*G ... i*G+G-1 of every list are the G completions of prompt i (what advantages.py expects).
"""
from dataclasses import dataclass
from typing import List, Optional

import torch

STOP = "</answer>"


@dataclass
class RolloutBatch:
    prompt_ids: List[List[int]]        # unpadded, one per completion (repeated G times per prompt)
    completion_ids: List[List[int]]    # unpadded; ends with the token that completed STOP, or EOS, or is cut at max length
    finish: List[str]                  # "stop" (saw </answer>), "eos", or "length"
    sample_logprobs: Optional[List[List[float]]]   # log p of each sampled token under the sampler, if requested
    group_size: int


@torch.no_grad()
def generate_rollouts(model, tok, prompts: List[str], group_size: int, max_new_tokens: int = 512,
                      seed: int = 0, return_logprobs: bool = False, greedy: bool = False, force_length: bool = False) -> RolloutBatch:
    tok.padding_side = "left"
    enc = tok(prompts, return_tensors="pt", padding=True, add_special_tokens=False)
    ids = enc.input_ids.repeat_interleave(group_size, 0)
    mask = enc.attention_mask.repeat_interleave(group_size, 0)
    ids, mask = ids.to(model.device), mask.to(model.device)     # sample on the model's device, not the CPU
    torch.manual_seed(seed)
    stopping = dict(stop_strings=[STOP], tokenizer=tok)
    if force_length:      # memory stress test only: ignore stop tag and EOS, always generate max_new_tokens
        stopping = dict(eos_token_id=None, min_new_tokens=max_new_tokens)
    out = model.generate(
        input_ids=ids, attention_mask=mask, do_sample=not greedy,
        **({} if greedy else dict(temperature=1.0, top_k=0, top_p=1.0)),
        max_new_tokens=max_new_tokens, pad_token_id=tok.pad_token_id, **stopping,
        return_dict_in_generate=True, output_logits=return_logprobs,
    )
    seqs = out.sequences[:, ids.shape[1]:].cpu()
    ids, mask = ids.cpu(), mask.cpu()
    prompt_ids, completion_ids, finish, logps = [], [], [], []
    for i in range(seqs.shape[0]):
        prompt_ids.append(ids[i][mask[i].bool()].tolist())
        row = seqs[i].tolist()
        n = row.index(tok.pad_token_id) if tok.pad_token_id in row else len(row)   # generate pads finished rows
        comp = row[:n]
        completion_ids.append(comp)
        if STOP in tok.decode(comp):
            finish.append("stop")
        elif tok.eos_token_id in comp:
            finish.append("eos")
        else:
            finish.append("length")
        if return_logprobs:
            lp = [torch.log_softmax(out.logits[t][i].float(), -1)[comp[t]].item() for t in range(n)]
            logps.append(lp)
    return RolloutBatch(prompt_ids, completion_ids, finish, logps if return_logprobs else None, group_size)


def build_training_batch(prompt_ids: List[List[int]], completion_ids: List[List[int]], pad_id: int):
    """Concatenate prompt+completion ids (no retokenisation) and shift for next-token scoring.

    Returns input_ids, attention_mask, labels, completion_mask, all (B, T-1), right padded.
    completion_mask[b, t] is True exactly where labels[b, t] is a completion token, i.e. the logits at
    position t predict a completion token. Prompt tokens and padding are never in the loss.
    """
    full = [p + c for p, c in zip(prompt_ids, completion_ids)]
    B, T = len(full), max(len(f) for f in full)
    x = torch.full((B, T), pad_id, dtype=torch.long)
    attn = torch.zeros((B, T), dtype=torch.long)
    cmask = torch.zeros((B, T), dtype=torch.bool)
    for b, (p, c) in enumerate(zip(prompt_ids, completion_ids)):
        x[b, : len(p) + len(c)] = torch.tensor(p + c)
        attn[b, : len(p) + len(c)] = 1
        cmask[b, len(p) : len(p) + len(c)] = True
    return x[:, :-1], attn[:, :-1], x[:, 1:], cmask[:, 1:]


def token_logprobs(model, input_ids, attention_mask, labels, completion_mask=None) -> torch.Tensor:
    """log p(label_t | tokens_<=t), float32, shape (B, T-1).

    With completion_mask, logits are only computed from the first position that predicts a completion token in any
    row (HF `logits_to_keep`), which skips the long prompt. Positions before it are returned as 0 and MUST be
    masked by the caller (the loss does). Still materialises (B, kept, vocab) in float32.
    """
    T = input_ids.shape[1]
    start = 0 if completion_mask is None else int(completion_mask.int().argmax(1).min())
    kw = {} if start == 0 else {"logits_to_keep": T - start}
    logits = model(input_ids=input_ids, attention_mask=attention_mask, **kw).logits.float()
    lp = torch.log_softmax(logits, -1).gather(-1, labels[:, start:].unsqueeze(-1)).squeeze(-1)
    if start == 0:
        return lp
    return torch.cat([lp.new_zeros(lp.shape[0], start), lp], 1)
