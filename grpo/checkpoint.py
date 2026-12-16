"""Exact-resume checkpoints: fp32 weights + AdamW state + data-order position, about 18 GB for the 1B model.

Only the latest one is kept. It is written to a temporary file and then renamed, so a crash while saving leaves the
previous checkpoint intact; that needs room for two copies on disk during the write. Generation seeds are derived
from the step number, so no torch RNG state is needed.
"""
import os
from pathlib import Path

import torch


def save_resume(path, model, opt, **loop_state):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".tmp")
    torch.save({"model": model.state_dict(), "optimizer": opt.state_dict(), **loop_state}, tmp)
    os.replace(tmp, path)


def load_resume(path, model, opt) -> dict:
    state = torch.load(path, map_location="cpu", weights_only=True, mmap=True)
    model.load_state_dict(state.pop("model"))
    opt.load_state_dict(state.pop("optimizer"))      # moves the moments to the parameters' device and dtype
    return state
