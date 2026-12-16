import os
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parent.parent
os.environ.setdefault("HF_HOME", str(ROOT / ".hf_cache"))
os.environ.setdefault("HF_HUB_OFFLINE", "1")
REPO, REV = "allenai/OLMo-2-0425-1B", "a1847dff35000b4271fa70afc5db10fd29fedbdf"


def require_cached(filename):
    """Skip unless the pinned file is in whichever HF cache is active (hosts may preset HF_HOME)."""
    from huggingface_hub import try_to_load_from_cache
    if not isinstance(try_to_load_from_cache(REPO, filename, revision=REV), str):
        pytest.skip("model not downloaded")


@pytest.fixture(scope="session")
def tok():
    from transformers import AutoTokenizer
    require_cached("tokenizer.json")
    t = AutoTokenizer.from_pretrained(REPO, revision=REV)
    t.padding_side = "left"        # always left for generation
    return t


@pytest.fixture(scope="session")
def model():
    import torch
    from transformers import AutoModelForCausalLM
    require_cached("model.safetensors.index.json")
    return AutoModelForCausalLM.from_pretrained(REPO, revision=REV, dtype=torch.bfloat16).eval()
