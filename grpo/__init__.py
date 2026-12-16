import os
from pathlib import Path

# Keep every script, test and shell using the same model cache inside the project (avoids re-downloading).
os.environ.setdefault("HF_HOME", str(Path(__file__).resolve().parent.parent / ".hf_cache"))

# transformers otherwise downloads GPU kernels from the Hub at run time: code outside our pins, and it fails offline.
os.environ["USE_HUB_KERNELS"] = "NO"

MODEL_REPO, MODEL_REV = "allenai/OLMo-2-0425-1B", "a1847dff35000b4271fa70afc5db10fd29fedbdf"
