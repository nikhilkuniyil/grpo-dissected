import os
from pathlib import Path

# Keep every script, test and shell using the same model cache inside the project (avoids re-downloading).
os.environ.setdefault("HF_HOME", str(Path(__file__).resolve().parent.parent / ".hf_cache"))

MODEL_REPO, MODEL_REV = "allenai/OLMo-2-0425-1B", "a1847dff35000b4271fa70afc5db10fd29fedbdf"
