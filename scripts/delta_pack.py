"""Ship a bf16 snapshot as a compressed difference from the base model (about 27% of the size), and rebuild it exactly.
  python -m scripts.delta_pack pack   SNAPSHOT.safetensors PACK.npz        # where the base model is cached (laptop)
  python -m scripts.delta_pack unpack PACK.npz SNAPSHOT.safetensors        # where the base model is cached (GPU machine)
Difference = bit pattern of the snapshot's bf16 value XOR the bf16-rounded base value; unchanged weights become zero,
so it compresses well. Every tensor carries a SHA-256 of its original bytes and unpack refuses to write on a mismatch."""
import glob
import hashlib
import json
import sys
import zlib

import grpo  # noqa: F401
import numpy as np
import torch
from huggingface_hub import snapshot_download
from safetensors import safe_open
from safetensors.torch import save_file

from grpo import MODEL_REPO, MODEL_REV


def base_index():
    d = snapshot_download(MODEL_REPO, revision=MODEL_REV, local_files_only=True)
    idx = {}
    for f in sorted(glob.glob(d + "/*.safetensors")):
        with safe_open(f, "pt") as h:
            idx.update({k: f for k in h.keys()})
    return idx


def base_bf16(idx, k):
    with safe_open(idx[k], "pt") as h:
        return h.get_tensor(k).to(torch.bfloat16)


def planes(x16: np.ndarray):
    b = x16.astype("<u2").view(np.uint8).reshape(-1, 2)
    return b[:, 0].tobytes(), b[:, 1].tobytes()


def pack(snap, out):
    idx, arrays, meta = base_index(), {}, {}
    with safe_open(snap, "pt") as h:
        for n, k in enumerate(h.keys()):
            s = h.get_tensor(k)
            assert s.dtype == torch.bfloat16, (k, s.dtype)
            x = (s.contiguous().view(torch.int16) ^ base_bf16(idx, k).view(torch.int16)).numpy().reshape(-1)
            lo, hi = planes(x)
            arrays[f"{n}_lo"] = np.frombuffer(zlib.compress(lo, 6), np.uint8)
            arrays[f"{n}_hi"] = np.frombuffer(zlib.compress(hi, 6), np.uint8)
            meta[str(n)] = {"name": k, "shape": list(s.shape), "sha256": hashlib.sha256(s.contiguous().view(torch.uint8).numpy().tobytes()).hexdigest()}
    arrays["meta"] = np.frombuffer(json.dumps(meta).encode(), np.uint8)
    np.savez(out, **arrays)


def unpack(pack_path, out):
    idx, z, tensors = base_index(), np.load(pack_path, allow_pickle=False), {}
    meta = json.loads(z["meta"].tobytes())
    for n, m in meta.items():
        k, shape = m["name"], tuple(m["shape"])
        lo = np.frombuffer(zlib.decompress(z[f"{n}_lo"].tobytes()), np.uint8)
        hi = np.frombuffer(zlib.decompress(z[f"{n}_hi"].tobytes()), np.uint8)
        x = torch.from_numpy(np.stack([lo, hi], 1).copy().view("<i2").reshape(shape))
        t = (x ^ base_bf16(idx, k).view(torch.int16)).view(torch.bfloat16)
        got = hashlib.sha256(t.contiguous().view(torch.uint8).numpy().tobytes()).hexdigest()
        if got != m["sha256"]:
            raise SystemExit(f"CHECKSUM MISMATCH for {k}; nothing written")
        tensors[k] = t
    save_file(tensors, out, metadata={"format": "pt"})
    print(f"rebuilt {len(tensors)} tensors, all checksums match -> {out}")


if __name__ == "__main__":
    {"pack": pack, "unpack": unpack}[sys.argv[1]](sys.argv[2], sys.argv[3])
