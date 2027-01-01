"""Private on-disk format. Only the research run directory is writable."""
import hashlib
import json
import os
from pathlib import Path

import numpy as np

MODELS = {
    "text": "google-t5/t5-small",
    "vae": "stabilityai/sd-vae-ft-mse",
    "vision": "facebook/dinov2-small",
    "judge": "google/siglip-base-patch16-224",
    "caption": "Salesforce/blip-image-captioning-base",
}
DIT = dict(width=384, depth=12, heads=6, patch=2, text_dim=512, latent=32,
           swiglu=True, rmsnorm=True, rope_2d=True, qk_norm=True, adaln_single=True,
           fused_qkv=True, registers=4, pad_text_mult=8)
TOKENS = 64
GRID = (5, 9)
GROUP = 8


def read(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def write(path, data):
    path = Path(path)
    tmp = path.with_suffix(path.suffix + ".part")
    tmp.write_text(json.dumps(data, ensure_ascii=False, indent=2, allow_nan=False), encoding="utf-8")
    os.replace(tmp, path)


def digest(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True).encode()).hexdigest()


def layouts(c):
    n = max(c["sizes"]) + 2 * c["holdout"]
    return {
        "text": (np.float16, (n+1, TOKENS, 512)),  # last row is the null caption
        "length": (np.uint8, (n+1,)),
        "latent": (np.float16, (n, 8, c["height"]//8, c["width"]//8)),
        "teacher": (np.float16, (max(c["sizes"]), 1 + GRID[0]*GRID[1], 384)),
        "reference": (np.uint8, (2*c["holdout"], 224, 224, 3)),
    }


def arrays(root, c, mode="r", *, teacher=True):
    return {key: np.memmap(root/(key+".bin"), dtype=dtype, shape=shape, mode=mode)
            for key, (dtype, shape) in layouts(c).items() if teacher or key != "teacher"}


def progress(label, message):
    print(f"[{label}] {message}", flush=True)
