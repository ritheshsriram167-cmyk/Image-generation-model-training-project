"""Publish inference weights after a successful training run."""
import errno
import hashlib
import json
import os
import re
import shutil
import tempfile
from pathlib import Path

import torch
from safetensors import safe_open
from safetensors.torch import save_file

from src.config import check_disk, digest, read_json, resolve_output_dir, resolve_scratch


def model_path(c, model_id):
    if not re.fullmatch(r"[0-9a-f]{16}-s[0-9]+-[0-9a-f]{12}", model_id):
        raise ValueError("Invalid model identifier")
    return resolve_output_dir(c) / f"image-lab-{model_id}.safetensors"


def model_info(c, model_id):
    path = model_path(c, model_id)
    if path.is_symlink() or not path.is_file():
        raise FileNotFoundError("Model file unavailable")
    with safe_open(str(path), framework="pt", device="cpu") as weights:
        meta = weights.metadata() or {}
        if meta.get("image_lab") != model_id or not weights.keys():
            raise ValueError("Invalid model file")
    stat = path.stat()
    return dict(id=model_id, name=path.name, size_bytes=stat.st_size,
                image_size=int(meta["image_size"]), step=int(meta["step"]),
                run_id=meta["run_id"], created=stat.st_mtime, tiny=meta.get("tiny") == "true")


def _publish(source: Path, dest: Path):
    dest.parent.mkdir(parents=True, exist_ok=True)
    try:
        os.link(source, dest)
        return
    except OSError as exc:
        if exc.errno not in (errno.EXDEV, errno.EPERM, errno.ENOTSUP):
            raise
    # Separate mounts cannot share a link. Only open the final filename, exclusively.
    with source.open("rb") as src:
        out = dest.open("xb")
        try:
            with out:
                shutil.copyfileobj(src, out, length=4 << 20)
                out.flush()
                os.fsync(out.fileno())
                if out.tell() != source.stat().st_size:
                    raise OSError("Incomplete model export")
        except BaseException:
            dest.unlink(missing_ok=True)
            raise


def list_exported_models(c) -> list[dict]:
    out = resolve_output_dir(c)
    if not out.is_dir():
        return []
    rows = []
    for p in sorted(out.glob("image-lab-*.safetensors"), key=lambda x: x.stat().st_mtime, reverse=True):
        mid = p.stem.removeprefix("image-lab-")
        if not re.fullmatch(r"[0-9a-zA-Z_-]+", mid):
            continue
        try:
            with safe_open(str(p), framework="pt", device="cpu") as weights:
                meta = weights.metadata() or {}
            st = p.stat()
            rows.append({
                "id": mid,
                "name": p.name,
                "size_bytes": st.st_size,
                "image_size": int(meta.get("image_size", 0)),
                "step": int(meta.get("step", 0)),
                "run_id": str(meta.get("run_id", "")),
                "project_id": str(meta.get("project_id", "")),
                "created": st.st_mtime,
                "tiny": meta.get("tiny") == "true",
            })
        except Exception:
            continue
    return rows


def export_final(c, data_dir, train_dir, step):
    if type(step) is not int or step < 1:
        raise ValueError("Missing completed training step")
    manifest = read_json(data_dir / "manifest.json", {})
    if not manifest.get("manifest_hash"):
        raise ValueError("Missing prepared data manifest")

    checkpoint = train_dir / "checkpoints" / f"step-{step:09d}.pt"
    if not checkpoint.is_file():
        checkpoint = train_dir / "checkpoints" / "last.pt"
    state = torch.load(checkpoint, weights_only=True, map_location="cpu", mmap=True)
    if (state.get("step") != step or state.get("manifest_hash") != manifest["manifest_hash"]
            or state.get("model_config_hash") != digest(c["model"], 20)):
        raise ValueError("Final checkpoint does not match the completed run")
    fast = ("ema_fast" in state and
            str(state["scheduler"].get("best_ema")) == str(c["train"].get("ema_decay_fast", .999)))
    key = "ema_fast" if fast else "ema"
    weights = {k: v.contiguous() for k, v in state[key].items()}
    if not weights or weights.keys() != state["model"].keys():
        raise ValueError("Invalid final EMA weights")
    fingerprint = hashlib.sha256(manifest["manifest_hash"].encode())
    for name in sorted(weights):
        tensor = weights[name]
        if tensor.shape != state["model"][name].shape or not torch.isfinite(tensor).all():
            raise ValueError(f"Invalid final weight {name}")
        fingerprint.update(name.encode())
        fingerprint.update(tensor.detach().reshape(-1).view(torch.uint8).numpy())
    run_tag = train_dir.name if re.fullmatch(r"[0-9a-f]{16}", train_dir.name) else digest(str(train_dir), 16)
    model_id = f"{run_tag}-s{step}-{fingerprint.hexdigest()[:12]}"
    dest = model_path(c, model_id)
    if dest.exists():
        return model_info(c, model_id)
    architecture = dict(c["model"])
    architecture["repa"] = bool(architecture.get("repa") or c["train"].get("repa_weight", 0) > 0)
    helpers = {name: {k: c[name][k] for k in ("model", "revision", "max_tokens") if k in c[name]}
               for name in ("text", "vae")}
    metadata = dict(format="pt", image_lab=model_id, run_id=train_dir.name,
                    project_id=str(c.get("project_id") or ""),
                    flow_convention="noise_t1_data_t0", step=str(step),
                    image_size=str(c["data"]["image_size"]), weights=key,
                    tiny=json.dumps(bool(c.get("tiny"))), manifest_hash=manifest["manifest_hash"],
                    scaling_factor=str(manifest["scaling_factor"]), model=json.dumps(architecture),
                    text=json.dumps(helpers["text"]), vae=json.dumps(helpers["vae"]))
    scratch = resolve_scratch(c)
    check_disk(c, scratch, extra_gb=sum(v.nbytes for v in weights.values()) / 2**30)
    with tempfile.TemporaryDirectory(dir=scratch, prefix="export-") as staging:
        source = Path(staging) / dest.name
        save_file(weights, str(source), metadata=metadata)
        with source.open("r+b") as handle:
            os.fsync(handle.fileno())
        _publish(source, dest)
    return model_info(c, model_id)
