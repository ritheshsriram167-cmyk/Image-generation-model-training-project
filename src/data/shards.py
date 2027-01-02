"""Atomic work-unit queue and memory-mapped packed safetensors shards."""
import os
import threading
import time
from collections import OrderedDict
from pathlib import Path
from typing import Any

import torch
from safetensors import safe_open
from safetensors.torch import load_file, save_file

from src.config import read_json, write_json


def unit_dirs(run_dir: Path) -> tuple[Path, Path, Path, Path]:
    base = run_dir / "units"
    pending, claimed, done = base / "pending", base / "claimed", base / "done"
    shards = run_dir / "shards"
    for p in (pending, claimed, done, shards):
        p.mkdir(parents=True, exist_ok=True)
    return pending, claimed, done, shards


def write_work_unit(
    run_dir: Path,
    unit_id: str,
    items: list[dict],
    *,
    is_hf_temp: bool = False,
    preferred_gpu: int | None = None,
) -> Path:
    pending, _, _, _ = unit_dirs(run_dir)
    payload: dict[str, Any] = {}
    # Put preferred_gpu FIRST so claim_work_unit() can route GPU lanes via a 64-byte header read.
    if preferred_gpu is not None:
        payload["preferred_gpu"] = int(preferred_gpu)
    payload.update(unit_id=unit_id, items=items, hf_temp=is_hf_temp, created_at=time.time())
    path = pending / f"{unit_id}.json"
    # The ledger survives claiming and completion, including a lost .done marker.
    write_json(run_dir / "units" / "expected" / path.name, payload)
    write_json(path, payload)
    return path


def _peek_preferred_gpu(path: Path) -> int | None:
    try:
        with path.open("rb") as fh:
            head = fh.read(64)
        idx = head.find(b'"preferred_gpu":')
        if idx < 0:
            return None
        rest = head[idx + 16 :].lstrip()
        digits = []
        for ch in rest:
            if 48 <= ch <= 57:
                digits.append(chr(ch))
            else:
                break
        return int("".join(digits)) if digits else None
    except (OSError, ValueError):
        return None


def claim_work_unit(run_dir: Path, worker_id: str, *, preferred_gpu: int | None = None) -> dict | None:
    """Atomically claim a pending unit, preferring this GPU's assigned lane and stealing idle work if empty."""
    pending, claimed, done, _ = unit_dirs(run_dir)
    candidates = sorted(pending.glob("*.json"))
    if preferred_gpu is not None and len(candidates) > 1:
        own = []
        other = []
        for src in candidates:
            pg = _peek_preferred_gpu(src)
            if pg == int(preferred_gpu):
                own.append(src)
            else:
                other.append(src)
        candidates = own + other
    for src in candidates:
        unit_id = src.stem
        if (done / f"{unit_id}.done").is_file():
            src.unlink(missing_ok=True)
            continue
        dst = claimed / src.name
        try:
            src.rename(dst)
        except (FileNotFoundError, FileExistsError):
            continue
        except PermissionError as exc:
            if os.name == "nt" and getattr(exc, "winerror", None) in (5, 32):
                continue
            raise
        data = read_json(dst)
        if not isinstance(data, dict):
            raise ValueError(f"Unreadable work unit {unit_id}")
        data["worker_id"] = worker_id
        data["attempt"] = os.getenv("LAB_WORKER_ATTEMPT")
        data["claimed_at"] = time.time()
        data["pid"] = os.getpid()
        write_json(dst, data)
        return data
    return None


def release_incomplete_claims(run_dir: Path) -> int:
    """Return claimed units without a .done marker back to pending/ for crash recovery."""
    pending, claimed, done, _ = unit_dirs(run_dir)
    requeued = 0
    for file in sorted(claimed.glob("*.json")):
        unit_id = file.stem
        if (done / f"{unit_id}.done").is_file():
            file.unlink(missing_ok=True)
            continue
        target = pending / file.name
        try:
            file.rename(target)
            requeued += 1
        except FileExistsError:
            if target.is_file():
                file.unlink(missing_ok=True)
            else:
                file.replace(target)
                requeued += 1
        except FileNotFoundError:
            if not target.exists() and not (done / f"{unit_id}.done").is_file():
                raise
    return requeued


def mark_unit_done(run_dir: Path, unit_id: str, summary: dict) -> Path:
    _, claimed, done, _ = unit_dirs(run_dir)
    marker = done / f"{unit_id}.done"
    write_json(marker, summary)
    (claimed / f"{unit_id}.json").unlink(missing_ok=True)
    return marker


def pack_embeddings(seqs: list[torch.Tensor]) -> tuple[torch.Tensor, torch.Tensor]:
    """Pack variable-length real-token embeddings into contiguous FP16 tensor + int64 offsets."""
    if not seqs:
        return torch.empty((0, 0), dtype=torch.float16), torch.zeros((1,), dtype=torch.int64)
    dim = seqs[0].shape[-1]
    offsets = [0]
    packed_parts = []
    for s in seqs:
        t = s.detach().cpu().to(torch.float16).contiguous()
        if not torch.isfinite(t).all():
            raise ValueError("Non-finite FP16 text embedding detected before packing.")
        if t.ndim != 2 or t.shape[1] != dim or t.shape[0] < 1:
            raise ValueError(f"Invalid text embedding shape: {tuple(t.shape)}")
        packed_parts.append(t)
        offsets.append(offsets[-1] + t.shape[0])
    return torch.cat(packed_parts, dim=0).contiguous(), torch.tensor(offsets, dtype=torch.int64)


def save_shard(
    run_dir: Path,
    unit_id: str,
    tensors: dict[str, torch.Tensor],
    meta_rows: list[dict],
) -> tuple[Path, Path]:
    """Atomically write shard tensors (.safetensors) and metadata (.meta.json)."""
    _, _, _, shards = unit_dirs(run_dir)
    shard_path = shards / f"{unit_id}.safetensors"
    meta_path = shards / f"{unit_id}.meta.json"
    if tensors:
        for key in ("mean", "logvar", "flip_mean", "flip_logvar", "dino_patch", "dino_cls", "flip_dino_patch", "flip_dino_cls"):
            if key in tensors and not torch.isfinite(tensors[key]).all():
                raise ValueError(f"Non-finite values in shard tensor '{key}'")
        tmp_tensor = shard_path.with_name(f"{shard_path.name}.{os.getpid()}.{threading.get_ident()}.part")
        try:
            save_file({k: v.contiguous() for k, v in tensors.items()}, tmp_tensor)
            tmp_tensor.replace(shard_path)
        except BaseException:
            tmp_tensor.unlink(missing_ok=True)
            raise
    else:
        # Remove any stale shard file if a retry produced zero kept rows for this unit.
        shard_path.unlink(missing_ok=True)
    write_json(meta_path, meta_rows)
    return shard_path, meta_path


def save_empty_embedding(run_dir: Path, emb: torch.Tensor) -> Path:
    dest = run_dir / "empty_text.safetensors"
    if dest.is_file():
        return dest
    if emb.ndim != 2 or emb.shape[0] < 1 or not torch.isfinite(emb).all():
        raise ValueError("Non-finite or invalid-shape empty caption embedding.")
    tmp = dest.with_name(f"{dest.name}.{os.getpid()}.{threading.get_ident()}.part")
    try:
        save_file({"emb": emb.detach().cpu().to(torch.float16).contiguous()}, tmp)
        tmp.replace(dest)
    except BaseException:
        tmp.unlink(missing_ok=True)
        raise
    return dest


def load_empty_embedding(run_dir: Path) -> torch.Tensor:
    return load_file(run_dir / "empty_text.safetensors")["emb"]


class ShardStore:
    """Memory-mapped read-only accessor across verified shards with true LRU handle/offset caches."""

    def __init__(self, run_dir: Path, manifest: dict, *, max_open: int | None = None, num_workers: int = 1):
        self.run_dir = run_dir
        self.manifest = manifest
        self.shard_files = {name: run_dir / "shards" / name for name in manifest["shards"]}
        self.empty_emb = load_empty_embedding(run_dir)
        self._lock = threading.RLock()
        self._handles: OrderedDict[str, Any] = OrderedDict()
        self._views = {}
        self._keys_cache: OrderedDict[str, frozenset[str]] = OrderedDict()
        self._offset_cache: OrderedDict[str, torch.Tensor] = OrderedDict()
        if max_open is None:
            fd_limit = 128 if os.name == "nt" else 256
            try:
                import resource
                soft, _hard = resource.getrlimit(resource.RLIMIT_NOFILE)
                if soft != resource.RLIM_INFINITY and soft > 64:
                    fd_limit = max(16, min(256, (soft - 64) // max(1, int(num_workers) * 2)))
            except Exception:
                pass
            max_open = fd_limit
        self._max_open = max(1, int(max_open))

    def __del__(self):
        if hasattr(self, "_lock"):
            self.close()

    def _open(self, shard_name: str):
        with self._lock:
            handle = self._handles.get(shard_name)
            if handle is not None:
                self._handles.move_to_end(shard_name)
                return handle
            handle = safe_open(str(self.shard_files[shard_name]), framework="pt", device="cpu")
            self._handles[shard_name] = handle
            while len(self._handles) > self._max_open:
                evicted, _ = self._handles.popitem(last=False)
                self._keys_cache.pop(evicted, None)
                self._views.pop(evicted, None)
            return handle

    def _keys(self, shard_name: str) -> frozenset[str]:
        with self._lock:
            cached = self._keys_cache.get(shard_name)
            if cached is not None:
                self._keys_cache.move_to_end(shard_name)
                return cached
            keys = frozenset(self._open(shard_name).keys())
            self._keys_cache[shard_name] = keys
            while len(self._keys_cache) > self._max_open:
                self._keys_cache.popitem(last=False)
            return keys

    def _offsets(self, shard_name: str) -> torch.Tensor:
        with self._lock:
            cached = self._offset_cache.get(shard_name)
            if cached is not None:
                self._offset_cache.move_to_end(shard_name)
                return cached
            f = self._open(shard_name)
            med_off = f.get_tensor("med_off")
            self._offset_cache[shard_name] = med_off
            while len(self._offset_cache) > max(2048, self._max_open * 4):
                self._offset_cache.popitem(last=False)
            return med_off

    def has_flips(self, shard_name: str) -> bool:
        return "flip_mean" in self._keys(shard_name)

    def has_medium(self, shard_name: str) -> bool:
        return "med_emb" in self._keys(shard_name)

    def has_dino(self, shard_name: str) -> bool:
        return "dino_patch" in self._keys(shard_name)

    def has_flip_dino(self, shard_name: str) -> bool:
        return "flip_dino_patch" in self._keys(shard_name)

    def dino_cls(self, shard_name: str, row: int) -> torch.Tensor:
        with self._lock:
            keys = self._keys(shard_name)
            if "dino_cls" not in keys:
                raise KeyError(f"Shard {shard_name} has no dino_cls tensor")
            return self._open(shard_name).get_slice("dino_cls")[row]

    def get_item(
        self,
        shard_name: str,
        row: int,
        *,
        flipped: bool = False,
        with_dino: bool = False,
    ) -> dict:
        with self._lock:
            f = self._open(shard_name)
            keys = self._keys(shard_name)
            med_off = self._offsets(shard_name)
            views = self._views.get(shard_name)
            if views is None:
                views = {k: f.get_slice(k) for k in keys if k not in ("med_off", "flip_ok")}
                self._views[shard_name] = views
            if flipped and "flip_mean" in keys:
                mean = views["flip_mean"][row]
                logvar = views["flip_logvar"][row]
            else:
                mean = views["mean"][row]
                logvar = views["logvar"][row]
            s0, s1 = int(med_off[row]), int(med_off[row + 1])
            emb = views["med_emb"][s0:s1]
            out = {"mean": mean, "logvar": logvar, "emb": emb}
            if with_dino and "dino_patch" in keys:
                if flipped and "flip_dino_patch" in keys:
                    out["dino_patch"] = views["flip_dino_patch"][row]
                    if "flip_dino_cls" in keys:
                        out["dino_cls"] = views["flip_dino_cls"][row]
                    elif "dino_cls" in keys:
                        out["dino_cls"] = views["dino_cls"][row]
                else:
                    out["dino_patch"] = views["dino_patch"][row]
                    if "dino_cls" in keys:
                        out["dino_cls"] = views["dino_cls"][row]
            return out

    def close(self) -> None:
        lock = getattr(self, "_lock", None)
        if lock is None:
            return
        with lock:
            for attr in ("_views", "_handles", "_keys_cache", "_offset_cache"):
                d = getattr(self, attr, None)
                if isinstance(d, dict):
                    d.clear()
