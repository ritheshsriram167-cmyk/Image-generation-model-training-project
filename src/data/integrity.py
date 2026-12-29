"""Content validation shared by preflight, initial publication and restore."""
import hashlib
import math
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import torch
from PIL import Image
from safetensors import safe_open

from src.config import cpu_count, digest, patch_grid, read_json, run_id, write_json


def checksum(path):
    with path.open("rb") as fh:
        return hashlib.file_digest(fh, "sha256").hexdigest()


def _finite(x):
    # Bound temporary masks when several large shards are checked concurrently.
    return all(torch.isfinite(block).all() for block in x.flatten().split(2**21))


def _check_embedding(c, f, tier, n, *, check_values=True):
    keys = set(f.keys())
    if not {tier + "_emb", tier + "_off"} <= keys:
        raise ValueError(f"Missing {tier} embedding or offsets")
    off, emb = f.get_tensor(tier + "_off"), f.get_tensor(tier + "_emb")
    if (off.dtype != torch.long or off.shape != (n+1,) or off[0] != 0
            or emb.ndim != 2 or emb.shape[1] != c["model"]["text_dim"] or emb.dtype != torch.float16
            or off[-1] != len(emb) or (off.diff() <= 0).any() or (off.diff() > c["text"]["max_tokens"]).any()
            or (check_values and not _finite(emb))):
        raise ValueError(f"Invalid {tier} embedding or offsets")


def tensors_ok(c, path, n):
    with safe_open(str(path), framework="pt", device="cpu") as f:
        side = c["model"]["latent"]
        latent = ["mean","logvar"] + (["flip_mean","flip_logvar"] if c["data"]["flips"] else [])
        want_dino = bool(c.get("dino", {}).get("cache_features") or c["train"].get("repa_weight", 0) > 0)
        dino_keys = ["dino_patch", "dino_cls"] if want_dino else []
        present = set(f.keys())
        med_keys = ["med_emb", "med_off"] if c["caption"].get("three_tier", True) else []
        if present != set(latent + dino_keys + med_keys + ["flip_ok","det_emb","det_off","short_emb","short_off"]):
            raise ValueError("Invalid shard keys")
        for k in latent:
            x = f.get_tensor(k)
            if x.shape != (n,4,side,side) or x.dtype != torch.float16 or not _finite(x):
                raise ValueError(f"Invalid {k}")
        if want_dino:
            dino_dim = int(c.get("dino", {}).get("dim", 768))
            dp = f.get_tensor("dino_patch")
            dc = f.get_tensor("dino_cls")
            grid = patch_grid(side, c["model"]["patch"])
            if dp.shape != (n, grid * grid, dino_dim) or dp.dtype != torch.float16 or not _finite(dp):
                raise ValueError("Invalid dino_patch")
            if dc.shape != (n, dino_dim) or dc.dtype != torch.float16 or not torch.isfinite(dc).all():
                raise ValueError("Invalid dino_cls")
        flips = f.get_tensor("flip_ok")
        if flips.shape != (n,) or flips.dtype != torch.bool:
            raise ValueError("Invalid flips")
        for k in (("det", "short", "med") if med_keys else ("det", "short")):
            _check_embedding(c, f, k, n)
        return flips.tolist()


def reconcile(c, root, coord, existing=None, progress=None):
    units = root / "units"
    expected = coord.get("ledger", {})
    binding = read_json(root / "binding.json", {})
    if not binding or binding.get("id") != coord.get("binding") or coord.get("schema") != 2:
        raise ValueError("Invalid preparation schema or binding")
    subset = {"id": coord["subset_id"]} if coord.get("subset_id") else None
    if run_id(dict(c,inventory=binding["inventory"]),coord["datasets"],subset) != binding["id"]:
        raise ValueError("Data configuration changed")
    if c.get("inventory") and c["inventory"] != binding["inventory"]:
        raise ValueError("Source version changed")
    if (any((units / "pending").glob("*.json")) or any((units / "claimed").glob("*.json"))
            or len(expected) != coord["units"]
            or set(expected) != {f.stem for f in (units / "done").glob("*.done")}
            or set(expected) != {f.stem for f in (units / "expected").glob("*.json")}):
        raise ValueError("Incomplete, extra or outstanding work units")
    hashes = {}
    seen = set()
    required = set()
    def _check_unit(item: tuple[str, str]):
        uid, fingerprint = item
        rows = read_json(units / "expected" / (uid + ".json"))["items"]
        marker = read_json(units / "done" / (uid + ".done"))
        ids = [(r["id"], r["sha256"]) for r in rows]
        if (not ids or digest(ids, 64) != fingerprint or marker["unit_id"] != uid
                or marker["sha256s"] != [h for _, h in ids] or marker["meta"] != uid + ".meta.json"):
            raise ValueError(f"Invalid unit {uid}")
        meta = root / "shards" / marker["meta"]
        meta_hash = checksum(meta)
        results = read_json(meta)
        if sorted(ids) != sorted((r["id"], r["sha256"]) for r in results):
            raise ValueError("Unit rows do not match inventory")
        kept = [r for r in results if r["kept"]]
        n = len(kept)
        if (n != marker["kept"] or n + marker["rejected"] != len(rows)
                or [r["row"] for r in kept] != list(range(n))
                or marker["shard"] != (uid + ".safetensors" if n else None)):
            raise ValueError("Inconsistent shard rows")
        shard_name = shard_hash = None
        if n:
            shard_name = marker["shard"]
            path = root / "shards" / shard_name
            shard_hash = checksum(path)
            if not existing or existing.get("checksums", {}).get(shard_name) != shard_hash:
                if tensors_ok(c, path, n) != [r["flip_ok"] for r in kept]:
                    raise ValueError("Flip flags disagree")
            elif c["caption"].get("three_tier", True):
                with safe_open(str(path), framework="pt", device="cpu") as f:
                    _check_embedding(c, f, "med", n, check_values=False)
        return ids, meta.name, meta_hash, shard_name, shard_hash, len(rows)

    items_sorted = sorted(expected.items())
    n_workers = min(8, max(2, cpu_count() * 2)) if len(items_sorted) > 1 else 1
    total_expected_rows = 0
    if n_workers > 1:
        with ThreadPoolExecutor(n_workers) as pool:
            checked = pool.map(_check_unit, items_sorted)
            for i, (ids, meta_name, meta_hash, shard_name, shard_hash, n_rows) in enumerate(checked):
                if progress:
                    progress(i+1)
                required.add(meta_name)
                hashes[meta_name] = meta_hash
                seen.update(h for _, h in ids)
                total_expected_rows += n_rows
                if shard_name is not None:
                    required.add(shard_name)
                    hashes[shard_name] = shard_hash
    else:
        for i, item in enumerate(items_sorted):
            ids, meta_name, meta_hash, shard_name, shard_hash, n_rows = _check_unit(item)
            if progress:
                progress(i+1)
            required.add(meta_name)
            hashes[meta_name] = meta_hash
            seen.update(h for _, h in ids)
            total_expected_rows += n_rows
            if shard_name is not None:
                required.add(shard_name)
                hashes[shard_name] = shard_hash
    if len(seen) != coord["accepted"] or len(seen) != total_expected_rows:
        raise ValueError("Accepted inputs missing or duplicated")
    if required != {p.name for p in (root/"shards").iterdir() if p.suffix in (".safetensors",".json")}:
        raise ValueError("Orphaned or missing shard")
    for name in ("empty_text.safetensors","scaling_factor.json","coordinator.json"):
        hashes[name] = checksum(root/name)
    sf = read_json(root/"scaling_factor.json")["scaling_factor"]
    if not math.isfinite(sf) or sf <= 0:
        raise ValueError("Invalid VAE scale")
    with safe_open(str(root/"empty_text.safetensors"),framework="pt",device="cpu") as f:
        x = f.get_tensor("emb")
        if (x.ndim != 2 or x.shape[1] != c["model"]["text_dim"] or x.dtype != torch.float16
                or not 0 < len(x) <= c["text"]["max_tokens"] or not torch.isfinite(x).all()):
            raise ValueError("Invalid null embedding")
    if existing and hashes != existing.get("checksums"):
        raise ValueError("Prepared file checksum mismatch")
    return hashes


def seal(root, m, hashes, c):
    images = {}
    for item in m["val_items"]:
        name = item["id"] + ".png"
        p = root / "val_images" / name
        if p.parent != root / "val_images" or not p.is_file():
            raise ValueError("Missing validation image")
        images[name] = checksum(p)
        with Image.open(p) as im:
            if im.size != (c["data"]["image_size"],)*2:
                raise ValueError("Invalid validation image shape")
            im.verify()
    doc = dict(m, schema=2, checksums=hashes, validation_hashes=images)
    doc.pop("manifest_hash",None)
    doc["manifest_hash"] = digest(doc,64)
    return doc
