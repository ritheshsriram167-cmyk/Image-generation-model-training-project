"""Idempotent verification: near-dup dHash+thumb, counts, scaling_factor, val split, 50 pairs, manifest."""
import hashlib
import os
import random
import shutil
from pathlib import Path

from safetensors import safe_open

from src.config import image_wh, read_json, write_json
from src.data.integrity import reconcile, seal


class _Dedup:
    def __init__(self, threshold: int = 3):
        self.threshold = threshold
        self.bands: list[dict[int, list[tuple[int, bytes]]]] = [{} for _ in range(4)]

    def is_duplicate(self, hex_hash: str, thumb_hex: str = "") -> bool:
        bits = int(hex_hash, 16)
        rgb = bytes.fromhex(thumb_hex) if thumb_hex else b""
        buckets = [tbl.setdefault((bits >> (i * 16)) & 0xFFFF, []) for i, tbl in enumerate(self.bands)]
        seen_buckets: set[int] = set()
        seen_recs: set[int] = set()
        for bucket in buckets:
            bid = id(bucket)
            if bid in seen_buckets:
                continue
            seen_buckets.add(bid)
            for rec_other in bucket[-256:]:
                rid = id(rec_other)
                if rid in seen_recs:
                    continue
                seen_recs.add(rid)
                other, other_rgb = rec_other
                if (bits ^ other).bit_count() <= self.threshold:
                    if not rgb or not other_rgb:
                        return True
                    if len(rgb) == len(other_rgb) and sum(abs(a - b) for a, b in zip(rgb, other_rgb)) <= 6 * len(rgb):
                        return True
        rec = (bits, rgb)
        for bucket in buckets:
            bucket.append(rec)
            if len(bucket) > 512:
                del bucket[:-256]
        return False


def verify_run(c: dict, run_dir: Path, *, force: bool = False, progress=None) -> dict:
    try:
        return _verify(c, run_dir, force, progress)
    except InterruptedError:
        raise
    except (KeyError, OSError, TypeError, IndexError, RuntimeError, SyntaxError) as exc:
        raise ValueError(f"Invalid prepared data: {exc}") from exc
    except Exception as exc:
        from safetensors import SafetensorError
        if isinstance(exc, SafetensorError):
            raise ValueError(f"Invalid shard: {exc}") from exc
        raise


def _verify(c, run_dir, force, progress):
    manifest_path = run_dir / "manifest.json"
    existing = read_json(manifest_path)
    if manifest_path.exists() and not existing:
        raise ValueError("Damaged manifest")
    coord = read_json(run_dir / "coordinator.json")
    if not coord or not coord.get("complete") or coord.get("failed"):
        raise ValueError(f"Coordinator did not complete cleanly: {(coord or {}).get('error', 'incomplete')}")
    if not (run_dir / "empty_text.safetensors").is_file():
        raise ValueError("Missing empty_text.safetensors embedding.")

    hashes = reconcile(c, run_dir, coord, existing, progress)
    if existing:
        if seal(run_dir,existing,hashes,c) != existing:
            raise ValueError("Invalid manifest or validation checksum")
        if not force:
            return existing
    done_markers = sorted((run_dir / "units" / "done").glob("*.done"))
    if not done_markers:
        raise ValueError("No completed work units found.")

    shards_dir = run_dir / "shards"
    cand_dir = run_dir / "candidates"
    val_dir = run_dir / "val_images"
    pairs_dir = run_dir / "pairs"
    val_dir.mkdir(parents=True, exist_ok=True)
    pairs_dir.mkdir(parents=True, exist_ok=True)

    dedup = _Dedup(int(c["data"].get("near_bits", 3)))
    reasons = dict(coord.get("reasons", {}))
    kept_entries: list[dict] = []
    shard_info: dict[str, dict] = {}
    captioned = encoded = 0
    has_dino_flag = False

    for unit_idx, marker_file in enumerate(done_markers, 1):
        if progress and unit_idx % 4 == 0:
            progress(unit_idx)
        marker = read_json(marker_file, {})
        meta_file = shards_dir / marker["meta"]
        meta_rows = read_json(meta_file, [])
        shard_name = marker.get("shard")
        shard_rows = 0
        if shard_name:
            shard_path = shards_dir / shard_name
            if not shard_path.is_file():
                raise ValueError(f"Missing shard file: {shard_name}")
            with safe_open(str(shard_path), framework="pt", device="cpu") as f:
                keys = set(f.keys())
                req = {"mean", "logvar", "flip_ok", "med_emb", "med_off"}
                if not req.issubset(keys):
                    raise ValueError(f"Shard {shard_name} missing required tensors: {sorted(req - keys)}")
                shard_rows = f.get_slice("mean").get_shape()[0]
                if "dino_patch" in keys:
                    has_dino_flag = True
                if f.get_slice("logvar").get_shape()[0] != shard_rows:
                    raise ValueError(f"Shard {shard_name} mean/logvar count mismatch.")
                if f.get_slice("med_off").get_shape()[0] != shard_rows + 1:
                    raise ValueError(f"Shard {shard_name} med_off mismatch.")
            shard_info[shard_name] = {
                "rows": shard_rows,
                "bytes": shard_path.stat().st_size,
            }

        unit_kept = 0
        for row in meta_rows:
            if not row.get("kept"):
                r = row.get("reason", "unknown")
                reasons[r] = reasons.get(r, 0) + 1
                continue
            unit_kept += 1
            captioned += 1
            encoded += 1
            if dedup.is_duplicate(row["dhash"], row.get("thumb", "")):
                reasons["near_duplicate"] = reasons.get("near_duplicate", 0) + 1
                continue
            med_text = row.get("medium") or row["caption"]
            kept_entries.append({
                "id": row["id"],
                "sha256": row["sha256"],
                "source": row["source"],
                "license": row["license"],
                "caption": med_text,
                "medium": med_text,
                "flip_ok": bool(row.get("flip_ok", False)),
                "sharpness": float(row.get("sharpness", 0.0)) if "sharpness" in row else None,
                "shard": shard_name,
                "row": int(row["row"]),
            })
        if unit_kept != shard_rows:
            raise ValueError(f"Count mismatch in {marker['unit_id']}: meta={unit_kept}, shard={shard_rows}")

    if len(kept_entries) < 2:
        raise ValueError(f"Need at least 2 usable images after verification (got {len(kept_entries)}).")

    # K3 fix: freeze validation split strictly on data.split_seed (independent of train.seed).
    # Smooth target_val without an abrupt jump at n_kept=200.
    val_frac = float(c["data"]["val_fraction"])
    split_seed = int(c["data"].get("split_seed", 42))
    n_kept = len(kept_entries)
    target_val = min(n_kept // 2, max(1, round(n_kept * val_frac)))
    cand_exists = cand_dir.is_dir()
    with_png = [e for e in kept_entries if cand_exists and (cand_dir / f"{e['id']}.png").is_file()]
    without_png = [e for e in kept_entries if not (cand_exists and (cand_dir / f"{e['id']}.png").is_file())]
    key_fn = lambda e: hashlib.sha256(f"{split_seed}:{e['sha256']}".encode("utf8")).hexdigest()

    # Preserve committed val_items & pairs.json when re-verifying after candidates/ was already deleted.
    preserving_committed = bool(existing and not with_png and existing.get("val_items"))
    if preserving_committed:
        kept_by_id = {e["id"]: e for e in kept_entries}
        existing_val_ids = {e["id"] for e in existing["val_items"] if isinstance(e, dict) and e.get("id")}
        if existing_val_ids <= set(kept_by_id) and all((val_dir / f"{vid}.png").is_file() for vid in existing_val_ids):
            val_ids = existing_val_ids
        else:
            raise ValueError("Committed validation split no longer matches rebuilt entries or val_images/.")
    elif len(with_png) >= target_val:
        scored_val = sorted(with_png, key=key_fn)[:target_val]
        val_ids = {e["id"] for e in scored_val}
    else:
        scored_val = sorted(with_png, key=key_fn) + sorted(without_png, key=key_fn)[: max(0, target_val - len(with_png))]
        val_ids = {e["id"] for e in scored_val}
    train_items = [e for e in kept_entries if e["id"] not in val_ids]
    val_items = [e for e in kept_entries if e["id"] in val_ids]

    def _link_or_copy(src: Path, dst: Path) -> None:
        if src.resolve() == dst.resolve():
            return
        dst.unlink(missing_ok=True)
        try:
            os.link(src, dst)
        except OSError:
            shutil.copyfile(src, dst)

    if not preserving_committed:
        for e in val_items:
            src_png = cand_dir / f"{e['id']}.png"
            dst_png = val_dir / f"{e['id']}.png"
            if src_png.is_file():
                _link_or_copy(src_png, dst_png)

    pairs_path = pairs_dir / "pairs.json"
    existing_pairs = read_json(pairs_path) if preserving_committed else None
    keep_existing_pairs = (
        preserving_committed
        and isinstance(existing_pairs, list)
        and bool(existing_pairs)
        and all(
            isinstance(row, list) and len(row) >= 1 and isinstance(row[0], str)
            and (pairs_dir / f"{row[0]}.png").resolve().parent == pairs_dir.resolve()
            and (pairs_dir / f"{row[0]}.png").is_file()
            for row in existing_pairs
        )
    )
    if not keep_existing_pairs:
        if preserving_committed:
            pair_pool = [e for e in kept_entries if (pairs_dir / f"{e['id']}.png").is_file()]
        else:
            pair_pool = with_png if len(with_png) >= min(50, len(kept_entries)) else (with_png or kept_entries)
        sample_pairs = random.Random(42).sample(pair_pool, min(50, len(pair_pool)))
        pairs_json = []
        for e in sample_pairs:
            src_png = cand_dir / f"{e['id']}.png"
            dst_png = pairs_dir / f"{e['id']}.png"
            if not preserving_committed and src_png.is_file():
                _link_or_copy(src_png, dst_png)
            if dst_png.is_file():
                pairs_json.append([e["id"], e["medium"], e["source"]])
        write_json(pairs_path, pairs_json)

    sf_doc = read_json(run_dir / "scaling_factor.json", {})
    raw_sf = sf_doc.get("scaling_factor", 0.5 if c.get("tiny") else 0.18215) if isinstance(sf_doc, dict) else (0.5 if c.get("tiny") else 0.18215)
    if type(raw_sf) not in (int, float):
        raise ValueError("Invalid scaling_factor type")
    scaling_factor = float(raw_sf)

    sharp_vals = sorted(e["sharpness"] for e in kept_entries if e.get("sharpness") is not None)
    sharp_stats = None
    if sharp_vals:
        n_s = len(sharp_vals)
        sharp_stats = {
            "median": round(sharp_vals[n_s // 2], 2),
            "p10": round(sharp_vals[max(0, int(0.1 * (n_s - 1)))], 2),
            "p90": round(sharp_vals[min(n_s - 1, int(0.9 * (n_s - 1)))], 2),
        }

    manifest = {
        "datasets": sorted(coord["datasets"]),
        "sources": coord.get("sources", {}),
        "subset_id": coord.get("subset_id"),
        "image_size": int(c["data"]["image_size"]),
        "image_width": image_wh(c)[0],
        "split_seed": split_seed,
        "label_mode": "medium",
        "scaling_factor": scaling_factor,
        "has_dino": has_dino_flag,
        "sharpness": sharp_stats,
        "counts": {
            "found": int(coord["found"]),
            "rejected": max(0, int(coord["found"]) - len(kept_entries)),
            "cleaned": int(coord["accepted"]),
            "captioned": captioned,
            "encoded": encoded,
            "kept": len(kept_entries),
            "train": len(train_items),
            "validation": len(val_items),
        },
        "reasons": reasons,
        "shards": shard_info,
        "train_items": [{"id": e["id"], "shard": e["shard"], "row": e["row"], "flip_ok": e["flip_ok"]} for e in train_items],
        "val_items": [{"id": e["id"], "shard": e["shard"], "row": e["row"], "caption": e["caption"]} for e in val_items],
        "flips": bool(c["data"]["flips"]),
    }
    manifest = seal(run_dir,manifest,hashes,c)
    if existing and manifest != existing:
        raise ValueError("Rebuilt manifest differs")
    summary = {k:manifest[k] for k in ("counts","manifest_hash","reasons","datasets","subset_id")}
    write_json(run_dir / "summary.json", dict(summary,units=coord["units"]))
    write_json(manifest_path, manifest)

    # Delete raw candidate PNGs ONLY after manifest.json is atomically committed.
    if cand_dir.exists():
        shutil.rmtree(cand_dir)
    return manifest
