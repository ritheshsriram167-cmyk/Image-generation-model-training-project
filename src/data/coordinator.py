"""CPU coordinator: header-first scan, streaming SHA-256 dedup, resume-safe tail-aware work units."""
import hashlib
import io
import os
import struct
import threading
import time
import zipfile
import zlib
from collections import OrderedDict, deque
from concurrent.futures import FIRST_COMPLETED, ThreadPoolExecutor, wait
from contextlib import closing
from pathlib import Path
from typing import Iterator

from PIL import Image

from src.config import image_wh, run_id, check_disk, digest, pin_scan_thread, read_json, write_json
from src.data.catalog import (allowed_roots, catalog_images, hash_stream, hf_dataset, inventory_local, inventory_versions,
                              resolve_scan_workers, sampled_rows, validate_source)
from src.data.labels import SidecarDirCache, clean_external_caption, index_folder_captions, index_zip_captions, lookup_caption
from src.data.shards import release_incomplete_claims, unit_dirs, write_work_unit

_zip_local = threading.local()
_zip_caches_lock = threading.Lock()
_zip_caches: list[OrderedDict[str, zipfile.ZipFile]] = []


def _close_zip_dict(cache: OrderedDict[str, zipfile.ZipFile]) -> None:
    for zf in list(cache.values()):
        try:
            zf.close()
        except OSError:
            pass
    cache.clear()


def clear_zip_cache() -> None:
    """Close only the current thread's cached ZipFile handles (never affects other threads)."""
    cache: OrderedDict[str, zipfile.ZipFile] | None = getattr(_zip_local, "cache", None)
    if not cache:
        return
    _close_zip_dict(cache)


def close_all_zip_caches() -> None:
    """Close all tracked thread-local ZipFile caches (call after pool shutdown at worker exit)."""
    with _zip_caches_lock:
        caches = list(_zip_caches)
        _zip_caches.clear()
    for cache in caches:
        _close_zip_dict(cache)


def _open_zip(path: str) -> zipfile.ZipFile:
    cache: OrderedDict[str, zipfile.ZipFile] | None = getattr(_zip_local, "cache", None)
    if cache is None:
        cache = OrderedDict()
        _zip_local.cache = cache
        with _zip_caches_lock:
            _zip_caches.append(cache)
    zf = cache.get(path)
    if zf is not None and zf.fp is not None:
        cache.move_to_end(path)
        return zf
    zf = zipfile.ZipFile(path)
    cache[path] = zf
    while len(cache) > 8:
        _, evicted = cache.popitem(last=False)
        try:
            evicted.close()
        except OSError:
            pass
    return zf


def read_raw_bytes(path: str, member: int, max_bytes: int) -> tuple[bytes | None, str | None]:
    try:
        if member >= 0:
            zf = _open_zip(path)
            info = zf.infolist()[member]
            if info.file_size > max_bytes or (info.flag_bits & 1):
                return None, "oversize_or_locked"
            return zf.read(info), None
        p = Path(path)
        if p.stat().st_size > max_bytes:
            return None, "oversize"
        return p.read_bytes(), None
    except (OSError, IndexError, zipfile.BadZipFile, zlib.error, NotImplementedError):
        return None, "unreadable"


class _ScanZipReader:
    """Keep one directory index for the current archive across the inspection pool."""

    def __init__(self):
        self._lock = threading.Lock()
        self._archive = None

    def open_member(self, path, member, limit):
        with self._lock:
            if self._archive is None or self._archive.filename != path:
                self.close()
                self._archive = zipfile.ZipFile(path)
            info = self._archive.infolist()[member]
            if info.file_size > limit or info.flag_bits & 1:
                return None, 0
            # Open member streams keep their underlying file alive across archive switches.
            return self._archive.open(info), info.file_size

    def close(self):
        if self._archive is not None:
            self._archive.close()
            self._archive = None


def _effective_size(im: Image.Image) -> tuple[int, int]:
    w, h = im.size
    try:
        if im.getexif().get(274, 1) in (5, 6, 7, 8):
            return h, w
    except Exception:
        pass
    return w, h


def inspect_candidate(candidate: tuple, settings: dict, archives: _ScanZipReader | None = None) -> dict:
    """Validate the header first. Reuse verified file hashes and bound ZIP buffering."""
    source_id, src_license, path, member, is_hf_temp = candidate[:5]
    in_memory: bytes | None = candidate[5] if len(candidate) > 5 else None
    catalog_sha = candidate[6] if len(candidate) > 6 else None
    ext_caption_or_spec = candidate[7] if len(candidate) > 7 else None
    ext_caption: str | None = ext_caption_or_spec if isinstance(ext_caption_or_spec, str) else None
    max_bytes = int(settings["max_file_mb"]) * 2**20

    def reject(reason):
        return {"ok": False, "reason": reason, "source": source_id, "license": src_license}

    try:
        if member >= 0 and in_memory is None:
            if archives is None:
                with closing(_ScanZipReader()) as reader:
                    return inspect_candidate(candidate, settings, reader)
            fp, size = archives.open_member(path, member, max_bytes)
            if fp is None:
                return reject("oversize_or_locked")
            if size <= 512 * 1024:
                # Small members need only one decompression for both the header and hash.
                with fp:
                    in_memory = fp.read()
                fp = io.BytesIO(in_memory)
        elif in_memory is not None:
            if len(in_memory) > max_bytes:
                return reject("oversize")
            fp = io.BytesIO(in_memory)
        else:
            fp = open(path, "rb", buffering=64 * 1024)

        with fp:
            if in_memory is None and member < 0 and os.fstat(fp.fileno()).st_size > max_bytes:
                return reject("oversize")
            with Image.open(fp) as im:
                w, h = _effective_size(im)
            if w <= 0 or h <= 0:
                return reject("unreadable")
            if w * h > int(settings["max_pixels"]):
                return reject("oversize")
            if min(w, h) < int(settings["min_short_side"]):
                return reject("too_small")
            if max(w, h) / min(w, h) > float(settings["max_aspect_ratio"]):
                return reject("aspect_ratio")
            if in_memory is not None:
                sha = hashlib.sha256(in_memory).hexdigest()
            elif member < 0 and isinstance(catalog_sha, bytes) and len(catalog_sha) == 32:
                # The worker checks this digest again on the actual bytes before decoding.
                sha = catalog_sha.hex()
            else:
                fp.seek(0)
                _, sha = hash_stream(fp)
    except (OSError, ValueError, SyntaxError, EOFError, zlib.error, IndexError, zipfile.BadZipFile,
            Image.DecompressionBombError, struct.error, NotImplementedError):
        return reject("unreadable")

    if ext_caption is None and isinstance(ext_caption_or_spec, tuple) and len(ext_caption_or_spec) == 5:
        froot, froot_str, fmap, use_folder_labels, sidecar_cache = ext_caption_or_spec
        ext_caption = lookup_caption(
            root=froot, image_path=path, member=-1, meta_map=fmap,
            use_folder_labels=use_folder_labels, sidecar_cache=sidecar_cache,
            root_resolved=froot_str,
        )
    rec = {
        "ok": True,
        "id": sha[:20] + "-" + digest([path, member], 8),
        "sha256": sha,
        "path": path,
        "member": member,
        "source": source_id,
        "license": src_license,
        "width": w,
        "height": h,
        "hf_temp": is_hf_temp,
    }
    if ext_caption:
        rec["caption"] = ext_caption
    return rec


def _stream_candidates(
    c: dict,
    dataset_ids: list[str],
    run_dir: Path,
    subset: dict | None,
    inventory: dict | None = None,
    sidecar_cache: SidecarDirCache | None = None,
) -> Iterator[tuple]:
    cap_mode = str(c["caption"].get("mode", "florence")).lower()
    strip_old_labels = cap_mode == "florence"
    use_folder_labels = False if strip_old_labels else bool(c["data"].get("use_folder_labels", False))
    folder_meta_cache: dict[str, tuple[Path | None, str | None, dict[str, str]]] = {}
    zip_meta_cache: OrderedDict[str, tuple[dict[str, str], list[str]]] = OrderedDict()

    def _local_ext_caption(source_id: str, root: Path | None, file_path: str, member: int):
        # Fresh Florence-2 relabeling ignores all old sidecar, metadata, COCO, object-label, and folder names.
        if strip_old_labels:
            return None
        if member >= 0:
            if file_path not in zip_meta_cache:
                try:
                    with zipfile.ZipFile(file_path) as zf:
                        zip_meta_cache[file_path] = (index_zip_captions(zf), [i.filename for i in zf.infolist()])
                except (OSError, zipfile.BadZipFile):
                    zip_meta_cache[file_path] = ({}, [])
                while len(zip_meta_cache) > 4:
                    zip_meta_cache.popitem(last=False)
            else:
                zip_meta_cache.move_to_end(file_path)
            zmap, names = zip_meta_cache[file_path]
            mname = names[member] if 0 <= member < len(names) else None
            return lookup_caption(root=root, image_path=file_path, member=member, meta_map=zmap,
                                  member_name=mname, use_folder_labels=use_folder_labels)
        if source_id not in folder_meta_cache:
            froot = root if (root is not None and root.is_dir()) else None
            froot_str = str(froot.resolve()) if froot is not None else None
            folder_meta_cache[source_id] = (froot, froot_str, index_folder_captions(froot) if froot else {})
        froot, froot_str, fmap = folder_meta_cache[source_id]
        # Defer sidecar/metadata lookup to the parallel worker pool so the producer never stalls on FUSE RPCs.
        return (froot, froot_str, fmap, use_folder_labels, sidecar_cache)

    def _hf_candidate(source_id: str, idx: int, raw: bytes) -> tuple[str, bool, bytes]:
        raw_dir = run_dir / "hf_raw" / digest(source_id, 12)
        raw_file = raw_dir / f"{idx}"
        return str(raw_file), True, raw

    roots = allowed_roots(c)
    if subset is not None:
        hf_cache = {}
        local_sources = {row["id"]: validate_source(row["id"], roots) for row in subset["sources"]}
        local_sources = {k: v for k, v in local_sources.items() if v is not None}
        for source_id, src_license, path, member, _size, stamp in sampled_rows(c, subset, with_hash=True):
            if source_id in local_sources:
                ext_cap = _local_ext_caption(source_id, local_sources[source_id], path, member)
                yield source_id, src_license, path, member, False, None, stamp, ext_cap
            else:
                if source_id not in hf_cache:
                    hf_cache[source_id] = hf_dataset(source_id, c["data"])
                ds, real_lic, cap_col = hf_cache[source_id]
                row_obj = ds[member]
                val = row_obj[c["data"]["hf_column"]] or {}
                ext_cap = None if (strip_old_labels or not cap_col) else clean_external_caption(row_obj.get(cap_col))
                if val.get("bytes") is not None:
                    staged, is_temp, mem = _hf_candidate(source_id, member, val["bytes"])
                    yield source_id, real_lic, staged, -1, is_temp, mem, None, ext_cap
                else:
                    yield source_id, real_lic, str(val.get("path") or ""), -1, False, None, None, ext_cap
        return

    for name in sorted(set(dataset_ids)):
        resolved = validate_source(name, roots)
        if resolved is not None:
            version = (inventory or {}).get(name)
            rows = catalog_images(c, version, resolved) if version else inventory_local(resolved, fingerprint_files=False)
            for file_path, member, _size, stamp in rows:
                ext_cap = _local_ext_caption(name, resolved, file_path, member)
                yield name, "local/user-provided", file_path, member, False, None, stamp, ext_cap
        else:
            ds, src_lic, cap_col = hf_dataset(name, c["data"])
            col = c["data"]["hf_column"]
            for idx, row in enumerate(ds):
                val = row[col] or {}
                ext_cap = None if (strip_old_labels or not cap_col) else clean_external_caption(row.get(cap_col))
                if val.get("bytes") is not None:
                    staged, is_temp, mem = _hf_candidate(name, idx, val["bytes"])
                    yield name, src_lic, staged, -1, is_temp, mem, None, ext_cap
                else:
                    yield name, src_lic, str(val.get("path") or ""), -1, False, None, None, ext_cap


def _write_hf_bytes(c, run_dir: Path, path: Path, raw: bytes) -> None:
    if not path.resolve().is_relative_to((run_dir / "hf_raw").resolve()):
        raise ValueError("Prepared HF bytes belong to another workspace")
    check_disk(c, run_dir)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".part")
    tmp.write_bytes(raw)
    tmp.replace(path)


def _load_existing_state(run_dir: Path) -> tuple[set[str], int, dict[str, int], int, dict[str, str]]:
    """Rebuild seen SHA-256 hashes and counters from pending/, claimed/, and done/ shards."""
    seen_hashes: set[str] = set()
    pending_dir, claimed_dir, done_dir, shards_dir = unit_dirs(run_dir)
    unit_seq = 0
    for directory in (pending_dir, claimed_dir):
        for f in directory.glob("*.json"):
            data = read_json(f, {})
            for item in data.get("items", []):
                if item.get("sha256"):
                    seen_hashes.add(item["sha256"])
            unit_seq = max(unit_seq, (int(f.stem.split("-")[-1]) + 1) if "-" in f.stem else unit_seq + 1)
    for f in done_dir.glob("*.done"):
        marker = read_json(f, {})
        recorded_hashes = marker.get("sha256s")
        if isinstance(recorded_hashes, list) and recorded_hashes:
            for sha in recorded_hashes:
                if sha:
                    seen_hashes.add(str(sha))
        else:
            meta_name = marker.get("meta")
            if meta_name and (shards_dir / meta_name).is_file():
                for row in read_json(shards_dir / meta_name, []):
                    if row.get("sha256"):
                        seen_hashes.add(row["sha256"])
        unit_seq = max(unit_seq, (int(f.stem.split("-")[-1]) + 1) if "-" in f.stem else unit_seq + 1)
    prev = read_json(run_dir / "coordinator_progress.json", {})
    reasons = dict(prev.get("reasons", {}))
    sources = dict(prev.get("sources", {}))
    return seen_hashes, unit_seq, reasons, int(prev.get("accepted", 0)), sources


def _restore_hf_inputs(c, run_dir, ledger, datasets):
    for item in ledger["items"]:
        if not item.get("hf_temp"):
            continue
        path = Path(item["path"])
        source = item["source"]
        root = (run_dir / "hf_raw" / digest(source, 12)).resolve()
        if path.resolve().parent != root or not path.name.isdecimal():
            raise ValueError("Prepared HF bytes belong to another workspace")
        if path.is_file():
            continue
        if source not in datasets:
            datasets[source], _, _ = hf_dataset(source, c["data"])
        raw = datasets[source][int(path.name)][c["data"]["hf_column"]]["bytes"]
        if raw is None or hashlib.sha256(raw).hexdigest() != item["sha256"]:
            raise ValueError("Remote source changed")
        _write_hf_bytes(c, run_dir, path, raw)


def _recover_units(c,run_dir,summary):
    from src.data.integrity import checksum
    expected = run_dir/"units/expected"
    old = read_json(run_dir/"manifest.json",{})
    checks = old.get("checksums",{})
    datasets = {}
    for uid,fingerprint in summary.get("ledger",{}).items():
        ledger = read_json(expected/(uid+".json"))
        if not ledger or digest([(it["id"],it["sha256"]) for it in ledger["items"]],64)!=fingerprint:
            raise ValueError(f"Missing or invalid source ledger for {uid}. Use a new data revision.")
        marker = run_dir/"units/done"/(uid+".done")
        done = read_json(marker,{})
        files = [uid+".meta.json"]
        if done.get("kept"):
            files.append(uid+".safetensors")
        if done.get("unit_id")==uid and all((run_dir/"shards"/name).is_file() and
               (name not in checks or checksum(run_dir/"shards"/name)==checks[name]) for name in files):
            continue
        _restore_hf_inputs(c, run_dir, ledger, datasets)
        marker.unlink(missing_ok=True)
        write_json(run_dir/"units/pending"/(uid+".json"),ledger)


def coordinate(
    c: dict,
    dataset_ids: list[str],
    run_dir: Path,
    *,
    subset: dict | None = None,
    stop_event: threading.Event | None = None,
    progress_cb=None,
    gpu_count: int = 1,
    verified_inventory: dict | None = None,
) -> dict:
    """Scan candidates with a sliding async queue, warm-start early units, and emit tail-aware units."""
    unit_dirs(run_dir)
    release_incomplete_claims(run_dir)
    summary_path = run_dir / "coordinator.json"
    existing = read_json(summary_path)
    try:
        inventory = verified_inventory if verified_inventory is not None else inventory_versions(c, dataset_ids, subset)
        binding = run_id(dict(c, inventory=inventory), dataset_ids, subset)
        previous = read_json(run_dir / "binding.json")
        if (previous and previous["id"] != binding) or (c.get("inventory") and c["inventory"] != inventory):
            raise ValueError("Input inventory or configuration changed. Create a new preparation run.")
        if not previous and (existing or any((run_dir / "units/done").glob("*.done"))):
            if not (existing or {}).get("failed"):
                raise ValueError("Legacy preparation requires a fresh versioned run")
        write_json(run_dir / "binding.json", {"id": binding, "inventory": inventory})
    except Exception as exc:
        if not existing:
            write_json(summary_path, {"complete": True, "failed": True, "error": str(exc)})
        raise
    if existing and existing.get("complete") and not existing.get("failed"):
        _recover_units(c,run_dir,existing)
        if progress_cb:
            progress_cb(existing)
        return existing

    # Clear prior failure marker on restart.
    if existing and existing.get("failed"):
        summary_path.unlink(missing_ok=True)

    datasets = {}
    for record in (run_dir / "units/expected").glob("*.json"):
        if (run_dir/"units/done"/(record.stem+".done")).is_file():
            continue
        pending = run_dir/"units/pending"/record.name
        payload = read_json(record)
        if not payload or payload.get("unit_id") != record.stem or not payload.get("items"):
            raise ValueError(f"Damaged work ledger for {record.stem}")
        _restore_hf_inputs(c, run_dir, payload, datasets)
        if not pending.exists():
            write_json(pending,payload)
    datasets.clear()
    emitted_hashes, unit_seq, _prev_reasons, _prev_accepted, sources_info = _load_existing_state(run_dir)
    pixel_budget = int(c["data"]["work_unit_images"]) * 256**2
    width, height = image_wh(c)
    unit_size = max(1, pixel_budget // max(256**2, width * height))
    gpus = max(1, gpu_count)
    # Warm-start the first 2*gpus units at <=64 images (2 full batches of 32) so GPUs start immediately without tiny tails.
    warm_unit_size = min(unit_size, max(64, 128 * 256**2 // max(256**2, width * height)))
    warm_units_limit = gpus * 2
    # Scanning/header/SHA-256 is mostly FUSE I/O wait with GIL released; use large concurrent batches.
    workers = resolve_scan_workers(c)
    max_in_flight = min(768, max(256, workers * 12))
    sidecar_cache = SidecarDirCache()
    # Recount cleanly from the stream on resume while skipping re-emission of already-emitted hashes.
    # This guarantees zero duplicate units, zero double-counted rejections, and never negative rejected counts.
    seen_hashes: set[str] = set()
    reasons: dict[str, int] = {}
    found = accepted = 0
    buffer: list[dict] = []
    start = time.monotonic()
    last_cb = start

    # Backpressure on compressed HF bytes as well as job count. Allow one large row to make progress.
    queued_bytes = 0
    byte_limit = 64 * 1024**2
    try:
        with closing(_ScanZipReader()) as archives, ThreadPoolExecutor(workers, initializer=pin_scan_thread) as pool:
            in_flight: deque = deque()
            stream = _stream_candidates(c, dataset_ids, run_dir, subset, inventory, sidecar_cache=sidecar_cache)
            try:
                exhausted = False
                while not exhausted or in_flight:
                    if (stop_event and stop_event.is_set()) or (run_dir / "stop").exists():
                        raise InterruptedError("Preparation stopped during listing.")
                    while not exhausted and len(in_flight) < max_in_flight and queued_bytes < byte_limit:
                        cand = next(stream, None)
                        if cand is None:
                            exhausted = True
                            break
                        raw = cand[5] if len(cand) > 5 else None
                        queued_bytes += len(raw) if raw is not None else 0
                        in_flight.append((pool.submit(inspect_candidate, cand, c["data"], archives), raw))
                    if not in_flight:
                        break
                    # Avoid FIFO head-of-line stalling when one FUSE file hangs while 47 threads finished.
                    if not in_flight[0][0].done():
                        done_set, _ = wait([f for f, _ in in_flight], return_when=FIRST_COMPLETED)
                        for idx_f, (fut_cand, raw_cand) in enumerate(in_flight):
                            if fut_cand in done_set:
                                del in_flight[idx_f]
                                future, raw = fut_cand, raw_cand
                                break
                        else:
                            future, raw = in_flight.popleft()
                    else:
                        future, raw = in_flight.popleft()
                    queued_bytes -= len(raw) if raw is not None else 0
                    res = future.result()
                    sources_info[res["source"]] = res.get("license", "unknown")
                    found += 1
                    if not res["ok"]:
                        reasons[res["reason"]] = reasons.get(res["reason"], 0) + 1
                    else:
                        sha = res["sha256"]
                        if sha in seen_hashes:
                            reasons["exact_duplicate"] = reasons.get("exact_duplicate", 0) + 1
                        else:
                            seen_hashes.add(sha)
                            accepted += 1
                            if sha not in emitted_hashes:
                                if raw is not None and res.get("hf_temp"):
                                    _write_hf_bytes(c, run_dir, Path(res["path"]), raw)
                                buffer.append(res)
                                emitted_hashes.add(sha)
                                target_sz = warm_unit_size if unit_seq < warm_units_limit else unit_size
                                if len(buffer) >= target_sz:
                                    check_disk(c, run_dir)
                                    unit_id = f"unit-{unit_seq:06d}"
                                    unit_seq += 1
                                    write_work_unit(run_dir, unit_id, buffer, is_hf_temp=any(x.get("hf_temp") for x in buffer))
                                    buffer = []
                                    write_json(run_dir / "coordinator_progress.json", {"accepted": accepted, "reasons": reasons, "sources": sources_info})
                    if progress_cb and (found % 256 == 0 or (time.monotonic() - last_cb) >= 0.5):
                        last_cb = time.monotonic()
                        progress_cb({
                            "complete": False,
                            "failed": False,
                            "found": found,
                            "accepted": accepted,
                            "rejected": max(0, found - accepted),
                            "reasons": reasons,
                            "units": unit_seq,
                            "elapsed": round(time.monotonic() - start, 2),
                        })
            finally:
                for fut, _ in in_flight:
                    fut.cancel()
                stream.close()
        # Tail-aware splitting so multiple GPUs finish the last images together.
        if buffer:
            check_disk(c, run_dir)
            chunk_sz = len(buffer) if gpus <= 1 else max(1, min(256, (len(buffer) + gpus - 1) // gpus))
            for pos in range(0, len(buffer), chunk_sz):
                part = buffer[pos : pos + chunk_sz]
                unit_id = f"unit-{unit_seq:06d}"
                unit_seq += 1
                write_work_unit(run_dir, unit_id, part, is_hf_temp=any(x.get("hf_temp") for x in part))

        ledger = {f.stem: digest([(it["id"], it["sha256"]) for it in read_json(f)["items"]], 64)
                  for f in sorted((run_dir / "units/expected").glob("*.json"))}
        summary = {
            "schema": 2, "binding": binding, "ledger": ledger,
            "complete": True,
            "failed": False,
            "datasets": sorted(set(dataset_ids)),
            "subset_id": subset["id"] if subset else None,
            "sources": sources_info,
            "found": found,
            "accepted": accepted,
            "rejected": max(0, found - accepted),
            "reasons": reasons,
            "units": unit_seq,
            "elapsed": round(time.monotonic() - start, 2),
        }
        write_json(summary_path, summary)
        if progress_cb:
            progress_cb(summary)
        return summary
    except InterruptedError:
        write_json(summary_path, {"complete": True, "failed": True, "stopped": True, "error": "Preparation stopped."})
        raise
    except Exception as exc:
        write_json(summary_path, {"complete": True, "failed": True, "error": f"{type(exc).__name__}: {exc}"})
        raise
    finally:
        sidecar_cache.clear()
        clear_zip_cache()
