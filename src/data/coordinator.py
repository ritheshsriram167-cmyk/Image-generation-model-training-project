"""CPU coordinator: header-first scan, streaming SHA-256 dedup, resume-safe tail-aware work units."""
import hashlib
import io
import os
import re
import struct
import threading
import time
import zipfile
import zlib
from collections import OrderedDict
from concurrent.futures import FIRST_COMPLETED, ThreadPoolExecutor, wait
from contextlib import closing
from pathlib import Path
from typing import Iterator

from PIL import Image

from src.config import image_wh, run_id, check_disk, digest, pin_scan_thread, read_json, write_json
from src.data.catalog import (allowed_roots, catalog_images, hash_stream, hf_dataset, inventory_local, inventory_versions,
                              resolve_scan_workers, sampled_rows, source_cfg_for, validate_source)
from src.data.labels import SidecarDirCache, clean_external_caption, index_folder_captions, index_zip_captions, lookup_caption
from src.data.shards import release_incomplete_claims, unit_dirs, write_work_unit

_zip_local = threading.local()
_zip_caches_lock = threading.Lock()
_zip_caches: list[tuple[threading.Lock, OrderedDict[str, tuple[tuple | None, zipfile.ZipFile]]]] = []


def _zip_identity(path: str) -> tuple | None:
    try:
        st = os.stat(path)
        return (st.st_ino, st.st_mtime_ns, st.st_size)
    except OSError:
        return None


def _close_zip_dict(cache: OrderedDict[str, tuple[tuple | None, zipfile.ZipFile]]) -> None:
    for _ident, zf in list(cache.values()):
        try:
            zf.close()
        except OSError:
            pass
    cache.clear()


def clear_zip_cache() -> None:
    """Close only the current thread's cached ZipFile handles (never affects other threads)."""
    entry = getattr(_zip_local, "entry", None)
    if not entry:
        return
    lock, cache = entry
    with lock:
        _close_zip_dict(cache)


def close_all_zip_caches() -> None:
    """Close all tracked thread-local ZipFile caches (call after pool shutdown at worker exit)."""
    with _zip_caches_lock:
        entries = list(_zip_caches)
        _zip_caches.clear()
    for lock, cache in entries:
        with lock:
            _close_zip_dict(cache)


def _open_zip(path: str) -> zipfile.ZipFile:
    entry = getattr(_zip_local, "entry", None)
    if entry is None:
        lock = threading.Lock()
        cache: OrderedDict[str, tuple[tuple | None, zipfile.ZipFile]] = OrderedDict()
        entry = (lock, cache)
        _zip_local.entry = entry
        with _zip_caches_lock:
            _zip_caches.append(entry)
    lock, cache = entry
    ident = _zip_identity(path)
    with lock:
        cached = cache.get(path)
        if cached is not None:
            old_ident, zf = cached
            if zf.fp is not None and (ident is None or old_ident == ident):
                cache.move_to_end(path)
                return zf
            cache.pop(path, None)
            try:
                zf.close()
            except OSError:
                pass
        zf = zipfile.ZipFile(path)
        cache[path] = (ident, zf)
        while len(cache) > 8:
            _, (_old_id, evicted) = cache.popitem(last=False)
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
    """Per-thread bounded LRU ZIP reader so multi-dataset archive scans never serialize on one lock."""

    def __init__(self, max_open: int = 8):
        self._lock = threading.Lock()
        self._max_open = max(1, int(max_open))
        self._entries: list[OrderedDict[str, tuple[tuple | None, zipfile.ZipFile]]] = []
        self._local = threading.local()

    def _thread_cache(self) -> OrderedDict[str, tuple[tuple | None, zipfile.ZipFile]]:
        cache = getattr(self._local, "cache", None)
        if cache is None:
            cache = OrderedDict()
            self._local.cache = cache
            with self._lock:
                self._entries.append(cache)
        return cache

    def open_member(self, path, member, limit):
        ident = _zip_identity(path)
        cache = self._thread_cache()
        cached = cache.get(path)
        if cached is not None:
            old_ident, zf = cached
            if zf.fp is not None and (ident is None or old_ident == ident):
                cache.move_to_end(path)
            else:
                cache.pop(path, None)
                try:
                    zf.close()
                except OSError:
                    pass
                cached = None
        if cached is None:
            zf = zipfile.ZipFile(path)
            cache[path] = (ident, zf)
            while len(cache) > self._max_open:
                _, (_oid, evicted) = cache.popitem(last=False)
                try:
                    evicted.close()
                except OSError:
                    pass
        infos = zf.infolist()
        if member < 0 or member >= len(infos):
            return None, 0
        info = infos[member]
        if info.file_size > limit or info.flag_bits & 1:
            return None, 0
        # Open member streams keep their underlying file alive across archive evictions.
        return zf.open(info), info.file_size

    def close(self):
        with self._lock:
            entries = list(self._entries)
            self._entries.clear()
        for cache in entries:
            for _ident, zf in list(cache.values()):
                try:
                    zf.close()
                except OSError:
                    pass
            cache.clear()


class _PrefixHashStream:
    """Buffers the first prefix bytes read by PIL header probing so hashing avoids re-decompressing ZIPs."""

    def __init__(self, raw_fp, prefix_limit: int = 256 * 1024):
        self._fp = raw_fp
        self._buf = bytearray()
        self._pos = 0
        self._prefix_limit = prefix_limit
        self._overflowed = False

    def read(self, size: int = -1) -> bytes:
        if not self._overflowed and self._pos < len(self._buf):
            end = len(self._buf) if size is None or size < 0 else min(len(self._buf), self._pos + size)
            chunk = bytes(self._buf[self._pos:end])
            self._pos = end
            if size is None or size < 0 or len(chunk) < size:
                rem = -1 if size is None or size < 0 else (size - len(chunk))
                more = self._fp.read(rem)
                if more:
                    if len(self._buf) + len(more) <= self._prefix_limit:
                        self._buf.extend(more)
                        self._pos = len(self._buf)
                    else:
                        self._overflowed = True
                    return chunk + more
            return chunk
        data = self._fp.read(size)
        if data and not self._overflowed:
            if len(self._buf) + len(data) <= self._prefix_limit:
                self._buf.extend(data)
                self._pos = len(self._buf)
            else:
                self._overflowed = True
        return data

    def readline(self, size: int = -1) -> bytes:
        if not self._overflowed:
            data = self._fp.readline(size)
            if data:
                if len(self._buf) + len(data) <= self._prefix_limit:
                    self._buf.extend(data)
                    self._pos = len(self._buf)
                else:
                    self._overflowed = True
            return data
        return self._fp.readline(size)

    def tell(self) -> int:
        return self._pos if not self._overflowed else self._fp.tell()

    def seek(self, offset: int, whence: int = 0) -> int:
        if not self._overflowed and whence == 0 and 0 <= offset <= len(self._buf):
            self._pos = offset
            return self._pos
        if not self._overflowed and whence == 1 and 0 <= self._pos + offset <= len(self._buf):
            self._pos += offset
            return self._pos
        self._overflowed = True
        return self._fp.seek(offset, whence)

    def seekable(self) -> bool:
        return True

    def sha256_hex(self) -> str:
        if not self._overflowed:
            h = hashlib.sha256()
            h.update(self._buf)
            while chunk := self._fp.read(2 * 1024 * 1024):
                h.update(chunk)
            return h.hexdigest()
        self._fp.seek(0)
        return hash_stream(self._fp)[1]

    def close(self) -> None:
        self._fp.close()

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        self.close()
        return False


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
        prefix_stream = None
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
            else:
                prefix_stream = _PrefixHashStream(fp)
                fp = prefix_stream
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
            elif prefix_stream is not None:
                sha = prefix_stream.sha256_hex()
            else:
                fp.seek(0)
                _, sha = hash_stream(fp)
    except Image.DecompressionBombError:
        return reject("oversize")
    except (OSError, ValueError, SyntaxError, EOFError, zlib.error, IndexError, zipfile.BadZipFile,
            struct.error, NotImplementedError):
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
                except (OSError, zipfile.BadZipFile, zlib.error, NotImplementedError):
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
                    ov = source_cfg_for(c, source_id)
                    col = (ov or {}).get("image_column") or (ov or {}).get("hf_column") or c["data"]["hf_column"]
                    hf_cache[source_id] = (*hf_dataset(source_id, c["data"], source_cfg=ov), col)
                ds, real_lic, cap_col, col = hf_cache[source_id]
                row_obj = ds[member]
                val = row_obj[col] or {}
                ext_cap = None if (strip_old_labels or not cap_col) else clean_external_caption(row_obj.get(cap_col))
                if val.get("bytes") is not None:
                    staged, is_temp, mem = _hf_candidate(source_id, member, val["bytes"])
                    yield source_id, real_lic, staged, -1, is_temp, mem, None, ext_cap
                elif val.get("path"):
                    yield source_id, real_lic, str(val["path"]), -1, False, None, None, ext_cap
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
            ov = source_cfg_for(c, name)
            ds, src_lic, cap_col = hf_dataset(name, c["data"], source_cfg=ov)
            col = (ov or {}).get("image_column") or (ov or {}).get("hf_column") or c["data"]["hf_column"]
            for idx, row in enumerate(ds):
                val = row[col] or {}
                ext_cap = None if (strip_old_labels or not cap_col) else clean_external_caption(row.get(cap_col))
                if val.get("bytes") is not None:
                    staged, is_temp, mem = _hf_candidate(name, idx, val["bytes"])
                    yield name, src_lic, staged, -1, is_temp, mem, None, ext_cap
                elif val.get("path"):
                    yield name, src_lic, str(val["path"]), -1, False, None, None, ext_cap


def _write_hf_bytes(c, run_dir: Path, path: Path, raw: bytes) -> None:
    if not path.resolve().is_relative_to((run_dir / "hf_raw").resolve()):
        raise ValueError("Prepared HF bytes belong to another workspace")
    check_disk(c, run_dir)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f"{path.name}.{os.getpid()}.{threading.get_ident()}.part")
    try:
        tmp.write_bytes(raw)
        for attempt in range(8):
            try:
                tmp.replace(path)
                break
            except PermissionError as exc:
                if os.name != "nt" or getattr(exc, "winerror", None) not in (5, 32) or attempt == 7:
                    raise
                time.sleep(0.01 * (attempt + 1))
    except BaseException:
        tmp.unlink(missing_ok=True)
        raise


def _parse_unit_seq(stem: str) -> int | None:
    m = re.search(r"-(\d+)$", stem)
    return int(m.group(1)) + 1 if m else None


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
            parsed = _parse_unit_seq(f.stem)
            unit_seq = max(unit_seq, parsed if parsed is not None else unit_seq + 1)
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
        parsed = _parse_unit_seq(f.stem)
        unit_seq = max(unit_seq, parsed if parsed is not None else unit_seq + 1)
    prev = read_json(run_dir / "coordinator_progress.json", {})
    reasons = dict(prev.get("reasons", {}))
    sources = dict(prev.get("sources", {}))
    return seen_hashes, unit_seq, reasons, int(prev.get("accepted", 0)), sources


def _restore_hf_inputs(c, run_dir, ledger, datasets):
    from src.data.integrity import checksum
    for item in ledger["items"]:
        if not item.get("hf_temp"):
            continue
        path = Path(item["path"])
        source = item["source"]
        root = (run_dir / "hf_raw" / digest(source, 12)).resolve()
        if path.resolve().parent != root or not (path.name.isascii() and path.name.isdecimal()):
            raise ValueError("Prepared HF bytes belong to another workspace")
        if path.is_file():
            try:
                if checksum(path) == item["sha256"]:
                    continue
            except OSError:
                pass
            path.unlink(missing_ok=True)
        if source not in datasets:
            ov = source_cfg_for(c, source)
            col = (ov or {}).get("image_column") or (ov or {}).get("hf_column") or c["data"]["hf_column"]
            datasets[source] = (*hf_dataset(source, c["data"], source_cfg=ov), col)
        ds, _lic, _cap_col, col = datasets[source]
        raw = ds[int(path.name)][col]["bytes"]
        if raw is None or hashlib.sha256(raw).hexdigest() != item["sha256"]:
            raise ValueError("Remote source changed")
        _write_hf_bytes(c, run_dir, path, raw)


def _recover_units(c, run_dir, summary):
    from src.data.integrity import checksum, tensors_ok
    expected = run_dir / "units/expected"
    old = read_json(run_dir / "manifest.json", {})
    checks = old.get("checksums", {}) if isinstance(old, dict) else {}
    datasets = {}
    requeued_any = False
    for uid, fingerprint in summary.get("ledger", {}).items():
        ledger = read_json(expected / (uid + ".json"))
        if not ledger or digest([(it["id"], it["sha256"]) for it in ledger["items"]], 64) != fingerprint:
            raise ValueError(f"Missing or invalid source ledger for {uid}. Use a new data revision.")
        marker = run_dir / "units/done" / (uid + ".done")
        done = read_json(marker, {}) or {}
        meta_name = uid + ".meta.json"
        shard_name = uid + ".safetensors"
        meta_path = run_dir / "shards" / meta_name
        shard_path = run_dir / "shards" / shard_name
        kept_n = int(done.get("kept") or 0)
        if not kept_n:
            shard_path.unlink(missing_ok=True)
        ok = (
            done.get("unit_id") == uid
            and meta_path.is_file()
            and (meta_name not in checks or checksum(meta_path) == checks[meta_name])
        )
        if ok and kept_n > 0:
            if not shard_path.is_file():
                ok = False
            elif shard_name in checks:
                ok = checksum(shard_path) == checks[shard_name]
            else:
                try:
                    tensors_ok(c, shard_path, kept_n)
                except Exception:
                    ok = False
        if ok:
            continue
        _restore_hf_inputs(c, run_dir, ledger, datasets)
        marker.unlink(missing_ok=True)
        write_json(run_dir / "units/pending" / (uid + ".json"), ledger)
        requeued_any = True
    if requeued_any and not (run_dir / "manifest.json").is_file():
        # Preserve any committed manifest.json whose immutable ledger fingerprint matched:
        # verify_run() runs reconcile() + seal() after repair, preserving val_items/pairs.json
        # while still failing closed if repaired bytes diverge.
        (run_dir / "summary.json").unlink(missing_ok=True)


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
    ledger = {}
    def record_unit(unit_id, rows):
        ledger[unit_id] = digest([(it["id"], it["sha256"]) for it in rows], 64)

    for record in (run_dir / "units/expected").glob("*.json"):
        pending = run_dir/"units/pending"/record.name
        payload = read_json(record)
        if not payload or payload.get("unit_id") != record.stem or not payload.get("items"):
            raise ValueError(f"Damaged work ledger for {record.stem}")
        record_unit(record.stem, payload["items"])
        if (run_dir/"units/done"/(record.stem+".done")).is_file():
            continue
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
    unique_ds = sorted(set(dataset_ids))
    max_in_flight = min(1024, max(256, workers * 16))
    sidecar_cache = SidecarDirCache()
    # Recount cleanly from the stream on resume while skipping re-emission of already-emitted hashes.
    # This guarantees zero duplicate units, zero double-counted rejections, and never negative rejected counts.
    seen_hashes: set[str] = set()
    reasons: dict[str, int] = {}
    found = accepted = 0
    lane_buffers: dict[int, list[dict]] = {lane: [] for lane in range(gpus)}
    start = time.monotonic()
    last_cb = start

    # Backpressure on compressed HF bytes as well as job count. Allow one large row to make progress.
    queued_bytes = 0
    byte_limit = 64 * 1024**2
    streams: list[tuple[int, int, Iterator[tuple]]] = []

    def _flush_lane_buffer(lane_id: int, buf: list[dict], *, tail: bool = False) -> None:
        nonlocal unit_seq
        if not buf:
            return
        check_disk(c, run_dir)
        if not tail:
            unit_id = f"unit-{unit_seq:06d}"
            unit_seq += 1
            write_work_unit(
                run_dir, unit_id, buf,
                is_hf_temp=any(x.get("hf_temp") for x in buf),
                preferred_gpu=(lane_id if len(unique_ds) >= 2 and gpus >= 2 else None),
            )
            record_unit(unit_id, buf)
            write_json(run_dir / "coordinator_progress.json", {"accepted": accepted, "reasons": reasons, "sources": sources_info})
            return
        pos = 0
        while pos < len(buf):
            rem = len(buf) - pos
            if gpus <= 1:
                chunk_sz = rem
            elif rem > 256:
                chunk_sz = 128
            elif rem > 128:
                chunk_sz = 64
            elif rem > 64:
                chunk_sz = 32
            else:
                chunk_sz = max(1, (rem + gpus - 1) // gpus)
            part = buf[pos : pos + chunk_sz]
            pos += len(part)
            unit_id = f"unit-{unit_seq:06d}"
            unit_seq += 1
            write_work_unit(
                run_dir, unit_id, part,
                is_hf_temp=any(x.get("hf_temp") for x in part),
                preferred_gpu=(lane_id if len(unique_ds) >= 2 and gpus >= 2 else None),
            )
            record_unit(unit_id, part)

    try:
        with closing(_ScanZipReader()) as archives, ThreadPoolExecutor(workers, initializer=pin_scan_thread) as pool:
            pending_futs: dict = {}
            ready_map: dict[int, tuple[int, dict, bytes | None]] = {}
            submit_seq = 0
            next_seq = 0
            # Open one independent stream per dataset so multi-dataset runs interleave simultaneously across GPU lanes.
            if len(unique_ds) >= 2:
                for ds_idx, ds_name in enumerate(unique_ds):
                    ds_subset = None
                    if subset is not None:
                        src_rows = [r for r in subset["sources"] if r["id"] == ds_name]
                        if not src_rows:
                            continue
                        ds_subset = dict(subset, sources=src_rows, total=sum(r["images"] for r in src_rows))
                    s_iter = _stream_candidates(c, [ds_name], run_dir, ds_subset, inventory, sidecar_cache=sidecar_cache)
                    streams.append((ds_idx, ds_idx % gpus, s_iter))
            else:
                streams.append((0, 0, _stream_candidates(c, dataset_ids, run_dir, subset, inventory, sidecar_cache=sidecar_cache)))
            alive_streams = list(streams)
            rr_idx = 0
            try:
                while alive_streams or pending_futs or ready_map:
                    if (stop_event and stop_event.is_set()) or (run_dir / "stop").exists():
                        raise InterruptedError("Preparation stopped during listing.")
                    while alive_streams and (len(pending_futs) + len(ready_map)) < max_in_flight and queued_bytes < byte_limit:
                        pos_s = rr_idx % len(alive_streams)
                        ds_idx, lane_id, s_iter = alive_streams[pos_s]
                        cand = next(s_iter, None)
                        if cand is None:
                            s_iter.close()
                            alive_streams.pop(pos_s)
                            continue
                        rr_idx = pos_s + 1
                        raw = cand[5] if len(cand) > 5 else None
                        queued_bytes += len(raw) if raw is not None else 0
                        fut = pool.submit(inspect_candidate, cand, c["data"], archives)
                        pending_futs[fut] = (submit_seq, lane_id, raw)
                        submit_seq += 1
                    if pending_futs:
                        done_set, _ = wait(pending_futs.keys(), return_when=FIRST_COMPLETED)
                        for fut in done_set:
                            seq, lane_id, raw = pending_futs.pop(fut)
                            ready_map[seq] = (lane_id, fut.result(), raw)
                    # Drain completed candidates in deterministic round-robin order so dedup survivors stay reproducible.
                    while next_seq in ready_map:
                        lane_id, res, raw = ready_map.pop(next_seq)
                        next_seq += 1
                        queued_bytes -= len(raw) if raw is not None else 0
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
                                    buf = lane_buffers[lane_id]
                                    buf.append(res)
                                    emitted_hashes.add(sha)
                                    target_sz = warm_unit_size if unit_seq < warm_units_limit else unit_size
                                    if len(buf) >= target_sz:
                                        _flush_lane_buffer(lane_id, buf, tail=False)
                                        lane_buffers[lane_id] = []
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
                for fut in pending_futs:
                    fut.cancel()
                for _di, _li, s_iter in streams:
                    try:
                        s_iter.close()
                    except Exception:
                        pass
        # Exponential tail shrinkage per GPU lane so multiple GPUs drain final images together.
        for lane_id in sorted(lane_buffers.keys()):
            if lane_buffers[lane_id]:
                _flush_lane_buffer(lane_id, lane_buffers[lane_id], tail=True)
                lane_buffers[lane_id] = []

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
