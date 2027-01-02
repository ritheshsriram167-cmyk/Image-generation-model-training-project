"""Background metadata scanner and seeded subset selector (10%/20%/50%/count/all)."""
import hashlib
import os
import random
import re
import secrets
import sqlite3
import stat
import threading
import time
import zipfile
from collections import deque
from functools import lru_cache
from concurrent.futures import ThreadPoolExecutor
from contextlib import closing, nullcontext
from pathlib import Path
from typing import Any, Iterator

from src.config import check_disk, digest, pin_scan_thread, read_json, resolve_input_root, resolve_scratch, scan_cpu_count, write_json

EXT = {".jpg", ".jpeg", ".png", ".bmp", ".webp", ".tif", ".tiff", ".gif", ".avif"}
IMAGE_EXTENSIONS = tuple(EXT)
IMAGE_OR_ZIP = (*IMAGE_EXTENSIONS, ".zip")


def discover_inputs(root: Path) -> list[str]:
    result = []
    try:
        if not root.is_dir():
            return result
        root_resolved = root.resolve()
        with os.scandir(root) as scan:
            mounts = sorted(
                Path(item.path) for item in scan
                if (item.is_dir(follow_symlinks=False)
                    or (item.name.lower().endswith(".zip") and item.is_file(follow_symlinks=False)))
            )
    except OSError:
        return result
    for path in mounts:
        try:
            if path.name in ("datasets", "competitions") and path.is_dir() and not path.is_symlink():
                found = []
                with os.scandir(path) as level1:
                    for e1 in sorted(level1, key=lambda e: e.name):
                        if not e1.is_dir(follow_symlinks=False):
                            continue
                        if path.name == "competitions":
                            p1 = Path(e1.path)
                            if p1.resolve().is_relative_to(root_resolved):
                                found.append(p1)
                        else:
                            try:
                                with os.scandir(e1.path) as level2:
                                    for e2 in sorted(level2, key=lambda e: e.name):
                                        if e2.is_dir(follow_symlinks=False):
                                            p2 = Path(e2.path)
                                            if p2.resolve().is_relative_to(root_resolved):
                                                found.append(p2)
                            except OSError:
                                continue
                if found:
                    result.extend(map(str, found))
                    continue
            if path.resolve().is_relative_to(root_resolved):
                result.append(str(path))
        except OSError:
            continue
    return result


def source_id_of(entry) -> str:
    return str(entry["id"] if isinstance(entry, dict) else entry).strip()


def source_cfg_for(c: dict, name: str) -> dict | None:
    for entry in c.get("data", {}).get("sources") or []:
        if isinstance(entry, dict) and source_id_of(entry) == name:
            return entry
    return None


def validate_source(name: str, allowed_roots: list[Path]) -> Path | None:
    """Return None for HF repo IDs (owner/dataset), or resolved Path under allowed roots.
    Checks local filesystem inside allowed_roots first even when name matches foo/bar."""
    if isinstance(name, dict):
        name = source_id_of(name)
    cleaned = name.strip()
    if len(cleaned) >= 2 and cleaned[0] == cleaned[-1] and cleaned[0] in ("'", '"'):
        cleaned = cleaned[1:-1].strip()
    name = cleaned
    if not name or "\x00" in name:
        raise ValueError("Enter a valid folder path, ZIP path, or Hugging Face dataset ID.")
    resolved_roots = [r.resolve() for r in allowed_roots]
    if not Path(name).is_absolute():
        for root in resolved_roots:
            cand = (root / name).resolve()
            if cand.is_relative_to(root) and (cand.is_dir() or (cand.is_file() and cand.suffix.lower() == ".zip")):
                return cand
    if re.fullmatch(r"[\w-]+/[\w.-]+", name) and ".." not in name:
        return None
    path = Path(name).resolve()
    if not any(path.is_relative_to(r) for r in resolved_roots):
        roots_text = ", ".join(str(r) for r in allowed_roots)
        raise ValueError(f"Path must live under {roots_text}, or be a Hugging Face owner/dataset ID.")
    if not (path.is_dir() or (path.is_file() and path.suffix.lower() == ".zip")):
        raise ValueError(f"Source does not exist or is not a folder/ZIP: {name}")
    return path


def allowed_roots(c: dict) -> list[Path]:
    return [resolve_input_root(c), resolve_scratch(c) / "data"]


def hf_dataset(name: str, d: dict, source_cfg: dict | None = None):
    from datasets import Image as HFImage, load_dataset
    from src.data.labels import detect_hf_caption_column
    ov = source_cfg if isinstance(source_cfg, dict) else {}
    split = ov.get("split") or ov.get("hf_split") or d["hf_split"]
    revision = ov.get("revision") if "revision" in ov else d.get("hf_revision")
    ds = load_dataset(name, split=split, revision=revision)
    col = ov.get("image_column") or ov.get("hf_column") or d["hf_column"]
    if col not in ds.column_names:
        raise ValueError(f"{name} needs data.hf_column set to an image column: {ds.column_names}")
    cap_col = detect_hf_caption_column(
        list(ds.column_names),
        preferred=ov.get("caption_column") or ov.get("hf_caption_column") or d.get("hf_caption_column"),
        label_pref=ov.get("label_column") or ov.get("hf_label_column") or d.get("hf_label_column"),
    )
    keep_cols = [col] + ([cap_col] if (cap_col and cap_col != col) else [])
    ds = ds.select_columns(keep_cols).cast_column(col, HFImage(decode=False))
    return ds, getattr(ds.info, "license", None) or "unknown", cap_col


def _list_directory(folder: str):
    # Keep DirEntry metadata until a worker needs it. Never stat every file on the producer.
    dirs, files = [], []
    errors = 0
    with os.scandir(folder) as entries:
        for entry in entries:
            try:
                if entry.is_dir(follow_symlinks=False):
                    dirs.append(entry.path)
                elif entry.name.lower().endswith(IMAGE_OR_ZIP) and entry.is_file(follow_symlinks=False):
                    files.append(entry)
            except OSError:
                errors += 1
    files.sort(key=lambda e: e.name)
    dirs.sort(reverse=True)
    return files, dirs, errors


def _iter_entries(path: Path, pool, skipped, subtrees):
    """Preserve file-first DFS order while looking ahead at up to 64 directories in DFS order."""
    root = str(path)
    stack = [root]
    ahead = {}
    try:
        while stack:
            folder = stack.pop()
            if folder in subtrees:
                # Emit this entire indexed subtree at its usual position in the directory walk.
                yield folder
                continue
            task = ahead.pop(folder, None)
            try:
                entries, children, errors = task.result() if task else _list_directory(folder)
            except OSError:
                if folder == root:
                    raise
                skipped[0] += 1
                continue
            skipped[0] += errors
            stack.extend(children)
            if pool is not None:
                for next_dir in reversed(stack):
                    if len(ahead) >= 64:
                        break
                    if next_dir not in ahead and next_dir not in subtrees:
                        ahead[next_dir] = pool.submit(_list_directory, next_dir)
            yield from entries
    finally:
        for task in ahead.values():
            task.cancel()


_read_buffers = threading.local()


def hash_stream(stream) -> tuple[int, str]:
    # Reuse a large 2 MiB buffer per thread to slash FUSE syscall round-trips on large datasets.
    buf = getattr(_read_buffers, "view", None)
    if buf is None:
        buf = _read_buffers.view = memoryview(bytearray(2 * 1024 * 1024))
    h = hashlib.sha256()
    size = 0
    while count := stream.readinto(buf):
        h.update(buf[:count])
        size += count
    return size, h.hexdigest()


def _hash_regular_file(fpath: str) -> str:
    with open(fpath, "rb", buffering=0) as stream:
        return hash_stream(stream)[1]


def _identity(st):
    return st.st_dev, st.st_ino, st.st_size, st.st_mtime_ns, st.st_ctime_ns


@lru_cache(maxsize=250_000)
def _unchanged_digest(path, identity):
    with open(path, "rb", buffering=0) as stream:
        _, stamp = hash_stream(stream)
        if _identity(os.fstat(stream.fileno())) != identity:
            raise ValueError(f"Input changed during scanning: {path}. Refresh the dataset.")
    return stamp


def _fingerprint(path, st):
    # Windows ctime is creation time. Avoid reuse on coarse clocks and unknown inodes.
    if os.name == "posix" and st.st_ino and st.st_ctime_ns % 1_000_000_000:
        return _unchanged_digest(path, _identity(st))
    return _hash_regular_file(path)


_gpu_count_cache: int | None = None


def _detect_gpu_count() -> int:
    global _gpu_count_cache
    if _gpu_count_cache is not None:
        return _gpu_count_cache
    try:
        import torch
        _gpu_count_cache = int(torch.cuda.device_count()) if torch.cuda.is_available() else 0
    except Exception:
        _gpu_count_cache = 0
    return _gpu_count_cache


def resolve_scan_workers(c: dict | None = None) -> int:
    raw = (c or {}).get("data", {}).get("scan_workers", "auto")
    if type(raw) is int and raw >= 1:
        return raw
    # Balance FUSE latency hiding against CPU/GIL contention with GPU prep workers.
    return min(24, max(8, scan_cpu_count() * 4))


def _resolve_idle_catalog_workers(c: dict | None, n_sources: int) -> int:
    """Scale idle multi-dataset catalog I/O pool (never called while training/prep is busy)."""
    raw = (c or {}).get("data", {}).get("scan_workers", "auto")
    if type(raw) is int and raw >= 1:
        return raw
    base = resolve_scan_workers(c)
    active_sources = max(1, min(8, int(n_sources)))
    return min(64, max(base, active_sources * 12))


def _image_row(entry, fingerprint_files):
    if fingerprint_files and os.name == "posix" and entry.path.startswith("/kaggle/input/"):
        # scandir already established a regular, non-link file on the read-only input mount.
        # Count bytes during hashing to avoid another metadata lookup over FUSE.
        with open(entry.path, "rb", buffering=0) as stream:
            size, stamp = hash_stream(stream)
        return entry.path, -1, size, stamp
    st = entry.stat(follow_symlinks=False)
    if not stat.S_ISREG(st.st_mode):
        raise OSError("Input is no longer a regular file")
    stamp = _fingerprint(entry.path, st) if fingerprint_files else ""
    return entry.path, -1, st.st_size, stamp


def _zip_rows(path: str, root_zip: bool, skipped):
    try:
        with zipfile.ZipFile(path) as zf:
            for idx, member in enumerate(zf.infolist()):
                parts = member.filename.replace("\\", "/").split("/")
                if (not member.is_dir() and not (member.flag_bits & 1) and "__MACOSX" not in parts
                        and not parts[-1].startswith("._") and parts[-1].lower().endswith(IMAGE_EXTENSIONS)):
                    yield path, idx, member.file_size, f"{member.CRC}/{member.filename}"
    except (zipfile.BadZipFile, OSError, ValueError) as exc:
        if root_zip:
            raise ValueError(f"Unreadable ZIP archive: {path}") from exc
        skipped[0] += 1


def _zip_rows_batch(path: str) -> tuple[list[tuple[str, int, int, str]], int]:
    err_count = [0]
    rows = list(_zip_rows(path, False, err_count))
    return rows, err_count[0]


def _cached_tree(db_path, folder=None):
    with closing(sqlite3.connect(db_path)) as db:
        cols = _image_columns(db, True)
        sql = f"SELECT {cols} FROM images"
        params = ()
        if folder is not None:
            prefix = str(folder) + os.sep
            sql += " WHERE substr(path,1,?)=?"
            params = (len(prefix), prefix)
        for filename, member, size, stamp in db.execute(sql + " ORDER BY rowid", params):
            yield filename, member, size, stamp.hex() if stamp is not None else ""


def inventory_local(
    path: Path, *, fingerprint_files=True, workers: int | None = None,
    skipped: list[int] | None = None, executor=None, subtrees=None,
) -> Iterator[tuple[str, int, int, str]]:
    """Bounded parallel metadata and hash reads, emitted in stable source order."""
    if skipped is None:
        skipped = [0]
    if path.is_file():
        st = path.lstat()
        if stat.S_ISREG(st.st_mode):
            if path.suffix.lower() == ".zip":
                yield from _zip_rows(str(path), True, skipped)
            else:
                yield str(path), -1, st.st_size, _fingerprint(str(path), st) if fingerprint_files else ""
        return
    n = workers if workers and workers >= 1 else resolve_scan_workers()
    subtrees = subtrees or {}
    # A user can also add a subfolder after its read-only parent finished indexing.
    for parent in path.parents:
        if str(parent) in subtrees:
            yield from _cached_tree(subtrees[str(parent)], path)
            return
    window = min(2048, max(256, n * 32))
    # Listing for preparation already has its own parallel image readers.
    owned = executor is None and fingerprint_files and n > 1
    context = ThreadPoolExecutor(n, initializer=pin_scan_thread) if owned else nullcontext(executor)
    with context as pool:
        pending = deque()

        def drain():
            entry, task = pending.popleft()
            if isinstance(entry, str):
                yield from _cached_tree(subtrees[entry])
            elif entry.name.lower().endswith(".zip"):
                if task is not None:
                    rows, z_err = task.result()
                    skipped[0] += z_err
                    yield from rows
                else:
                    yield from _zip_rows(entry.path, False, skipped)
            else:
                try:
                    row = task.result() if task is not None else _image_row(entry, fingerprint_files)
                except OSError:
                    skipped[0] += 1
                    return
                yield row

        try:
            for entry in _iter_entries(path, pool, skipped, subtrees):
                # Pipeline ZIP central-directory reads asynchronously alongside file hashing.
                task = None
                if pool is not None and not isinstance(entry, str):
                    if entry.name.lower().endswith(".zip"):
                        task = pool.submit(_zip_rows_batch, entry.path)
                    else:
                        task = pool.submit(_image_row, entry, fingerprint_files)
                pending.append((entry, task))
                if pool is None or len(pending) >= window:
                    yield from drain()
            while pending:
                yield from drain()
        finally:
            for _, task in pending:
                if task is not None:
                    task.cancel()


_VALID_TAG_RE = re.compile(r"^[0-9a-f]{16,64}$")


def _catalog_path(c: dict, version: str) -> Path:
    if not isinstance(version, str) or not _VALID_TAG_RE.fullmatch(version):
        raise ValueError(f"Invalid catalog version tag: {version!r}")
    base_raw = resolve_scratch(c) / "catalog"
    base_res = base_raw.resolve()
    p = base_res / f"{version}.sqlite"
    if p.is_symlink():
        raise ValueError(f"Catalog version path must not be a symlink: {version!r}")
    if base_raw.exists():
        # Re-read base.resolve() inside the same existence state to avoid Windows 8.3/long-path TOCTOU races.
        base_now = base_raw.resolve()
        p_res = (base_now / f"{version}.sqlite").resolve()
        if p_res.parent != base_now:
            raise ValueError(f"Catalog version path escapes catalog directory: {version!r}")
        return p_res
    return p


def _catalog_index_path(c: dict) -> Path:
    return resolve_scratch(c) / "catalog" / "index.json"


def _is_readonly_kaggle_path(path: Path | None) -> bool:
    return path is not None and os.name == "posix" and path.is_relative_to("/kaggle/input")


def _stat_dir_snapshot(cur: str) -> tuple[tuple[int, int], list[str], list]:
    dst = os.lstat(cur)
    child_dirs = []
    child_files = []
    with os.scandir(cur) as entries:
        for e in entries:
            if e.is_dir(follow_symlinks=False):
                child_dirs.append(e.path)
            elif e.name.lower().endswith(IMAGE_OR_ZIP) and e.is_file(follow_symlinks=False):
                child_files.append(e)
    child_files.sort(key=lambda e: e.name)
    child_dirs.sort(reverse=True)
    return (dst.st_ino, dst.st_mtime_ns), child_dirs, child_files


def _stat_fingerprint(path: Path, *, max_file_stats: int = 2000, executor=None) -> str | None:
    """Parallelized lightweight stat-only fingerprint (identical digest order to serial DFS)."""
    try:
        st = path.lstat()
        h = hashlib.sha256()
        if stat.S_ISREG(st.st_mode):
            h.update(f"F\0{st.st_ino}\0{st.st_size}\0{st.st_mtime_ns}\n".encode("utf8"))
            return h.hexdigest()[:24]
        if not stat.S_ISDIR(st.st_mode):
            return None
        root_str = str(path)
        stack = [root_str]
        dir_count = 0
        file_count = 0
        stated_files = 0
        total_size = 0
        n_workers = min(16, max(4, scan_cpu_count() * 4))
        ahead: dict[str, Any] = {}
        pool_ctx = nullcontext(executor) if executor is not None else ThreadPoolExecutor(n_workers, initializer=pin_scan_thread)
        with pool_ctx as pool:
            try:
                while stack:
                    cur = stack.pop()
                    task = ahead.pop(cur, None)
                    (d_ino, d_mtime), child_dirs, child_files = task.result() if task else _stat_dir_snapshot(cur)
                    dir_count += 1
                    h.update(f"D\0{cur}\0{d_ino}\0{d_mtime}\n".encode("utf8"))
                    file_count += len(child_files)
                    h.update(f"N\0{len(child_files)}\0{len(child_dirs)}\n".encode("utf8"))
                    remaining = max_file_stats - stated_files
                    if remaining > 0 and child_files:
                        stride = max(1, len(child_files) // remaining) if len(child_files) > remaining else 1
                        sample_idxs = set(range(0, len(child_files), stride))
                        sample_idxs.add(len(child_files) - 1)
                    else:
                        sample_idxs = set()
                    stat_targets = [
                        (idx_f, e) for idx_f, e in enumerate(child_files)
                        if idx_f in sample_idxs
                    ][:max(0, remaining)]
                    stat_map = {}
                    if len(stat_targets) > 1:
                        futs = [(idx_f, pool.submit(lambda ent: ent.stat(follow_symlinks=False), e)) for idx_f, e in stat_targets]
                        for idx_f, fut in futs:
                            stat_map[idx_f] = fut.result()
                    elif stat_targets:
                        idx_f, e = stat_targets[0]
                        stat_map[idx_f] = e.stat(follow_symlinks=False)
                    for idx_f, e in enumerate(child_files):
                        fst = stat_map.get(idx_f)
                        if fst is not None:
                            stated_files += 1
                            total_size += fst.st_size
                            h.update(f"E\0{e.name}\0{fst.st_size}\0{fst.st_mtime_ns}\n".encode("utf8"))
                        else:
                            h.update(f"E\0{e.name}\n".encode("utf8"))
                    stack.extend(child_dirs)
                    for next_dir in reversed(stack):
                        if len(ahead) >= 64:
                            break
                        if next_dir not in ahead:
                            ahead[next_dir] = pool.submit(_stat_dir_snapshot, next_dir)
            finally:
                for fut in ahead.values():
                    fut.cancel()
        h.update(f"T\0{dir_count}\0{file_count}\0{total_size}\n".encode("utf8"))
        return h.hexdigest()[:24]
    except OSError:
        return None


def _hash_hf_row(name: str, idx: int, val: dict) -> tuple[str, int, int, str] | None:
    data = val.get("bytes")
    if data is not None:
        return name, idx, len(data), hashlib.sha256(data).hexdigest()
    if not val.get("path"):
        return None
    try:
        with open(val["path"], "rb", buffering=0) as stream:
            size, stamp = hash_stream(stream)
    except (FileNotFoundError, IsADirectoryError):
        return None
    return name, idx, size, stamp


def scan_source(c: dict, name: str, progress=None) -> dict:
    path = validate_source(name, allowed_roots(c))
    reuse = _is_readonly_kaggle_path(path) and path.is_dir()
    pool = c.get("_scan_executor")
    stat_fp = _stat_fingerprint(path, executor=pool) if path is not None else None
    partial = _catalog_path(c, digest(name, 20)).with_name(f"{digest(name, 20)}.{os.getpid()}.{threading.get_ident()}.building")
    partial.parent.mkdir(parents=True, exist_ok=True)
    partial.unlink(missing_ok=True)
    version = hashlib.sha256(name.encode("utf8"))
    count = total = 0
    skipped = [0]
    src_license = "local/user-provided"
    n_workers = resolve_scan_workers(c)
    last_cb = time.monotonic()
    stream = None
    try:
        with closing(sqlite3.connect(partial)) as db:
            # Safe because `partial` is unpublished and atomically renamed only after close.
            db.execute("PRAGMA journal_mode=OFF")
            db.execute("PRAGMA synchronous=OFF")
            db.execute("PRAGMA temp_store=MEMORY")
            db.execute("CREATE TABLE images(path TEXT, member INTEGER, size INTEGER, sha256 BLOB)")
            pending = []
            if path is not None:
                stream = inventory_local(path, workers=n_workers, skipped=skipped, executor=pool,
                                         subtrees=c.get("_scan_subtrees") if reuse else None)
            else:
                ov = source_cfg_for(c, name)
                ds, src_license, _cap_col = hf_dataset(name, c["data"], source_cfg=ov)
                col = (ov or {}).get("image_column") or (ov or {}).get("hf_column") or c["data"]["hf_column"]

                def _hf_iter():
                    max_in_flight = min(64, n_workers * 3)
                    context = nullcontext(pool) if pool is not None else ThreadPoolExecutor(n_workers, initializer=pin_scan_thread)
                    with context as readers:
                        in_flight: deque = deque()
                        queued_bytes = 0
                        try:
                            for idx, row in enumerate(ds):
                                val = row[col] or {}
                                size = len(val.get("bytes") or b"")
                                queued_bytes += size
                                in_flight.append((readers.submit(_hash_hf_row, name, idx, val), size))
                                while len(in_flight) >= max_in_flight or queued_bytes >= 64 * 1024**2:
                                    task, size = in_flight.popleft()
                                    queued_bytes -= size
                                    yield task.result()
                            while in_flight:
                                yield in_flight.popleft()[0].result()
                        finally:
                            for fut, _ in in_flight:
                                fut.cancel()

                stream = _hf_iter()
            for item in stream:
                if item is None:
                    skipped[0] += 1
                    continue
                file_path, member, size, stamp = item
                if member != -1:
                    reuse = False
                version.update(f"{len(file_path)}:{file_path}\0{member}\0{size}\0{stamp}\n".encode("utf8"))
                pending.append((file_path, member, size, bytes.fromhex(stamp) if member == -1 or path is None else None))
                total += size
                count += 1
                if count % 16384 == 0:
                    db.executemany("INSERT INTO images VALUES(?,?,?,?)", pending)
                    pending.clear()
                    db.commit()
                    check_disk(c, partial.parent)
                if progress and (count % 256 == 0 or (time.monotonic() - last_cb) >= 0.4):
                    last_cb = time.monotonic()
                    progress(count, total)
            if pending:
                db.executemany("INSERT INTO images VALUES(?,?,?,?)", pending)
                db.commit()
        if progress:
            progress(count, total)
        tag = version.hexdigest()[:24]
        final = _catalog_path(c, tag)
        try:
            partial.replace(final)
        except PermissionError:
            # Windows may hold open the same content-addressed catalog during selection.
            if not final.is_file():
                raise
            partial.unlink(missing_ok=True)
        row_out = dict(
            id=name, images=count, bytes=total, version=tag, state="ready",
            license=src_license, skipped=skipped[0], scanned_at=time.time(),
            readonly=_is_readonly_kaggle_path(path), reusable_tree=bool(reuse and not skipped[0]),
        )
        if stat_fp is not None:
            row_out["stat_fp"] = stat_fp
        return row_out
    except BaseException:
        partial.unlink(missing_ok=True)
        raise
    finally:
        if stream is not None:
            stream.close()


def inventory_versions(c, ids, selection=None, *, progress=None):
    unique_ids = sorted(set(ids))
    versions: dict[str, str] = {}
    known = {r["id"]: r["version"] for r in selection["sources"]} if selection else {}
    saved_index = read_json(_catalog_index_path(c), {}) or {}
    prog_lock = threading.Lock()
    counts_by_name: dict[str, int] = {}

    def _emit(src_name: str, local_count: int) -> None:
        if not progress:
            return
        with prog_lock:
            counts_by_name[src_name] = max(counts_by_name.get(src_name, 0), int(local_count))
            total_seen = sum(counts_by_name.values())
        progress(src_name, total_seen)

    def _inspect_one(name: str) -> tuple[str, str]:
        path = validate_source(name, allowed_roots(c))
        cached_row = saved_index.get(name) if isinstance(saved_index, dict) else None
        cached_tag = cached_row.get("version") if isinstance(cached_row, dict) else None
        tag = known.get(name) or (c.get("inventory") or {}).get(name) or cached_tag
        # Read-only /kaggle/input datasets rarely mutate mid-session; verify a lightweight stat fingerprint
        # before reusing the one-time scan cache so changed mounts invalidate stale catalogs.
        valid_tag = isinstance(tag, str) and bool(_VALID_TAG_RE.fullmatch(tag))
        if _is_readonly_kaggle_path(path) and valid_tag and _catalog_path(c, tag).is_file():
            cached_fp = cached_row.get("stat_fp") if isinstance(cached_row, dict) and cached_tag == tag else None
            cur_fp = _stat_fingerprint(path) if cached_fp else None
            if cached_fp and cur_fp == cached_fp:
                if isinstance(cached_row.get("images"), int) and type(cached_row.get("images")) is int:
                    count = cached_row["images"]
                else:
                    with closing(sqlite3.connect(_catalog_path(c, tag))) as db:
                        count = db.execute("SELECT COUNT(*) FROM images").fetchone()[0]
                _emit(name, count)
                return name, tag
        if selection and path is not None and valid_tag and _catalog_path(c, tag).is_file():
            version = hashlib.sha256(name.encode("utf8"))
            count = 0
            last = time.monotonic()
            for file_path, member, size, stamp in inventory_local(path, workers=resolve_scan_workers(c)):
                version.update(f"{len(file_path)}:{file_path}\0{member}\0{size}\0{stamp}\n".encode("utf8"))
                count += 1
                if progress and time.monotonic() - last >= 0.4:
                    _emit(name, count)
                    last = time.monotonic()
            _emit(name, count)
            return name, version.hexdigest()[:24]
        notify = (lambda cnt, _sz: _emit(name, cnt)) if progress else None
        row = scan_source(c, name, notify)
        _emit(name, row["images"])
        return name, row["version"]

    if len(unique_ids) > 1:
        max_parallel = min(len(unique_ids), max(2, _detect_gpu_count(), 6))
        with ThreadPoolExecutor(max_parallel, initializer=pin_scan_thread) as pool:
            for src_name, ver in pool.map(_inspect_one, unique_ids):
                versions[src_name] = ver
    else:
        for name in unique_ids:
            src_name, ver = _inspect_one(name)
            versions[src_name] = ver

    if selection and versions != {r["id"]: r["version"] for r in selection["sources"]}:
        raise ValueError("Input inventory changed. Refresh and confirm the selection again.")
    return versions


class Catalog:
    """Coordinate source walks with one shared, quota-aware pool of file readers."""

    def __init__(self, c: dict):
        self.c = c
        self.rows: dict[str, dict] = {}
        self._prev_ready: dict[str, dict] = {}
        self.lock = threading.Lock()
        self.pending: list[str] = []
        self.thread: threading.Thread | None = None
        self._threads: list[threading.Thread] = []
        self._drainers = 0
        self._readers = None
        self._old_readers: list[ThreadPoolExecutor] = []
        self._active: set[str] = set()
        self._closed = False
        self._workers = resolve_scan_workers(c)
        self._load_index()

    def _load_index(self) -> None:
        raw = read_json(_catalog_index_path(self.c), {})
        if not isinstance(raw, dict):
            return
        for name, row in raw.items():
            if not isinstance(name, str) or not name.strip() or "\x00" in name:
                continue
            if not isinstance(row, dict) or row.get("state") != "ready":
                continue
            ver = row.get("version")
            if not isinstance(ver, str) or not _VALID_TAG_RE.fullmatch(ver):
                continue
            imgs = row.get("images")
            nbytes = row.get("bytes")
            if type(imgs) is not int or imgs < 0 or type(nbytes) is not int or nbytes < 0:
                continue
            try:
                cat_file = _catalog_path(self.c, ver)
            except ValueError:
                continue
            if not cat_file.is_file():
                continue
            if Path(name).is_absolute() and not Path(name).exists():
                continue
            self.rows[name] = dict(row)

    def _save_index(self, extra: tuple[str, dict] | None = None) -> None:
        ready = {
            name: row for name, row in self._prev_ready.items()
            if isinstance(row, dict) and row.get("state") == "ready" and row.get("version")
        }
        for name, row in self.rows.items():
            if row.get("state") == "ready" and row.get("version"):
                ready[name] = row
        if extra is not None and extra[1].get("state") == "ready" and extra[1].get("version"):
            ready[extra[0]] = extra[1]
        try:
            write_json(_catalog_index_path(self.c), ready)
        except OSError:
            pass

    def schedule(self, names: list[str], *, refresh: bool = False) -> list[dict]:
        gpu_count = _detect_gpu_count()
        with self.lock:
            if self._closed:
                return []
            added = False
            self._threads = [t for t in self._threads if t.is_alive()]
            for name in names:
                row = self.rows.get(name)
                if row and (not refresh or row["state"] == "scanning"):
                    continue
                if row and row.get("state") == "ready" and row.get("version"):
                    self._prev_ready[name] = dict(row)
                assigned_gpu = None
                if gpu_count >= 1:
                    prev_gpu = row.get("assigned_gpu") if isinstance(row, dict) else None
                    slot_idx = sum(1 for k in self.rows if k != name)
                    assigned_gpu = prev_gpu if isinstance(prev_gpu, int) else (slot_idx % gpu_count)
                self.rows[name] = dict(
                    id=name, state="scanning", images=0, bytes=0, license="unknown",
                    phase="queued", worker_limit=self._workers, assigned_gpu=assigned_gpu,
                )
                self.pending.append(name)
                added = True
            total_sources = len(self.pending) + len(self._active)
            target_workers = _resolve_idle_catalog_workers(self.c, total_sources)
            if self.pending and self._readers is None:
                self._workers = target_workers
                self._readers = ThreadPoolExecutor(self._workers, initializer=pin_scan_thread, thread_name_prefix="catalog")
            elif target_workers > self._workers and self._readers is not None:
                self._old_readers.append(self._readers)
                self._workers = target_workers
                self._readers = ThreadPoolExecutor(self._workers, initializer=pin_scan_thread, thread_name_prefix="catalog")
            for n in names:
                if n in self.rows and self.rows[n].get("state") == "scanning":
                    self.rows[n]["worker_limit"] = self._workers
            # Launch one independent drainer per non-overlapping dataset (up to 8 concurrent sources).
            max_drainers = min(8, max(2, total_sources), self._workers)
            while added and self._drainers < max_drainers:
                th = threading.Thread(target=self._drain, daemon=True)
                self.thread = th
                self._threads.append(th)
                self._drainers += 1
                th.start()
            return [
                dict(self.rows[n], info=("Local/Mounted" if Path(n).is_absolute() else "Hugging Face"))
                for n in names
            ]

    def close(self):
        with self.lock:
            self._closed = True
            self.pending.clear()
            readers = self._readers
            old_readers = list(self._old_readers)
            self._old_readers.clear()
            threads = list(self._threads)
        if readers is not None:
            readers.shutdown(wait=False, cancel_futures=True)
        for old_p in old_readers:
            old_p.shutdown(wait=False, cancel_futures=True)
        cur = threading.current_thread()
        for th in threads:
            if th is not cur and th.is_alive():
                th.join(timeout=5.0)
        with self.lock:
            self._threads = [t for t in self._threads if t.is_alive()]
            if not self._threads:
                self.thread = None
                self._readers = None
        _unchanged_digest.cache_clear()

    def _next_source(self):
        for idx, name in enumerate(self.pending):
            path = Path(name)
            if path.is_absolute() and any(path.is_relative_to(other) or Path(other).is_relative_to(path)
                                          for other in self._active):
                continue
            self._active.add(name)
            return self.pending.pop(idx)
        return None

    def _drain(self) -> None:
        pin_scan_thread()
        while True:
            with self.lock:
                name = self._next_source()
                if name is None:
                    self._drainers -= 1
                    if not self._drainers:
                        self.thread = None
                        if self._readers is not None:
                            self._readers.shutdown(wait=False)
                            self._readers = None
                        for old_p in self._old_readers:
                            old_p.shutdown(wait=False)
                        self._old_readers.clear()
                    return
                self.rows[name]["phase"] = "indexing"
                readers = self._readers
                path = Path(name)
                subtrees = {
                    str(Path(n)): r["version"] for n, r in self.rows.items()
                    if r.get("reusable_tree") and r.get("readonly") and Path(n) != path
                    and (Path(n).is_relative_to(path) or path.is_relative_to(n))
                }
            started = time.monotonic()

            def _progress(count, size):
                with self.lock:
                    if self._closed:
                        raise InterruptedError("Catalog closed")
                    elapsed = max(0.001, time.monotonic() - started)
                    self.rows[name].update(images=count, bytes=size, phase="indexing",
                                           images_per_sec=round(count / elapsed, 1))

            try:
                cached = {n: _catalog_path(self.c, v) for n, v in subtrees.items()}
                cfg = dict(self.c, _scan_executor=readers,
                           _scan_subtrees={n: p for n, p in cached.items() if p.is_file()})
                row = scan_source(cfg, name, _progress)
                row["elapsed_s"] = round(time.monotonic() - started, 2)
            except InterruptedError:
                with self.lock:
                    self._active.discard(name)
                    prev = self._prev_ready.pop(name, None)
                    if self._closed:
                        if prev is not None:
                            self.rows[name] = prev
                        else:
                            self.rows.pop(name, None)
                    else:
                        self.rows[name] = prev if prev is not None else dict(id=name, state="stopped", images=0, bytes=0, license="unknown")
                continue
            except Exception as exc:
                row = dict(id=name, state="failed", error=str(exc), images=0, bytes=0, license="unknown")
            except BaseException:
                with self.lock:
                    self._active.discard(name)
                    prev = self._prev_ready.pop(name, None)
                    if prev is not None:
                        self.rows[name] = prev
                    else:
                        self.rows.pop(name, None)
                    self._drainers = max(0, self._drainers - 1)
                raise
            with self.lock:
                self._active.discard(name)
                if self._closed:
                    prev = self._prev_ready.pop(name, None)
                    if row.get("state") == "ready":
                        self.rows[name] = row
                    elif prev is not None:
                        self.rows[name] = prev
                    else:
                        self.rows.pop(name, None)
                    continue
                if row.get("state") == "ready":
                    self._prev_ready.pop(name, None)
                    prev_gpu = self.rows.get(name, {}).get("assigned_gpu")
                    if prev_gpu is not None:
                        row = dict(row, assigned_gpu=prev_gpu)
                    # Persist index.json BEFORE publishing state='ready' so restart/readers never miss it.
                    self._save_index(extra=(name, row))
                    self.rows[name] = row
                else:
                    prev = self._prev_ready.pop(name, None)
                    if prev is not None:
                        restored = dict(prev, refresh_error=row.get("error", "Refresh failed"))
                        self._save_index(extra=(name, restored))
                        self.rows[name] = restored
                    else:
                        self.rows[name] = row

    def selected(self, ids: list[str]) -> list[dict]:
        with self.lock:
            rows = [self.rows.get(name, {}) for name in ids]
            if any(r.get("state") != "ready" for r in rows):
                raise ValueError("Wait for dataset scanning to finish or fix failed paths.")
            if any(r.get("images", 0) == 0 for r in rows):
                raise ValueError("Remove empty datasets from the selection.")
            return [dict(r) for r in rows]


def _image_columns(db, with_hash):
    if not with_hash:
        return "path,member,size"
    # Workspaces built before the hash column still work via the original full-read path.
    columns = {row[1] for row in db.execute("PRAGMA table_info(images)")}
    return "path,member,size," + ("sha256" if "sha256" in columns else "NULL")


def catalog_images(c, version, source):
    """Yield an already verified local inventory for headless preparation."""
    db_file = _catalog_path(c, version)
    if not db_file.is_file():
        # The caller has verified the source. If its disposable index has since been
        # evicted, fall back to the original walk followed by full image hashing.
        yield from inventory_local(source, fingerprint_files=False)
        return
    with closing(sqlite3.connect(db_file)) as db:
        cols = _image_columns(db, True)
        yield from db.execute(f"SELECT {cols} FROM images ORDER BY rowid")


def _sample_indices(total, count, seed):
    # For a majority selection, store only the omitted rows.
    picked = random.Random(seed).sample(range(total), min(count, total - count))
    picked.sort()
    return picked


def _percent_quotas(sources: list[dict], percent: int, minimum: int, cap: int | None) -> int:
    """Round source quotas together so fractions do not silently shrink the selection."""
    limits = [min(r["images"], cap) if cap else r["images"] for r in sources]
    floors = [min(n, max(1, minimum)) for n in limits]
    raw = [min(limit * 100, r["images"] * percent) for limit, r in zip(limits, sources)]
    target = max(sum(floors), sum(raw) // 100)
    counts = [max(low, amount // 100) for low, amount in zip(floors, raw)]
    gap = target - sum(counts)
    if gap > 0:
        # Largest remainders first. Source IDs were sorted before this step.
        for i in sorted(range(len(raw)), key=lambda j: raw[j] - counts[j] * 100, reverse=True):
            if counts[i] < limits[i]:
                counts[i] += 1
                gap -= 1
                if not gap:
                    break
    elif gap < 0:
        # A tiny dataset needs at least one slot. Take the surplus from larger ones.
        for i in sorted(range(len(raw)), key=lambda j: counts[j] - floors[j], reverse=True):
            take = min(-gap, counts[i] - floors[i])
            counts[i] -= take
            gap += take
            if not gap:
                break
    for r, count in zip(sources, counts):
        r["selected"] = count
    return sum(counts)


def _source_indices(sources: list[dict], seed: int, complement: bool) -> list[int]:
    """Store only the smaller side of a selection and replay it from saved quotas."""
    result = []
    offset = 0
    for row in sources:
        n, selected = row["images"], row["selected"]
        if not 0 <= selected <= n:
            raise ValueError("Invalid per-source selection")
        k = n - selected if complement else selected
        rng = random.Random(f"{seed}/{row['id']}/{row['version']}")
        result.extend(sorted(rng.sample(range(offset, offset + n), k)))
        offset += n
    return result


def sampled_rows(c: dict, plan: dict, *, sizes_only: bool = False, with_hash: bool = False, picked=None):
    n, k = plan["total"], plan["count"]
    complement = k > n // 2
    if picked is None:
        if plan.get("balance") == "per_source_percent":
            picked = _source_indices(plan["sources"], plan["seed"], complement)
            if len(picked) != min(k, n - k):
                raise ValueError("Per-source quotas do not match the confirmed total")
        elif plan.get("balance") == "balanced" or plan.get("per_source_cap") or plan.get("min_per_source"):
            abs_picked = _balanced_indices(
                plan["sources"], k, plan["seed"],
                min_per=int(plan.get("min_per_source") or 0),
                cap_per=plan.get("per_source_cap"),
            )
            picked = sorted(set(range(n)) - set(abs_picked)) if complement else abs_picked
        else:
            picked = _sample_indices(n, k, plan["seed"])
    else:
        if any(i < 0 or i >= n for i in picked):
            raise ValueError("Sample index out of range")
    start = offset = 0
    for row in plan["sources"]:
        db_file = _catalog_path(c, row["version"])
        if not db_file.is_file():
            raise ValueError("Scan cache missing. Refresh and confirm the selection again.")
        length = row["images"]
        with closing(sqlite3.connect(db_file)) as db:
            cols = "SUM(size)" if sizes_only else _image_columns(db, with_hash)
            if complement and not sizes_only:
                for i, rec in enumerate(db.execute(f"SELECT {cols} FROM images ORDER BY rowid")):
                    if start < len(picked) and picked[start] == offset + i:
                        start += 1
                        continue
                    yield row["id"], row.get("license", "unknown"), *rec
            else:
                while start < len(picked) and picked[start] < offset + length:
                    part = []
                    while start < len(picked) and picked[start] < offset + length and len(part) < 500:
                        part.append(picked[start] - offset + 1)
                        start += 1
                    q = f"SELECT {cols} FROM images WHERE rowid IN ({','.join('?' * len(part))}) ORDER BY rowid"
                    for rec in db.execute(q, part):
                        if sizes_only:
                            yield rec[0] or 0
                        else:
                            yield row["id"], row.get("license", "unknown"), *rec
        offset += length


def _balanced_indices(rows: list[dict], total_count: int, seed: int, *, min_per: int = 0, cap_per: int | None = None) -> list[int]:
    """Allocate quota evenly across sources (respecting availability, min_per_source, per_source_cap)."""
    rng = random.Random(seed)
    sizes = [int(r["images"]) for r in rows]
    caps = [min(s, int(cap_per)) if cap_per is not None and int(cap_per) > 0 else s for s in sizes]
    target = min(total_count, sum(caps))
    alloc = [min(caps[i], max(0, int(min_per))) for i in range(len(rows))]
    used = sum(alloc)
    if used > target:
        # Scale down proportionally while keeping >= 1 when target allows.
        order = list(range(len(rows)))
        rng.shuffle(order)
        order.sort(key=lambda i: alloc[i], reverse=True)
        idx_ptr = 0
        while used > target:
            i = order[idx_ptr % len(order)]
            if alloc[i] > 0:
                alloc[i] -= 1
                used -= 1
            idx_ptr += 1
    while used < target:
        room = [i for i in range(len(rows)) if alloc[i] < caps[i]]
        if not room:
            break
        rng.shuffle(room)
        share = max(1, (target - used) // len(room))
        progressed = False
        for i in room:
            take = min(share, caps[i] - alloc[i], target - used)
            if take > 0:
                alloc[i] += take
                used += take
                progressed = True
        if not progressed:
            break
    picked: list[int] = []
    offset = 0
    for i, s in enumerate(sizes):
        k = alloc[i]
        if k > 0:
            chosen = rng.sample(range(s), k)
            chosen.sort()
            picked.extend(offset + x for x in chosen)
        offset += s
    picked.sort()
    return picked


def make_plan(c: dict, rows: list[dict], mode: str, value: int, *, seed: int | None = None, fresh_random: bool | None = None,
              balance: str | None = None, per_source_cap: int | None = None, min_per_source: int | None = None) -> dict:
    if fresh_random is None:
        fresh_random = bool(c["data"].get("random_each_time", False))
    rows = sorted(rows, key=lambda r: r["id"])
    abs_paths = [Path(r["id"]).resolve() for r in rows if Path(r["id"]).is_absolute()]
    if any(a.is_relative_to(b) for i, a in enumerate(abs_paths) for j, b in enumerate(abs_paths) if i != j):
        raise ValueError("Selected paths overlap. Pick only one level of the folder tree.")
    total = sum(r["images"] for r in rows)
    cap_val = c["data"].get("per_source_cap") if per_source_cap is None else per_source_cap
    min_val = int(c["data"].get("min_per_source", 0) if min_per_source is None else min_per_source)
    sources = [{k: r[k] for k in ("id", "images", "bytes", "version", "license")} for r in rows]
    by_source = mode == "percent" and len(sources) > 1
    if mode != "all" and type(value) is not int:
        raise ValueError("Selection value must be an integer.")
    if mode == "percent" and 1 <= value <= 100:
        count = total * value // 100
        if by_source:
            count = _percent_quotas(sources, value, min_val, cap_val)
    elif mode == "count" and 1 <= value <= total:
        count = value
    elif mode == "all":
        count, value = total, 100
    else:
        raise ValueError("Use 1-100 percent or a positive count within the scanned total.")
    if count < 2:
        raise ValueError("Select at least 2 images.")
    if seed is not None:
        chosen_seed = int(seed)
    elif fresh_random and count < total:
        chosen_seed = secrets.randbelow(2**31 - 1) + 1
    else:
        chosen_seed = int(c["data"]["sample_seed"])
    bal_mode = "per_source_percent" if by_source else str(balance or c["data"].get("subset_balance", "uniform_union")).lower()
    use_balanced = (bal_mode == "balanced" and len(rows) > 1) or bool(cap_val) or min_val > 0
    if use_balanced and not by_source:
        abs_picked = _balanced_indices(rows, count, chosen_seed, min_per=min_val, cap_per=cap_val)
        count = len(abs_picked)
        if count < 2:
            raise ValueError("Selected caps/minimums left fewer than 2 images. Increase count or relax per_source_cap.")
        if count > total // 2:
            exc_set = set(range(total)) - set(abs_picked)
            picked = sorted(exc_set)
        else:
            picked = abs_picked
        preview, last_idx = abs_picked[:12], abs_picked[-1]
    else:
        picked = (_source_indices(sources, chosen_seed, count > total // 2)
                  if by_source else _sample_indices(total, count, chosen_seed))
        if count <= total // 2:
            preview, last_idx = picked[:12], picked[-1]
        else:
            preview = []
            pos = 0
            for idx in range(total):
                if pos < len(picked) and picked[pos] == idx:
                    pos += 1
                    continue
                preview.append(idx)
                if len(preview) == min(12, count):
                    break
            last_idx = total - 1
            for excluded in reversed(picked):
                if excluded != last_idx:
                    break
                last_idx -= 1
    spread = dict(min_index=preview[0], max_index=last_idx, preview_indices=preview, random=count < total, balance=bal_mode)
    plan = dict(
        sources=sources,
        mode=mode,
        value=value,
        count=count,
        total=total,
        seed=chosen_seed,
        spread=spread,
    )
    if use_balanced or by_source:
        plan["balance"] = bal_mode
        if cap_val is not None:
            plan["per_source_cap"] = int(cap_val)
        if min_val > 0:
            plan["min_per_source"] = int(min_val)
    plan["id"] = digest(plan, 20)
    sampled = sum(sampled_rows(c, plan, sizes_only=True, picked=picked)) if count != total else 0
    plan["bytes"] = sum(r["bytes"] for r in rows) - sampled if count > total // 2 else sampled
    return plan
