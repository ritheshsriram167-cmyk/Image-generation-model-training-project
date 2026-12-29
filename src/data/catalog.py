"""Background metadata scanner and seeded subset selector (10%/20%/50%/count/all)."""
import hashlib
import json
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
from typing import Iterator

from src.config import check_disk, core_plan, digest, pin_worker_thread, read_json, resolve_input_root, resolve_scratch, worker_cpu_count, write_json

EXT = {".jpg", ".jpeg", ".png", ".bmp", ".webp", ".tif", ".tiff", ".gif", ".avif"}


def discover_inputs(root: Path) -> list[str]:
    result = []
    try:
        if not root.is_dir():
            return result
        with os.scandir(root) as scan:
            mounts = sorted(
                Path(item.path) for item in scan
                if (item.is_dir(follow_symlinks=False) or item.name.lower().endswith(".zip"))
            )
    except OSError:
        return result
    for path in mounts:
        try:
            if path.name in ("datasets", "competitions") and path.is_dir():
                pattern = "*/*" if path.name == "datasets" else "*"
                found = sorted(p for p in path.glob(pattern) if p.is_dir())
                if found:
                    result.extend(map(str, found))
                    continue
            result.append(str(path))
        except OSError:
            continue
    return result


def validate_source(name: str, allowed_roots: list[Path]) -> Path | None:
    """Return None for HF repo IDs (owner/dataset), or resolved Path under allowed roots."""
    cleaned = name.strip()
    if len(cleaned) >= 2 and cleaned[0] == cleaned[-1] and cleaned[0] in ("'", '"'):
        cleaned = cleaned[1:-1].strip()
    name = cleaned
    if not name or "\x00" in name:
        raise ValueError("Enter a valid folder path, ZIP path, or Hugging Face dataset ID.")
    if re.fullmatch(r"[\w-]+/[\w.-]+", name) and ".." not in name:
        return None
    path = Path(name).resolve()
    if not any(path.is_relative_to(r.resolve()) for r in allowed_roots):
        roots_text = ", ".join(str(r) for r in allowed_roots)
        raise ValueError(f"Path must live under {roots_text}, or be a Hugging Face owner/dataset ID.")
    if not (path.is_dir() or (path.is_file() and path.suffix.lower() == ".zip")):
        raise ValueError(f"Source does not exist or is not a folder/ZIP: {name}")
    return path


def allowed_roots(c: dict) -> list[Path]:
    return [resolve_input_root(c), resolve_scratch(c) / "data"]


def hf_dataset(name: str, d: dict):
    from datasets import Image as HFImage, load_dataset
    ds = load_dataset(name, split=d["hf_split"], revision=d.get("hf_revision"))
    col = d["hf_column"]
    if col not in ds.column_names:
        raise ValueError(f"{name} needs data.hf_column set to an image column: {ds.column_names}")
    return ds.select_columns([col]).cast_column(col, HFImage(decode=False)), getattr(ds.info, "license", None) or "unknown"


def _iter_files(path: Path, *, skipped: list[int] | None = None) -> Iterator[tuple[str, os.stat_result]]:
    """Yield paths and file metadata in deterministic order, skipping broken child entries."""
    if path.is_file():
        st = path.lstat()
        if stat.S_ISREG(st.st_mode):
            yield str(path), st
        return
    root_str = str(path)
    stack = [root_str]
    while stack:
        folder = stack.pop()
        dirs: list[tuple[str, str]] = []
        files: list[tuple[str, str, os.DirEntry]] = []
        try:
            with os.scandir(folder) as scan:
                for entry in scan:
                    try:
                        if entry.is_dir(follow_symlinks=False):
                            dirs.append((entry.name, entry.path))
                        elif entry.is_file(follow_symlinks=False):
                            lname = entry.name.lower()
                            dot = lname.rfind(".")
                            if dot >= 0:
                                ext = lname[dot:]
                                if ext in EXT or ext == ".zip":
                                    files.append((entry.name, entry.path, entry))
                    except OSError:
                        if skipped is not None:
                            skipped[0] += 1
                        continue
        except OSError:
            if folder == root_str:
                raise
            if skipped is not None:
                skipped[0] += 1
            continue
        files.sort(key=lambda r: r[0])
        for _name, fpath, entry in files:
            try:
                st = entry.stat(follow_symlinks=False)
                if stat.S_ISREG(st.st_mode):
                    yield fpath, st
            except OSError:
                if skipped is not None:
                    skipped[0] += 1
                continue
        dirs.sort(key=lambda r: r[0], reverse=True)
        for _dname, dpath in dirs:
            stack.append(dpath)


def _hash_regular_file(fpath: str) -> str:
    h = hashlib.sha256()
    with open(fpath, "rb", buffering=1024 * 1024) as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def _identity(st):
    return st.st_dev, st.st_ino, st.st_size, st.st_mtime_ns, st.st_ctime_ns


@lru_cache(maxsize=250_000)
def _unchanged_digest(path, identity):
    h = hashlib.sha256()
    with open(path, "rb", buffering=1024 * 1024) as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            h.update(chunk)
        if _identity(os.fstat(stream.fileno())) != identity:
            raise ValueError(f"Input changed during scanning: {path}. Refresh the dataset.")
    return h.hexdigest()


@lru_cache(maxsize=250_000)
def _readonly_input_digest(path: str, size: int, mtime_ns: int) -> str:
    return _hash_regular_file(path)


def _fingerprint(path, st):
    # Kaggle /kaggle/input is a read-only FUSE mount; avoid re-reading GBs across browse/confirm/prepare.
    if os.name == "posix" and path.startswith("/kaggle/input/"):
        return _readonly_input_digest(path, st.st_size, st.st_mtime_ns)
    # Windows ctime is creation time. Avoid reuse on coarse clocks and unknown inodes.
    if os.name == "posix" and st.st_ino and st.st_ctime_ns % 1_000_000_000:
        return _unchanged_digest(path, _identity(st))
    return _hash_regular_file(path)


def resolve_scan_workers(c: dict | None = None) -> int:
    raw = (c or {}).get("data", {}).get("scan_workers", "auto")
    if isinstance(raw, int) and raw >= 1:
        return raw
    # Use only worker CPU cores so background scans never starve the control core (CPU 0).
    return min(12, max(3, worker_cpu_count() * 2))


def inventory_local(
    path: Path,
    *,
    fingerprint_files=True,
    workers: int | None = None,
    skipped: list[int] | None = None,
) -> Iterator[tuple[str, int, int, str]]:
    """Deterministic sliding-window local inventory (zero stop-and-go batch barriers)."""
    n_workers = workers if (workers is not None and workers >= 1) else resolve_scan_workers()
    max_in_flight = max(32, n_workers * 4)
    is_root_zip = path.is_file() and path.suffix.lower() == ".zip"

    with (ThreadPoolExecutor(n_workers, initializer=pin_worker_thread) if (fingerprint_files and n_workers > 1) else nullcontext(None)) as maybe_pool:
        pool = maybe_pool if isinstance(maybe_pool, ThreadPoolExecutor) else None
        in_flight: deque = deque()

        def _drain_one() -> tuple[str, int, int, str]:
            fpath, size, fut = in_flight.popleft()
            return fpath, -1, size, fut.result()

        try:
            for fpath, st in _iter_files(path, skipped=skipped):
                size = st.st_size
                if not fpath.lower().endswith(".zip"):
                    if not fingerprint_files:
                        yield fpath, -1, size, ""
                        continue
                    if pool is None:
                        try:
                            yield fpath, -1, size, _fingerprint(fpath, st)
                        except OSError:
                            if skipped is not None:
                                skipped[0] += 1
                            continue
                        continue
                    in_flight.append((fpath, size, pool.submit(_fingerprint, fpath, st)))
                    if len(in_flight) >= max_in_flight:
                        try:
                            yield _drain_one()
                        except OSError:
                            if skipped is not None:
                                skipped[0] += 1
                            continue
                    continue
                while in_flight:
                    try:
                        yield _drain_one()
                    except OSError:
                        if skipped is not None:
                            skipped[0] += 1
                        continue
                try:
                    with zipfile.ZipFile(fpath) as zf:
                        for idx, entry in enumerate(zf.infolist()):
                            parts = entry.filename.replace("\\", "/").split("/")
                            if (
                                not entry.is_dir()
                                and "__MACOSX" not in parts
                                and not parts[-1].startswith("._")
                                and Path(entry.filename).suffix.lower() in EXT
                            ):
                                yield fpath, idx, entry.file_size, f"{entry.CRC}/{entry.filename}"
                except (zipfile.BadZipFile, OSError, ValueError) as exc:
                    if is_root_zip:
                        raise ValueError(f"Unreadable ZIP archive: {fpath}") from exc
                    if skipped is not None:
                        skipped[0] += 1
                    continue
            while in_flight:
                try:
                    yield _drain_one()
                except OSError:
                    if skipped is not None:
                        skipped[0] += 1
                    continue
        finally:
            for _fp, _sz, fut in in_flight:
                fut.cancel()


def _catalog_path(c: dict, version: str) -> Path:
    return resolve_scratch(c) / "catalog" / f"{version}.sqlite"


def _catalog_index_path(c: dict) -> Path:
    return resolve_scratch(c) / "catalog" / "index.json"


def _is_readonly_kaggle_path(path: Path | None) -> bool:
    return path is not None and os.name == "posix" and str(path).startswith("/kaggle/input/")


def _hash_hf_row(name: str, idx: int, val: dict) -> tuple[str, int, int, str]:
    data = val.get("bytes")
    if data is not None:
        return name, idx, len(data), hashlib.sha256(data).hexdigest()
    f = str(val.get("path") or "")
    return name, idx, os.path.getsize(f), _hash_regular_file(f)


def scan_source(c: dict, name: str, progress=None) -> dict:
    path = validate_source(name, allowed_roots(c))
    partial = _catalog_path(c, digest(name, 20)).with_suffix(f".{os.getpid()}.{threading.get_ident()}.building")
    partial.parent.mkdir(parents=True, exist_ok=True)
    partial.unlink(missing_ok=True)
    version = hashlib.sha256(name.encode("utf8"))
    count = total = 0
    skipped = [0]
    src_license = "local/user-provided"
    n_workers = resolve_scan_workers(c)
    last_cb = time.monotonic()
    try:
        with closing(sqlite3.connect(partial)) as db:
            # Safe because `partial` is unpublished and atomically renamed only after close.
            db.execute("PRAGMA journal_mode=OFF")
            db.execute("PRAGMA synchronous=OFF")
            db.execute("PRAGMA temp_store=MEMORY")
            db.execute("CREATE TABLE images(path TEXT, member INTEGER, size INTEGER)")
            pending: list[tuple[str, int, int]] = []
            if path is not None:
                stream = inventory_local(path, workers=n_workers, skipped=skipped)
            else:
                ds, src_license = hf_dataset(name, c["data"])
                col = c["data"]["hf_column"]

                def _hf_iter():
                    max_in_flight = min(32, n_workers * 2)
                    with ThreadPoolExecutor(n_workers, initializer=pin_worker_thread) as pool:
                        in_flight: deque = deque()
                        try:
                            for idx, row in enumerate(ds):
                                in_flight.append(pool.submit(_hash_hf_row, name, idx, row[col] or {}))
                                if len(in_flight) >= max_in_flight:
                                    yield in_flight.popleft().result()
                            while in_flight:
                                yield in_flight.popleft().result()
                        finally:
                            for fut in in_flight:
                                fut.cancel()

                stream = _hf_iter()
            for file_path, member, size, stamp in stream:
                version.update(f"{len(file_path)}:{file_path}\0{member}\0{size}\0{stamp}\n".encode("utf8"))
                pending.append((file_path, member, size))
                total += size
                count += 1
                if count % 4096 == 0:
                    db.executemany("INSERT INTO images VALUES(?,?,?)", pending)
                    pending.clear()
                    db.commit()
                    check_disk(c, partial.parent)
                if progress and (count % 256 == 0 or (time.monotonic() - last_cb) >= 0.4):
                    last_cb = time.monotonic()
                    progress(count, total)
            if pending:
                db.executemany("INSERT INTO images VALUES(?,?,?)", pending)
                db.commit()
        if progress:
            progress(count, total)
        tag = version.hexdigest()[:24]
        final = _catalog_path(c, tag)
        if final.exists():
            partial.unlink(missing_ok=True)
        else:
            partial.replace(final)
        return dict(
            id=name, images=count, bytes=total, version=tag, state="ready",
            license=src_license, skipped=skipped[0], scanned_at=time.time(),
            readonly=_is_readonly_kaggle_path(path),
        )
    except BaseException:
        partial.unlink(missing_ok=True)
        raise


def inventory_versions(c, ids, selection=None, *, progress=None):
    versions = {}
    known = {r["id"]:r["version"] for r in selection["sources"]} if selection else {}
    saved_index = read_json(_catalog_index_path(c), {}) or {}
    seen = 0
    for name in sorted(set(ids)):
        path = validate_source(name, allowed_roots(c))
        cached_row = saved_index.get(name) if isinstance(saved_index, dict) else None
        cached_tag = cached_row.get("version") if isinstance(cached_row, dict) else None
        tag = known.get(name) or (c.get("inventory") or {}).get(name) or cached_tag
        # Read-only /kaggle/input datasets never mutate mid-session; reuse the one-time scan cache directly.
        if _is_readonly_kaggle_path(path) and tag and _catalog_path(c, tag).is_file():
            versions[name] = tag
            count = int((cached_row or {}).get("images", 0))
            seen += count
            if progress:
                progress(name, seen)
            continue
        if path is not None and tag and _catalog_path(c,tag).is_file():
            version = hashlib.sha256(name.encode("utf8"))
            count = 0
            last = time.monotonic()
            for file_path, member, size, stamp in inventory_local(path,workers=resolve_scan_workers(c)):
                version.update(f"{len(file_path)}:{file_path}\0{member}\0{size}\0{stamp}\n".encode("utf8"))
                count += 1
                if progress and time.monotonic()-last >= .4:
                    progress(name,seen+count)
                    last = time.monotonic()
            versions[name] = version.hexdigest()[:24]
            if not selection and versions[name] != tag:
                row = scan_source(c,name)
                versions[name], count = row["version"], row["images"]
        else:
            notify = (lambda count, size: progress(name,seen+count)) if progress else None
            row = scan_source(c,name,notify)
            versions[name], count = row["version"], row["images"]
        seen += count
        if progress:
            progress(name,seen)
    if selection and versions != {r["id"]: r["version"] for r in selection["sources"]}:
        raise ValueError("Input inventory changed. Refresh and confirm the selection again.")
    return versions


class Catalog:
    """One-time persistent metadata scanner pinned to worker CPU cores."""

    def __init__(self, c: dict):
        self.c = c
        self.rows: dict[str, dict] = {}
        self.lock = threading.Lock()
        self.pending: list[str] = []
        self.thread: threading.Thread | None = None
        self._drainers = 0
        self._load_index()

    def _load_index(self) -> None:
        raw = read_json(_catalog_index_path(self.c), {})
        if not isinstance(raw, dict):
            return
        for name, row in raw.items():
            if not isinstance(row, dict) or row.get("state") != "ready" or not row.get("version"):
                continue
            if not _catalog_path(self.c, str(row["version"])).is_file():
                continue
            if Path(name).is_absolute() and not Path(name).exists():
                continue
            self.rows[name] = dict(row)

    def _save_index(self) -> None:
        ready = {name: row for name, row in self.rows.items() if row.get("state") == "ready" and row.get("version")}
        try:
            write_json(_catalog_index_path(self.c), ready)
        except OSError:
            pass

    def schedule(self, names: list[str], *, refresh: bool = False) -> list[dict]:
        with self.lock:
            for name in names:
                row = self.rows.get(name)
                if row and (not refresh or row["state"] == "scanning"):
                    continue
                self.rows[name] = dict(id=name, state="scanning", images=0, bytes=0, license="unknown", phase="scanning")
                self.pending.append(name)
            while self._drainers < min(2, len(self.pending)):
                self.thread = threading.Thread(target=self._drain, daemon=True)
                self._drainers += 1
                self.thread.start()
            return [
                dict(self.rows[n], info=("Local/Mounted" if Path(n).is_absolute() else "Hugging Face"))
                for n in names
            ]

    def _drain(self) -> None:
        pin_worker_thread()
        while True:
            with self.lock:
                if not self.pending:
                    self._drainers -= 1
                    if not self._drainers:
                        self.thread = None
                    return
                name = self.pending.pop(0)

            def _progress(count, size):
                with self.lock:
                    if name in self.rows:
                        self.rows[name].update(images=count, bytes=size, phase="scanning")

            try:
                cfg = self.c
                if self._drainers > 1:
                    cfg = dict(cfg, data=dict(cfg["data"], scan_workers=max(2, resolve_scan_workers(cfg) // 2)))
                # Strictly ONE pass per dataset (no duplicate pre-count walk).
                row = scan_source(cfg, name, _progress)
            except Exception as exc:
                row = dict(id=name, state="failed", error=str(exc), images=0, bytes=0, license="unknown")
            with self.lock:
                self.rows[name] = row
                if row.get("state") == "ready":
                    self._save_index()

    def selected(self, ids: list[str]) -> list[dict]:
        with self.lock:
            rows = [self.rows.get(name, {}) for name in ids]
            if any(r.get("state") != "ready" for r in rows):
                raise ValueError("Wait for dataset scanning to finish or fix failed paths.")
            if any(r.get("images", 0) == 0 for r in rows):
                raise ValueError("Remove empty datasets from the selection.")
            return [dict(r) for r in rows]


def sampled_rows(c: dict, plan: dict, *, sizes_only: bool = False):
    n, k = plan["total"], plan["count"]
    complement = k > n // 2
    picked = sorted(random.Random(plan["seed"]).sample(range(n), min(k, n - k)))
    start = offset = 0
    for row in plan["sources"]:
        db_file = _catalog_path(c, row["version"])
        if not db_file.is_file():
            raise ValueError("Scan cache missing. Refresh and confirm the selection again.")
        length = row["images"]
        with closing(sqlite3.connect(db_file)) as db:
            if complement and not sizes_only:
                excluded = set()
                while start < len(picked) and picked[start] < offset + length:
                    excluded.add(picked[start])
                    start += 1
                for i, rec in enumerate(db.execute("SELECT path,member,size FROM images ORDER BY rowid")):
                    if offset + i not in excluded:
                        yield row["id"], row.get("license", "unknown"), *rec
            else:
                cols = "SUM(size)" if sizes_only else "path,member,size"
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


def make_plan(c: dict, rows: list[dict], mode: str, value: int, *, seed: int | None = None, fresh_random: bool = False) -> dict:
    rows = sorted(rows, key=lambda r: r["id"])
    abs_paths = [Path(r["id"]).resolve() for r in rows if Path(r["id"]).is_absolute()]
    if any(a.is_relative_to(b) for i, a in enumerate(abs_paths) for j, b in enumerate(abs_paths) if i != j):
        raise ValueError("Selected paths overlap. Pick only one level of the folder tree.")
    total = sum(r["images"] for r in rows)
    if mode == "percent" and 1 <= value <= 100:
        count = total * value // 100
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
    if count < total and min(count, total - count) <= 200_000:
        sample_indices = sorted(random.Random(chosen_seed).sample(range(total), min(count, total))) if count <= 200_000 else []
        if not sample_indices:
            excluded = set(random.Random(chosen_seed).sample(range(total), total - count))
            sample_indices = [i for i in range(min(total, 5000)) if i not in excluded]
            first_idx = next((i for i in range(total) if i not in excluded), 0)
            last_idx = next((i for i in range(total - 1, -1, -1) if i not in excluded), total - 1)
        else:
            first_idx, last_idx = sample_indices[0], sample_indices[-1]
        spread = {
            "min_index": first_idx,
            "max_index": last_idx,
            "preview_indices": sample_indices[:12],
            "random": True,
        }
    elif count < total:
        probe = sorted(random.Random(chosen_seed).sample(range(total), min(12, count)))
        spread = {
            "min_index": probe[0],
            "max_index": probe[-1],
            "preview_indices": probe,
            "random": True,
        }
    else:
        spread = {
            "min_index": 0,
            "max_index": max(0, total - 1),
            "preview_indices": list(range(min(12, total))),
            "random": False,
        }
    plan = dict(
        sources=[{k: r[k] for k in ("id", "images", "bytes", "version", "license")} for r in rows],
        mode=mode,
        value=value,
        count=count,
        total=total,
        seed=chosen_seed,
        spread=spread,
    )
    plan["id"] = digest(plan, 20)
    sampled = sum(sampled_rows(c, plan, sizes_only=True)) if count != total else 0
    plan["bytes"] = sum(r["bytes"] for r in rows) - sampled if count > total // 2 else sampled
    return plan
