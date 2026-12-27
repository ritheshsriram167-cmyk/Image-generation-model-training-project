"""Background metadata scanner and seeded subset selector (10%/20%/50%/count/all)."""
import hashlib
import json
import os
import random
import re
import sqlite3
import stat
import threading
import zipfile
from concurrent.futures import ThreadPoolExecutor
from contextlib import closing, nullcontext
from pathlib import Path
from typing import Iterator

from src.config import check_disk, cpu_count, digest, resolve_input_root, resolve_scratch

EXT = {".jpg", ".jpeg", ".png", ".bmp", ".webp", ".tif", ".tiff", ".gif", ".avif"}


def discover_inputs(root: Path) -> list[str]:
    result = []
    if not root.is_dir():
        return result
    with os.scandir(root) as scan:
        mounts = sorted(
            Path(item.path) for item in scan
            if item.is_dir() or item.name.lower().endswith(".zip")
        )
    for path in mounts:
        if path.name in ("datasets", "competitions") and path.is_dir():
            pattern = "*/*" if path.name == "datasets" else "*"
            found = sorted(p for p in path.glob(pattern) if p.is_dir())
            if found:
                result.extend(map(str, found))
                continue
        result.append(str(path))
    return result


def validate_source(name: str, allowed_roots: list[Path]) -> Path | None:
    """Return None for HF repo IDs (owner/dataset), or resolved Path under allowed roots."""
    name = name.strip()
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


def _iter_files(path: Path) -> Iterator[Path]:
    if path.is_file():
        yield path
        return
    def _fail(err):
        raise err
    for folder, dirs, files in os.walk(path, onerror=_fail):
        dirs.sort()
        files.sort()
        for fname in files:
            fpath = Path(folder) / fname
            if fpath.suffix.lower() in EXT or fpath.suffix.lower() == ".zip":
                yield fpath


def _hash_regular_file(fpath: Path) -> str:
    with fpath.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def resolve_scan_workers(c: dict | None = None) -> int:
    raw = (c or {}).get("data", {}).get("scan_workers", "auto")
    if isinstance(raw, int) and raw >= 1:
        return raw
    # Use 2x vCPU threads for I/O + OpenSSL SHA-256 (GIL released in hashlib.file_digest).
    return min(16, max(4, cpu_count() * 2))


def inventory_local(path: Path, *, fingerprint_files=True, workers: int | None = None) -> Iterator[tuple[str, int, int, str]]:
    n_workers = workers if (workers is not None and workers >= 1) else resolve_scan_workers()
    pending_files: list[tuple[Path, int]] = []

    def _flush(pool: ThreadPoolExecutor | None) -> Iterator[tuple[str, int, int, str]]:
        if not pending_files:
            return
        batch = list(pending_files)
        pending_files.clear()
        if not fingerprint_files or len(batch) == 1 or pool is None:
            for fpath, size in batch:
                fp = _hash_regular_file(fpath) if fingerprint_files else ""
                yield str(fpath), -1, size, fp
        else:
            for (fpath, size), fp in zip(batch, pool.map(lambda row: _hash_regular_file(row[0]), batch), strict=True):
                yield str(fpath), -1, size, fp

    with ThreadPoolExecutor(n_workers) if (fingerprint_files and n_workers > 1) else nullcontext(None) as maybe_pool:
        pool = maybe_pool if isinstance(maybe_pool, ThreadPoolExecutor) else None
        for fpath in _iter_files(path):
            try:
                info = fpath.lstat()
            except OSError:
                continue
            if not stat.S_ISREG(info.st_mode):
                continue
            if fpath.suffix.lower() != ".zip":
                if not fingerprint_files:
                    yield str(fpath), -1, info.st_size, ""
                    continue
                pending_files.append((fpath, info.st_size))
                if len(pending_files) >= 256:
                    yield from _flush(pool)
                continue
            yield from _flush(pool)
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
                            yield str(fpath), idx, entry.file_size, f"{entry.CRC}/{entry.filename}"
            except zipfile.BadZipFile as exc:
                raise ValueError(f"Unreadable ZIP archive: {fpath}") from exc
        yield from _flush(pool)


def _catalog_path(c: dict, version: str) -> Path:
    return resolve_scratch(c) / "catalog" / f"{version}.sqlite"


def scan_source(c: dict, name: str, progress=None) -> dict:
    path = validate_source(name, allowed_roots(c))
    partial = _catalog_path(c, digest(name, 20)).with_suffix(f".{os.getpid()}.{threading.get_ident()}.building")
    partial.parent.mkdir(parents=True, exist_ok=True)
    partial.unlink(missing_ok=True)
    version = hashlib.sha256(name.encode("utf8"))
    count = total = 0
    src_license = "local/user-provided"
    with closing(sqlite3.connect(partial)) as db:
        db.execute("CREATE TABLE images(path TEXT, member INTEGER, size INTEGER)")
        pending = []
        if path is not None:
            stream = inventory_local(path, workers=resolve_scan_workers(c))
        else:
            ds, src_license = hf_dataset(name, c["data"])
            col = c["data"]["hf_column"]
            def _hf_iter():
                for idx, row in enumerate(ds):
                    val = row[col] or {}
                    data = val.get("bytes")
                    if data is not None:
                        yield name, idx, len(data), hashlib.sha256(data).hexdigest()
                    else:
                        f = Path(val.get("path") or "")
                        with f.open("rb") as stream:
                            fingerprint = hashlib.file_digest(stream, "sha256").hexdigest()
                        yield name, idx, f.stat().st_size, fingerprint
            stream = _hf_iter()
        for file_path, member, size, stamp in stream:
            version.update(json.dumps([file_path, member, size, stamp]).encode("utf8"))
            pending.append((file_path, member, size))
            total += size
            count += 1
            if count % 4096 == 0:
                db.executemany("INSERT INTO images VALUES(?,?,?)", pending)
                pending.clear()
                db.commit()
                check_disk(c, partial.parent)
                if progress:
                    progress(count, total)
        if pending:
            db.executemany("INSERT INTO images VALUES(?,?,?)", pending)
            db.commit()
    tag = version.hexdigest()[:24]
    final = _catalog_path(c, tag)
    if final.exists():
        partial.unlink(missing_ok=True)
    else:
        partial.replace(final)
    return dict(id=name, images=count, bytes=total, version=tag, state="ready", license=src_license)


def inventory_versions(c, ids, selection=None):
    versions = {name: scan_source(c, name)["version"] for name in sorted(set(ids))}
    if selection and versions != {r["id"]: r["version"] for r in selection["sources"]}:
        raise ValueError("Input inventory changed. Refresh and confirm the selection again.")
    return versions


class Catalog:
    """Background metadata scanner so browsing and subset sizing never block the API."""

    def __init__(self, c: dict):
        self.c = c
        self.rows: dict[str, dict] = {}
        self.lock = threading.Lock()
        self.pending: list[str] = []
        self.thread: threading.Thread | None = None

    def schedule(self, names: list[str], *, refresh: bool = False) -> list[dict]:
        with self.lock:
            for name in names:
                row = self.rows.get(name)
                if row and (not refresh or row["state"] == "scanning"):
                    continue
                self.rows[name] = dict(id=name, state="scanning", images=0, bytes=0, license="unknown")
                self.pending.append(name)
            if self.pending and self.thread is None:
                self.thread = threading.Thread(target=self._drain, daemon=True)
                self.thread.start()
            return [
                dict(self.rows[n], info=("Local/Mounted" if Path(n).is_absolute() else "Hugging Face"))
                for n in names
            ]

    def _drain(self) -> None:
        while True:
            with self.lock:
                if not self.pending:
                    self.thread = None
                    return
                name = self.pending.pop(0)

            def _progress(count, size):
                with self.lock:
                    if name in self.rows:
                        self.rows[name].update(images=count, bytes=size)

            try:
                row = scan_source(self.c, name, _progress)
            except Exception as exc:
                row = dict(id=name, state="failed", error=str(exc), images=0, bytes=0, license="unknown")
            with self.lock:
                self.rows[name] = row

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


def make_plan(c: dict, rows: list[dict], mode: str, value: int) -> dict:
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
    plan = dict(
        sources=[{k: r[k] for k in ("id", "images", "bytes", "version", "license")} for r in rows],
        mode=mode,
        value=value,
        count=count,
        total=total,
        seed=int(c["data"]["sample_seed"]),
    )
    plan["id"] = digest(plan, 20)
    sampled = sum(sampled_rows(c, plan, sizes_only=True)) if count != total else 0
    plan["bytes"] = sum(r["bytes"] for r in rows) - sampled if count > total // 2 else sampled
    return plan
