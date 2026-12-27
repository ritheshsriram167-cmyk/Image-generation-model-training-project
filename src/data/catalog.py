"""A scratch-only metadata index. No decoding, captioning or GPU work during scans."""
import hashlib
import json
import random
import sqlite3
import threading
from contextlib import closing
from pathlib import Path
from typing import Iterator

from src.core import check_space, digest, temp
from src.data.sources import hf_images, hf_record, inventory, source


def location(c: dict, version: str) -> Path:
    return temp(c) / "catalog" / (version + ".sqlite")


def entries(c: dict, name: str) -> Iterator[tuple[str, int, int, str]]:
    path = source(name, Path(c["paths"]["input"]))
    if path is not None:
        yield from inventory(path)
        return
    d = c["data"]
    ds = hf_images(name, d)
    for index, row in enumerate(ds):
        value = row[d["hf_column"]] or {}
        data = value.get("bytes")
        if data is not None:
            size = len(data)
            stamp = hashlib.sha256(data).hexdigest()
        else:
            file = Path(value.get("path") or "")
            size = file.stat().st_size if file.is_file() else 0
            stamp = str(file)
        yield name, index, size, stamp


def scan(c: dict, name: str, progress=None) -> dict:
    """Publish only complete inventories. Old confirmations keep their own immutable version."""
    partial = location(c, digest(name)).with_suffix(".building")
    partial.parent.mkdir(parents=True, exist_ok=True)
    partial.unlink(missing_ok=True)
    version = hashlib.sha256(name.encode())
    total = count = 0
    with closing(sqlite3.connect(partial)) as db:
        db.execute("CREATE TABLE images(path TEXT, member INTEGER, size INTEGER)")
        pending = []
        for file, member, size, stamp in entries(c, name):
            version.update(json.dumps([file, member, size, stamp]).encode())
            pending.append((file, member, size))
            total += size
            count += 1
            if count % 4096 == 0:
                db.executemany("INSERT INTO images VALUES(?,?,?)", pending)
                pending.clear()
                db.commit()
                check_space(c)
                if progress:
                    progress(count, total)
        db.executemany("INSERT INTO images VALUES(?,?,?)", pending)
        db.commit()
    tag = version.hexdigest()[:24]
    final = location(c, tag)
    if final.exists():
        partial.unlink()
    else:
        partial.replace(final)
    return dict(id=name, images=count, bytes=total, version=tag, state="ready")


class Catalog:
    """Scan mounts in a background thread so the browser can poll and select completed rows."""
    def __init__(self, c: dict):
        self.c = c
        self.rows = {}
        self.lock = threading.Lock()
        self.pending = []
        self.thread = None

    def schedule(self, names: list[str], refresh: bool = False) -> list[dict]:
        with self.lock:
            for name in names:
                row = self.rows.get(name)
                if row and (not refresh or row["state"] == "scanning"):
                    continue
                self.rows[name] = dict(id=name, state="scanning", images=0, bytes=0)
                self.pending.append(name)
            if self.pending and self.thread is None:
                self.thread = threading.Thread(target=self._drain, daemon=True)
                self.thread.start()
            return [dict(self.rows[n], info="Kaggle" if Path(n).is_absolute() else "Hugging Face")
                    for n in names]

    def _drain(self):
        while True:
            with self.lock:
                if not self.pending:
                    self.thread = None
                    return
                name = self.pending.pop(0)

            def progress(count, size):
                with self.lock:
                    self.rows[name].update(images=count, bytes=size)
            try:
                row = scan(self.c, name, progress)
            except Exception as exc:
                row = dict(id=name, state="failed", error=str(exc), images=0, bytes=0)
            with self.lock:
                self.rows[name] = row

    def selected(self, ids: list[str]) -> list[dict]:
        with self.lock:
            rows = [self.rows.get(name, {}) for name in ids]
            if any(r.get("state") != "ready" for r in rows):
                raise ValueError("Wait for the scan to finish or fix the input path.")
            if any(r["images"] == 0 for r in rows):
                raise ValueError("Remove empty datasets from the selection.")
            return rows


def sampled_rows(c: dict, plan: dict, sizes_only=False):
    """Sample unique global positions, then load only selected rows in source order."""
    n, k = plan["total"], plan["count"]
    complement = k > n // 2
    picked = sorted(random.Random(plan["seed"]).sample(range(n), min(k, n-k)))
    start = 0
    offset = 0
    for row in plan["sources"]:
        file = location(c, row["version"])
        if not file.is_file():
            raise ValueError("Scan cache missing. Refresh and confirm the selection again.")
        length = row["images"]
        with closing(sqlite3.connect(file)) as db:
            if complement and not sizes_only:
                excluded = set()
                while start < len(picked) and picked[start] < offset + length:
                    excluded.add(picked[start])
                    start += 1
                for i, record in enumerate(db.execute("SELECT * FROM images ORDER BY rowid")):
                    if offset+i not in excluded:
                        yield row["id"], *record
            else:
                columns = "SUM(size)" if sizes_only else "*"
                while start < len(picked) and picked[start] < offset + length:
                    part = []
                    while start < len(picked) and picked[start] < offset+length and len(part) < 500:
                        part.append(picked[start]-offset+1)
                        start += 1
                    query = f"SELECT {columns} FROM images WHERE rowid IN (" + ",".join("?"*len(part)) + ") ORDER BY rowid"
                    for record in db.execute(query, part):
                        yield record[0] if sizes_only else (row["id"], *record)
        offset += length


def chosen(c: dict, plan: dict) -> Iterator[tuple[str, str, int, int]]:
    yield from sampled_rows(c, plan)


def make_plan(c: dict, rows: list[dict], mode: str, value: int) -> dict:
    rows = sorted(rows, key=lambda r: r["id"])
    paths = [Path(r["id"]).resolve() for r in rows if Path(r["id"]).is_absolute()]
    if any(a.is_relative_to(b) for i, a in enumerate(paths) for j, b in enumerate(paths) if i != j):
        raise ValueError("These input paths overlap. Select only one level of the folder tree.")
    n = sum(row["images"] for row in rows)
    if mode == "percent" and 1 <= value <= 100:
        count = n * value // 100
    elif mode == "count" and 1 <= value <= n:
        count = value
    elif mode == "all":
        count, value = n, 100
    else:
        raise ValueError("Use 1–100 percent or a positive count within the scanned total.")
    minimum = max(2, c["train"]["overfit"] + 1)
    if count < minimum:
        raise ValueError(f"Select at least {minimum} candidates for this profile.")
    plan = dict(sources=rows, mode=mode, value=value, count=count, total=n, seed=c["data"]["sample_seed"])
    plan["id"] = digest(plan)
    sampled = sum(sampled_rows(c, plan, sizes_only=True)) if count != n else 0
    plan["bytes"] = sum(row["bytes"] for row in rows) - sampled if count > n // 2 else sampled
    return plan


def selected_records(c: dict, folder: Path) -> Iterator[tuple[str, int]]:
    d = c["data"]
    current = ds = None
    for name, file, member, size in chosen(c, d["subset"]):
        if Path(name).is_absolute():
            yield file, member
        else:
            if current != name:
                ds = hf_images(name, d)
                current = name
            value = ds[member][d["hf_column"]] or {}
            yield hf_record(value, folder / digest(name), member), -1
