"""Tests for multi-path parallel dataset scanning, GPU lane routing, and concurrent ZIP safety."""
from __future__ import annotations

import hashlib
import os
import stat
import threading
import time
import zipfile
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from PIL import Image

from src.config import load_config, read_json
from src.data import catalog as cat_mod
from src.data.catalog import Catalog, _stat_fingerprint, inventory_versions
from src.data.coordinator import _ScanZipReader, coordinate
from src.data.shards import claim_work_unit, write_work_unit


def _make_imgs(folder: Path, prefix: str, count: int, salt: int = 0) -> Path:
    folder.mkdir(parents=True, exist_ok=True)
    for i in range(count):
        Image.new("RGB", (32, 32), ((i * 37 + salt * 13) % 255, (i * 53 + 20 + salt * 29) % 255, (i * 71 + 40 + salt * 41) % 255)).save(
            folder / f"{prefix}_{i:03d}.png"
        )
    return folder


def _serial_stat_fp(path: Path, max_file_stats: int = 2000) -> str:
    h = hashlib.sha256()
    stack = [str(path)]
    dir_count = file_count = stated_files = total_size = 0
    while stack:
        cur = stack.pop()
        dst = os.lstat(cur)
        dir_count += 1
        h.update(f"D\0{cur}\0{dst.st_ino}\0{dst.st_mtime_ns}\n".encode("utf8"))
        child_dirs, child_files = [], []
        with os.scandir(cur) as entries:
            for e in entries:
                if e.is_dir(follow_symlinks=False):
                    child_dirs.append(e.path)
                elif e.name.lower().endswith(cat_mod.IMAGE_OR_ZIP) and e.is_file(follow_symlinks=False):
                    child_files.append(e)
        child_files.sort(key=lambda e: e.name)
        child_dirs.sort(reverse=True)
        file_count += len(child_files)
        h.update(f"N\0{len(child_files)}\0{len(child_dirs)}\n".encode("utf8"))
        remaining = max_file_stats - stated_files
        sample_idxs = set()
        if remaining > 0 and child_files:
            stride = max(1, len(child_files) // remaining) if len(child_files) > remaining else 1
            sample_idxs = set(range(0, len(child_files), stride))
            sample_idxs.add(len(child_files) - 1)
        for idx_f, e in enumerate(child_files):
            if stated_files < max_file_stats and idx_f in sample_idxs:
                fst = e.stat(follow_symlinks=False)
                stated_files += 1
                total_size += fst.st_size
                h.update(f"E\0{e.name}\0{fst.st_size}\0{fst.st_mtime_ns}\n".encode("utf8"))
            else:
                h.update(f"E\0{e.name}\n".encode("utf8"))
        stack.extend(child_dirs)
    h.update(f"T\0{dir_count}\0{file_count}\0{total_size}\n".encode("utf8"))
    return h.hexdigest()[:24]


def test_catalog_scans_four_datasets_concurrently_with_gpu_lanes(tmp_path: Path, monkeypatch):
    inputs = tmp_path / "inputs"
    ds = [str(_make_imgs(inputs / f"ds{i}", f"d{i}", 3)) for i in range(4)]
    cfg = load_config(tiny=True, overrides={
        "storage": {"scratch_dir": str(tmp_path / "scratch")},
        "data": {"input_root": str(inputs)},
    })
    monkeypatch.setattr(cat_mod, "_gpu_count_cache", 2)

    barrier = threading.Barrier(4, timeout=3.0)
    peak_active = 0
    active = 0
    lock = threading.Lock()
    real_scan = cat_mod.scan_source

    def slow_scan(c, name, progress=None):
        nonlocal active, peak_active
        with lock:
            active += 1
            peak_active = max(peak_active, active)
        try:
            # Proves all 4 datasets enter scan_source simultaneously instead of capping at 2!
            barrier.wait()
            return real_scan(c, name, progress)
        finally:
            with lock:
                active -= 1

    monkeypatch.setattr(cat_mod, "scan_source", slow_scan)
    cat = Catalog(cfg)
    try:
        rows = cat.schedule(ds)
        assert [r["assigned_gpu"] for r in rows] == [0, 1, 0, 1]
        for _ in range(300):
            if all(cat.rows[d]["state"] == "ready" for d in ds):
                break
            time.sleep(0.02)
        assert all(cat.rows[d]["state"] == "ready" for d in ds), [cat.rows[d] for d in ds]
        assert peak_active == 4
        assert [cat.rows[d]["assigned_gpu"] for d in ds] == [0, 1, 0, 1]
    finally:
        cat.close()


def test_inventory_versions_parallel_and_stat_fp_exact_parity(tmp_path: Path, monkeypatch):
    inputs = tmp_path / "inputs"
    d0 = _make_imgs(inputs / "a" / "sub1", "a1", 4)
    _make_imgs(inputs / "a" / "sub2", "a2", 4)
    d1 = _make_imgs(inputs / "b", "b", 4)
    assert _stat_fingerprint(inputs / "a") == _serial_stat_fp(inputs / "a")

    cfg = load_config(tiny=True, overrides={
        "storage": {"scratch_dir": str(tmp_path / "scratch")},
        "data": {"input_root": str(inputs)},
    })
    barrier = threading.Barrier(2, timeout=3.0)
    real_scan = cat_mod.scan_source

    def sync_scan(c, name, progress=None):
        barrier.wait()
        return real_scan(c, name, progress)

    monkeypatch.setattr(cat_mod, "scan_source", sync_scan)
    vers = inventory_versions(cfg, [str(d0), str(d1)])
    assert set(vers.keys()) == {str(d0), str(d1)}


def test_coordinator_interleaves_multi_datasets_with_gpu_lane_routing_and_steal(tmp_path: Path):
    inputs = tmp_path / "inputs"
    d0 = _make_imgs(inputs / "alpha", "al", 150, salt=1)
    d1 = _make_imgs(inputs / "beta", "be", 150, salt=2)
    cfg = load_config(tiny=True, overrides={
        "storage": {"scratch_dir": str(tmp_path / "scratch")},
        "data": {"input_root": str(inputs), "work_unit_images": 100},
    })
    run_dir = tmp_path / "scratch" / "run_multi"
    summary = coordinate(cfg, [str(d0), str(d1)], run_dir, gpu_count=2)
    assert summary["accepted"] == 300
    pending = sorted((run_dir / "units" / "pending").glob("*.json"))
    lanes = {read_json(p).get("preferred_gpu") for p in pending}
    assert lanes == {0, 1}

    # Verify lane affinity: gpu1 claims a lane-1 unit first even though unit-000000 is lane-0.
    u_g1 = claim_work_unit(run_dir, "gpu1", preferred_gpu=1)
    assert u_g1 is not None and u_g1["preferred_gpu"] == 1
    assert all(it["source"] == str(d1) for it in u_g1["items"])

    # Verify work stealing: drain all lane-0 units, then gpu0 steals remaining lane-1 work.
    solo_dir = tmp_path / "scratch" / "run_steal"
    write_work_unit(solo_dir, "unit-000000", [{"id": "x", "sha256": "a" * 64}], preferred_gpu=1)
    stolen = claim_work_unit(solo_dir, "gpu0", preferred_gpu=0)
    assert stolen is not None and stolen["unit_id"] == "unit-000000"


def test_scan_zip_reader_concurrent_multi_archive(tmp_path: Path):
    zpaths = []
    for zi in range(2):
        zp = tmp_path / f"arch_{zi}.zip"
        with zipfile.ZipFile(zp, "w") as zf:
            for k in range(5):
                zf.writestr(f"img_{k}.bin", f"zip{zi}-item{k}".encode("utf8"))
        zpaths.append(str(zp))

    reader = _ScanZipReader(max_open=4)
    try:
        def _read_pair(args):
            zp, idx = args
            fp, sz = reader.open_member(zp, idx, 1024)
            assert fp is not None and sz > 0
            with fp:
                return fp.read()

        with ThreadPoolExecutor(6) as pool:
            jobs = [(zp, k) for zp in zpaths for k in range(5)] * 4
            got = list(pool.map(_read_pair, jobs))
        assert len(got) == 40
        assert all(g.startswith(b"zip") for g in got)
    finally:
        reader.close()
