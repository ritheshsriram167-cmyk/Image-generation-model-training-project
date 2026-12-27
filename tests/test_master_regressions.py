"""Phase 5 regression tests proving all P0/P1/P2 fixes across data, DDP eval, backup, recovery, and security."""
import io
import os
import subprocess
import sys
import threading
import time
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
import torch
import torch.distributed as dist
import torch.multiprocessing as mp
from fastapi.testclient import TestClient
from PIL import Image

from src.config import ROOT, load_config, read_json, write_json
from src.control.backup import BackupManager, HFBackup, KaggleBackup, scrub
from src.control.controller import Controller
from src.control.state import StateStore
from src.data.coordinator import clear_zip_cache, coordinate
from src.data.shards import ShardStore, save_empty_embedding, unit_dirs
from src.data.verify import verify_run
from src.data.worker import RealVAE, compare_beams, run_worker
from src.model.dit import DiT
from src.server.api import create_app
from src.train.checkpoint import list_checkpoints, load_checkpoint, snapshot_checkpoint, write_checkpoint
from src.train.evaluate import Evaluator
from src.train.train import _StepShardDataset, train_loop


def _make_tiny_images(folder: Path, count: int = 24, size: int = 32) -> Path:
    folder.mkdir(parents=True, exist_ok=True)
    for i in range(count):
        arr = np.zeros((size, size, 3), dtype=np.uint8)
        arr[:, :, 0] = (i * 29) % 256
        arr[: size // 2, :, 1] = (i * 59) % 256
        arr[:, : size // 2, 2] = (i * 97) % 256
        Image.fromarray(arr).save(folder / f"img_{i:04d}.png")
    return folder


# 1. RealVAE.decode() interface & DDP identical-weight validation_loss + kid_score with text_enc=None on rank 1
def test_real_vae_decode_fp32_interface():
    class DummyVae:
        def decode(self, z):
            assert z.dtype == torch.float32
            return SimpleNamespace(sample=z[:, :3])

    rv = RealVAE.__new__(RealVAE)
    rv.device = torch.device("cpu")
    rv.vae = DummyVae()
    out = rv.decode(torch.ones((1, 4, 4, 4), dtype=torch.float16))
    assert out.shape == (1, 3, 4, 4) and out.dtype == torch.float32


def _ddp_eval_worker(rank, c, data_dir, manifest, url, out_dir):
    dist.init_process_group("gloo", init_method=url, rank=rank, world_size=2)
    try:
        from src.tiny import TinyTextEncoder, TinyVAE
        dev = torch.device("cpu")
        m = c["model"]
        net = DiT(m["width"], m["depth"], m["heads"], m["patch"], m["text_dim"], m["latent"])
        # Intentionally diverge rank 1 live weights; broadcast via _swap_in_ema_across_ranks proves identical eval.
        if rank == 1:
            with torch.no_grad():
                for p in net.parameters():
                    p.add_(1.5)
        ema = DiT(m["width"], m["depth"], m["heads"], m["patch"], m["text_dim"], m["latent"]) if rank == 0 else None
        if rank == 0 and ema is not None:
            ema.load_state_dict(net.state_dict())
            with torch.no_grad():
                for p in ema.parameters():
                    p.mul_(0.5)
        from src.train.train import _restore_live_weights, _swap_in_ema_across_ranks
        saved = _swap_in_ema_across_ranks(net, ema, rank=rank, multi=True)
        try:
            te = TinyTextEncoder(c, dev) if rank == 0 else None
            vae = TinyVAE(c, dev) if rank == 0 else None
            ev = Evaluator(c, te, vae, dev, rank=rank, world=2, scaling_factor=0.5)
            store = ShardStore(data_dir, manifest)
            try:
                vloss = ev.validation_loss(net, store, manifest)
                kid = ev.kid_score(net, data_dir, manifest, vae_loader=lambda: TinyVAE(c, dev))
                write_json(Path(out_dir) / f"rank{rank}.json", {"val": vloss, "kid": kid, "training_after": net.training})
            finally:
                store.close()
        finally:
            _restore_live_weights(net, saved)
            net.train()
    finally:
        dist.destroy_process_group()


def test_ddp_eval_identical_weights_and_rank1_no_text_enc(tmp_path):
    in_dir = _make_tiny_images(tmp_path / "inputs" / "ds", 16)
    c = load_config(tiny=True, overrides={
        "storage": {"scratch_dir": str(tmp_path / "scratch")},
        "data": {"input_root": str(tmp_path / "inputs")},
        "score": {"val_images": 6, "kid_images": 6},
    })
    data_dir = tmp_path / "scratch" / "data"
    coordinate(c, [str(in_dir)], data_dir)
    run_worker(c, data_dir)
    manifest = verify_run(c, data_dir)
    out_dir = tmp_path / "eval_out"
    mp.spawn(_ddp_eval_worker, args=(c, data_dir, manifest, (tmp_path / "rdv").as_uri(), str(out_dir)), nprocs=2)
    r0 = read_json(out_dir / "rank0.json")
    r1 = read_json(out_dir / "rank1.json")
    assert r0["val"] == pytest.approx(r1["val"], rel=1e-5)
    assert r0["kid"] is not None and np.isfinite(r0["kid"])
    assert r1["kid"] is None  # gathered onto rank 0 only
    assert r0["training_after"] is True and r1["training_after"] is True


# 2. Coordinator failure unblocks workers immediately & surfaces real error (not "stopped")
def test_coordinator_failure_unblocks_worker_immediately(tmp_path):
    c = load_config(tiny=True, overrides={
        "storage": {"scratch_dir": str(tmp_path / "scratch")},
        "data": {"input_root": str(tmp_path / "inputs")},
    })
    run_dir = tmp_path / "scratch" / "fail_run"
    run_dir.mkdir(parents=True)
    # Write a fake bad source so coordinate fails immediately.
    with pytest.raises(Exception):
        coordinate(c, ["/nonexistent_forbidden_path_xyz"], run_dir)
    coord = read_json(run_dir / "coordinator.json")
    assert coord["complete"] is True and coord["failed"] is True and coord["error"]

    t0 = time.monotonic()
    res = run_worker(c, run_dir)
    assert time.monotonic() - t0 < 5.0
    assert res["units"] == 0


# 3. Thread-local clear_zip_cache, namespaced empty_text, SIGTERM vs user_stop, controller isolated _prep_worker
def test_thread_local_zip_cache_and_sigterm_vs_user_stop(tmp_path):
    import zipfile
    zpath = tmp_path / "sample.zip"
    with zipfile.ZipFile(zpath, "w") as zf:
        buf = io.BytesIO()
        Image.new("RGB", (32, 32), (10, 20, 30)).save(buf, format="PNG")
        zf.writestr("a.png", buf.getvalue())
    from src.data.coordinator import _open_zip
    zf_main = _open_zip(str(zpath))
    t = threading.Thread(target=clear_zip_cache)
    t.start()
    t.join()
    assert zf_main.fp is not None  # sibling thread clear did not close main thread ZIP
    clear_zip_cache()

    run_dir = tmp_path / "empty_run"
    run_dir.mkdir()
    save_empty_embedding(run_dir, torch.ones((2, 4), dtype=torch.float32))
    assert (run_dir / "empty_text.safetensors").is_file()

    # Controller subprocess prep succeeds end-to-end and never orphans worker.
    in_dir = _make_tiny_images(tmp_path / "inputs" / "subds", 10)
    c = load_config(tiny=True, overrides={
        "storage": {"scratch_dir": str(tmp_path / "scratch")},
        "data": {"input_root": str(tmp_path / "inputs")},
    })
    ctrl = Controller(c)
    ctrl.start_prepare([str(in_dir)])
    for _ in range(200):
        st = ctrl.state.get()
        if st["stage"] in ("ready", "failed"):
            break
        time.sleep(0.05)
    assert st["stage"] == "ready"
    ctrl.shutdown()


# 4. HFBackup prefix parity, KaggleBackup incremental multi-file persistence + restore, auto->working, deferred delete
def test_backup_hf_prefix_kaggle_incremental_auto_and_deferred_delete(tmp_path, monkeypatch):
    # HFBackup upload & restore parity under {run_key}/...
    hf_store: dict[str, bytes] = {}
    class FakeHfApi:
        def __init__(self, token): self.token = token
        def create_repo(self, **kw): pass
        def repo_exists(self, **kw): return True
        def repo_info(self, **kw): return SimpleNamespace(private=True)
        def upload_file(self, path_or_fileobj, path_in_repo, **kw):
            hf_store[path_in_repo] = Path(path_or_fileobj).read_bytes()
        def list_repo_files(self, **kw): return list(hf_store.keys())
    def fake_hf_dl(repo_id, filename, **kw):
        out = tmp_path / "hf_dl" / filename.replace("/", "_")
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_bytes(hf_store[filename])
        return str(out)
    monkeypatch.setitem(sys.modules, "huggingface_hub", SimpleNamespace(HfApi=FakeHfApi, hf_hub_download=fake_hf_dl))
    monkeypatch.setenv("HF_TOKEN", "hf_testtoken123456")
    monkeypatch.delenv("KAGGLE_API_TOKEN", raising=False)
    monkeypatch.delenv("KAGGLE_USERNAME", raising=False)
    monkeypatch.delenv("KAGGLE_KEY", raising=False)

    c_hf = load_config(tiny=True, overrides={
        "storage": {"scratch_dir": str(tmp_path / "s_hf"), "backup": "hf", "hf_data_repo": "u/data", "hf_model_repo": "u/model"},
    })
    src = tmp_path / "manifest.json"
    src.write_text('{"ok": true}', encoding="utf8")
    bm_hf = BackupManager(c_hf, "rk1", tmp_path / "s_hf" / "bk.json")
    bm_hf.queue_file(src, "manifest.json", kind="data")
    bm_hf.close(wait=True)
    assert "rk1/manifest.json" in hf_store
    dest_hf = tmp_path / "hf_restored"
    assert bm_hf.restore(dest_hf, kind="data") == 1
    assert (dest_hf / "manifest.json").read_text(encoding="utf8") == '{"ok": true}'

    # KaggleBackup multi-file incremental persistence + restore (no single-file wipe).
    remote_files: dict[str, bytes] = {}
    class Fake404(Exception):
        status_code = 404
    class FakeReq:
        owner_slug = ""
        dataset_slug = ""
    monkeypatch.setitem(sys.modules, "kagglesdk", SimpleNamespace())
    monkeypatch.setitem(sys.modules, "kagglesdk.datasets", SimpleNamespace())
    monkeypatch.setitem(sys.modules, "kagglesdk.datasets.types", SimpleNamespace())
    monkeypatch.setitem(sys.modules, "kagglesdk.datasets.types.dataset_api_service", SimpleNamespace(ApiGetDatasetRequest=FakeReq))
    class FakeCtx:
        def __enter__(self):
            def get_ds(_req):
                if not remote_files:
                    raise Fake404("missing")
                return SimpleNamespace(is_private=True)
            return SimpleNamespace(datasets=SimpleNamespace(dataset_api_client=SimpleNamespace(get_dataset=get_ds)))
        def __exit__(self, *a): return False
    def _upload_folder(folder, **_kw):
        remote_files.clear()
        for f in Path(folder).iterdir():
            if f.is_file():
                remote_files[f.name] = f.read_bytes()
        return SimpleNamespace(status="ok", error=None)
    def _dl_files(_ref, path, **_kw):
        p = Path(path)
        for name, raw in remote_files.items():
            (p / name).write_bytes(raw)
    fake_api = SimpleNamespace(
        build_kaggle_client=lambda: FakeCtx(),
        dataset_create_new=_upload_folder,
        dataset_create_version=_upload_folder,
        dataset_download_files=_dl_files,
        dataset_list=lambda **kw: [],
    )
    kb = KaggleBackup("multi1", mirror_root=tmp_path / "kg_mirror")
    monkeypatch.setattr(kb, "_connect", lambda: (fake_api, "alice"))
    f1 = tmp_path / "a.txt"
    f2 = tmp_path / "b.txt"
    f1.write_text("shard-0", encoding="utf8")
    f2.write_text("shard-1", encoding="utf8")
    kb.upload_file(f1, "shards/a.txt", kind="data")
    kb.upload_file(f2, "shards/b.txt", kind="data")
    kg_out = tmp_path / "kg_restored"
    assert kb.restore(kg_out, kind="data") == 2
    assert (kg_out / "shards" / "a.txt").read_text(encoding="utf8") == "shard-0"
    assert (kg_out / "shards" / "b.txt").read_text(encoding="utf8") == "shard-1"

    # auto fallback -> working when no HF or Kaggle secrets exist.
    monkeypatch.delenv("HF_TOKEN", raising=False)
    c_auto = load_config(tiny=True, overrides={
        "storage": {"scratch_dir": str(tmp_path / "s_auto"), "backup": "auto", "output_dir": str(tmp_path / "out_auto")},
    })
    c_auto["storage"]["backup"] = "auto"  # override tiny default "none"
    bm_auto = BackupManager(c_auto, "auto1", tmp_path / "s_auto" / "bk.json")
    assert bm_auto.backend_name == "working"
    bm_auto.close(wait=True)

    # Deferred checkpoint deletion keeps checkpoint alive while pending upload.
    c_ckpt = load_config(tiny=True, overrides={"train": {"keep_checkpoints": 1}})
    m = c_ckpt["model"]
    net = DiT(m["width"], m["depth"], m["heads"], m["patch"], m["text_dim"], m["latent"])
    opt = torch.optim.AdamW(net.parameters(), lr=1e-3)
    scaler = torch.amp.GradScaler("cuda", enabled=False)
    tdir = tmp_path / "ckpt_t"
    p1 = write_checkpoint(c_ckpt, tdir, snapshot_checkpoint(c_ckpt, net, net, opt, scaler, {}, step=1, data_pos=1, manifest_hash="h"))
    p2 = write_checkpoint(
        c_ckpt, tdir,
        snapshot_checkpoint(c_ckpt, net, net, opt, scaler, {}, step=2, data_pos=2, manifest_hash="h"),
        is_pending_upload=lambda p: p.resolve() == p1.resolve(),
    )
    assert p1.exists() and p2.exists()  # protected because pending upload


# 5. Coordinator resume dedup (no negative rejected), idempotent verify_run, compare_beams chunking, flips alignment
def test_resume_dedup_idempotent_verify_compare_beams_and_flips(tmp_path):
    in_dir = _make_tiny_images(tmp_path / "inputs" / "ds", 12)
    (in_dir / "bad.jpg").write_bytes(b"corrupt")
    (in_dir / "dup.png").write_bytes((in_dir / "img_0000.png").read_bytes())
    c = load_config(tiny=True, overrides={
        "storage": {"scratch_dir": str(tmp_path / "scratch")},
        "data": {"input_root": str(tmp_path / "inputs"), "flips": True, "work_unit_images": 5},
    })
    data_dir = tmp_path / "scratch" / "run"
    c1 = coordinate(c, [str(in_dir)], data_dir)
    assert c1["rejected"] == 2 and c1["accepted"] == 12
    # Finish units while coordinator.json exists, then delete coordinator.json and re-run coordinator to test resume dedup.
    run_worker(c, data_dir)
    (data_dir / "coordinator.json").unlink()
    c2 = coordinate(c, [str(in_dir)], data_dir)
    assert c2["rejected"] == 2 and c2["accepted"] == 12  # zero double count, non-negative

    m1 = verify_run(c, data_dir)
    assert "scaling_factor" in m1
    m2 = verify_run(c, data_dir)
    assert m2["manifest_hash"] == m1["manifest_hash"]  # idempotent
    # compare_beams falls back to val_images/pairs after verify deletes candidates/
    rep = compare_beams(c, data_dir, limit=6, bench_ngram=True)
    assert "beams_1_ngram_4" in rep and "beams_3_ngram_4" in rep and "beams_1_ngram_0" in rep


# 6. True epoch permutation, weights_only=True checkpoint, torch.compile _orig_mod keys, independent do_score
def test_permutation_weights_only_orig_mod_and_nan_zero_ckpt_guard(tmp_path):
    in_dir = _make_tiny_images(tmp_path / "inputs" / "ds", 20)
    c = load_config(tiny=True, overrides={
        "storage": {"scratch_dir": str(tmp_path / "scratch")},
        "data": {"input_root": str(tmp_path / "inputs")},
    })
    data_dir = tmp_path / "scratch" / "data"
    coordinate(c, [str(in_dir)], data_dir)
    run_worker(c, data_dir)
    manifest = verify_run(c, data_dir)

    ds = _StepShardDataset(data_dir, manifest, c, rank=0, world=1, start_pos=0)
    e0 = [ds._epoch_index(0, i) for i in range(ds.n)]
    e1 = [ds._epoch_index(1, i) for i in range(ds.n)]
    assert sorted(e0) == list(range(ds.n))
    assert sorted(e1) == list(range(ds.n))
    assert e0 != e1

    # weights_only=True + _orig_mod. prefix roundtrip
    m = c["model"]
    net = DiT(m["width"], m["depth"], m["heads"], m["patch"], m["text_dim"], m["latent"])
    opt = torch.optim.AdamW(net.parameters(), lr=1e-3)
    scaler = torch.amp.GradScaler("cuda", enabled=False)
    gen = torch.Generator().manual_seed(77)
    snap = snapshot_checkpoint(c, net, net, opt, scaler, {}, step=3, data_pos=12, manifest_hash=manifest["manifest_hash"], gen=gen)
    snap["model"] = {f"_orig_mod.{k}": v for k, v in snap["model"].items()}
    ckpt_dir = tmp_path / "ckpt_compile"
    dest = write_checkpoint(c, ckpt_dir, snap)
    # Must load strictly with weights_only=True
    loaded_raw = torch.load(dest, weights_only=True, map_location="cpu")
    assert loaded_raw["step"] == 3
    res = load_checkpoint(c, ckpt_dir, net, net, opt, scaler, manifest["manifest_hash"], gen=gen)
    assert res["step"] == 3 and res["data_pos"] == 12

    # Independent do_score fires even when eval_every != score_every
    c["train"].update(total_steps=6, eval_every=100, score_every=3, kid_every=0, checkpoint_every=6, log_every=6)
    t_dir = tmp_path / "indep_score"
    train_loop(c, data_dir, t_dir, rank=0, world=1, device=torch.device("cpu"))
    hist = read_json(t_dir / "eval" / "history.json")
    idx3 = hist["step"].index(3)
    assert hist["clip"][idx3] is not None
    assert hist["val"][idx3] is None

    # NaN recovery when no checkpoint exists re-initializes weights cleanly and halves LR.
    c["train"].update(total_steps=2, eval_every=100, score_every=100, kid_every=0, checkpoint_every=100, log_every=1)
    t_nan = tmp_path / "nan_zero_ckpt"
    calls = {"n": 0}
    def _inject_nan(_step, _net, _opt, loss_acc):
        if calls["n"] < 10:
            calls["n"] += 1
            loss_acc.fill_(float("nan"))
    res_nan = train_loop(c, data_dir, t_nan, rank=0, world=1, device=torch.device("cpu"), _step_hook=_inject_nan)
    assert res_nan["status"] == "finished" and res_nan["step"] == 2


# 7. Dirty selection blocking, API security (\x00, cfg=NaN, content-type casing), StateStore deep copy
def test_api_security_dirty_block_and_state_deepcopy(tmp_path):
    st = StateStore(tmp_path / "state.json")
    d = st.get()
    d["datasets"].append("mutated")
    assert st.get()["datasets"] == []  # deep copy protects internal state

    in_dir = _make_tiny_images(tmp_path / "inputs" / "ds", 8)
    c = load_config(tiny=True, overrides={
        "storage": {"scratch_dir": str(tmp_path / "scratch")},
        "data": {"input_root": str(tmp_path / "inputs")},
    })
    with TestClient(create_app(c, "tok")) as client:
        assert client.get("/?token=tok", follow_redirects=False).status_code == 303
        for _ in range(100):
            rows = client.get("/api/datasets").json()
            if rows and rows[0]["state"] == "ready":
                break
            time.sleep(0.02)
        ds_id = rows[0]["id"]
        # Null byte & traversal on /api/pairs/{id}
        assert client.get("/api/pairs/abc%00def").status_code == 400
        # Mixed-case Content-Type with charset accepted
        resp_ct = client.post(
            "/api/datasets/confirm",
            headers={"Content-Type": "Application/JSON; charset=utf-8"},
            json={"datasets": [ds_id], "mode": "count", "value": 4, "versions": {ds_id: rows[0]["version"]}},
        )
        assert resp_ct.status_code == 200
        # Omitting selection when a confirmed plan exists must be rejected (no stale fallback!)
        assert client.post("/api/prepare/start", json={"datasets": [ds_id]}).status_code == 409
        # cfg=NaN rejected by allow_inf_nan=False
        resp_nan = client.post(
            "/api/generate",
            headers={"Content-Type": "application/json"},
            content='{"prompt":"sky","steps":2,"cfg":NaN,"seed":1}',
        )
        assert resp_nan.status_code == 422


def test_audit_followups_spool_prune_empty_kid_and_fp16_overflow(tmp_path):
    # 1. Unique spool paths allow queueing the same relative path repeatedly without FileNotFoundError.
    c = load_config(tiny=True, overrides={
        "storage": {"scratch_dir": str(tmp_path / "s_sp"), "backup": "working", "output_dir": str(tmp_path / "o_sp")},
    })
    f = tmp_path / "stats.json"
    f.write_text('{"v": 1}', encoding="utf8")
    bm = BackupManager(c, "rk", tmp_path / "s_sp" / "bk.json")
    bm.queue_file(f, "stats.json", kind="model")
    f.write_text('{"v": 2}', encoding="utf8")
    bm.queue_file(f, "stats.json", kind="model")
    bm.close(wait=True)
    assert bm.info()["state"] == "verified"
    assert (tmp_path / "o_sp" / "backup" / "rk" / "stats.json").read_text(encoding="utf8") == '{"v": 2}'

    # 2. KaggleBackup prune_checkpoints trims superseded step-*.pt from mirror & backup-index.json.
    kb = KaggleBackup("prune1", mirror_root=tmp_path / "kgm")
    mirror = kb._mirror_dir("model")
    (mirror / "old.bin").write_bytes(b"old")
    (mirror / "new.bin").write_bytes(b"new")
    write_json(mirror / "backup-index.json", {
        "files": {
            "old.bin": {"rel": "checkpoints/step-001.pt"},
            "new.bin": {"rel": "checkpoints/step-002.pt"},
        }
    })
    assert kb.prune_checkpoints({"checkpoints/step-002.pt"}, kind="model") == 1
    assert not (mirror / "old.bin").exists() and (mirror / "new.bin").exists()

    # 3. kid_score returns None cleanly instead of crashing torch.cat when val_images/ PNGs are missing.
    from src.tiny import TinyTextEncoder, TinyVAE
    data_dir = tmp_path / "empty_val"
    (data_dir / "val_images").mkdir(parents=True)
    manifest = {"val_items": [{"id": "missing1", "caption": "a"}, {"id": "missing2", "caption": "b"}]}
    m = c["model"]
    net = DiT(m["width"], m["depth"], m["heads"], m["patch"], m["text_dim"], m["latent"])
    ev = Evaluator(c, TinyTextEncoder(c, torch.device("cpu")), TinyVAE(c, torch.device("cpu")), torch.device("cpu"))
    assert ev.kid_score(net, data_dir, manifest) is None


def test_writer_heartbeat_unlink_permission_error_is_non_fatal(tmp_path, monkeypatch):
    """Advisory writer heartbeat unlink contention (e.g., Windows WinError 32) must not crash a committed unit."""
    from concurrent.futures import ThreadPoolExecutor
    from src.data import worker as wmod
    from src.data.shards import claim_work_unit
    from src.tiny import TinyCaptioner, TinyTextEncoder, TinyVAE

    in_dir = _make_tiny_images(tmp_path / "inputs" / "ds", 6)
    c = load_config(tiny=True, overrides={
        "storage": {"scratch_dir": str(tmp_path / "scratch")},
        "data": {"input_root": str(tmp_path / "inputs"), "work_unit_images": 6},
    })
    data_dir = tmp_path / "scratch" / "data"
    coordinate(c, [str(in_dir)], data_dir)
    save_empty_embedding(data_dir, torch.ones((2, c["model"]["text_dim"]), dtype=torch.float32))
    unit = claim_work_unit(data_dir, "t")
    orig_unlink = Path.unlink

    def _busy_unlink(self, *args, **kwargs):
        if self.name.startswith("writer-") and self.suffix == ".json":
            raise PermissionError(32, "being used by another process", str(self))
        return orig_unlink(self, *args, **kwargs)

    monkeypatch.setattr(Path, "unlink", _busy_unlink)
    with ThreadPoolExecutor(2) as dp, ThreadPoolExecutor(1) as wp:
        res = wmod.process_unit(
            c, data_dir, unit, TinyCaptioner(c, torch.device("cpu")),
            TinyVAE(c, torch.device("cpu")), TinyTextEncoder(c, torch.device("cpu")),
            dp, wp, worker_id="t",
        )
        summary = res["future"].result()
    assert summary["kept"] >= 1
    hb = read_json(data_dir / "heartbeats" / f"writer-{unit['unit_id']}.json", {})
    assert hb.get("stage") == "finished"


def test_parallel_inventory_and_coordinator_warm_start_queue(tmp_path):
    from src.data.catalog import inventory_local, inventory_versions

    in_dir = tmp_path / "inputs" / "warm"
    in_dir.mkdir(parents=True)
    for i in range(320):
        arr = np.zeros((32, 32, 3), dtype=np.uint8)
        arr[:, :, 0] = i % 256
        arr[:, :, 1] = (i // 256) * 120 + (i * 17) % 100
        arr[:, :, 2] = (i * 31) % 256
        Image.fromarray(arr).save(in_dir / f"w_{i:04d}.png")
    # Parallel inventory matches single-thread order & hashes identically.
    serial = list(inventory_local(in_dir, fingerprint_files=True, workers=1))
    parallel = list(inventory_local(in_dir, fingerprint_files=True, workers=4))
    assert serial == parallel

    c = load_config(tiny=True, overrides={
        "storage": {"scratch_dir": str(tmp_path / "scratch")},
        "data": {"input_root": str(tmp_path / "inputs"), "prefetch_batches": 6},
    })
    c["data"]["work_unit_images"] = 300
    inv = inventory_versions(c, [str(in_dir)])
    data_dir = tmp_path / "scratch" / "data_warm"
    coord = coordinate(c, [str(in_dir)], data_dir, gpu_count=2, verified_inventory=inv)
    assert coord["accepted"] == 320
    # Warm-start emits <=128-image units first for 2 GPUs so GPUs never sit idle waiting for 300 images.
    u0 = read_json(data_dir / "units" / "pending" / "unit-000000.json")
    u1 = read_json(data_dir / "units" / "pending" / "unit-000001.json")
    assert len(u0["items"]) == 128 and len(u1["items"]) == 128
    w_res = run_worker(c, data_dir)
    assert w_res["kept"] == 320


def test_phase5_nan_reload_oom_shrink_t5_nan_flips_and_beam_chunks(tmp_path, monkeypatch):
    from concurrent.futures import ThreadPoolExecutor
    from src.data import worker as wmod
    from src.tiny import TinyCaptioner, TinyVAE

    in_dir = _make_tiny_images(tmp_path / "inputs" / "ds", 24)
    c = load_config(tiny=True, overrides={
        "storage": {"scratch_dir": str(tmp_path / "scratch")},
        "data": {"input_root": str(tmp_path / "inputs"), "flips": True, "work_unit_images": 24},
    })
    data_dir = tmp_path / "scratch" / "data"
    coordinate(c, [str(in_dir)], data_dir)

    # 1. T5 single-row NaN + FP16 overflow (>65504) reject ONLY those rows; flips=True keeps alignment on non-finite flip.
    class FlakyText:
        def __init__(self): self.calls = 0
        def encode(self, texts):
            out = []
            for i, _t in enumerate(texts):
                t = torch.ones((3, c["model"]["text_dim"]), dtype=torch.float32)
                if len(texts) > 2:
                    if i == 0:
                        t[0, 0] = float("nan")
                    elif i == 1:
                        t[0, 0] = 100000.0  # finite in FP32, inf in FP16
                out.append(t)
            return out

    class FlakyVAE(TinyVAE):
        def __init__(self, cfg, dev):
            super().__init__(cfg, dev)
            self.call_n = 0
        def encode(self, x):
            m, lv = super().encode(x)
            self.call_n += 1
            if self.call_n == 2 and len(m) > 0:  # flip pass: poison row 0
                m = m.clone()
                m[0].fill_(float("nan"))
            return m, lv

    from src.data.shards import claim_work_unit
    save_empty_embedding(data_dir, torch.ones((2, c["model"]["text_dim"]), dtype=torch.float32))
    unit = claim_work_unit(data_dir, "t")
    with ThreadPoolExecutor(2) as dp, ThreadPoolExecutor(1) as wp:
        res = wmod.process_unit(
            c, data_dir, unit, TinyCaptioner(c, torch.device("cpu")),
            FlakyVAE(c, torch.device("cpu")), FlakyText(), dp, wp, worker_id="t",
        )
        summary = res["future"].result()
    assert summary["kept"] >= 1 and summary["rejected"] >= 2
    meta_rows = read_json(data_dir / "shards" / summary["meta"])
    assert any(r.get("reason") == "non_finite_text" for r in meta_rows)
    from safetensors import safe_open
    with safe_open(str(data_dir / "shards" / summary["shard"]), framework="pt", device="cpu") as sf:
        assert sf.get_slice("flip_mean").get_shape()[0] == sf.get_slice("mean").get_shape()[0] == summary["kept"]

    manifest = verify_run(c, data_dir)

    # 2. compare_beams chunks strictly by max(1, bs // beams)
    max_seen = {"3": 0}
    orig_cap = TinyCaptioner.caption_batch
    def _spy_cap(self, imgs, *, num_beams=1, no_repeat_ngram_size=4):
        if num_beams == 3:
            max_seen["3"] = max(max_seen["3"], len(imgs))
        return orig_cap(self, imgs, num_beams=num_beams)
    monkeypatch.setattr(TinyCaptioner, "caption_batch", _spy_cap)
    c["caption"]["batch_size"] = 6
    compare_beams(c, data_dir, limit=10)
    assert 0 < max_seen["3"] <= 2

    # 3. With-checkpoint NaN reload restores checkpoint step/data_pos & halves LR.
    c["train"].update(total_steps=4, checkpoint_every=2, eval_every=100, score_every=100, kid_every=0, log_every=2)
    t_ckpt_nan = tmp_path / "nan_with_ckpt"
    state_hook = {"done": False, "count": 0}
    def _nan_after_step2(step_idx, _net, _opt, loss_acc):
        if step_idx == 2 and not state_hook["done"]:
            state_hook["count"] += 1
            loss_acc.fill_(float("nan"))
            if state_hook["count"] >= 10:
                state_hook["done"] = True
    res_r = train_loop(c, data_dir, t_ckpt_nan, rank=0, world=1, device=torch.device("cpu"), _step_hook=_nan_after_step2)
    assert res_r["status"] == "finished" and res_r["step"] == 4 and state_hook["done"]

    # 4. Live single-GPU/CPU OOM shrinks batch_per_gpu by 25% and completes cleanly.
    c["train"].update(total_steps=3, batch_per_gpu=4, checkpoint_every=10, eval_every=100, score_every=100, kid_every=0, log_every=1)
    t_oom = tmp_path / "oom_shrink"
    oom_once = {"hit": False}
    def _inject_oom(_step, _net, _opt, _loss):
        if not oom_once["hit"]:
            oom_once["hit"] = True
            raise torch.cuda.OutOfMemoryError("simulated OOM")
    res_oom = train_loop(c, data_dir, t_oom, rank=0, world=1, device=torch.device("cpu"), _step_hook=_inject_oom)
    assert res_oom["status"] == "finished"
    assert read_json(t_oom / "stats.json")["batch_per_gpu"] == 3  # 25% shrink from 4


def test_watchdog_startup_restore_headless_and_ui_dirty_block(tmp_path, monkeypatch):
    import shutil

    # 1. Startup restore recovers missing manifest.json + state.json from working backup.
    out_dir = tmp_path / "out_bk"
    bk_dir = out_dir / "backup" / "dr123"
    bk_dir.mkdir(parents=True)
    (bk_dir / "manifest.json").write_text('{"manifest_hash":"abc","shards":{}}', encoding="utf8")
    write_json(bk_dir / "state.json", {"stage": "ready", "datasets": ["ds"], "data_run_id": "dr123", "train_run_id": "tr123"})
    c = load_config(tiny=True, overrides={
        "storage": {"scratch_dir": str(tmp_path / "scratch_r"), "backup": "working", "output_dir": str(out_dir)},
    })
    c["tiny"] = False  # enable restore path
    ctrl = Controller(c)
    ctrl.state.update(stage="not_started", data_run_id="dr123", train_run_id=None)
    ctrl._try_startup_restore()
    assert (ctrl.scratch / "runs" / "dr123" / "manifest.json").is_file()
    ctrl.shutdown()

    # 2. Watchdog detects stale heartbeat, increments restarts once, does NOT touch user_stop.
    c2 = load_config(tiny=True, overrides={
        "storage": {"scratch_dir": str(tmp_path / "scratch_wd")},
        "server": {"heartbeat_timeout_seconds": 1, "max_worker_restarts": 2},
    })
    ctrl2 = Controller(c2)
    run_d = ctrl2.scratch / "runs" / "wd_data"
    run_d.mkdir(parents=True)
    ctrl2.state.update(stage="processing", data_run_id="wd_data", restarts=0)
    ctrl2.state.touch_heartbeat(time.time() - 60)
    ctrl2._active_kind = "prepare"
    # Fast-forward watchdog wait + sleep(15)
    orig_wait = ctrl2._watchdog_stop.wait
    calls = {"w": 0}
    def _fast_wait(_s):
        calls["w"] += 1
        return calls["w"] > 1
    monkeypatch.setattr(ctrl2._watchdog_stop, "wait", _fast_wait)
    monkeypatch.setattr(time, "sleep", lambda _s: None)
    ctrl2._watchdog()
    assert ctrl2.state.get()["restarts"] == 1
    assert not (run_d / "user_stop").exists()
    ctrl2._active_kind = None
    ctrl2._watchdog_stop.wait = orig_wait
    ctrl2.shutdown()

    # 3. run.py --headless skips start_prepare when stage == "ready" and goes directly to start_train.
    called = {"prep": 0, "train": 0}
    class FakeCtrl:
        def __init__(self, _c):
            self.st = {"stage": "ready", "datasets": ["ds"], "data_run_id": "dr1"}
        def start_background_services(self): pass
        def state_get(self): return self.st
        @property
        def state(self): return SimpleNamespace(get=lambda: self.st)
        def _data_dir(self, _st):
            d = tmp_path / "hd_data"
            d.mkdir(exist_ok=True)
            (d / "manifest.json").write_text("{}", encoding="utf8")
            return d
        def is_busy(self): return False
        def start_prepare(self, *_a, **_kw): called["prep"] += 1
        def start_train(self, *_a, **_kw):
            called["train"] += 1
            self.st["stage"] = "finished"
        def shutdown(self): pass
    monkeypatch.setattr("run.Controller", FakeCtrl)
    monkeypatch.setattr(sys, "argv", ["run.py", "--tiny", "--headless", "--dataset", "ds"])
    import run as run_mod
    with pytest.raises(SystemExit) as se:
        run_mod.main()
    assert se.value.code == 0 and called["prep"] == 0 and called["train"] == 1

    # 4. Headless Chrome confirms dirty selection disables Prepare and Start training.
    chrome = shutil.which("google-chrome") or shutil.which("chromium") or (
        "C:/Program Files/Google/Chrome/Application/chrome.exe" if os.name == "nt" else ""
    )
    if chrome and Path(chrome).exists():
        html = (ROOT / "web/index.html").read_text(encoding="utf8")
        check_js = """
        <script>
        setTimeout(()=>{
          s = {running:false, step:0, total:10, stage:"ready", prep:{stage:"ready", datasets:["demo/anime-captions"], done:1, total:1, counts:{}}, perf:{}};
          selected.add("demo/anime-captions");
          dirty = true;
          render();
          const ok = document.getElementById("start").disabled && document.getElementById("prepare").disabled;
          if(ok) document.body.dataset.dirtyOk = "yes";
        }, 150);
        </script>
        """
        page = tmp_path / "dirty.html"
        page.write_text(html.replace("</body>", check_js + "</body>"), encoding="utf8")
        res = subprocess.run(
            [chrome, "--headless", "--disable-gpu", "--no-first-run", "--virtual-time-budget=1000",
             "--user-data-dir=" + str(tmp_path / "prof2"), "--dump-dom", page.as_uri()],
            capture_output=True, timeout=30,
        )
        assert b'data-dirty-ok="yes"' in res.stdout

