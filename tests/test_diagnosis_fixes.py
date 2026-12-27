"""Regression tests for full-project diagnosis fixes."""
import io
import sqlite3
import sys
import threading
import zipfile
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch
from fastapi.testclient import TestClient
from PIL import Image, PngImagePlugin

import src.data.prepare as prep
from src.core import read, temp, workspace, write
from src.data.encoding import Captioner, adaptive_batches, is_oom, load_image
from src.data.sources import clean, opened
from src.server.app import create_app
from src.train import backup, kaggle_sync
from src.train.evaluate import Evaluation
from src.train.storage import save


def test_large_icc_jpeg_cleaned_without_raising_max_text_chunk(tmp_path):
    """Exact reproduction of the Kaggle screenshot MAX_TEXT_CHUNK bug."""
    assert PngImagePlugin.MAX_TEXT_CHUNK == 1024 * 1024
    jpg = tmp_path / "huge_icc.jpg"
    Image.new("RGB", (300, 300), (20, 80, 160)).save(
        jpg, format="JPEG", icc_profile=b"A" * (2 * 1024 * 1024)
    )
    settings = dict(size=256, max_ratio=3.0, max_file_mb=64, max_pixels=40_000_000)
    cropped = clean(str(jpg), -1, settings)
    assert isinstance(cropped, Image.Image)
    assert "icc_profile" not in cropped.info
    out = tmp_path / "crop.png"
    prep.store_crop(cropped, out)
    reopened = load_image(out)
    assert reopened.size == (256, 256) and reopened.mode == "RGB"
    assert PngImagePlugin.MAX_TEXT_CHUNK == 1024 * 1024


def test_self_healing_poisoned_legacy_png_in_captioning_and_encoding(lab, monkeypatch):
    """Existing workspace PNGs carrying >1 MiB iCCP chunks heal automatically on resume."""
    c, ids = lab
    c["data"]["size"] = 32
    folder = workspace(c, ids)
    folder.mkdir(parents=True, exist_ok=True)
    db = sqlite3.connect(folder / "index.sqlite")
    p = prep.Progress(folder, ids)
    n = prep.index(db, c, p)
    prep.cleaning(db, c, p, n)

    target_id = db.execute("SELECT id FROM items WHERE bits IS NOT NULL ORDER BY id LIMIT 1").fetchone()[0]
    poison_path = prep.picture(folder, target_id)
    # Poison an already-cleaned PNG on disk exactly like v3 did.
    Image.new("RGB", (32, 32), (10, 20, 30)).save(
        poison_path, format="PNG", icc_profile=b"Z" * (2 * 1024 * 1024)
    )
    with pytest.raises(ValueError, match="MAX_TEXT_CHUNK"):
        with Image.open(poison_path) as im:
            im.load()

    class ImageCaptions:
        preload = staticmethod(lambda paths: [load_image(x) for x in paths])
        recovered = 0

        def __init__(self, cfg):
            pass

        def __call__(self, images):
            assert all(isinstance(x, Image.Image) for x in images)
            return ["a clean test photograph" for _ in images]

    monkeypatch.setattr(prep, "Captioner", ImageCaptions)
    prep.captioning(db, c, p)
    assert p.state.get("repaired", 0) >= 1
    assert db.execute("SELECT caption, reason FROM items WHERE id=?", (target_id,)).fetchone()[1] is None
    # File on disk must now open safely without altering MAX_TEXT_CHUNK.
    assert load_image(poison_path).size == (32, 32)

    # Poison again before encoding to verify encoding self-healing too.
    Image.new("RGB", (32, 32), (10, 20, 30)).save(
        poison_path, format="PNG", icc_profile=b"Y" * (2 * 1024 * 1024)
    )
    prep.encoding(db, c, p, n)
    db.close()
    assert load_image(poison_path).size == (32, 32)
    assert prep.status(c, ids)["stage"] == "ready"


def test_single_unrecoverable_crop_skipped_without_aborting_captioning(lab, monkeypatch):
    c, ids = lab
    folder = workspace(c, ids)
    folder.mkdir(parents=True, exist_ok=True)
    db = sqlite3.connect(folder / "index.sqlite")
    p = prep.Progress(folder, ids)
    n = prep.index(db, c, p)
    prep.cleaning(db, c, p, n)

    target_id, orig_path, member = db.execute(
        "SELECT id, path, member FROM items WHERE bits IS NOT NULL ORDER BY id LIMIT 1"
    ).fetchone()
    # Corrupt both cached crop and original so repair cannot succeed.
    prep.picture(folder, target_id).write_bytes(b"broken")
    Path(orig_path).write_bytes(b"broken")

    class ImageCaptions:
        preload = staticmethod(lambda paths: [load_image(x) for x in paths])
        recovered = 0

        def __init__(self, cfg):
            pass

        def __call__(self, images):
            assert all(isinstance(x, Image.Image) for x in images)
            return ["a clean test photograph" for _ in images]

    monkeypatch.setattr(prep, "Captioner", ImageCaptions)
    prep.captioning(db, c, p)
    reason = db.execute("SELECT reason FROM items WHERE id=?", (target_id,)).fetchone()[0]
    assert reason == "corrupt"
    assert db.execute("SELECT count(*) FROM items WHERE reason IS NULL AND caption IS NOT NULL").fetchone()[0] >= 2
    db.close()


def test_parallel_zip_reads_are_thread_safe_and_close_handles(tmp_path):
    zips = []
    expected = {}
    for zidx in range(3):
        zp = tmp_path / f"set-{zidx}.zip"
        with zipfile.ZipFile(zp, "w", compression=zipfile.ZIP_DEFLATED) as z:
            for i in range(40):
                payload = f"zip-{zidx}-item-{i}".encode() * 100
                z.writestr(f"img_{i}.bin", payload)
                expected[(str(zp), i)] = payload
        zips.append(str(zp))

    def read_one(job):
        path, member = job
        arc = opened(path)
        return arc.read(arc.infolist()[member])

    jobs = list(expected.keys()) * 2
    try:
        with ThreadPoolExecutor(8) as pool:
            results = list(pool.map(read_one, jobs))
        for job, got in zip(jobs, results, strict=True):
            assert got == expected[job]
    finally:
        opened.cache_clear()


def test_is_oom_and_caption_error_isolation():
    assert is_oom(torch.cuda.OutOfMemoryError("cuda"))
    assert is_oom(RuntimeError("CUBLAS_STATUS_ALLOC_FAILED while calling cublas"))
    assert is_oom(RuntimeError("CUDA out of memory. Tried to allocate"))
    assert not is_oom(RuntimeError("invalid tensor shape"))

    calls = []

    def flaky(group):
        calls.append(list(group))
        if "poison" in group:
            raise ValueError("bad sample")
        return [f"photo of {x}" for x in group]

    out = [item for part, _ in adaptive_batches(["a", "poison", "b", "c"], 4, flaky, "test", isolate_errors=True)
           for item in part]
    assert out == ["photo of a", "", "photo of b", "photo of c"]


def test_kaggle_sync_helpers_and_owner_resolution(tmp_path, monkeypatch):
    assert kaggle_sync.normalize_status(SimpleNamespace(name="READY")) == "ready"
    assert kaggle_sync.normalize_status("DatasetStatus.FAILED") == "failed"
    assert kaggle_sync.normalize_status("OK") == "ok"
    assert kaggle_sync.normalize_status(None) == ""

    assert kaggle_sync.is_not_found(SimpleNamespace(status_code=404))
    assert kaggle_sync.is_not_found(SimpleNamespace(response=SimpleNamespace(status_code=404)))
    class FakeApiError(Exception):
        pass
    assert kaggle_sync.is_not_found(FakeApiError("404 Client Error: Not found"))
    assert not kaggle_sync.is_not_found(TimeoutError("request timed out"))
    assert not kaggle_sync.is_not_found(FakeApiError("403 Forbidden"))

    scrubbed = kaggle_sync.scrub("Bearer KGAT_secret123456 https://x.trycloudflare.com/?token=abc", ("myrealkey",))
    assert "KGAT_secret123456" not in scrubbed
    assert "token=abc" not in scrubbed
    assert "myrealkey" not in kaggle_sync.scrub("bad myrealkey value", ("myrealkey",))

    # KAGGLE_API_TOKEN without CONFIG_NAME_USER falls back to dataset_list(mine=True).
    fake_api = SimpleNamespace(
        CONFIG_NAME_USER="username",
        get_config_value=lambda k: None,
        build_kaggle_client=None,
        dataset_list=lambda mine=False, page_size=1: [SimpleNamespace(ref="alice/my-ds")],
    )
    assert kaggle_sync._resolve_owner(fake_api, {"KAGGLE_API_TOKEN": "KGAT_demo"}) == "alice"

    # fetch uses dataset_version_number when supported by the installed Kaggle API.
    called = {}
    def download_with_ver(dataset, file_name, path=None, force=False, quiet=True, unzip=True, dataset_version_number=None):
        called.update(dataset=dataset, file_name=file_name, ver=dataset_version_number)
        (Path(path) / file_name).write_text("{}", encoding="utf8")

    kaggle_sync.fetch(SimpleNamespace(dataset_download_file=download_with_ver), "alice/ds", 3, "image-lab.json", tmp_path)
    assert called == dict(dataset="alice/ds", file_name="image-lab.json", ver=3)


def test_backup_recover_unconfigured_vs_error(tmp_path, monkeypatch):
    c = dict(backup=dict(active=True))
    run = tmp_path / "run"
    run.mkdir()

    # Unconfigured secrets allow training to continue with local safety checkpoints.
    monkeypatch.setattr(backup, "invoke", lambda *_: dict(error="No secret", code="unconfigured"))
    backup.recover(c, run, "fp1")
    assert read(run / "backup.json")["state"] == "unconfigured"

    # Configured secret whose remote check fails still refuses to overwrite at step 0.
    monkeypatch.setattr(backup, "invoke", lambda *_: dict(error="API down", detail="HTTPError: 503"))
    with pytest.raises(RuntimeError, match="HTTPError: 503"):
        backup.recover(c, run, "fp1")
    assert read(run / "backup.json")["state"] == "error"


def test_app_clears_intent_on_failure_and_normalizes_paths(lab, monkeypatch):
    c, ids = lab
    c["server"]["inputs"] = ids
    c["backup"]["active"] = True
    temp(c).mkdir()
    monkeypatch.setattr("src.server.app.Jobs.usage", lambda self: None)
    monkeypatch.setattr("src.server.app.credentials_available", lambda: False)

    fail_proc = SimpleNamespace(poll=lambda: 1, returncode=1, wait=lambda: 1)
    monkeypatch.setattr("src.server.jobs.subprocess.Popen", lambda cmd, **kw: fail_proc)

    with TestClient(create_app(c, "secret")) as client:
        assert client.get("/?token=secret").status_code == 200
        # Add trailing slash path -> accepted and normalized cleanly.
        assert client.post("/api/datasets", json={"id": ids[0] + "/"}).status_code == 200
        assert client.get("/api/status").json()["backup"]["state"] == "unconfigured"

        # Wait for scan
        import time
        for _ in range(100):
            row = client.get("/api/datasets").json()[0]
            if row["state"] == "ready":
                break
            time.sleep(0.01)
        plan = client.post("/api/datasets/confirm", json=dict(
            datasets=ids, mode="count", value=7, versions={ids[0]: row["version"]}
        )).json()
        assert client.post("/api/prepare/start", json=dict(datasets=ids, selection=plan["id"])).status_code == 200
        intent = temp(c) / f"interrupted-{c['profile']}.json"
        assert intent.exists()
        # Next status poll notices exit code 1 and clears intent so restarts won't crash-loop.
        st = client.get("/api/status").json()
        assert not intent.exists()
        assert "exited with code 1" in st["error"]
        # compact=true reflects interrupted prep status instead of hanging on stale stage.
        c_with_plan = dict(c, data=dict(c["data"], subset=plan))
        folder = workspace(c_with_plan, ids)
        write(folder / "status.json", dict(stage="captioning", done=10, total=20, datasets=ids))
        compact = client.get("/api/status?compact=true").json()
        assert compact["prep"]["stage"] == "failed"
        assert compact["prep"]["error"]


def test_storage_cleans_part_file_on_save_error(lab, monkeypatch):
    c, ids = lab
    c["data"]["reserve_gib"] = 0
    run = temp(c) / "run"
    run.mkdir(parents=True)
    net = torch.nn.Linear(2, 2)
    opt = torch.optim.AdamW(net.parameters())
    scaler = torch.amp.GradScaler("cuda", enabled=False)

    def boom(*args, **kwargs):
        Path(args[1]).write_bytes(b"partial")
        raise OSError("disk full")

    monkeypatch.setattr("src.train.storage.torch.save", boom)
    with pytest.raises(OSError, match="disk full"):
        save(c, run, net, net, opt, scaler, 1, 1, "fp", publish=False)
    assert not list(run.glob("*.part"))


def test_spike_circuit_breaker_and_eval_nonfinite_sanitization(lab, monkeypatch):
    with pytest.raises(RuntimeError, match="Too many unreadable crops"):
        prep._check_unrecoverable_spike(25, 25, 25)
    with pytest.raises(RuntimeError, match="Too many unreadable crops"):
        prep._check_unrecoverable_spike(5, 20, 1)
    # Below threshold does not abort.
    prep._check_unrecoverable_spike(2, 20, 1)

    c, ids = lab
    c["eval"]["kid_every"] = 1
    ev = Evaluation(c, SimpleNamespace(device=torch.device("cpu")))
    monkeypatch.setattr(ev, "generate", lambda *a, **kw: [Image.new("RGB", (32, 32))])
    monkeypatch.setattr(ev, "siglip", lambda *a, **kw: float("nan"))
    monkeypatch.setattr(ev, "distribution", lambda *a, **kw: float("inf"))
    monkeypatch.setattr("src.train.evaluate.objective", lambda *a, **kw: torch.tensor(float("nan")))
    data = SimpleNamespace(val=torch.tensor([0, 1]), get=lambda g, t: (None,))
    run = temp(c) / "eval-run"
    run.mkdir(parents=True)
    res = ev.report(None, data, run, 1)
    assert res == {"val": None}


def test_backup_retry_handles_missing_staged_file(tmp_path):
    run = tmp_path / "run"
    run.mkdir()
    write(run / "pending-backup.json", dict(step=50, completed=False, fingerprint="fp"))
    backup.retry(run)
    st = read(run / "backup.json")
    assert st["state"] == "error" and "missing" in st["error"].lower()


def test_kaggle_sync_handles_obfuscated_403_safely(monkeypatch):
    class FakeHTTPError(Exception):
        def __init__(self, code, msg, body=""):
            super().__init__(msg)
            self.response = SimpleNamespace(status_code=code, text=body)

    class FakeReq:
        owner_slug = ""
        dataset_slug = ""

    fake_mod = SimpleNamespace(ApiGetDatasetRequest=FakeReq)
    monkeypatch.setitem(sys.modules, "kagglesdk", SimpleNamespace())
    monkeypatch.setitem(sys.modules, "kagglesdk.datasets", SimpleNamespace())
    monkeypatch.setitem(sys.modules, "kagglesdk.datasets.types", SimpleNamespace())
    monkeypatch.setitem(sys.modules, "kagglesdk.datasets.types.dataset_api_service", fake_mod)

    class FakeCtx:
        def __enter__(self):
            def get_dataset(req):
                raise FakeHTTPError(403, "403 Client Error: Forbidden", '{"message":"Permission denied"}')
            return SimpleNamespace(datasets=SimpleNamespace(dataset_api_client=SimpleNamespace(get_dataset=get_dataset)))

        def __exit__(self, *args):
            return False

    # Case 1: dataset_list(mine=True) succeeds and slug is absent -> missing dataset (None).
    api_missing = SimpleNamespace(
        build_kaggle_client=lambda: FakeCtx(),
        dataset_list=lambda mine=True, search=None, page=1, page_size=20: [SimpleNamespace(ref="alice/other")],
    )
    assert kaggle_sync.lookup(api_missing, "alice/image-lab-resume-abc") is None

    # Case 2: dataset_list(mine=True) finds the dataset -> real permission failure (Unsafe).
    api_existing = SimpleNamespace(
        build_kaggle_client=lambda: FakeCtx(),
        dataset_list=lambda mine=True, search=None, page=1, page_size=20: [SimpleNamespace(ref="alice/image-lab-resume-abc")],
    )
    with pytest.raises(kaggle_sync.Unsafe, match="existing backup dataset"):
        kaggle_sync.lookup(api_existing, "alice/image-lab-resume-abc")

    # Case 3: dataset_list(mine=True) itself returns 403 -> real token/auth failure (Unsafe).
    def denied_list(mine=True, search=None, page=1, page_size=20):
        raise FakeHTTPError(403, "403 Client Error: Forbidden", '{"message":"Invalid token"}')
    api_denied = SimpleNamespace(build_kaggle_client=lambda: FakeCtx(), dataset_list=denied_list)
    with pytest.raises(kaggle_sync.Unsafe, match="dataset_list"):
        kaggle_sync.lookup(api_denied, "alice/image-lab-resume-abc")

    # Case 4: dataset_list(mine=True) belongs to a different account -> username mismatch (Unsafe).
    api_mismatch = SimpleNamespace(
        build_kaggle_client=lambda: FakeCtx(),
        dataset_list=lambda mine=True, search=None, page=1, page_size=20: [SimpleNamespace(ref="bob/something")],
    )
    with pytest.raises(kaggle_sync.Unsafe, match="username mismatch"):
        kaggle_sync.lookup(api_mismatch, "alice/image-lab-resume-abc")


def test_captioner_prepared_slicing_and_retry_beams():
    model = Captioner.__new__(Captioner)
    model.batch, model.beams, model.retry_beams, model.retry, model.recovered = 4, 1, 3, True, 0
    seen_beams = []

    def fake_gen_inputs(inputs, beams):
        seen_beams.append((inputs["pixel_values"].shape[0], beams))
        if inputs["pixel_values"].shape[0] > 2:
            raise torch.cuda.OutOfMemoryError("sim")
        return ["", "good caption text"] if inputs["pixel_values"][0].item() == 0 else ["nice blue sky", "green meadow view"]

    def fake_gen(files, task, *, beams=None):
        seen_beams.append(("retry", len(files), beams))
        return ["recovered detailed caption"]

    model._generate_inputs = fake_gen_inputs
    model.generate = fake_gen
    prepared = {"pixel_values": torch.tensor([0., 1., 2., 3.]), "input_ids": torch.ones(4, 3)}
    out = model([0, 1, 2, 3], prepared=prepared)
    assert out == ["recovered detailed caption", "good caption text", "nice blue sky", "green meadow view"]
    assert model.recovered == 1
    assert (4, 1) in seen_beams and (2, 1) in seen_beams
    assert ("retry", 1, 3) in seen_beams


def test_text_cache_deduplicates_within_batch_and_tracks_hits():
    from collections import OrderedDict
    from src.train.batches import Text

    class DummyEnc:
        device = "cpu"
        calls = 0

        def __call__(self, input_ids, attention_mask):
            self.calls += 1
            return SimpleNamespace(last_hidden_state=input_ids.float().unsqueeze(-1))

    text = Text.__new__(Text)
    text.encoder, text.device = DummyEnc(), torch.device("cpu")
    text.tok = SimpleNamespace(pad_token_id=0)
    text.cache, text.capacity, text.used = OrderedDict(), 4096, 0
    text.cache_hits = text.cache_misses = 0
    # Batch contains 3 copies of the same caption -> encoder should run once on 1 row.
    ids = torch.tensor([[5, 6, 1, 0], [5, 6, 1, 0], [5, 6, 1, 0]])
    h, mask = text(ids)
    assert text.encoder.calls == 1
    assert text.cache_misses == 1 and text.cache_hits == 2
    assert h.shape == (3, 3, 1) and mask.shape == (3, 3)
    text(ids)
    assert text.encoder.calls == 1 and text.cache_hits == 5


def test_snapshot_state_is_immutable_copy(lab):
    from src.train.storage import save_snapshot, snapshot_state

    c, _ = lab
    c["data"]["reserve_gib"] = 0
    run = temp(c) / "snap-run"
    run.mkdir(parents=True)
    net = torch.nn.Linear(2, 2)
    ema = torch.nn.Linear(2, 2)
    opt = torch.optim.AdamW(net.parameters())
    scaler = torch.amp.GradScaler("cuda", enabled=False)
    before = net.weight.detach().clone()
    state = snapshot_state(net, ema, opt, scaler, 1, 1, run.name, "fp")
    with torch.no_grad():
        net.weight.fill_(999.0)
    dest = save_snapshot(c, run, state, publish=False)
    loaded = torch.load(dest, weights_only=True)
    assert torch.equal(loaded["model"]["weight"], before)


def test_cpu_adamw_foreach_matches_pytorch_exact():
    import copy
    from src.train.offload import CPUAdamW

    a = torch.nn.Linear(16, 8)
    b = copy.deepcopy(a)
    ref = torch.optim.AdamW(a.parameters(), lr=1e-3, foreach=False)
    off = CPUAdamW(b.parameters(), lr=1e-3, foreach=True)
    for _ in range(5):
        x = torch.randn(6, 16)
        for m, o in ((a, ref), (b, off)):
            o.zero_grad(set_to_none=True)
            m(x).square().mean().backward()
            o.step()
    for p, q in zip(a.parameters(), b.parameters()):
        torch.testing.assert_close(p, q, atol=0, rtol=0)



