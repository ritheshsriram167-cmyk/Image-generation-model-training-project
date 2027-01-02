"""Tests for Full Research Report upgrades, SC-HFR latent, medium-only captions, fresh random subsets,
Kaggle Secrets scanner, pure-Python MEGA v1/v2 encrypted sync, optional lab timer, and API/UI."""
from __future__ import annotations

import hashlib
import json
import secrets
from pathlib import Path
from types import SimpleNamespace

import httpx
import numpy as np
import pytest
import torch
from fastapi.testclient import TestClient
from PIL import Image

from src.config import load_config, read_json
from src.control.kaggle_guard import KaggleGuard
from src.control.hf_sync import HfSync
from src.control.projects import ProjectStore
from src.control.secrets_scanner import (
    load_secrets_into_env,
    mask_email,
    public_secret_report,
    scan_hf_secrets,
    scan_kaggle_secrets,
)
from src.data.catalog import make_plan, sampled_rows, scan_source
from src.data.coordinator import coordinate
from src.data.shards import ShardStore
from src.data.verify import verify_run
from src.data.worker import medium_caption
from src.metrics import compute_cqi, compute_latent_cqi, reflect16_fft_loss, ssim_2pass_components
from src.model.dit import RMSNorm, build_dit
from src.model.flow import SCHFRCalibration, flow_losses, min_snr_weight, sd3_time_shift
from src.model.sample import sample_latents
from src.server.api import create_app


class _FakeKaggleSecrets:
    def __init__(self, mapping: dict[str, str]):
        self._m = dict(mapping)

    def get_secret(self, name: str) -> str:
        if name not in self._m:
            raise KeyError(name)
        return self._m[name]


def test_t4_dit_v2_and_rmsnorm_stability():
    cfg = {
        "width": 64, "depth": 2, "heads": 4, "patch": 2, "text_dim": 32, "latent": 4,
        "swiglu": True, "rmsnorm": True, "rope_2d": True, "qk_norm": True,
        "adaln_single": True, "fused_qkv": True, "registers": 4, "pad_text_mult": 8,
    }
    net = build_dit(cfg)
    assert net.registers == 4 and net.adaln_single is not None
    x = torch.randn(2, 4, 4, 4)
    t = torch.tensor([0.2, 0.7])
    h = torch.randn(2, 5, 32)
    m = torch.ones(2, 5, dtype=torch.bool)
    out = net(x, t, h, m)
    assert out.shape == x.shape and torch.isfinite(out).all()

    rn = RMSNorm(64)
    big = torch.full((2, 16, 64), 300.0, dtype=torch.float16)
    y = rn(big)
    assert torch.isfinite(y).all() and y.abs().max().item() > 0.1


def test_research_losses_time_shift_min_snr_and_schfr_latent():
    t = torch.tensor([0.0, 0.25, 0.5, 0.75, 1.0])
    shifted = sd3_time_shift(t, 3.0)
    assert shifted[0].item() == pytest.approx(1e-3)
    assert shifted[-1].item() == pytest.approx(0.999)
    assert shifted[2].item() > 0.5

    w = min_snr_weight(torch.tensor([0.5]), gamma=5.0)
    assert w.item() > 0 and torch.isfinite(w).all()

    net = build_dit({"width": 32, "depth": 1, "heads": 2, "patch": 2, "text_dim": 16, "latent": 8,
                     "adaln_single": True, "fused_qkv": True, "registers": 2, "pad_text_mult": 8})
    z = torch.randn(2, 4, 8, 8)
    h = torch.randn(2, 6, 16)
    m = torch.ones(2, 6, dtype=torch.bool)
    cal = SCHFRCalibration(z.device)
    loss, parts = flow_losses(
        net, z, h, m, min_snr_gamma=5.0, time_shift=2.0,
        schfr_cal=cal, curriculum_alpha=0.5, progress=0.4, self_correct=True,
    )
    assert torch.isfinite(loss) and loss.item() > 0 and "mse" in parts
    loss.backward()
    net.zero_grad(set_to_none=True)
    cal.commit(curriculum_alpha=0.5)
    d = cal.to_dict()
    assert d["updates"] == 1 and len(d["bin_errors"]) == 16
    t_draw = cal.sample_timesteps(4, shift=1.0)
    assert t_draw.shape == (4,) and torch.isfinite(t_draw).all()
    cal2 = SCHFRCalibration(z.device, saved=d)
    assert cal2.updates == 1 and torch.allclose(cal2.bin_errors, cal.bin_errors, atol=1e-4)
    with pytest.raises(ValueError, match="Fixed SC-HFR"):
        flow_losses(net, z, h, m, loss_type="unsupported")


def test_k1_cfg_bypass_ab2_rescale_and_k9_validation():
    calls = {"n": 0}

    class DummyNet:
        def __call__(self, x, t, h, m):
            calls["n"] += x.shape[0]
            return torch.full_like(x, 0.1)

    noise = torch.randn(2, 4, 4, 4)
    he = torch.zeros(2, 4, 8)
    me = torch.ones(2, 4, dtype=torch.bool)
    ht = torch.ones(2, 4, 8)
    mt = torch.ones(2, 4, dtype=torch.bool)

    calls["n"] = 0
    z1 = sample_latents(DummyNet(), noise, he, me, ht, mt, steps=5, guidance=1.0, sampler="ab2", rescale_cfg=0.5)
    assert calls["n"] == 5 * 2 and torch.isfinite(z1).all()

    calls["n"] = 0
    z0 = sample_latents(DummyNet(), noise, he, me, ht, mt, steps=4, guidance=0.0, sampler="euler")
    assert calls["n"] == 4 * 2 and torch.isfinite(z0).all()

    with pytest.raises(ValueError):
        sample_latents(DummyNet(), noise, he, me, ht, mt, steps=0, guidance=2.0)
    with pytest.raises(ValueError):
        sample_latents(DummyNet(), noise, he, me, ht, mt, steps=-3, guidance=2.0)


def test_metrics_cqi_lcqi_ssim_and_fft():
    black = torch.zeros(1, 3, 64, 64)
    score, err = ssim_2pass_components(black, black)
    assert score.item() == 1.0 and err.item() == 0.0

    x = torch.rand(1, 3, 32, 32)
    assert reflect16_fft_loss(x, x).item() == 0.0

    img = Image.fromarray((np.random.RandomState(0).randint(0, 255, (64, 64, 3))).astype(np.uint8))
    noise_img = Image.fromarray((np.random.RandomState(1).randint(0, 255, (64, 64, 3))).astype(np.uint8))
    assert compute_cqi(img, img) >= 99.5
    assert compute_cqi(noise_img, img) < compute_cqi(img, img)

    z = torch.randn(4, 16, 16)
    z_noisy = z + 3.0 * torch.randn_like(z)
    assert compute_latent_cqi(z, z) >= 99.5
    assert compute_latent_cqi(z_noisy, z) < compute_latent_cqi(z, z)


def test_medium_only_captions_and_k3_frozen_split(tmp_path):
    med = medium_caption("A red sports car parked along a winding coastal highway at sunset. Waves crash below the cliffs.")
    assert med and "car" in med.lower()

    inp = tmp_path / "inputs" / "ds"
    inp.mkdir(parents=True)
    for i in range(12):
        Image.new("RGB", (48, 48), (i * 20, 90, 255 - i * 15)).save(inp / f"img_{i}.png")

    c = load_config(tiny=True, overrides={"storage": {"scratch_dir": str(tmp_path), "backup": "none"}, "data": {"split_seed": 777}})
    data_dir = tmp_path / "data_run"
    data_dir.mkdir()
    coordinate(c, [str(inp)], data_dir)
    from src.data.worker import run_worker
    run_worker(c, data_dir)
    manifest = verify_run(c, data_dir)
    assert manifest["label_mode"] == "medium"
    assert "three_tier_captions" not in manifest
    assert manifest["split_seed"] == 777
    assert manifest["image_size"] == c["data"]["image_size"]

    store = ShardStore(data_dir, manifest)
    first_item = manifest["train_items"][0]
    assert store.has_medium(first_item["shard"])
    rec = store.get_item(first_item["shard"], first_item["row"])
    assert rec["emb"].ndim == 2 and torch.isfinite(rec["emb"]).all()
    store.close()

    pairs = read_json(data_dir / "pairs" / "pairs.json", [])
    assert pairs and len(pairs[0]) == 3


def test_project_store_single_model_rule_and_remote_import(tmp_path):
    ps = ProjectStore(tmp_path)
    p = ps.create_project("Cars 256", image_size=256, loss_type="sc_hfr_latent")
    mdir = ps.model_dir(p["id"])
    ckpt1 = mdir / "checkpoints" / "step-000000100.pt"
    ckpt2 = mdir / "checkpoints" / "step-000000200.pt"
    ckpt1.write_bytes(b"weights-v1")
    ckpt2.write_bytes(b"weights-v2")
    v1 = ps.register_version(p["id"], ckpt1, step=100, metrics={"loss": 0.5, "cqi": 42.1})
    v2 = ps.register_version(p["id"], ckpt2, step=200, metrics={"loss": 0.3, "cqi": 55.8})
    assert v1["label"] == "v0001" and v2["label"] == "v0002"
    vers = ps.list_versions(p["id"])
    assert [v["version"] for v in vers] == [2, 1]

    # Import remote project discovered from MEGA on a fresh workspace.
    ps2 = ProjectStore(tmp_path / "fresh_ws")
    imported = ps2.import_remote_project({
        "id": "cars-256-abc123",
        "name": "Cars 256",
        "image_size": 256,
        "loss_type": "sc_hfr_latent",
        "hf_repo_id": "owner/lab",
        "updated_at": 500.0,
        "versions": [{"version": 3, "step": 300, "name": "v0003_step-000000300.pt", "size_bytes": 1234, "sha256": "aa" * 32, "hf_file_id": "project-cars-256-abc123/models/v0003_step-000000300.pt", "specs": {"cqi": 71.2}}],
    }, set_active=True)
    assert imported["hf_repo_id"] == "owner/lab"
    assert ps2.get_active()["id"] == "cars-256-abc123"
    assert ps2.list_versions("cars-256-abc123")[0]["metrics"]["cqi"] == 71.2


def test_secrets_scanner_and_kaggle_guard(tmp_path, monkeypatch):
    fake_kc = _FakeKaggleSecrets({
        "HF_TOKEN": "hf_DummyTokenValue99",
        "HF_REPO_ID": "alice/my-private-lab",
        "KAGGLE_USERNAME": "alice",
        "Kaggle key": "KGAT_secret_token_value",
        "NTFY_TOPIC": "my-lab-alerts",
    })
    hf = scan_hf_secrets(client=fake_kc, _use_kaggle=False)
    assert hf["configured"] is True
    assert hf["token"] == "hf_DummyTokenValue99"
    assert hf["repo_id"] == "alice/my-private-lab"
    assert mask_email("artist@example.com") == "ar***@example.com"

    kg = scan_kaggle_secrets(client=fake_kc, _use_kaggle=False)
    assert kg["configured"] is True and kg["username"] == "alice"

    rep = public_secret_report(client=fake_kc, _use_kaggle=False)
    dumped = json.dumps(rep)
    assert "hf_DummyTokenValue99" not in dumped
    assert "KGAT_secret_token_value" not in dumped
    assert "HF_TOKEN" in rep["found_names"] and "HF_REPO_ID" in rep["found_names"]

    sent_urls: list[str] = []

    def handler(request: httpx.Request) -> httpx.Response:
        sent_urls.append(str(request.url))
        return httpx.Response(200, text="ok")

    monkeypatch.setattr("src.control.secrets_scanner._get_kaggle_client", lambda: fake_kc)
    guard = KaggleGuard(tmp_path, http_client=httpx.Client(transport=httpx.MockTransport(handler)))
    beacon = guard.emit_beacon(
        "shutdown_warning",
        project={"id": "demo-1", "name": "Demo"},
        latest_version={"label": "v0003", "step": 300},
        session_info={"elapsed_s": 10000, "remaining_s": 800},
        metrics={"loss": 0.123, "cqi": 64.5},
        notify_remote=True,
    )
    assert "https://ntfy.sh/my-lab-alerts" in sent_urls
    assert "hf_DummyTokenValue99" not in json.dumps(beacon)
    assert "KGAT_secret_token_value" not in json.dumps(beacon)
    assert beacon["event"] == "shutdown_warning" and beacon["step"] == 300
    from src.control import secrets_scanner as ss
    ss.reset_secret_cache()








def test_fresh_random_ten_percent_selection(tmp_path):
    in_root = tmp_path / "inputs" / "hundred"
    in_root.mkdir(parents=True)
    for i in range(100):
        Image.new("RGB", (32, 32), ((i * 7) % 256, (i * 13) % 256, (i * 19) % 256)).save(in_root / f"img_{i:03d}.png")
    c = load_config(tiny=True, overrides={
        "storage": {"scratch_dir": str(tmp_path / "scratch")},
        "data": {"input_root": str(tmp_path / "inputs")},
    })
    row = scan_source(c, str(in_root))
    assert row["images"] == 100
    picked_sets = []
    for _ in range(6):
        plan = make_plan(c, [row], "percent", 10, fresh_random=True)
        assert plan["count"] == 10
        assert plan["spread"]["random"] is True
        chosen = sorted(Path(p).name for _sid, _lic, p, _m, _sz in sampled_rows(c, plan))
        assert len(chosen) == 10
        assert chosen != [f"img_{i:03d}.png" for i in range(10)]
        picked_sets.append(tuple(chosen))
    assert len(set(picked_sets)) >= 4, "Fresh random 10% selection must vary across confirms!"


def test_projects_hf_kaggle_api_and_no_gdrive_or_mega_ui(tmp_path, monkeypatch):
    monkeypatch.delenv("HF_TOKEN", raising=False)
    monkeypatch.delenv("HF_REPO_ID", raising=False)
    c = load_config(tiny=True, overrides={"storage": {"scratch_dir": str(tmp_path), "backup": "none"}})
    app = create_app(c, "tok-123")
    with TestClient(app) as client:
        client.get("/?token=tok-123")
        for gone in ("/api/gdrive/status", "/api/gdrive/config", "/api/gdrive/auth-url", "/api/mega/status"):
            assert client.get(gone).status_code == 404 or client.post(gone, json={}).status_code == 404

        r = client.post("/api/projects", json={"name": "Lab Project", "image_size": 32, "loss_type": "sc_hfr_latent"})
        assert r.status_code == 200
        proj = r.json()
        assert proj["image_size"] == 32 and proj["loss_type"] == "sc_hfr_latent"

        st = client.get("/api/status").json()
        assert "gdrive" not in st and "mega" not in st
        assert st["hf"]["provider"] == "huggingface"
        assert st["hf"]["no_raw_data_policy"] is True
        assert "kaggle_guard" in st

        assert client.get("/api/ping").status_code == 200
        assert client.get("/api/ping").json()["ok"] is True
        assert client.get("/api/health").status_code == 200
        assert client.get("/api/health").json()["server"] == "v2-stable"
        assert client.get("/api/hf/status").status_code == 200
        assert client.get("/api/kaggle/status").status_code == 200
        beacon = client.post("/api/kaggle/handoff", json={})
        assert beacon.status_code == 200 and beacon.json()["event"] == "manual_status"

        gs = client.get("/api/settings")
        assert gs.status_code == 200
        sdoc = gs.json()
        assert sdoc["large_dataset_defaults"]["train"]["loss_type"] == "sc_hfr_latent"
        assert sdoc["large_dataset_defaults"]["train"]["lr"] == 1e-4
        assert sdoc["large_dataset_defaults"]["storage"]["hf_keep_versions"] == 10

        upd = client.post("/api/settings", json={
            "train": {"lr": 2.5e-4, "warmup_steps": 500, "time_shift": 1.5},
            "score": {"val_images": 16, "prompt_accuracy_images": 16},
            "storage": {"hf_keep_versions": 12},
        })
        assert upd.status_code == 200
        assert upd.json()["train"]["lr"] == 2.5e-4
        assert upd.json()["train"]["warmup_steps"] == 500
        assert upd.json()["storage"]["hf_keep_versions"] == 12
        assert client.get("/api/hf/status").json()["keep_versions"] == 12

        bad_set = client.post("/api/settings", json={"train": {"caption_dropout": 1.5}})
        assert bad_set.status_code == 422

        rst = client.post("/api/settings", json={"reset_defaults": True})
        assert rst.status_code == 200
        assert rst.json()["train"]["lr"] == 1e-4
        assert rst.json()["storage"]["hf_keep_versions"] == 10

        assert client.get("/api/graphs/..%2Fsecret.png").status_code == 404
        bad = client.get(f"/api/projects/{proj['id']}/checkpoints/..%2Fsecret.pt/download")
        assert bad.status_code == 404

    html = (Path(__file__).resolve().parents[1] / "web/index.html").read_text(encoding="utf-8")
    for forbidden in ("Google Drive", "Google OAuth", "driveClientId", "driveClientSecret", "Open Google Sign-In", "/api/gdrive", "/api/mega", "megaManualForm"):
        assert forbidden not in html, f"Found leftover UI text: {forbidden}"
    for required in (
        "Hugging Face Hub", "Lab timer &amp; Kaggle Secrets", "Fixed SC-HFR",
        "Re-roll random", "randomEachTime", "tuningPanel", "postTestCard",
        "runEvalBtn", "saveSettingsBtn", "resetDefaultsBtn", "optHfKeep",
    ):
        assert required in html, f"Missing expected UI element: {required}"


def test_post_training_eval_endpoint_and_graphs_end_to_end(tmp_path):
    import time
    in_root = tmp_path / "inputs" / "photos"
    in_root.mkdir(parents=True)
    for i in range(12):
        arr = np.zeros((32, 32, 3), dtype=np.uint8)
        arr[:, :, 0] = (i * 21) % 256
        arr[:16, :, 2] = (i * 45) % 256
        Image.fromarray(arr).save(in_root / f"p_{i:02d}.png")

    c = load_config(tiny=True, overrides={
        "storage": {"scratch_dir": str(tmp_path / "scratch"), "backup": "none"},
        "data": {"input_root": str(tmp_path / "inputs")},
        "train": {"total_steps": 6, "checkpoint_every": 6, "eval_every": 6, "score_every": 6, "kid_every": 0, "log_every": 2},
    })
    with TestClient(create_app(c, "eval-tok")) as client:
        client.get("/?token=eval-tok")
        for _ in range(100):
            rows = client.get("/api/datasets").json()
            if rows and rows[0]["state"] == "ready":
                break
            time.sleep(0.02)
        ds_id = rows[0]["id"]
        plan = client.post("/api/datasets/confirm", json={
            "datasets": [ds_id], "mode": "count", "value": 10, "versions": {ds_id: rows[0]["version"]},
        }).json()
        assert client.post("/api/prepare/start", json={"datasets": [ds_id], "selection": plan["id"]}).status_code == 200
        for _ in range(200):
            st = client.get("/api/status").json()
            if st["stage"] in ("ready", "failed"):
                break
            time.sleep(0.05)
        assert st["stage"] == "ready"
        assert client.post("/api/train/start", json={"datasets": [ds_id], "selection": plan["id"]}).status_code == 200
        for _ in range(200):
            st = client.get("/api/status").json()
            if st["stage"] in ("finished", "failed"):
                break
            time.sleep(0.05)
        assert st["stage"] == "finished"

        # History includes new speed/lr/grad_norm metrics
        hist = client.get("/api/history").json()
        assert hist["step"] and len(hist["lr"]) == len(hist["step"]) and len(hist["images_per_sec"]) == len(hist["step"])

        # Trigger on-demand post-training test suite
        ev_res = client.post("/api/eval/run", json={"sample_steps": 2, "guidance": 2.0, "val_images": 4, "prompt_images": 4, "kid_images": 0})
        assert ev_res.status_code == 200
        for _ in range(200):
            st = client.get("/api/status").json()
            if not st["eval_running"] and (st.get("post_test_report") or st.get("eval_error")):
                break
            time.sleep(0.05)
        assert st.get("eval_error") is None
        rep = st["post_test_report"]
        assert rep["checks"] and any(ch["name"] == "FP32 Weights" and ch["status"] == "PASS" for ch in rep["checks"])
        graphs = client.get("/api/graphs").json()["graphs"]
        assert len(graphs) == 4
        img_resp = client.get(graphs[0]["url"])
        assert img_resp.status_code == 200 and img_resp.headers["content-type"] == "image/png"


def test_dataset_scanner_resilience_and_quoted_paths(tmp_path):
    from src.data.catalog import Catalog, validate_source
    in_root = tmp_path / "inputs" / "mixed"
    in_root.mkdir(parents=True)
    for i in range(6):
        Image.new("RGB", (32, 32), (i * 30, 80, 160)).save(in_root / f"ok_{i}.png")
    # Corrupt nested zip inside folder must NOT abort the whole folder scan.
    (in_root / "broken.zip").write_bytes(b"not a real zip")
    c = load_config(tiny=True, overrides={
        "storage": {"scratch_dir": str(tmp_path / "scratch")},
        "data": {"input_root": str(tmp_path / "inputs")},
    })
    assert validate_source(f'"{in_root}"', [tmp_path / "inputs"]) == in_root.resolve()
    row = scan_source(c, str(in_root))
    assert row["state"] == "ready"
    assert row["images"] == 6
    assert row["skipped"] == 1

    # Standalone corrupt zip must still fail cleanly.
    with pytest.raises(ValueError, match="Unreadable ZIP"):
        scan_source(c, str(in_root / "broken.zip"))

    cat = Catalog(c)
    cat.schedule([str(in_root)])
    import time
    for _ in range(100):
        rows = cat.schedule([str(in_root)])
        if rows[0]["state"] != "scanning":
            break
        time.sleep(0.02)
    assert rows[0]["state"] == "ready" and rows[0]["images"] == 6


def test_secret_scanner_ttl_cache_prevents_status_rpc_storm(tmp_path, monkeypatch):
    from src.control import secrets_scanner as ss
    calls = {"n": 0}

    class CountingClient:
        def get_secret(self, name: str) -> str:
            calls["n"] += 1
            raise KeyError(name)

    ss.reset_secret_cache()
    monkeypatch.setattr(ss, "_KAGGLE_CLIENT_CACHE", CountingClient())
    for k in ("HF_TOKEN", "HF_REPO_ID", "KAGGLE_API_TOKEN", "KAGGLE_USERNAME", "KAGGLE_KEY"):
        monkeypatch.delenv(k, raising=False)
    try:
        guard = KaggleGuard(tmp_path, use_kaggle_secrets=False)
        guard.public_status()
        assert calls["n"] == 0, "Even the first dashboard request must be network-free"
        ss.refresh_live_secrets(force=False)
        first_calls = calls["n"]
        assert first_calls > 0
        ss.refresh_live_secrets(force=False)
        assert calls["n"] == first_calls, "A fresh scan must satisfy duplicate reads"
        for _ in range(10):
            guard.public_status()
        assert calls["n"] == first_calls, "Repeated status polls must NOT spam Kaggle Secrets RPCs!"
    finally:
        ss.reset_secret_cache()


def test_kaggle_guard_status_never_blocks_during_api_verify(tmp_path, monkeypatch):
    import threading, time
    started = threading.Event()
    release = threading.Event()

    class SlowApi:
        CONFIG_NAME_USER = "username"
        def authenticate(self):
            started.set()
            release.wait(timeout=3.0)
        def get_config_value(self, _k):
            return "alice"
        def dataset_list(self, mine=True, page_size=1):
            return []

    import sys
    from types import SimpleNamespace
    fake_mod = SimpleNamespace(KaggleApi=SlowApi)
    monkeypatch.setitem(sys.modules, "kaggle", SimpleNamespace())
    monkeypatch.setitem(sys.modules, "kaggle.api", SimpleNamespace())
    monkeypatch.setitem(sys.modules, "kaggle.api.kaggle_api_extended", fake_mod)
    monkeypatch.setenv("KAGGLE_USERNAME", "alice")
    monkeypatch.setenv("KAGGLE_KEY", "KGAT_dummy_value")

    guard = KaggleGuard(tmp_path, use_kaggle_secrets=False)
    th = threading.Thread(target=guard.scan_and_verify_api, daemon=True)
    th.start()
    assert started.wait(timeout=2.0)
    t0 = time.perf_counter()
    st = guard.public_status()
    dt_ms = (time.perf_counter() - t0) * 1000.0
    release.set()
    th.join(timeout=2.0)
    assert dt_ms < 200.0, f"public_status blocked for {dt_ms:.1f}ms during scan_and_verify_api!"
    assert "api_configured" in st
    assert guard.public_status()["api_verified"] is True


def test_catalog_one_time_scan_persists_across_restart(tmp_path, monkeypatch):
    import time
    from PIL import Image
    from src.config import load_config
    from src.data.catalog import Catalog, inventory_versions

    ds_dir = tmp_path / "data" / "imgs"
    ds_dir.mkdir(parents=True)
    for i in range(4):
        Image.new("RGB", (32, 32), (i * 40, 80, 120)).save(ds_dir / f"im_{i}.png")

    cfg = load_config(tiny=True, overrides={
        "storage": {"scratch_dir": str(tmp_path / "scratch")},
        "data": {"sources": [str(ds_dir)], "input_root": str(tmp_path / "data")},
    })

    calls = [0]
    from src.data import catalog as cat_mod
    real_scan = cat_mod.scan_source
    real_inv = cat_mod.inventory_local

    def spy_scan(c, name, progress=None):
        calls[0] += 1
        return real_scan(c, name, progress)

    inv_calls = [0]
    def spy_inv(*args, **kwargs):
        inv_calls[0] += 1
        return real_inv(*args, **kwargs)

    monkeypatch.setattr(cat_mod, "scan_source", spy_scan)
    monkeypatch.setattr(cat_mod, "inventory_local", spy_inv)

    cat1 = Catalog(cfg)
    cat1.schedule([str(ds_dir)])
    for _ in range(100):
        row = cat1.rows[str(ds_dir)]
        if row["state"] != "scanning":
            break
        time.sleep(0.02)
    assert cat1.rows[str(ds_dir)]["state"] == "ready"
    assert cat1.rows[str(ds_dir)]["images"] == 4
    assert calls[0] == 1, f"Expected strictly 1 scan_source call, got {calls[0]}"
    assert inv_calls[0] == 1, f"Expected strictly 1 directory walk (no duplicate pre-count!), got {inv_calls[0]}"

    # Simulate server restart: persisted index.json hydrates instantly with ZERO rescans.
    cat2 = Catalog(cfg)
    rows = cat2.schedule([str(ds_dir)], refresh=False)
    time.sleep(0.05)
    assert rows[0]["state"] == "ready"
    assert rows[0]["images"] == 4
    assert calls[0] == 1, "Restart must NOT rescan already-cached dataset"

    # Read-only /kaggle/input fast path check for inventory_versions (unit-mocked safely).
    monkeypatch.setattr(cat_mod, "_is_readonly_kaggle_path", lambda p: p is not None)
    before_inv = inv_calls[0]
    vers = inventory_versions(cfg, [str(ds_dir)])
    assert vers[str(ds_dir)] == rows[0]["version"]
    assert inv_calls[0] == before_inv, "Read-only cached dataset must reuse version without re-walking!"


def test_core_plan_and_worker_env():
    from src.config import core_plan, worker_cpu_count, worker_env
    plan = core_plan()
    assert plan["total"] >= 1
    assert isinstance(plan["worker_cores"], list) and len(plan["worker_cores"]) >= 1
    assert worker_cpu_count() >= 1
    env = worker_env(world=2)
    assert int(env["OMP_NUM_THREADS"]) >= 1
    assert int(env["MKL_NUM_THREADS"]) >= 1


def test_secret_scanner_retries_kaggle_client_while_hf_is_one_shot(monkeypatch):
    import sys
    from types import SimpleNamespace
    from src.control import secrets_scanner as ss

    ss.reset_secret_cache()
    monkeypatch.delenv("KAGGLE_USERNAME", raising=False)
    monkeypatch.delenv("KAGGLE_KEY", raising=False)
    monkeypatch.delenv("HF_TOKEN", raising=False)

    attempts = [0]
    class FlakyClient:
        def __init__(self):
            attempts[0] += 1
            if attempts[0] == 1:
                raise RuntimeError("transient secrets outage")
        def get_secret(self, name):
            if name == "KAGGLE_USERNAME":
                return "alice"
            if name == "KAGGLE_KEY":
                return "KGAT_supersecret"
            if name == "HF_TOKEN":
                return "hf_should_not_rescan"
            raise KeyError("not found")

    monkeypatch.setitem(sys.modules, "kaggle_secrets", SimpleNamespace(UserSecretsClient=FlakyClient))
    # First call fails -> HF one-time latch engages; Kaggle API can still be explicitly refreshed.
    r1 = ss.scan_hf_secrets(_use_kaggle=True, force_refresh=False)
    assert r1["configured"] is False
    assert ss.secret_diagnostics()["hf_scan_done"] is True
    assert "transient secrets outage" in ss.secret_diagnostics()["client_error"]
    # Explicit force_refresh retries Kaggle client, NEVER rescans HF_TOKEN after initial check!
    r2 = ss.scan_kaggle_secrets(_use_kaggle=True, force_refresh=True)
    assert r2["configured"] is True
    assert r2["username"] == "alice"
    assert ss.scan_hf_secrets(_use_kaggle=True, force_refresh=True)["configured"] is False
    assert attempts[0] == 2
    assert "KGAT_supersecret" not in str(ss.secret_diagnostics())
    ss.reset_secret_cache()


def test_dataset_names_skips_parent_of_preset(tmp_path):
    from src.config import load_config
    from src.control.controller import Controller

    parent = tmp_path / "image-dataset"
    child = parent / "train2014"
    other = tmp_path / "other-dataset"
    child.mkdir(parents=True)
    other.mkdir(parents=True)
    cfg = load_config(tiny=True, overrides={
        "storage": {"scratch_dir": str(tmp_path / "scratch")},
        "data": {"sources": [str(child)], "input_root": str(tmp_path)},
    })
    ctrl = Controller(cfg)
    try:
        names = ctrl.dataset_names(discover_fn=lambda: [str(parent), str(other)])
        assert str(child) in names
        assert str(other) in names
        assert str(parent) not in names, "Parent mount must not duplicate configured child preset!"
    finally:
        ctrl.shutdown()








def test_manual_kaggle_secrets_known_aliases_custom_and_no_leak(tmp_path, monkeypatch):
    import os
    import sys
    from src.control import backup as backup_mod
    from src.control import controller as ctrl_mod
    from src.control import hf_sync as hf_mod
    from src.control import secrets_scanner as ss

    dummy_hf_tok = "hf_ManualSecToken_888"
    dummy_kg_user = "dummy-kg-user"
    dummy_kg_tok = "KGAT_dummy_manual_token_123456"
    dummy_custom_val = "DummyCustomSecret!77"

    class _MiniFakeHfApi:
        def whoami(self, *, token: str):
            if token != dummy_hf_tok:
                raise RuntimeError("401 Unauthorized")
            return {"name": "manual-hf", "type": "user"}
        def create_repo(self, **kw): pass
        def repo_info(self, **kw): return SimpleNamespace(private=True, siblings=[], usedStorage=0)
        def list_repo_tree(self, **kw): return []

    fake_hf = _MiniFakeHfApi()
    monkeypatch.setattr(ctrl_mod, "HfSync", lambda *a, **kw: hf_mod.HfSync(*a, api=fake_hf, **kw))

    ss.reset_secret_cache()
    for k in ("HF_TOKEN", "HF_REPO_ID", "KAGGLE_USERNAME", "KAGGLE_KEY", "KAGGLE_API_TOKEN", "CUSTOM_TEST_SECRET"):
        monkeypatch.delenv(k, raising=False)

    class _RateLimitedClient:
        def get_secret(self, _name: str) -> str:
            raise RuntimeError("429 Too Many Requests: rate limit exceeded")

    monkeypatch.setattr(ss, "_KAGGLE_CLIENT_CACHE", _RateLimitedClient())
    ss.refresh_live_secrets(force=True)

    seen_env_in_auth = {}

    class _FakeKaggleApi:
        CONFIG_NAME_USER = "username"

        def authenticate(self):
            seen_env_in_auth["KAGGLE_API_TOKEN"] = os.environ.get("KAGGLE_API_TOKEN")
            seen_env_in_auth["KAGGLE_USERNAME"] = os.environ.get("KAGGLE_USERNAME")

        def get_config_value(self, _k):
            return dummy_kg_user

        def dataset_list(self, mine=True, page_size=1):
            return []

    monkeypatch.setitem(sys.modules, "kaggle", SimpleNamespace())
    monkeypatch.setitem(sys.modules, "kaggle.api", SimpleNamespace())
    monkeypatch.setitem(sys.modules, "kaggle.api.kaggle_api_extended", SimpleNamespace(KaggleApi=_FakeKaggleApi))

    c = load_config(tiny=True, overrides={"storage": {"scratch_dir": str(tmp_path), "backup": "none"}})
    try:
        with TestClient(create_app(c, "tok-ms")) as client:
            client.get("/?token=tok-ms")

            # Alias "HuggingFace Token" -> HUGGINGFACE_TOKEN -> HF_TOKEN connects private repo immediately!
            r1 = client.post("/api/secrets/manual", json={"name": "HUGGINGFACE_TOKEN", "value": f"  {dummy_hf_tok}  "})
            assert r1.status_code == 200 and r1.json()["canonical_key"] == "HF_TOKEN"
            assert r1.json()["hf"]["connected"] is True
            assert r1.json()["hf"]["auth_source"] == "manual_secrets"

            # Manual Kaggle API credentials verify via scoped temporary env, leaving os.environ clean afterward.
            r3 = client.post("/api/secrets/manual", json={"name": "KAGGLE_USERNAME", "value": dummy_kg_user})
            assert r3.status_code == 200 and r3.json()["kaggle_guard"]["api_verified"] is False
            r4 = client.post("/api/secrets/manual", json={"name": "Kaggle key", "value": dummy_kg_tok})
            assert r4.status_code == 200
            r4_doc = r4.json()
            assert r4_doc["canonical_key"] == "KAGGLE_KEY"
            assert r4_doc["kaggle_guard"]["api_verified"] is True
            assert r4_doc["kaggle_guard"]["manual_api_active"] is True
            assert seen_env_in_auth["KAGGLE_API_TOKEN"] == dummy_kg_tok
            assert seen_env_in_auth["KAGGLE_USERNAME"] == dummy_kg_user
            assert os.environ.get("KAGGLE_API_TOKEN") is None
            assert os.environ.get("KAGGLE_KEY") is None
            assert os.environ.get("KAGGLE_USERNAME") is None

            r5 = client.post("/api/secrets/manual", json={"name": "CUSTOM_TEST_SECRET", "value": dummy_custom_val})
            assert r5.status_code == 200
            assert r5.json()["canonical_key"] is None and r5.json()["is_known"] is False
            assert ss.read_secret("CUSTOM_TEST_SECRET") == dummy_custom_val
            assert os.environ.get("CUSTOM_TEST_SECRET") is None

            assert dummy_custom_val not in ss.scrub_secrets(f"boom {dummy_custom_val}")
            assert dummy_custom_val not in backup_mod.scrub(f"boom {dummy_custom_val}")
            assert dummy_hf_tok not in backup_mod.scrub(f"err {dummy_hf_tok}")

            ss.refresh_live_secrets(force=True)
            assert ss.read_secret("CUSTOM_TEST_SECRET") == dummy_custom_val
            assert ss.scan_hf_secrets(_use_kaggle=False)["configured"] is True
            ss.load_secrets_into_env(_use_kaggle=False)
            assert os.environ.get("KAGGLE_API_TOKEN") is None
            assert os.environ.get("HF_TOKEN") is None
            assert os.environ.get("CUSTOM_TEST_SECRET") is None

            blobs = [
                json.dumps(r1.json()), json.dumps(r3.json()), json.dumps(r4_doc), json.dumps(r5.json()),
                json.dumps(client.get("/api/secrets/manual").json()),
                json.dumps(client.get("/api/hf/status").json()),
                json.dumps(client.get("/api/kaggle/status").json()),
                json.dumps(client.get("/api/status").json()),
            ]
            for secret_val in (dummy_hf_tok, dummy_kg_tok, dummy_custom_val):
                for b in blobs:
                    assert secret_val not in b
                for disk_file in tmp_path.rglob("*"):
                    if disk_file.is_file() and disk_file.suffix in (".json", ".log", ".txt", ".yaml", ".yml"):
                        assert secret_val not in disk_file.read_text(encoding="utf-8", errors="ignore")

            diag = client.get("/api/secrets/manual").json()["secret_diag"]
            assert "CUSTOM_TEST_SECRET" in diag["manual_custom_names"]
            assert "HUGGINGFACE_TOKEN" in diag["manual_names"]
            assert "HF_TOKEN" not in diag["failed_names"]
            assert "KAGGLE_KEY" not in diag["failed_names"]

            d1 = client.post("/api/secrets/manual/delete", json={"name": "HF_TOKEN"})
            assert d1.status_code == 200 and d1.json()["removed"] is True
            assert d1.json()["hf"]["connected"] is False
            assert ss.read_secret("CUSTOM_TEST_SECRET") == dummy_custom_val

            d2 = client.post("/api/secrets/manual/delete", json={"name": "KAGGLE_KEY"})
            assert d2.status_code == 200 and d2.json()["kaggle_guard"]["api_verified"] is False

            cl = client.post("/api/secrets/manual/clear", json={})
            assert cl.status_code == 200 and cl.json()["cleared"] >= 2
            assert cl.json()["manual_secrets"] == []
            assert ss.read_secret("CUSTOM_TEST_SECRET") == ""

            assert client.post("/api/secrets/manual", json={"name": "CUSTOM_TEST_SECRET", "value": dummy_custom_val}).status_code == 200
            assert ss.read_secret("CUSTOM_TEST_SECRET") == dummy_custom_val
        assert ss.read_secret("CUSTOM_TEST_SECRET") == ""

        monkeypatch.setenv("HF_TOKEN", dummy_hf_tok)
        hf_env = ss.scan_hf_secrets(_use_kaggle=False)
        assert hf_env["configured"] is True and hf_env["sources"]["HF_TOKEN"]["source"] == "env"
    finally:
        ss.reset_secret_cache()


def test_manual_kaggle_secrets_restrictions_validation_rate_limit_and_ui(tmp_path, monkeypatch):
    from src.control import secrets_scanner as ss

    dummy_val = "DummyRestrictedVal!55"
    ss.reset_secret_cache()
    c = load_config(tiny=True, overrides={"storage": {"scratch_dir": str(tmp_path), "backup": "none"}})
    try:
        with TestClient(create_app(c, "tok-ssec")) as client:
            # Unauthenticated rejected (401).
            assert client.post("/api/secrets/manual", json={"name": "MY_KEY", "value": dummy_val}).status_code == 401
            assert client.get("/api/secrets/manual").status_code == 401

            client.get("/?token=tok-ssec")

            # Non-JSON rejected (415).
            assert client.post(
                "/api/secrets/manual",
                content=f"name=MY_KEY&value={dummy_val}",
                headers={"Content-Type": "application/x-www-form-urlencoded"},
            ).status_code == 415

            # Cross-origin, null origin, and loopback-to-non-loopback Host rejected (403).
            for path, payload in (
                ("/api/secrets/manual", {"name": "MY_KEY", "value": dummy_val}),
                ("/api/secrets/manual/delete", {"name": "MY_KEY"}),
                ("/api/secrets/manual/clear", {}),
            ):
                assert client.post(path, json=payload, headers={"Origin": "https://evil.example"}).status_code == 403
                assert client.post(path, json=payload, headers={"Origin": "null"}).status_code == 403
                assert client.post(
                    path, json=payload, headers={"Origin": "http://127.0.0.1:9999", "Host": "demo.trycloudflare.com"},
                ).status_code == 403

            # Invalid names / blank / multiline values rejected without echoing dummy value (400/422).
            for bad_body in (
                {"name": "123_BAD", "value": dummy_val},
                {"name": "BAD\nNAME", "value": dummy_val},
                {"name": "GOOD_NAME", "value": "   "},
                {"name": "GOOD_NAME", "value": f"line1\n{dummy_val}"},
            ):
                resp = client.post("/api/secrets/manual", json=bad_body)
                assert resp.status_code in (400, 422)
                assert dummy_val not in resp.text

            # Rate limit: 30 updates allowed in 60s, 31st returns 429 without echoing dummy value.
            for i in range(30):
                ok = client.post("/api/secrets/manual", json={"name": f"CUSTOM_{i}", "value": dummy_val})
                assert ok.status_code == 200
            lim = client.post("/api/secrets/manual", json={"name": "CUSTOM_0", "value": dummy_val})
            assert lim.status_code == 429 and dummy_val not in lim.text

            # Verify max 32 manual entries cap (direct helper check after resetting window).
            ss.reset_secret_cache()
            for i in range(30):
                ss.set_manual_secret(f"CAP_{i}", dummy_val)
            ss._manual_attempts.clear()
            ss.set_manual_secret("CAP_30", dummy_val)
            ss.set_manual_secret("CAP_31", dummy_val)
            with pytest.raises(ValueError, match="Maximum"):
                ss.set_manual_secret("CAP_32", dummy_val)
            # Updating an existing key still works at the cap.
            ss.set_manual_secret("CAP_0", "UpdatedDummy!2")
            assert ss.read_secret("CAP_0") == "UpdatedDummy!2"

        html = (Path(__file__).resolve().parents[1] / "web/index.html").read_text(encoding="utf-8")
        for required in (
            'id="secretManualForm" autocomplete="off"',
            'id="secretManualName"',
            'id="secretManualValue" type="password" autocomplete="new-password"',
            'id="secretManualSaveBtn"',
            'id="secretManualClearAllBtn"',
            'id="manualSecretList"',
            '$("secretManualValue").value=""',
            'action("secrets/manual",{name,value})',
            "secrets/manual/delete",
            "secrets/manual/clear",
            "manual (memory)",
        ):
            assert required in html, f"Missing expected manual secrets UI safeguard: {required}"
        assert "console.log" not in html
    finally:
        ss.reset_secret_cache()


def test_sc_hfr_latent_disables_autocast_for_loss_math_and_lerp(monkeypatch):
    import torch.nn.functional as F
    from src.model import flow as flow_mod

    # Simulate CUDA FP16 autocast behavior on CPU: if F.conv2d is called while autocast
    # is active outside the DiT forward pass, return Half (float16) to reproduce
    # Kaggle's exact torch.lerp crash.
    real_conv2d = F.conv2d
    in_net = {"active": False}
    loss_conv_calls = []
    net_conv_calls = []

    def fake_autocast_conv2d(inp, weight, *args, **kwargs):
        out = real_conv2d(inp, weight, *args, **kwargs)
        active = bool(torch.is_autocast_enabled("cpu"))
        if in_net["active"]:
            net_conv_calls.append((active, out.dtype))
            return out
        loss_conv_calls.append((active, out.dtype))
        return out.half() if active else out

    monkeypatch.setattr(F, "conv2d", fake_autocast_conv2d)

    saw_net_autocast = []
    net = build_dit({"width": 32, "depth": 1, "heads": 2, "patch": 2, "text_dim": 16, "latent": 8,
                     "adaln_single": True, "fused_qkv": True, "registers": 2, "pad_text_mult": 8})
    orig_fwd = net.forward

    def spy_fwd(*args, **kwargs):
        saw_net_autocast.append(bool(torch.is_autocast_enabled("cpu")))
        in_net["active"] = True
        try:
            return orig_fwd(*args, **kwargs)
        finally:
            in_net["active"] = False

    monkeypatch.setattr(net, "forward", spy_fwd)

    z = torch.randn(2, 4, 8, 8, dtype=torch.float32)
    h = torch.randn(2, 6, 16, dtype=torch.float32)
    m = torch.ones(2, 6, dtype=torch.bool)
    cal = SCHFRCalibration(z.device)

    for alpha in (0.0, 0.5, 1.0):
        loss_conv_calls.clear()
        net_conv_calls.clear()
        saw_net_autocast.clear()
        with torch.autocast("cpu", dtype=torch.bfloat16):
            loss, parts = flow_mod.flow_losses(
                net, z, h, m, t=torch.tensor([0.2, 0.5]), loss_type="sc_hfr_latent", min_snr_gamma=5.0, time_shift=2.0,
                schfr_cal=cal, curriculum_alpha=alpha, progress=0.0, self_correct=True,
                direction_weight=0.1,
            )
        assert torch.isfinite(loss) and loss.dtype == torch.float32 and torch.isfinite(parts["mse"])
        assert loss_conv_calls and all(not active and dt == torch.float32 for active, dt in loss_conv_calls), f"loss conv2d ran in autocast: {loss_conv_calls}"
        assert net_conv_calls and all(active for active, _dt in net_conv_calls), f"DiT patch_embed lost autocast: {net_conv_calls}"
        assert saw_net_autocast == [True, True], f"DiT forward & self-correction should retain caller autocast: {saw_net_autocast}"
        loss.backward()
        net.zero_grad(set_to_none=True)

    # Also verify direct metrics calls disable autocast.
    loss_conv_calls.clear()
    with torch.autocast("cpu", dtype=torch.bfloat16):
        sc, er = ssim_2pass_components(torch.rand(2, 4, 8, 8), torch.rand(2, 4, 8, 8), k=5, sigma=1.0)
        ff = reflect16_fft_loss(torch.rand(2, 4, 8, 8), torch.rand(2, 4, 8, 8))
    assert sc.dtype == torch.float32 and er.dtype == torch.float32 and ff.dtype == torch.float32
    assert loss_conv_calls and all(not active and dt == torch.float32 for active, dt in loss_conv_calls)
