"""Tests for Full Research Report upgrades, 3-tier captions, single-model projects, Google Drive OAuth sync, and API."""
from __future__ import annotations

import json
import math
from pathlib import Path
from unittest.mock import MagicMock

import httpx
import numpy as np
import pytest
import torch
from fastapi.testclient import TestClient
from PIL import Image

from src.config import load_config, read_json
from src.control.gdrive import GoogleDriveSync
from src.control.projects import ProjectStore
from src.data.coordinator import coordinate
from src.data.shards import ShardStore, pack_embeddings, save_empty_embedding
from src.data.verify import verify_run
from src.data.worker import build_caption_tiers, process_unit
from src.metrics import compute_cqi, compute_latent_cqi, reflect16_fft_loss, ssim_2pass_components
from src.model.dit import RMSNorm, build_dit
from src.model.flow import flow_losses, min_snr_weight, sd3_time_shift
from src.model.sample import sample_latents
from src.server.api import create_app
from src.tiny import TinyCaptioner, TinyTextEncoder, TinyVAE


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
    h = torch.randn(2, 5, 32)  # not a multiple of 8 -> tests pad_text_mult=8
    m = torch.ones(2, 5, dtype=torch.bool)
    out = net(x, t, h, m)
    assert out.shape == x.shape and torch.isfinite(out).all()

    # Large amplitude stress test: RMSNorm FP32 accumulation must not overflow to 0 or NaN.
    rn = RMSNorm(64)
    big = torch.full((2, 16, 64), 300.0, dtype=torch.float16)
    y = rn(big)
    assert torch.isfinite(y).all() and y.abs().max().item() > 0.1


def test_research_losses_time_shift_and_min_snr():
    t = torch.tensor([0.0, 0.25, 0.5, 0.75, 1.0])
    shifted = sd3_time_shift(t, 3.0)
    assert shifted[0].item() == pytest.approx(1e-3)
    assert shifted[-1].item() == pytest.approx(0.999)
    assert shifted[2].item() > 0.5  # more weight on noisier timesteps

    w = min_snr_weight(torch.tensor([0.5]), gamma=5.0)
    assert w.item() > 0 and torch.isfinite(w).all()

    net = build_dit({"width": 32, "depth": 1, "heads": 2, "patch": 2, "text_dim": 16, "latent": 4,
                     "adaln_single": True, "fused_qkv": True, "registers": 2, "pad_text_mult": 8})
    z = torch.randn(2, 4, 4, 4)
    h = torch.randn(2, 6, 16)
    m = torch.ones(2, 6, dtype=torch.bool)
    for ltype in ("mse", "l3_dual_space", "l6_norm_adaptive"):
        loss, parts = flow_losses(net, z, h, m, loss_type=ltype, min_snr_gamma=5.0, time_shift=2.0)
        assert torch.isfinite(loss) and loss.item() > 0 and "mse" in parts
        loss.backward()
        net.zero_grad(set_to_none=True)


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
    assert calls["n"] == 5 * 2 and torch.isfinite(z1).all()  # K1: single pass!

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


def test_three_tier_captions_and_k3_frozen_split(tmp_path):
    s, m, l = build_caption_tiers("A red sports car parked along a winding coastal highway at sunset. Waves crash below the cliffs.")
    assert s and m and l
    assert len(s.split()) <= 4 and "car" in s.lower()
    assert len(s) <= len(m) <= len(l)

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
    assert manifest["three_tier_captions"] is True
    assert manifest["split_seed"] == 777
    assert manifest["image_size"] == c["data"]["image_size"]

    # Check shard contains all 3 tiers and ShardStore serves them.
    store = ShardStore(data_dir, manifest)
    first_item = manifest["train_items"][0]
    assert store.has_medium(first_item["shard"])
    for tier in ("short", "medium", "long"):
        rec = store.get_item(first_item["shard"], first_item["row"], caption_tier=tier)
        assert rec["emb"].ndim == 2 and torch.isfinite(rec["emb"]).all()
    store.close()

    # pairs.json holds 5-tuples [id, long, source, medium, short].
    pairs = read_json(data_dir / "pairs" / "pairs.json", [])
    assert pairs and len(pairs[0]) == 5


def test_project_store_single_model_rule(tmp_path):
    ps = ProjectStore(tmp_path)
    p = ps.create_project("Cars 256", image_size=256, loss_type="l3_dual_space")
    mdir = ps.model_dir(p["id"])
    ckpt1 = mdir / "checkpoints" / "step-000000100.pt"
    ckpt2 = mdir / "checkpoints" / "step-000000200.pt"
    ckpt1.write_bytes(b"weights-v1")
    ckpt2.write_bytes(b"weights-v2")
    v1 = ps.register_version(p["id"], ckpt1, step=100, metrics={"loss": 0.5})
    v2 = ps.register_version(p["id"], ckpt2, step=200, metrics={"loss": 0.3})
    assert v1["label"] == "v0001" and v2["label"] == "v0002"
    vers = ps.list_versions(p["id"])
    assert [v["version"] for v in vers] == [2, 1]  # append-only, newest first


def test_gdrive_oauth_append_only_and_recovery(tmp_path):
    uploaded: dict[str, dict] = {}
    calls: list[tuple[str, str]] = []
    meta_by_id: dict[str, dict] = {}
    seq = {"id": 0}

    def handler(request: httpx.Request) -> httpx.Response:
        calls.append((request.method, str(request.url)))
        assert request.method != "DELETE", "Google Drive sync MUST NEVER delete old versions!"
        url = str(request.url)
        if request.method == "POST" and "oauth2.googleapis.com/token" in url:
            return httpx.Response(200, json={"access_token": "ya29.fake-token-123", "refresh_token": "1//fake-refresh-456", "expires_in": 3600})
        if request.method == "GET" and "userinfo" in url:
            return httpx.Response(200, json={"email": "owner@example.com"})
        if request.method == "GET" and "/drive/v3/files" in url and "alt=media" not in url:
            q = request.url.params.get("q", "")
            if "mimeType = 'application/vnd.google-apps.folder'" in q:
                return httpx.Response(200, json={"files": []})
            files = [
                {"id": fid, "name": m["name"], "size": str(len(uploaded[fid])), "appProperties": m.get("appProperties", {})}
                for fid, m in meta_by_id.items()
            ]
            return httpx.Response(200, json={"files": files})
        if request.method == "POST" and "/drive/v3/files" in url and "uploadType=resumable" not in url:
            seq["id"] += 1
            return httpx.Response(200, json={"id": f"folder-{seq['id']}"})
        if request.method == "POST" and "uploadType=resumable" in url:
            body = json.loads(request.content.decode())
            seq["id"] += 1
            fid = f"file-{seq['id']}"
            meta_by_id[fid] = body
            uploaded[fid] = b""
            return httpx.Response(200, headers={"Location": f"https://upload.example.test/{fid}"})
        if request.method == "PUT" and "upload.example.test/" in url:
            fid = url.rsplit("/", 1)[-1]
            uploaded[fid] += request.content
            return httpx.Response(200, json={"id": fid, "name": meta_by_id[fid]["name"], "size": str(len(uploaded[fid]))})
        if request.method == "GET" and "alt=media" in url:
            fid = url.split("/files/")[1].split("?")[0]
            # Deliberately corrupt v2 payload to verify fallback to v1!
            if meta_by_id[fid]["name"].startswith("v0002"):
                return httpx.Response(200, content=b"corrupted-bytes")
            return httpx.Response(200, content=uploaded[fid])
        return httpx.Response(404)

    client = httpx.Client(transport=httpx.MockTransport(handler))
    gd = GoogleDriveSync(tmp_path, http_client=client)
    pub = gd.save_config(client_id="12345.apps.googleusercontent.com", client_secret="super-secret-xyz")
    assert pub["configured"] and pub["has_secret"]
    assert "super-secret-xyz" not in json.dumps(pub)

    auth = gd.build_auth_url()
    assert "code_challenge_method=S256" in auth["url"] and "drive.file" in auth["url"]
    connected = gd.exchange_code("fake-auth-code", state=auth["state"])
    assert connected["connected"] and connected["email"] == "owner@example.com"
    assert "ya29" not in json.dumps(connected) and "1//fake" not in json.dumps(connected)

    f1 = tmp_path / "ckpt1.pt"
    f2 = tmp_path / "ckpt2.pt"
    f1.write_bytes(b"valid-v1-checkpoint-data")
    f2.write_bytes(b"valid-v2-checkpoint-data")
    m1 = gd.upload_model_version("demo-proj", f1, version=1, step=100)
    m2 = gd.upload_model_version("demo-proj", f2, version=2, step=200)
    assert m1["filename"] == "v0001_step-000000100.pt"
    assert m2["filename"] == "v0002_step-000000200.pt"

    # Recovery sees v2 first, detects SHA-256 corruption, and safely falls back to v1!
    dest = tmp_path / "recovered"
    restored = gd.restore_latest_version("demo-proj", dest)
    assert restored is not None and restored["version"] == 1 and restored["step"] == 100
    assert (dest / "last.pt").read_bytes() == b"valid-v1-checkpoint-data"
    assert all(method != "DELETE" for method, _ in calls)


def test_projects_gdrive_and_models_api(tmp_path):
    c = load_config(tiny=True, overrides={"storage": {"scratch_dir": str(tmp_path), "backup": "none"}})
    app = create_app(c, "tok-123")
    with TestClient(app) as client:
        client.get("/?token=tok-123")
        r = client.post("/api/projects", json={"name": "Lab Project", "image_size": 32, "loss_type": "l3_dual_space"})
        assert r.status_code == 200
        proj = r.json()
        assert proj["image_size"] == 32

        plist = client.get("/api/projects").json()
        assert plist["active_id"] == proj["id"]

        cfg = client.post("/api/gdrive/config", json={"client_id": "abc.apps.googleusercontent.com", "client_secret": "hide-me"})
        assert cfg.status_code == 200 and "hide-me" not in cfg.text

        st = client.get("/api/status").json()
        assert st["project"]["id"] == proj["id"]
        assert st["gdrive"]["configured"] is True
        assert "hide-me" not in json.dumps(st)

        # Checkpoint download path traversal protection.
        bad = client.get(f"/api/projects/{proj['id']}/checkpoints/..%2Fsecret.pt/download")
        assert bad.status_code == 404

        models = client.get("/api/models").json()
        assert "models" in models and "versions" in models
