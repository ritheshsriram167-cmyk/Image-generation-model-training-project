"""Tests for Full Research Report upgrades, SC-HFR latent, 3-tier captions, fresh random subsets,
Kaggle Secrets scanner, pure-Python MEGA v1/v2 encrypted sync, Kaggle 3h Guard, and API/UI."""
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
from src.control.mega_sync import (
    MegaClient,
    MegaSync,
    _a32_to_base64,
    _a32_to_str,
    _aes_ecb_encrypt,
    _b64_url_encode,
    _decrypt_key,
    _enc_attr,
    _encrypt_key,
    _prepare_key_v1,
    _str_to_a32,
    _stringhash_v1,
)
from src.control.projects import ProjectStore
from src.control.secrets_scanner import (
    load_secrets_into_env,
    mask_email,
    public_secret_report,
    scan_kaggle_secrets,
    scan_mega_secrets,
)
from src.data.catalog import make_plan, sampled_rows, scan_source
from src.data.coordinator import coordinate
from src.data.shards import ShardStore
from src.data.verify import verify_run
from src.data.worker import build_caption_tiers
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


def _make_fake_mega_server(email: str, password: str, *, mode: str = "v2", used: int = 1234567, total: int = 20 * 1024**3, corrupt_v2_download: bool = False):
    """In-memory MEGA JSON-RPC server implementing real AES-ECB/CBC/CTR crypto for tests."""
    master_key = (0x11223344, 0x55667788, 0x99AABBCC, 0xDDEEFF00)
    salt = secrets.token_bytes(16)
    if mode == "v2":
        pbkdf2 = hashlib.pbkdf2_hmac("sha512", password.encode("utf-8"), salt, 100_000, dklen=32)
        pw_aes = _str_to_a32(pbkdf2[:16])
        expected_uh = _b64_url_encode(pbkdf2[16:])
    else:
        pw_aes = _prepare_key_v1(_str_to_a32(password.encode("utf-8")))
        expected_uh = _stringhash_v1(email.lower(), pw_aes)

    raw_sid_prefix = secrets.token_bytes(16)
    valid_tsid = _b64_url_encode(raw_sid_prefix + _a32_to_str(_encrypt_key(_str_to_a32(raw_sid_prefix), master_key)))
    enc_master = _a32_to_base64(_encrypt_key(master_key, pw_aes))
    user_handle = "user001"
    nodes: list[dict] = [{"h": "root0001", "p": "", "t": 2, "u": user_handle, "ts": 1}]
    uploads: dict[str, bytearray] = {}
    node_bytes: dict[str, bytes] = {}
    node_names_by_id: dict[str, str] = {}
    deleted_names: list[str] = []
    seq = {"n": 0}
    calls: list[tuple[str, str]] = []

    def handler(request: httpx.Request) -> httpx.Response:
        calls.append((request.method, str(request.url)))
        url = str(request.url)
        if "/upload/" in url:
            uid, offset_s = url.split("/upload/", 1)[1].split("/", 1)
            off = int(offset_s)
            buf = uploads.setdefault(uid, bytearray())
            chunk = request.content
            if off == len(buf):
                buf.extend(chunk)
            else:
                buf[off : off + len(chunk)] = chunk
            return httpx.Response(200, text=f"up-{uid}")
        if "/download/" in url:
            nid = url.split("/download/", 1)[1]
            data = bytes(node_bytes.get(nid, b""))
            fname = node_names_by_id.get(nid, "")
            if corrupt_v2_download and fname.startswith("v0002_step-") and fname.endswith(".pt"):
                arr = bytearray(data)
                if arr:
                    arr[0] ^= 0xFF
                data = bytes(arr)
            return httpx.Response(200, content=data)
        if "/cs" in url and request.method == "POST":
            payload = json.loads(request.content.decode("utf-8"))[0]
            act = payload.get("a")
            if act == "us0":
                return httpx.Response(200, json=[{"s": _b64_url_encode(salt)} if mode == "v2" else {}])
            if act == "us":
                if payload.get("user") != email.lower() or payload.get("uh") != expected_uh:
                    return httpx.Response(200, json=[-9])
                return httpx.Response(200, json=[{"k": enc_master, "tsid": valid_tsid, "u": user_handle}])
            if act == "uq":
                return httpx.Response(200, json=[{"cstrg": used, "mstrg": total}])
            if act == "f":
                return httpx.Response(200, json=[{"f": list(nodes)}])
            if act == "u":
                seq["n"] += 1
                uid = f"u{seq['n']}"
                uploads[uid] = bytearray()
                return httpx.Response(200, json=[{"p": f"https://upload.mega.test/upload/{uid}"}])
            if act == "p":
                parent = payload["t"]
                created = []
                for entry in payload["n"]:
                    seq["n"] += 1
                    nh = f"node{seq['n']:04d}"
                    raw_h = str(entry["h"])
                    data_bytes = b""
                    if raw_h.startswith("up-"):
                        data_bytes = bytes(uploads.pop(raw_h[3:], bytearray()))
                        node_bytes[nh] = data_bytes
                    rec = {
                        "h": nh,
                        "p": parent,
                        "t": entry["t"],
                        "a": entry["a"],
                        "k": f"{user_handle}:{entry['k']}",
                        "u": user_handle,
                        "s": len(data_bytes),
                        "ts": 100 + seq["n"],
                    }
                    # Track file name solely for corrupt-download simulation.
                    try:
                        from src.control.mega_sync import _b64_url_decode, _base64_to_a32, _dec_attr
                        rk = _decrypt_key(_base64_to_a32(entry["k"]), master_key)
                        ak = (rk[0] ^ rk[4], rk[1] ^ rk[5], rk[2] ^ rk[6], rk[3] ^ rk[7]) if entry["t"] == 0 and len(rk) >= 8 else rk[:4]
                        attr = _dec_attr(_b64_url_decode(entry["a"]), ak)
                        if attr and attr.get("n"):
                            node_names_by_id[nh] = attr["n"]
                    except Exception:
                        pass
                    nodes.append(rec)
                    created.append(rec)
                return httpx.Response(200, json=[{"f": created}])
            if act == "g":
                nid = payload["n"]
                data = node_bytes.get(nid, b"")
                return httpx.Response(200, json=[{"g": f"https://dl.mega.test/download/{nid}", "s": len(data)}])
            if act == "d":
                nid = payload["n"]
                deleted_names.append(node_names_by_id.get(nid, nid))
                nodes[:] = [rec for rec in nodes if rec["h"] != nid]
                node_bytes.pop(nid, None)
                return httpx.Response(200, json=[0])
        return httpx.Response(404)

    return httpx.Client(transport=httpx.MockTransport(handler)), calls, node_names_by_id, deleted_names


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
    for ltype in ("mse", "l3_dual_space", "l6_norm_adaptive", "sc_hfr_latent"):
        cal = SCHFRCalibration(z.device) if ltype == "sc_hfr_latent" else None
        loss, parts = flow_losses(
            net, z, h, m, loss_type=ltype, min_snr_gamma=5.0, time_shift=2.0,
            schfr_cal=cal, curriculum_alpha=0.5, progress=0.4,
            self_correct=(ltype == "sc_hfr_latent"),
        )
        assert torch.isfinite(loss) and loss.item() > 0 and "mse" in parts
        loss.backward()
        net.zero_grad(set_to_none=True)
        if cal is not None:
            cal.commit(curriculum_alpha=0.5)
            d = cal.to_dict()
            assert d["updates"] == 1 and len(d["bin_errors"]) == 16
            t_draw = cal.sample_timesteps(4, shift=1.0)
            assert t_draw.shape == (4,) and torch.isfinite(t_draw).all()
            cal2 = SCHFRCalibration(z.device, saved=d)
            assert cal2.updates == 1 and torch.allclose(cal2.bin_errors, cal.bin_errors, atol=1e-4)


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

    store = ShardStore(data_dir, manifest)
    first_item = manifest["train_items"][0]
    assert store.has_medium(first_item["shard"])
    for tier in ("short", "medium", "long"):
        rec = store.get_item(first_item["shard"], first_item["row"], caption_tier=tier)
        assert rec["emb"].ndim == 2 and torch.isfinite(rec["emb"]).all()
    store.close()

    pairs = read_json(data_dir / "pairs" / "pairs.json", [])
    assert pairs and len(pairs[0]) == 5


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
        "mega_folder_id": "node0099",
        "updated_at": 500.0,
        "versions": [{"version": 3, "step": 300, "name": "v0003_step-000000300.pt", "size_bytes": 1234, "sha256": "aa" * 32, "mega_file_id": "node0100", "specs": {"cqi": 71.2}}],
    }, set_active=True)
    assert imported["mega_folder_id"] == "node0099"
    assert ps2.get_active()["id"] == "cars-256-abc123"
    assert ps2.list_versions("cars-256-abc123")[0]["metrics"]["cqi"] == 71.2


def test_secrets_scanner_and_kaggle_guard(tmp_path, monkeypatch):
    fake_kc = _FakeKaggleSecrets({
        "Mega mail": "artist@example.com",
        "Mega password": "super-secret-password-99",
        "MEGA": "CustomModelsFolder",
        "KAGGLE_USERNAME": "alice",
        "Kaggle key": "KGAT_secret_token_value",
        "NTFY_TOPIC": "my-lab-alerts",
    })
    mg = scan_mega_secrets(client=fake_kc, _use_kaggle=False)
    assert mg["configured"] is True
    assert mg["email"] == "artist@example.com"
    assert mg["folder_name"] == "CustomModelsFolder"
    assert mask_email(mg["email"]) == "ar***@example.com"

    kg = scan_kaggle_secrets(client=fake_kc, _use_kaggle=False)
    assert kg["configured"] is True and kg["username"] == "alice"

    rep = public_secret_report(client=fake_kc, _use_kaggle=False)
    dumped = json.dumps(rep)
    assert "super-secret-password-99" not in dumped
    assert "KGAT_secret_token_value" not in dumped
    assert "artist@example.com" not in dumped
    assert "Mega mail" in rep["found_names"] and "Mega password" in rep["found_names"]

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
    assert "super-secret-password-99" not in json.dumps(beacon)
    assert "KGAT_secret_token_value" not in json.dumps(beacon)
    assert beacon["event"] == "shutdown_warning" and beacon["step"] == 300


def test_mega_v2_login_upload_specs_calibration_restore_and_raw_block(tmp_path, monkeypatch):
    client_http, calls, names, deleted_names = _make_fake_mega_server("user@example.com", "MegaPass!123", mode="v2", corrupt_v2_download=True)
    monkeypatch.setenv("MEGA_EMAIL", "user@example.com")
    monkeypatch.setenv("MEGA_PASSWORD", "MegaPass!123")
    monkeypatch.setenv("MEGA_FOLDER", "MyModelVault")

    ms = MegaSync(tmp_path, http_client=client_http, use_kaggle_secrets=False)
    st = ms.auto_connect()
    assert st["connected"] is True
    assert st["email"] == "us***@example.com"
    assert st["storage"]["total_bytes"] == 20 * 1024**3
    assert st["storage"]["free_bytes"] == 20 * 1024**3 - 1234567
    assert "MegaPass!123" not in json.dumps(st)

    # Raw images and datasets must NEVER be allowed on MEGA.
    raw_img = tmp_path / "photo.png"
    raw_img.write_bytes(b"fake-png")
    with pytest.raises(ValueError):
        ms.upload_model_version("demo-proj", raw_img, version=1, step=10)

    # Upload v1 and v2 checkpoints + specs + calibration JSON + final safetensors.
    f1 = tmp_path / "ckpt1.pt"
    f2 = tmp_path / "ckpt2.pt"
    f_final = tmp_path / "image-lab-final.safetensors"
    f1.write_bytes(b"valid-v1-checkpoint-bytes-0123456789" * 100)
    f2.write_bytes(b"valid-v2-checkpoint-bytes-abcdefghij" * 100)
    f_final.write_bytes(b"final-safetensors-weights")

    m1 = ms.upload_model_version(
        "demo-proj", f1, version=1, step=100,
        specs={"cqi": 48.2, "loss": 0.41},
        calibration={"schfr": {"bins": 16, "bin_errors": [1.0] * 16, "global_error": 0.9, "updates": 100}},
        project_meta={"name": "Demo Model", "image_size": 256, "loss_type": "sc_hfr_latent"},
    )
    m2 = ms.upload_model_version(
        "demo-proj", f2, version=2, step=200,
        specs={"cqi": 62.5, "loss": 0.25},
        calibration={"schfr": {"bins": 16, "bin_errors": [0.8] * 16, "global_error": 0.7, "updates": 200}},
        project_meta={"name": "Demo Model", "image_size": 256, "loss_type": "sc_hfr_latent"},
    )
    mf = ms.upload_final_model(
        "demo-proj", f_final, model_info={"id": "abc-s200-def", "step": 200, "image_size": 256},
        specs={"cqi": 62.5}, project_meta={"name": "Demo Model", "image_size": 256},
    )
    assert m1["filename"] == "v0001_step-000000100.pt"
    assert m2["filename"] == "v0002_step-000000200.pt"
    assert mf["kind"] == "final_model"
    assert not any(n.endswith(".png") or n.endswith(".jpg") for n in names.values())
    assert deleted_names == []

    # Test permanent log + graph PNG archiving & strict blocking of dataset PNG paths.
    fake_val_png = tmp_path / "val_images" / "sample.png"
    fake_val_png.parent.mkdir(parents=True, exist_ok=True)
    Image.new("RGB", (16, 16), (10, 20, 30)).save(fake_val_png)
    with pytest.raises(ValueError):
        ms.upload_graph_image("demo-proj", fake_val_png)

    from src.train.graphs import generate_training_graphs
    graph_paths = generate_training_graphs(
        tmp_path / "eval" / "graphs",
        history={
            "step": [10, 20, 30], "loss": [1.0, 0.7, 0.5], "val": [0.9, 0.65, 0.48],
            "clip": [0.2, 0.35, 0.5], "kid": [0.05, 0.03, 0.02],
            "lr": [1e-4, 1e-4, 8e-5], "images_per_sec": [12.0, 14.5, 15.2],
            "grad_norm": [1.2, 0.9, 0.7], "data_wait_pct": [2.0, 1.5, 1.1],
        },
        stats={"step": 30, "cycle": 1, "loss": 0.5, "val": 0.48, "clip": 0.5, "loss_type": "sc_hfr_latent", "lr": 8e-5, "images_per_sec": 15.2, "grad_norm": 0.7},
        results={"step": 30, "cycle": 1, "cqi": 62.5, "l_cqi": 60.0, "prompt_top1_pct": 45.0, "prompt_top5_pct": 75.0, "real_top1_pct": 90.0, "real_top5_pct": 99.0, "sharpness_pct": 92.0, "n_eval": 10, "image_size": 256},
        project_name="Demo Model",
        post_checks=[{"name": "FP32 Weights", "status": "PASS", "detail": "ok"}],
    )
    assert len(graph_paths) == 4 and all(p.is_file() and p.stat().st_size > 1000 for p in graph_paths)
    log_file = tmp_path / "lab.log"
    log_file.write_text("step 10 loss=1.0\nstep 30 loss=0.5\n", encoding="utf-8")
    bundle = ms.upload_metrics_bundle(
        "demo-proj", tag="step-000000030", train_dir=tmp_path, log_path=log_file, graph_paths=graph_paths,
        specs={"loss_type": "sc_hfr_latent", "cqi": 62.5},
    )
    assert len(bundle["logs"]) == 1 and len(bundle["graphs"]) == 4 and len(bundle["specs"]) == 1

    # Fresh MegaSync instance discovers project & specs automatically.
    ms2 = MegaSync(tmp_path / "restart", http_client=client_http, use_kaggle_secrets=False)
    assert ms2.auto_connect()["connected"] is True
    remote_projects = ms2.scan_remote_projects()
    assert len(remote_projects) == 1
    assert remote_projects[0]["id"] == "demo-proj"
    assert remote_projects[0]["name"] == "Demo Model"
    assert remote_projects[0]["latest_version"] == 2
    assert remote_projects[0]["latest_specs"]["cqi"] == 62.5

    # v2 download is intentionally corrupted -> verifies CBC-MAC/SHA-256 & falls back to v1 + restores calibration!
    dest = tmp_path / "recovered"
    cal_out = tmp_path / "recovered" / "calibration_state.json"
    restored = ms2.restore_latest_version("demo-proj", dest, calibration_dest=cal_out)
    assert restored is not None and restored["version"] == 1 and restored["step"] == 100
    assert restored["calibration_restored"] is True
    assert (dest / "last.pt").read_bytes() == f1.read_bytes()
    assert read_json(cal_out)["schfr"]["updates"] == 100


def test_mega_rolling_ten_model_retention_preserves_permanent_logs_specs_graphs(tmp_path, monkeypatch):
    client_http, _calls, names, deleted_names = _make_fake_mega_server("keep10@example.com", "MegaPass!123", mode="v2")
    monkeypatch.setenv("MEGA_EMAIL", "keep10@example.com")
    monkeypatch.setenv("MEGA_PASSWORD", "MegaPass!123")
    monkeypatch.setenv("MEGA_FOLDER", "RollingVault")

    ms = MegaSync(tmp_path, http_client=client_http, use_kaggle_secrets=False, keep_versions=10)
    assert ms.auto_connect()["connected"] is True

    log_file = tmp_path / "lab.log"
    log_file.write_text("permanent training log\n", encoding="utf-8")
    ms.upload_training_log("proj-keep", log_file, remote_name="run_001.log")

    from src.train.graphs import generate_training_graphs
    graphs = generate_training_graphs(tmp_path / "eval" / "graphs", history={"step": [1], "loss": [0.5]})
    ms.upload_graph_image("proj-keep", graphs[0], remote_name="loss_v1.png")

    for v in range(1, 13):
        pt = tmp_path / f"ckpt_{v}.pt"
        pt.write_bytes(f"weights-version-{v:02d}".encode("utf-8") * 20)
        res = ms.upload_model_version(
            "proj-keep", pt, version=v, step=v * 100,
            specs={"loss": round(1.0 / v, 4)},
            calibration={"schfr": {"updates": v * 100}},
            project_meta={"name": "Rolling Test", "image_size": 256, "loss_type": "sc_hfr_latent"},
        )
        if v <= 10:
            assert res["pruned_versions"] == []
        elif v == 11:
            assert res["pruned_versions"] == ["v0001_step-000000100.pt"]
        elif v == 12:
            assert res["pruned_versions"] == ["v0002_step-000000200.pt"]

    # Exactly 10 model weights remain; oldest 2 deleted; logs/specs/calibration/graphs NEVER deleted!
    vers = ms.list_versions("proj-keep")
    assert [r["version"] for r in vers] == list(range(12, 2, -1))
    assert deleted_names == ["v0001_step-000000100.pt", "v0002_step-000000200.pt"]
    remaining_names = set(names.values())
    assert "run_001.log" in remaining_names
    assert "loss_v1.png" in remaining_names
    assert "v0001_step-000000100_specs.json" in remaining_names
    assert "v0001_calibration.json" in remaining_names


def test_mega_v1_account_login(tmp_path):
    client_http, _calls, _names, _deleted = _make_fake_mega_server("legacy@example.com", "OldPass123", mode="v1")
    mc = MegaClient(http_client=client_http)
    quota = mc.login("legacy@example.com", "OldPass123")
    assert quota["total_bytes"] == 20 * 1024**3 and mc.root_id == "root0001"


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


def test_projects_mega_kaggle_api_and_no_gdrive_ui(tmp_path, monkeypatch):
    monkeypatch.delenv("MEGA_EMAIL", raising=False)
    monkeypatch.delenv("MEGA_PASSWORD", raising=False)
    c = load_config(tiny=True, overrides={"storage": {"scratch_dir": str(tmp_path), "backup": "none"}})
    app = create_app(c, "tok-123")
    with TestClient(app) as client:
        client.get("/?token=tok-123")
        # Legacy Google Drive endpoints must be completely gone.
        for gone in ("/api/gdrive/status", "/api/gdrive/config", "/api/gdrive/auth-url"):
            assert client.get(gone).status_code == 404 or client.post(gone, json={}).status_code == 404

        r = client.post("/api/projects", json={"name": "Lab Project", "image_size": 32, "loss_type": "sc_hfr_latent"})
        assert r.status_code == 200
        proj = r.json()
        assert proj["image_size"] == 32 and proj["loss_type"] == "sc_hfr_latent"

        st = client.get("/api/status").json()
        assert "gdrive" not in st
        assert st["mega"]["provider"] == "mega"
        assert st["mega"]["no_raw_data_policy"] is True
        assert "kaggle_guard" in st

        assert client.get("/api/ping").status_code == 200
        assert client.get("/api/ping").json()["ok"] is True
        assert client.get("/api/health").status_code == 200
        assert client.get("/api/health").json()["server"] == "v2-stable"
        assert client.get("/api/mega/status").status_code == 200
        assert client.get("/api/kaggle/status").status_code == 200
        beacon = client.post("/api/kaggle/handoff", json={})
        assert beacon.status_code == 200 and beacon.json()["event"] == "manual_status"

        # Settings GET / POST / validation / reset to Large-Dataset Defaults
        gs = client.get("/api/settings")
        assert gs.status_code == 200
        sdoc = gs.json()
        assert sdoc["large_dataset_defaults"]["train"]["loss_type"] == "sc_hfr_latent"
        assert sdoc["large_dataset_defaults"]["train"]["lr"] == 1e-4
        assert sdoc["large_dataset_defaults"]["storage"]["mega_keep_versions"] == 10

        upd = client.post("/api/settings", json={
            "train": {"lr": 2.5e-4, "warmup_steps": 500, "time_shift": 1.5},
            "score": {"val_images": 16, "prompt_accuracy_images": 16},
            "storage": {"mega_keep_versions": 12},
        })
        assert upd.status_code == 200
        assert upd.json()["train"]["lr"] == 2.5e-4
        assert upd.json()["train"]["warmup_steps"] == 500
        assert upd.json()["storage"]["mega_keep_versions"] == 12
        assert client.get("/api/mega/status").json()["keep_versions"] == 12

        bad_set = client.post("/api/settings", json={"train": {"short_caption_ratio": 0.8, "medium_caption_ratio": 0.5}})
        assert bad_set.status_code == 409

        rst = client.post("/api/settings", json={"reset_defaults": True})
        assert rst.status_code == 200
        assert rst.json()["train"]["lr"] == 1e-4
        assert rst.json()["storage"]["mega_keep_versions"] == 10

        # Graphs endpoint path traversal protection
        assert client.get("/api/graphs/..%2Fsecret.png").status_code == 404

        # Checkpoint download path traversal protection.
        bad = client.get(f"/api/projects/{proj['id']}/checkpoints/..%2Fsecret.pt/download")
        assert bad.status_code == 404

    html = (Path(__file__).resolve().parents[1] / "web/index.html").read_text(encoding="utf-8")
    for forbidden in ("Google Drive", "Google OAuth", "driveClientId", "driveClientSecret", "Open Google Sign-In", "/api/gdrive"):
        assert forbidden not in html, f"Found leftover Google Drive UI text: {forbidden}"
    for required in (
        "MEGA Cloud Storage", "Kaggle 3-Hour Session Guard", "SC-HFR Latent",
        "Re-roll random", "randomEachTime", "tuningPanel", "postTestCard",
        "runEvalBtn", "saveSettingsBtn", "resetDefaultsBtn", "optMegaKeep",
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
    for k in ("MEGA_EMAIL", "MEGA_PASSWORD", "KAGGLE_API_TOKEN", "KAGGLE_USERNAME", "KAGGLE_KEY"):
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


def test_secret_scanner_retries_after_client_and_lookup_failure(monkeypatch):
    import sys
    from types import SimpleNamespace
    from src.control import secrets_scanner as ss

    ss.reset_secret_cache()
    monkeypatch.delenv("MEGA_EMAIL", raising=False)
    monkeypatch.delenv("MEGA_PASSWORD", raising=False)

    attempts = [0]
    class FlakyClient:
        def __init__(self):
            attempts[0] += 1
            if attempts[0] == 1:
                raise RuntimeError("transient secrets outage")
        def get_secret(self, name):
            if name == "MEGA_EMAIL":
                return "user@example.com"
            if name == "MEGA_PASSWORD":
                return "supersecretpw"
            raise KeyError("not found")

    monkeypatch.setitem(sys.modules, "kaggle_secrets", SimpleNamespace(UserSecretsClient=FlakyClient))
    # First call fails -> client is None, diagnostic recorded (no secret values).
    r1 = ss.scan_mega_secrets(_use_kaggle=True, force_refresh=False)
    assert r1["configured"] is False
    diag1 = ss.secret_diagnostics()
    assert "transient secrets outage" in diag1["client_error"]
    # Explicit force_refresh MUST retry instantiating UserSecretsClient instead of caching None forever!
    r2 = ss.scan_mega_secrets(_use_kaggle=True, force_refresh=True)
    assert r2["configured"] is True
    assert r2["email"] == "user@example.com"
    assert attempts[0] == 2
    assert "supersecretpw" not in str(ss.secret_diagnostics())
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


def test_mega_manual_connect_session_only_and_preserves_secrets_path(tmp_path, monkeypatch):
    import os
    from src.control import mega_sync as ms_mod
    from src.control import secrets_scanner as ss

    dummy_email = "manual-dummy@example.com"
    dummy_pw = "Dummy Pass! 99"
    wrong_pw = "Wrong Dummy Pass! 00"
    fake_http, _calls, _names, _deleted = _make_fake_mega_server(dummy_email, dummy_pw, mode="v2")

    ss.reset_secret_cache()
    for k in ("MEGA_EMAIL", "MEGA_PASSWORD", "MEGA", "MEGA_FOLDER"):
        monkeypatch.delenv(k, raising=False)
    monkeypatch.setenv("KAGGLE_KERNEL_RUN_TYPE", "Interactive")

    class _RateLimitedSecretsClient:
        def get_secret(self, name: str) -> str:
            raise RuntimeError("429 Too Many Requests: rate limit exceeded")

    monkeypatch.setattr(ss, "_KAGGLE_CLIENT_CACHE", _RateLimitedSecretsClient())
    ss.refresh_live_secrets(force=True)
    # Force MegaClient inside MegaSync to talk strictly to the in-memory fake MEGA server.
    real_mega_client = ms_mod.MegaClient
    monkeypatch.setattr(ms_mod, "MegaClient", lambda **_kw: real_mega_client(http_client=fake_http))

    # Avoid mutating host env or hitting real network.
    c = load_config(tiny=True, overrides={"storage": {"scratch_dir": str(tmp_path), "backup": "none"}})
    app = create_app(c, "tok-manual")
    try:
        with TestClient(app) as client:
            client.get("/?token=tok-manual")

            # Confirm Kaggle Secrets lookup failure/rate-limit is surfaced prior to manual connect.
            pre = client.get("/api/mega/status").json()
            assert pre["connected"] is False
            assert pre["manual_active"] is False
            assert pre["auth_source"] == ""

            # Wrong password must fail cleanly, never echo raw email/password, never persist bad password.
            bad = client.post("/api/mega/manual-connect", json={"email": dummy_email, "password": wrong_pw})
            assert bad.status_code == 200
            bad_doc = bad.json()
            assert bad_doc["connected"] is False
            assert bad_doc["manual_active"] is False
            assert dummy_email not in json.dumps(bad_doc)
            assert wrong_pw not in json.dumps(bad_doc)

            # Valid dummy credentials (preserving spaces inside password) connect in session-only memory.
            ok = client.post(
                "/api/mega/manual-connect",
                json={"email": f"  {dummy_email}  ", "password": dummy_pw, "folder_name": "ManualVault/..bad"},
                headers={"Origin": "http://testserver"},
            )
            assert ok.status_code == 200
            doc = ok.json()
            assert doc["connected"] is True
            assert doc["manual_active"] is True
            assert doc["auth_source"] == "manual"
            assert doc["email"] == "ma***@example.com"
            assert doc["folder_name"] == "ManualVault..bad"
            assert doc["storage"]["total_bytes"] == 20 * 1024**3

            # Never echo or persist raw dummy credentials anywhere.
            st_api = client.get("/api/status").json()
            ms_api = client.get("/api/mega/status").json()
            for blob in (json.dumps(doc), json.dumps(st_api), json.dumps(ms_api)):
                assert dummy_email not in blob
                assert dummy_pw not in blob
                assert wrong_pw not in blob
            assert os.environ.get("MEGA_EMAIL") is None
            assert os.environ.get("MEGA_PASSWORD") is None
            for disk_file in tmp_path.rglob("*"):
                if disk_file.is_file() and disk_file.suffix in (".json", ".log", ".txt", ".yaml", ".yml"):
                    txt = disk_file.read_text(encoding="utf-8", errors="ignore")
                    assert dummy_email not in txt
                    assert dummy_pw not in txt
                    assert wrong_pw not in txt

            # Wrong password while a valid manual session is active must NOT destroy the working session.
            bad2 = client.post("/api/mega/manual-connect", json={"email": dummy_email, "password": wrong_pw})
            assert bad2.status_code == 200
            assert bad2.json()["connected"] is False
            assert wrong_pw not in json.dumps(bad2.json())
            assert client.get("/api/mega/status").json()["connected"] is True

            # Clear removes manual credentials from session memory and restores Kaggle Secrets status.
            cleared = client.post("/api/mega/manual-clear", json={}, headers={"Origin": "http://testserver"})
            assert cleared.status_code == 200
            cl_doc = cleared.json()
            assert cl_doc["connected"] is False
            assert cl_doc["manual_active"] is False
            assert cl_doc["auth_source"] == ""
            assert dummy_email not in json.dumps(cl_doc)
            assert dummy_pw not in json.dumps(cl_doc)
    finally:
        ss.reset_secret_cache()


def test_mega_manual_survives_secret_poll_handles_esid_relogin_and_clears_on_shutdown(tmp_path, monkeypatch):
    from src.control import controller as ctrl_mod
    from src.control import secrets_scanner as ss

    dummy_email = "relogin-dummy@example.com"
    dummy_pw = "Keep Space 42!"
    fake_http, _calls, _names, _deleted = _make_fake_mega_server(dummy_email, dummy_pw, mode="v2")
    ss.reset_secret_cache()
    monkeypatch.delenv("MEGA_EMAIL", raising=False)
    monkeypatch.delenv("MEGA_PASSWORD", raising=False)

    ms = MegaSync(tmp_path / "sync", http_client=fake_http, use_kaggle_secrets=False)
    st = ms.manual_connect(dummy_email, dummy_pw)
    assert st["connected"] is True and st["manual_active"] is True

    # Background secret polling (auto_connect from env while Secrets are missing/rate-limited) must keep manual session alive.
    assert ms.is_connected() is True
    st_after_poll = ms.auto_connect(from_env=True)
    assert st_after_poll["connected"] is True
    assert st_after_poll["auth_source"] == "manual"
    assert st_after_poll["manual_active"] is True

    # Simulated -15 ESID expiry auto-relogs in using in-memory manual credentials.
    attempts = {"n": 0}
    def _flaky_op(client):
        attempts["n"] += 1
        if attempts["n"] == 1:
            raise __import__("src.control.mega_sync", fromlist=["MegaError"]).MegaError("MEGA API error (-15): session expired")
        return client.get_storage_space()

    quota = ms._run_with_relogin(_flaky_op)
    assert attempts["n"] == 2
    assert quota["total_bytes"] == 20 * 1024**3

    # Manual clear wipes in-memory fields completely.
    cleared = ms.clear_manual_credentials()
    assert cleared["manual_active"] is False and cleared["connected"] is False
    assert ms._manual_email == "" and ms._manual_password == "" and ms._raw_password == "" and ms._auth_source == ""

    # Kaggle Secrets path still works afterward when Secrets/env become available.
    monkeypatch.setenv("MEGA_EMAIL", dummy_email)
    monkeypatch.setenv("MEGA_PASSWORD", dummy_pw)
    st_sec = ms.auto_connect(from_env=True)
    assert st_sec["connected"] is True
    assert st_sec["auth_source"] == "secrets"
    assert st_sec["manual_active"] is False

    # Controller.shutdown() clears manual credentials from memory.
    monkeypatch.delenv("MEGA_EMAIL", raising=False)
    monkeypatch.delenv("MEGA_PASSWORD", raising=False)
    cfg = load_config(tiny=True, overrides={"storage": {"scratch_dir": str(tmp_path / "ctrl"), "backup": "none"}})
    ctrl = ctrl_mod.Controller(cfg)
    ctrl.mega._http_client = fake_http
    ctrl.mega._use_kaggle_secrets = False
    assert ctrl.mega.manual_connect(dummy_email, dummy_pw)["connected"] is True
    assert ctrl.mega._manual_password == dummy_pw
    ctrl.shutdown()
    assert ctrl.mega._manual_password == "" and ctrl.mega._manual_email == ""
    assert ctrl.mega._auth_source == "" and ctrl.mega.is_connected() is False
    ss.reset_secret_cache()


def test_mega_manual_endpoint_restrictions_rate_limit_and_ui_masking(tmp_path, monkeypatch):
    from src.control import mega_sync as ms_mod

    dummy_email = "limit-dummy@example.com"
    dummy_pw = "Super Dummy Pw 7"
    fake_http, _calls, _names, _deleted = _make_fake_mega_server(dummy_email, "OtherValidPw!1", mode="v2")
    real_mega_client = ms_mod.MegaClient
    monkeypatch.setattr(ms_mod, "MegaClient", lambda **_kw: real_mega_client(http_client=fake_http))
    monkeypatch.delenv("MEGA_EMAIL", raising=False)
    monkeypatch.delenv("MEGA_PASSWORD", raising=False)

    c = load_config(tiny=True, overrides={"storage": {"scratch_dir": str(tmp_path), "backup": "none"}})
    with TestClient(create_app(c, "tok-sec")) as client:
        # Unauthenticated request rejected (401).
        unauth = client.post("/api/mega/manual-connect", json={"email": dummy_email, "password": dummy_pw})
        assert unauth.status_code == 401

        client.get("/?token=tok-sec")

        # Non-JSON Content-Type rejected (415).
        form_post = client.post(
            "/api/mega/manual-connect",
            content=f"email={dummy_email}&password={dummy_pw}",
            headers={"Content-Type": "application/x-www-form-urlencoded"},
        )
        assert form_post.status_code == 415

        # Cross-origin POST rejected (403) on both connect and clear endpoints.
        for path in ("/api/mega/manual-connect", "/api/mega/manual-clear"):
            xorig = client.post(
                path,
                json={"email": dummy_email, "password": dummy_pw} if path.endswith("connect") else {},
                headers={"Origin": "https://evil.example"},
            )
            assert xorig.status_code == 403
        # Sandboxed null origin also rejected (403).
        null_orig = client.post(
            "/api/mega/manual-connect",
            json={"email": dummy_email, "password": dummy_pw},
            headers={"Origin": "null"},
        )
        assert null_orig.status_code == 403

        # Invalid email / whitespace-only password rejected without echoing dummy password (400 / 422).
        bad_email = client.post("/api/mega/manual-connect", json={"email": "not-an-email", "password": dummy_pw})
        assert bad_email.status_code == 400 and dummy_pw not in bad_email.text
        blank_pw = client.post("/api/mega/manual-connect", json={"email": dummy_email, "password": "   "})
        assert blank_pw.status_code == 400
        too_short = client.post("/api/mega/manual-connect", json={"email": "a", "password": dummy_pw})
        assert too_short.status_code == 422 and dummy_pw not in too_short.text

        # Rate limit: 5 attempts allowed per 60s, 6th returns 429.
        for _ in range(3):  # 2 valid-format attempts above (bad_email & blank_pw) failed validation before limiter.
            resp = client.post("/api/mega/manual-connect", json={"email": dummy_email, "password": dummy_pw})
            assert resp.status_code == 200
        for _ in range(2):
            resp = client.post("/api/mega/manual-connect", json={"email": dummy_email, "password": dummy_pw})
            assert resp.status_code == 200
        limited = client.post("/api/mega/manual-connect", json={"email": dummy_email, "password": dummy_pw})
        assert limited.status_code == 429
        assert dummy_pw not in limited.text

    html = (Path(__file__).resolve().parents[1] / "web/index.html").read_text(encoding="utf-8")
    for required in (
        'id="megaManualForm" autocomplete="off"',
        'id="megaManualEmail" type="password" autocomplete="off"',
        'id="megaManualPassword" type="password" autocomplete="new-password"',
        'id="megaManualConnectBtn"',
        'id="megaManualClearBtn"',
        'action("mega/manual-connect",{email,password})',
        '$("megaManualPassword").value=""',
        "mega/manual-clear",
    ):
        assert required in html, f"Missing expected manual MEGA UI safeguard: {required}"
    assert "console.log" not in html


def test_manual_kaggle_secrets_known_aliases_custom_and_no_leak(tmp_path, monkeypatch):
    import os
    import sys
    from src.control import backup as backup_mod
    from src.control import mega_sync as ms_mod
    from src.control import secrets_scanner as ss

    dummy_email = "sec-manual@example.com"
    dummy_pw = "Manual Sec Pass! 88"
    dummy_kg_user = "dummy-kg-user"
    dummy_kg_tok = "KGAT_dummy_manual_token_123456"
    dummy_custom_val = "DummyCustomSecret!77"

    fake_http, _calls, _names, _deleted = _make_fake_mega_server(dummy_email, dummy_pw, mode="v2")
    real_mega_client = ms_mod.MegaClient
    monkeypatch.setattr(ms_mod, "MegaClient", lambda **_kw: real_mega_client(http_client=fake_http))

    ss.reset_secret_cache()
    for k in ("MEGA_EMAIL", "MEGA_PASSWORD", "KAGGLE_USERNAME", "KAGGLE_KEY", "KAGGLE_API_TOKEN", "CUSTOM_TEST_SECRET"):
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

        def dataset_list(self, mine=True):
            return []

    monkeypatch.setitem(sys.modules, "kaggle", SimpleNamespace())
    monkeypatch.setitem(sys.modules, "kaggle.api", SimpleNamespace())
    monkeypatch.setitem(sys.modules, "kaggle.api.kaggle_api_extended", SimpleNamespace(KaggleApi=_FakeKaggleApi))

    c = load_config(tiny=True, overrides={"storage": {"scratch_dir": str(tmp_path), "backup": "none"}})
    try:
        with TestClient(create_app(c, "tok-ms")) as client:
            client.get("/?token=tok-ms")

            # Alias "Mega mail" -> MEGA_EMAIL, and MEGA_PASSWORD preserves spaces.
            r1 = client.post("/api/secrets/manual", json={"name": "Mega mail", "value": f"  {dummy_email}  "})
            assert r1.status_code == 200 and r1.json()["canonical_key"] == "MEGA_EMAIL"
            assert r1.json()["saved_name"] == "Mega mail"
            assert r1.json()["mega"]["connected"] is False

            r2 = client.post("/api/secrets/manual", json={"name": "MEGA_PASSWORD", "value": dummy_pw})
            assert r2.status_code == 200
            r2_doc = r2.json()
            assert r2_doc["mega"]["connected"] is True
            assert r2_doc["mega"]["manual_active"] is False
            assert r2_doc["mega"]["auth_source"] == "manual_secrets"
            assert r2_doc["mega"]["email"] == "se***@example.com"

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

            # Custom secret name works in memory without ever touching os.environ or responses.
            r5 = client.post("/api/secrets/manual", json={"name": "CUSTOM_TEST_SECRET", "value": dummy_custom_val})
            assert r5.status_code == 200
            assert r5.json()["canonical_key"] is None and r5.json()["is_known"] is False
            assert ss.read_secret("CUSTOM_TEST_SECRET") == dummy_custom_val
            assert os.environ.get("CUSTOM_TEST_SECRET") is None

            # Scrubbers redact manual values automatically.
            assert dummy_custom_val not in ss.scrub_secrets(f"boom {dummy_custom_val}")
            assert dummy_custom_val not in backup_mod.scrub(f"boom {dummy_custom_val}")
            assert dummy_pw not in backup_mod.scrub(f"err {dummy_pw}")

            # Background live refresh must preserve all manual secrets AND never export them to os.environ.
            ss.refresh_live_secrets(force=True)
            assert ss.read_secret("CUSTOM_TEST_SECRET") == dummy_custom_val
            assert ss.scan_mega_secrets(_use_kaggle=False)["configured"] is True
            assert os.environ.get("KAGGLE_API_TOKEN") is None
            assert os.environ.get("KAGGLE_KEY") is None
            assert os.environ.get("KAGGLE_USERNAME") is None
            ss.load_secrets_into_env(_use_kaggle=False)
            assert os.environ.get("KAGGLE_API_TOKEN") is None
            assert os.environ.get("KAGGLE_KEY") is None
            assert os.environ.get("KAGGLE_USERNAME") is None
            assert os.environ.get("MEGA_EMAIL") is None
            assert os.environ.get("MEGA_PASSWORD") is None
            assert os.environ.get("CUSTOM_TEST_SECRET") is None

            # Zero values in any API endpoint or disk artifact.
            blobs = [
                json.dumps(r1.json()), json.dumps(r2_doc), json.dumps(r3.json()),
                json.dumps(r4_doc), json.dumps(r5.json()),
                json.dumps(client.get("/api/secrets/manual").json()),
                json.dumps(client.get("/api/mega/status").json()),
                json.dumps(client.get("/api/kaggle/status").json()),
                json.dumps(client.get("/api/status").json()),
            ]
            for secret_val in (dummy_email, dummy_pw, dummy_kg_tok, dummy_custom_val):
                for b in blobs:
                    assert secret_val not in b
                for disk_file in tmp_path.rglob("*"):
                    if disk_file.is_file() and disk_file.suffix in (".json", ".log", ".txt", ".yaml", ".yml"):
                        assert secret_val not in disk_file.read_text(encoding="utf-8", errors="ignore")
            assert os.environ.get("MEGA_EMAIL") is None
            assert os.environ.get("MEGA_PASSWORD") is None

            # Names only are listed in diagnostics.
            diag = client.get("/api/secrets/manual").json()["secret_diag"]
            assert "CUSTOM_TEST_SECRET" in diag["manual_custom_names"]
            assert "Mega mail" in diag["manual_names"]
            assert "MEGA_PASSWORD" in diag["manual_names"]
            assert "MEGA_EMAIL" not in diag["failed_names"]
            assert "KAGGLE_KEY" not in diag["failed_names"]

            # Delete a single manual secret -> disconnects MEGA cleanly; custom secret remains.
            d1 = client.post("/api/secrets/manual/delete", json={"name": "MEGA_PASSWORD"})
            assert d1.status_code == 200 and d1.json()["removed"] is True
            assert d1.json()["mega"]["connected"] is False
            assert ss.read_secret("CUSTOM_TEST_SECRET") == dummy_custom_val

            d2 = client.post("/api/secrets/manual/delete", json={"name": "KAGGLE_KEY"})
            assert d2.status_code == 200 and d2.json()["kaggle_guard"]["api_verified"] is False

            # Clear all wipes remaining manual secrets.
            cl = client.post("/api/secrets/manual/clear", json={})
            assert cl.status_code == 200 and cl.json()["cleared"] >= 3
            assert cl.json()["manual_secrets"] == []
            assert ss.read_secret("CUSTOM_TEST_SECRET") == ""

            # Re-add and verify Controller.shutdown() clears manual secrets from memory.
            assert client.post("/api/secrets/manual", json={"name": "CUSTOM_TEST_SECRET", "value": dummy_custom_val}).status_code == 200
            assert ss.read_secret("CUSTOM_TEST_SECRET") == dummy_custom_val
        assert ss.read_secret("CUSTOM_TEST_SECRET") == ""

        # Existing env/Kaggle Secrets path still works after manual clear.
        monkeypatch.setenv("MEGA_EMAIL", dummy_email)
        monkeypatch.setenv("MEGA_PASSWORD", dummy_pw)
        mg_env = ss.scan_mega_secrets(_use_kaggle=False)
        assert mg_env["configured"] is True and mg_env["sources"]["MEGA_EMAIL"]["source"] == "env"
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
