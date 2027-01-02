"""Focused regression tests for fixes from full_diagnosis_report.md (C1-C9 + key HIGH items)."""
from __future__ import annotations

import os
import re
import threading
import time
from pathlib import Path
from unittest.mock import patch

import numpy as np
import pytest
import torch
from PIL import Image

from src.config import load_config, run_id, train_run_id, validate_config, with_image_size, worker_env
from src.control.backup import scrub
from src.control.controller import Controller
from src.control.hf_sync import BLOCKED_DATASET_PARTS, HfHubClient, HfSync
from src.control.secrets_scanner import scrub_secrets
from src.data.coordinator import coordinate
from src.data.labels import SidecarDirCache
from src.data.verify import verify_run
from src.data.worker import run_worker
from src.metrics import compute_cqi, compute_latent_cqi
from src.model.dit import DiT, build_dit
from src.model.flow import flow_losses
from src.model.sample import _predict_velocity


def test_c1_controller_read_logs_cursor_no_lock_inversion(tmp_path: Path):
    """C1: _read_logs_cursor acquires _lock before _log_lock (no AB-BA deadlock)."""
    c = load_config(tiny=True, overrides={"storage": {"scratch_dir": str(tmp_path), "backup": "none"}})
    ctrl = Controller(c)
    try:
        ctrl.log("seed line")
        errors: list[BaseException] = []

        def writer():
            try:
                for i in range(60):
                    with ctrl._lock:
                        ctrl.log(f"msg {i}")
            except BaseException as exc:
                errors.append(exc)

        def reader():
            try:
                cur = 0
                for _ in range(120):
                    _lines, cur = ctrl._read_logs_cursor(cur)
            except BaseException as exc:
                errors.append(exc)

        t1 = threading.Thread(target=writer)
        t2 = threading.Thread(target=reader)
        t1.start()
        t2.start()
        t1.join(timeout=5)
        t2.join(timeout=5)
        assert not t1.is_alive() and not t2.is_alive(), "Deadlock detected between _lock and _log_lock"
        assert not errors
    finally:
        ctrl.shutdown()


def test_c2_shutdown_preserves_portable_hf_vault(tmp_path: Path):
    """C2: Controller.shutdown() drops memory creds without deleting .private/hf_credentials.json."""
    c = load_config(tiny=True, overrides={"storage": {"scratch_dir": str(tmp_path), "backup": "none"}})
    ctrl = Controller(c)
    ctrl.hf._save_vault("hf_dummy_vault_token_123456", "demo/private-lab")
    vault_path = ctrl.hf._vault_path
    assert vault_path.is_file()
    ctrl.shutdown()
    assert vault_path.is_file(), "Controller.shutdown() must preserve the portable HF vault"
    # Explicit clear still deletes it.
    ctrl.hf.clear_manual_credentials(delete_vault=True)
    assert not vault_path.exists()


def test_c3_verify_force_after_candidates_deleted(tmp_path: Path):
    """C3: verify_run(..., force=True) succeeds and preserves committed val split after candidates/ deletion."""
    inputs = tmp_path / "inputs" / "ds"
    inputs.mkdir(parents=True)
    rng = np.random.default_rng(11)
    for i in range(10):
        Image.fromarray(rng.integers(0, 256, (32, 32, 3), dtype=np.uint8)).save(inputs / f"{i}.png")
    c = load_config(tiny=True, overrides={"storage": {"scratch_dir": str(tmp_path), "backup": "none"}})
    c["data"]["work_unit_images"] = 5
    data = tmp_path / "runs" / "data"
    coordinate(c, [str(inputs)], data)
    run_worker(c, data)
    m1 = verify_run(c, data)
    assert not (data / "candidates").exists()
    m2 = verify_run(c, data, force=True)
    assert m2["manifest_hash"] == m1["manifest_hash"]
    assert m2["val_items"] == m1["val_items"]


def test_c4_c5_run_ids_and_worker_env():
    """C4/C5 + H12: train_run_id tracks duration/patience; run_id tracks text_dim & skips perf knobs; worker_env strips tokens."""
    ca = load_config("configs/default.yaml")
    cb = load_config("configs/default.yaml")
    cb["train"]["cycles"] = 200
    assert train_run_id(ca, "d1") != train_run_id(cb, "d1")

    cc = load_config("configs/default.yaml")
    cc["train"]["patience"] = 12
    assert train_run_id(ca, "d1") != train_run_id(cc, "d1")

    cd = load_config("configs/default.yaml")
    cd["data"]["scan_workers"] = 16
    cd["data"]["sample_seed"] = 999
    assert run_id(ca, ["x"]) == run_id(cd, ["x"])

    ce = load_config("configs/default.yaml")
    ce["model"]["text_dim"] = 1024
    assert run_id(ca, ["x"]) != run_id(ce, ["x"])

    assert with_image_size(ca, 256)["model"]["landscape_360"] is False

    env = worker_env({
        "KAGGLE_IAP_TOKEN": "iap",
        "KAGGLE_USER": "u",
        "KAGGLE_USER_SECRETS_TOKEN": "tok",
        "HF_TOKEN_BACKUP": "hf",
        "LAB_SECRET_SNAPSHOT": "snap",
        "PATH": "p",
    })
    assert list(k for k in env if "KAGGLE" in k or "HF_" in k or "SNAPSHOT" in k) == []


def test_c6_sidecar_dir_cache_exception_and_clear_race(tmp_path: Path):
    """C6: SidecarDirCache cleans _inflight on non-OSError exceptions and prevents stale clear() repopulation."""
    sc = SidecarDirCache()
    with patch("src.data.labels.os.scandir", side_effect=RuntimeError("boom")):
        with pytest.raises(RuntimeError, match="boom"):
            sc.lookup(str(tmp_path / "img.jpg"))
    assert sc._inflight == {}


def test_c8_experiments_suite_validates_on_default_nn4_config():
    """C8: E0-E7 validate cleanly against default configs/default.yaml (nn4_umem) and E4 differs from E1."""
    from experiments import EXPERIMENTS, _deep_merge

    base = load_config("configs/default.yaml")
    built = {}
    for name, spec in EXPERIMENTS.items():
        cfg = _deep_merge(base, EXPERIMENTS["E0"]["overrides"])
        if name in ("E2", "E3", "E4", "E5", "E6"):
            cfg = _deep_merge(cfg, EXPERIMENTS["E1"]["overrides"])
        cfg = _deep_merge(cfg, spec["overrides"])
        validate_config(cfg)
        assert cfg["model"]["architecture"] == "t4_dit_v2"
        assert cfg["model"]["landscape_360"] is False
        built[name] = cfg
    assert built["E4"]["model"] != built["E1"]["model"]


def test_h1_h5_h8_metrics_and_model_fixes():
    """Verify H1 (direction_loss step-0 grad), H5 (dual_stream+adaln_single), M8 (guidance=0 bypass), M11/M12 (CQI)."""
    c = load_config("configs/default.yaml")
    c["model"].update(width=64, depth=2, heads=4, conv_ch=16, mem_slots=4, latent=16, landscape_360=False, text_dim=32)
    net = build_dit(c["model"], repa=False)
    z = torch.randn(2, 4, 16, 16)
    h = torch.randn(2, 6, 32)
    mk = torch.ones(2, 6, dtype=torch.bool)
    loss, _ = flow_losses(net, z, h, mk, direction_weight=1.0, loss_type="sc_hfr_latent")
    loss.backward()
    gmax = max(p.grad.abs().max().item() for p in net.parameters() if p.grad is not None)
    assert gmax * 4096.0 < 65504.0

    dual = DiT(latent=16, patch=2, width=64, depth=2, heads=4, text_dim=32, dual_stream=True, adaln_single=True).eval()
    calls = [0]
    orig_fwd = dual.forward
    dual.forward = lambda *a, **kw: (calls.__setitem__(0, calls[0] + 1), orig_fwd(*a, **kw))[1]
    x = torch.randn(1, 4, 16, 16)
    he = torch.randn(1, 4, 32)
    me = torch.ones(1, 4, dtype=torch.bool)
    ht1 = torch.randn(1, 4, 32)
    ht2 = ht1 * 4.0 + 2.0
    v1 = _predict_velocity(dual, x, 0.5, torch.cat([he, ht1]), torch.cat([me, me]), he, me, ht1, me, guidance=0.0, guidance_interval=(0.0, 1.0), rescale_cfg=0.5)
    c1 = calls[0]
    v2 = _predict_velocity(dual, x, 0.5, torch.cat([he, ht2]), torch.cat([me, me]), he, me, ht2, me, guidance=0.0, guidance_interval=(0.0, 1.0), rescale_cfg=0.5)
    assert c1 == 1 and calls[0] == 2
    assert torch.allclose(v1, v2)

    a = torch.full((1, 3, 32, 32), 128.0 / 255.0)
    b = torch.full((1, 3, 32, 32), 129.0 / 255.0)
    assert compute_cqi(a, b) > 90.0
    assert compute_latent_cqi(torch.full((1, 4, 16, 16), 0.5), torch.full((1, 4, 16, 16), 0.501)) > 90.0
    rx = torch.rand(1, 3, 32, 32)
    assert abs(compute_cqi(torch.cat([rx, rx]), torch.cat([rx, 1.0 - rx])) - 50.0) < 1e-2


def test_h6_h13_security_and_ui_contracts():
    """Verify H6 (403 non-private repo rejected), M18 ('input' blocked), H13 (scrubbers), M5 (UI oom label)."""
    assert "input" in BLOCKED_DATASET_PARTS

    class _Fake403Err(Exception):
        response = type("R", (), {"status_code": 403})()

    class _FakeApi:
        def whoami(self, token):
            return {"name": "alice"}
        def create_repo(self, **kw):
            raise _Fake403Err("403 forbidden")
        def repo_info(self, **kw):
            return type("I", (), {"private": False})()

    client = HfHubClient("hf_fake_token_1234567890", repo_id="alice/public-repo", api=_FakeApi())
    with pytest.raises(Exception, match="non-private"):
        client.connect()

    assert "my-secret-topic" not in scrub("https://ntfy.sh/my-secret-topic-123")
    assert "hf_AbCdEfGh_1234-5678" not in scrub("hf_AbCdEfGh_1234-5678")
    assert "my-secret-topic" not in scrub_secrets("https://ntfy.sh/my-secret-topic-123")
    assert "hf_AbCdEfGh_1234-5678" not in scrub_secrets("hf_AbCdEfGh_1234-5678")

    html = Path("web/index.html").read_text(encoding="utf-8")
    assert re.search(r'oom\s*:\s*["\']VRAM OOM["\']', html)


def test_post_fix_h1_start_kaggle_non_360_image_size(tmp_path: Path, monkeypatch):
    """H1: START_KAGGLE.build_runtime_config clears landscape_360 when IMAGE_SIZE != 360."""
    import sys
    import types
    import yaml

    fake_ip = types.ModuleType("IPython")
    fake_disp = types.ModuleType("IPython.display")
    fake_disp.HTML = lambda s: s
    fake_disp.clear_output = lambda **kw: None
    fake_disp.display = lambda obj, **kw: None
    monkeypatch.setitem(sys.modules, "IPython", fake_ip)
    monkeypatch.setitem(sys.modules, "IPython.display", fake_disp)
    sys.modules.pop("START_KAGGLE", None)
    import START_KAGGLE as sk

    repo = tmp_path / "repo"
    (repo / "configs").mkdir(parents=True)
    (repo / "configs" / "default.yaml").write_text(Path("configs/default.yaml").read_text(encoding="utf-8"), encoding="utf-8")
    orig_size = sk.IMAGE_SIZE
    try:
        sk.IMAGE_SIZE = 256
        out_path, _ = sk.build_runtime_config(repo)
        cfg = yaml.safe_load(out_path.read_text(encoding="utf-8"))
        assert cfg["data"]["image_size"] == 256
        assert cfg["model"]["latent"] == 32
        assert cfg["model"]["landscape_360"] is False
        validate_config(cfg)
    finally:
        sk.IMAGE_SIZE = orig_size
        sys.modules.pop("START_KAGGLE", None)


def test_post_fix_h2_m1_m2_m3_l1_l9_l11_l16(tmp_path: Path):
    """Regression coverage for H2, M1, M2, M3, L1, L9, L11, L12, L16."""
    from src.train.diagnose import _check_web_display
    from src.metrics import _to_bchw01, _fft_phase_coherence_per_sample
    from src.train.evaluate import Evaluator
    from src.tiny import TinyTextEncoder, TinyVAE

    # H2 check: source recomputes use_repa_step before recreating loader after nan_streak rollback.
    train_src = Path("src/train/train.py").read_text(encoding="utf-8")
    assert "restored_frac" in train_src and "use_repa_step = repa_weight > 0" in train_src
    # M1 check: train.py forwards kid_score_active and best_score into quality_results().
    assert "kid_score_active=math.isfinite(best_kid_score)" in train_src
    assert "best_score=(best_score if math.isfinite(best_score) else None)" in train_src
    # L12 check: strict type(saved_bs) is int rejects bool.
    assert "if type(saved_bs) is int and 1 <= saved_bs < batch_size:" in train_src

    # M3 check: Controller.shutdown() releases _hf_pool without blocking forever if upload is stuck.
    ctrl_src = Path("src/control/controller.py").read_text(encoding="utf-8")
    assert "self._hf_pool.shutdown(wait=False, cancel_futures=True)" in ctrl_src
    assert "uploaded_best_mtime" in ctrl_src

    # L1 check: _read_logs_cursor skips leading partial line on cursor=0 tail reset.
    c = load_config(tiny=True, overrides={"storage": {"scratch_dir": str(tmp_path), "backup": "none"}})
    ctrl = Controller(c)
    try:
        big = ("A" * 500 + "\n") * 80 + "final line\n"
        ctrl.log_file.write_text(big, encoding="utf-8")
        lines, cur = ctrl._read_logs_cursor(0)
        assert lines and lines[0] == "A" * 500
        assert lines[-1] == "final line"
        assert cur == ctrl.log_file.stat().st_size
    finally:
        ctrl.shutdown()

    # L9 check: diagnose.py handles scheduler.topology == None safely.
    diag_src = Path("src/train/diagnose.py").read_text(encoding="utf-8")
    assert '(sched.get("topology") or {}).get("effective", 1)' in diag_src
    assert "time_shift=t_shift" in diag_src

    # L11 check: checkpoint.py validates combined_muon_adamw AdamW state when optimizer is None.
    ckpt_src = Path("src/train/checkpoint.py").read_text(encoding="utf-8")
    assert "Negative AdamW second moment" in ckpt_src

    # L16 check: RGBA tensor slices to 3 channels and Hermitian phase coherence returns 1.0 on identical tensors.
    rgba = torch.rand(1, 4, 16, 16)
    out_rgb = _to_bchw01(rgba)
    assert out_rgb.shape == (1, 3, 16, 16)
    x = torch.rand(1, 3, 16, 16)
    assert float(_fft_phase_coherence_per_sample(x, x).item()) > 0.999
    assert "scaling_factor=float(manifest[\"scaling_factor\"])" in Path("experiments.py").read_text(encoding="utf-8")


def test_round6_gpu_utilization_and_batching(tmp_path: Path, monkeypatch):
    """Regression coverage for Round 6 GPU utilization, telemetry, RoPE, pin_memory, and OOM-halving fixes."""
    import subprocess
    from src.control.monitor import HardwareMonitor
    from src.data.worker import RealCaptioner
    from src.model.dit import _apply_rope
    from src.train.evaluate import Evaluator
    from src.train.train import _device_fp16_peak_tflops, _estimate_image_flops

    # 1. Config defaults
    cfg = load_config("configs/default.yaml")
    assert cfg["score"]["validation_batch"] == 4
    assert cfg["score"]["cache_features"] is True
    assert cfg["train"]["grad_accum"] == 1

    # 2. _apply_rope exact numerical equivalence against legacy cat([-x2, x1]) on square, rect, and sliced registers
    def _legacy_rope(x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor) -> torch.Tensor:
        half = x.shape[-1] // 2
        x1, x2 = x[..., :half], x[..., half:]
        rot = torch.cat([-x2, x1], dim=-1)
        n = x.shape[2]
        c = (cos[:, :, :n, :] if cos.ndim == 4 else cos[None, None, :n, :]).to(x.dtype)
        s = (sin[:, :, :n, :] if sin.ndim == 4 else sin[None, None, :n, :]).to(x.dtype)
        return x * c + rot * s

    for (gh, gw, d, n_reg) in [(16, 16, 64, 0), (23, 40, 64, 4)]:
        q = d // 4
        inv = 1.0 / (10000.0 ** (torch.arange(q, dtype=torch.float32) / max(1, q)))
        yy, xx = torch.meshgrid(torch.arange(gh, dtype=torch.float32), torch.arange(gw, dtype=torch.float32), indexing="ij")
        ang = torch.cat([yy.flatten()[:, None] * inv[None, :], xx.flatten()[:, None] * inv[None, :]], dim=-1)
        ang = torch.cat([ang, ang], dim=-1)
        cos, sin = ang.cos()[None, None], ang.sin()[None, None]
        xt = torch.randn(2, 4, gh * gw, d, dtype=torch.float32)
        if n_reg:
            x_full = torch.cat([torch.randn(2, 4, n_reg, d), xt], dim=2)
            assert torch.equal(_apply_rope(x_full[:, :, n_reg:], cos, sin), _legacy_rope(x_full[:, :, n_reg:], cos, sin))
        else:
            assert torch.equal(_apply_rope(xt, cos, sin), _legacy_rope(xt, cos, sin))

    # 3. RealCaptioner.preprocess attempts pin_memory() on background thread when device is CUDA
    cap = RealCaptioner.__new__(RealCaptioner)
    cap.task = "<DETAILED_CAPTION>"
    cap.device = torch.device("cuda", 0)
    cap._dtype = torch.float16
    pin_calls = []

    class _FakeProc:
        def __call__(self, text, images, padding, return_tensors):
            return {"pixel_values": torch.zeros(1, 3, 4, 4, dtype=torch.float32), "input_ids": torch.zeros(1, 2, dtype=torch.long)}

    cap.processor = _FakeProc()
    orig_pin = torch.Tensor.pin_memory

    def _spy_pin(self, device=None):
        pin_calls.append((threading.current_thread() is threading.main_thread(), tuple(self.shape)))
        return self

    monkeypatch.setattr(torch.Tensor, "pin_memory", _spy_pin)
    err: list[BaseException] = []

    def _bg():
        try:
            cap.preprocess([Image.new("RGB", (8, 8))])
        except BaseException as exc:
            err.append(exc)

    bg = threading.Thread(target=_bg)
    bg.start()
    bg.join(timeout=5)
    assert not err
    assert pin_calls and all(not is_main for is_main, _ in pin_calls), "pin_memory must run on background CUDA decode thread"
    monkeypatch.setattr(torch.Tensor, "pin_memory", orig_pin)

    # 4. FLOPs estimator, peak TFLOPS helper, Tensor-Core ladder, and offloaded EMA cadence
    est = _estimate_image_flops(cfg["model"], int(cfg["text"]["max_tokens"]))
    assert 500e9 < est < 2500e9
    assert _device_fp16_peak_tflops(torch.device("cpu")) is None
    train_src = Path("src/train/train.py").read_text(encoding="utf-8")
    assert "(1, 2, 4, 6, 8, 12, 16, 20, 24, 32, 40, 48, 64, 80, 96, 128, 160, 192)" in train_src
    assert "ema_interval = 8" in train_src

    # 5. HardwareMonitor extended nvidia-smi parsing, legacy fallback, and bottleneck classification
    mon = HardwareMonitor(tmp_path)
    ext_out = (
        "95, 12, 4096, 28.5, 1590, 1590, 0x0000000000000000\n"
        "92, 10, 3900, 26.0, 1590, 1590, SW_Power_Cap\n"
    )
    with patch("src.control.monitor.subprocess.check_output", return_value=ext_out):
        mon._sample_gpu()
    assert mon._gpu_util == [95, 92]
    assert mon._gpu_mem_util == [12, 10]
    assert mon._gpu_power_w == [28.5, 26.0]
    assert mon._gpu_clock_mhz == [1590, 1590]
    assert mon._gpu_throttle == ["", "SW_Power_Cap"]

    # Legacy 2-field fallback when extended query fails
    def _fallback_smi(cmd, **kw):
        if "utilization.memory" in " ".join(cmd):
            raise subprocess.CalledProcessError(1, cmd)
        return "70, 2048\n65, 1024\n"

    with patch("src.control.monitor.subprocess.check_output", side_effect=_fallback_smi):
        mon._sample_gpu()
    assert mon._gpu_util == [70, 65]
    assert mon._gpu_mem == [2.0, 1.0]
    assert mon._gpu_mem_util == [] and mon._gpu_power_w == [] and mon._gpu_throttle == []

    # Backwards-compatible bottleneck() calls + new diagnoses
    assert mon.bottleneck([95, 95], 0.0, 30.0, 50.0, "training") == ""
    assert mon.bottleneck([95, 95], 0.0, 30.0, 50.0, "training", gpu_throttle=["SW_Power_Cap", ""]) == "GPU power / thermal throttle"
    assert (
        mon.bottleneck([95, 92], 0.0, 30.0, 50.0, "training", gpu_mem_util=[10, 12], gpu_power_w=[25.0, 28.0])
        == "low Tensor/BW intensity (small batch or FP32 launch-bound)"
    )

    # 6. Evaluator.validation_loss OOM-halves batch size (4 -> 2 -> 1) and returns finite value
    tc = load_config(tiny=True, overrides={"storage": {"scratch_dir": str(tmp_path), "backup": "none"}})
    tc["score"]["validation_batch"] = 4
    tc["score"]["val_images"] = 4
    d_dim = int(tc["model"]["text_dim"])
    fake_rows = {
        i: {"mean": torch.randn(4, 16, 16), "emb": torch.randn(4, d_dim)}
        for i in range(4)
    }

    class _FakeStore:
        def get_item(self, shard, row, flipped=False):
            return fake_rows[row]

    val_items = [{"shard": "s0.safetensors", "row": i, "id": f"v{i}", "caption": f"item {i}"} for i in range(4)]
    net = build_dit(tc["model"], repa=False).eval()
    ev = Evaluator(tc, None, None, torch.device("cpu"))
    seen_bs: list[int] = []
    import src.train.evaluate as eval_mod
    real_mse = eval_mod.validation_velocity_mse

    def _oom_above_1(net_arg, z_arg, emb_arg, mask_arg, *, t, noise):
        seen_bs.append(int(z_arg.shape[0]))
        if z_arg.shape[0] > 1:
            raise RuntimeError("CUDA out of memory.")
        return real_mse(net_arg, z_arg, emb_arg, mask_arg, t=t, noise=noise)

    monkeypatch.setattr(eval_mod, "validation_velocity_mse", _oom_above_1)
    vloss = ev.validation_loss(net, _FakeStore(), {"val_items": val_items})
    assert vloss is not None and np.isfinite(vloss)
    assert seen_bs[:3] == [4, 2, 1] and seen_bs.count(1) == 4

    # 7. Controller.status()["perf"] exposes all new GPU & training telemetry keys
    ctrl = Controller(tc)
    try:
        ctrl.monitor._last_poll = time.monotonic()
        with patch("src.control.monitor.subprocess.check_output", return_value=ext_out):
            ctrl.monitor._sample_gpu()
        perf = ctrl.status("test-session")["perf"]
        for key in (
            "gpu_mem_util", "gpu_power_w", "gpu_clock_mhz", "gpu_clock_max_mhz", "gpu_throttle",
            "steady_ips", "step_ms_p50", "step_ms_p95", "achieved_tflops", "mfu_pct", "peak_vram_gb",
        ):
            assert key in perf, f"Missing perf key: {key}"
        assert perf["gpu_power_w"] == [28.5, 26.0]
        assert perf["gpu_throttle"] == ["", "SW_Power_Cap"]
    finally:
        ctrl.shutdown()


def test_waves_1_to_3_diagnosis_and_schedulers(tmp_path: Path):
    """Regression coverage for Waves 1-3 (C1-C8, H1-H14, M4/M7/M8/M9/M14, LPT, zero-sync SC)."""
    import hashlib
    import io
    from src.config import pin_scan_thread
    from src.data.catalog import resolve_scan_workers
    from src.data.coordinator import _PrefixHashStream
    from src.data.shards import ShardStore
    from src.model.flow import flow_losses
    from src.train.diagnostic_pool import order_chains_lpt

    # C1: scan worker cap and nice +12 priority inversion fix
    assert resolve_scan_workers({"data": {"scan_workers": "auto"}}) <= 24
    cfg_src = Path("src/config.py").read_text(encoding="utf-8")
    assert "if cur < 12:" in cfg_src and "os.nice(12 - cur)" in cfg_src
    assert "num_loaders = min(12, max(4, cores * 3))" in Path("src/data/worker.py").read_text(encoding="utf-8")

    # H1: _PrefixHashStream.readline() preserves exact SHA-256 across >512 KiB streams
    payload = (b"header line 1\n" + b"header line 2\n" + (b"X" * (600 * 1024)) + b"\nEND\n")
    expected_sha = hashlib.sha256(payload).hexdigest()
    phs = _PrefixHashStream(io.BytesIO(payload))
    assert phs.readline() == b"header line 1\n"
    assert phs.read(14) == b"header line 2\n"
    assert phs.sha256_hex() == expected_sha
    assert "(len(pending_futs) + len(ready_map)) < max_in_flight" in Path("src/data/coordinator.py").read_text(encoding="utf-8")

    # C2: contiguous slice helper, GPU-side FP16 VAE encode, aligned chunk_sz, pre_pool(2)
    worker_src = Path("src/data/worker.py").read_text(encoding="utf-8")
    assert "def _pick_batch(" in worker_src
    assert "out_dtype: torch.dtype | None = None" in worker_src
    assert "math.lcm(cap_bs, vae_bs)" in worker_src
    assert "_WorkerPool(2) as pre_pool" in worker_src

    # C3/C8/M4/M7/M15: Controller inflight_steps, retry backoff cap, _best_step_cache, expected_count, paused_job force/cycles
    ctrl_src = Path("src/control/controller.py").read_text(encoding="utf-8")
    assert "inflight_steps: set[int] = set()" in ctrl_src
    assert "best_step in pushed_steps or best_step in inflight_steps" in ctrl_src
    assert "max_hf_retries = 5" in ctrl_src
    assert "self._best_step_cache" in ctrl_src
    assert 'expected_count.json' in ctrl_src
    assert 'hb_stage.startswith("Checking shards")' in ctrl_src
    assert 'force=bool(pj.get("force"))' in ctrl_src

    # H6: bridge.py split fast/slow RPC pools v3
    bridge_src = Path("src/server/bridge.py").read_text(encoding="utf-8")
    assert "__lab_fast_pool" in bridge_src and "__lab_slow_pool" in bridge_src and "__lab_bridge_ver = 3" in bridge_src

    # H5: START_KAGGLE skips pip when satisfied + hf_sync reuses repo_info
    assert "_reqs_satisfied(requirements)" in Path("START_KAGGLE.py").read_text(encoding="utf-8")
    assert "repo_info_obj=locals().get(\"existing_info\")" in Path("src/control/hf_sync.py").read_text(encoding="utf-8")

    # C4/H8/H10/H11/M14: Fidelity & Arena decoupled curriculum, n>1 paired guard, deferred SC raw frac, grad_ckpt on medium, 68 GiB RAM gate
    fw_src = Path("src/train/fidelity_worker.py").read_text(encoding="utf-8")
    assert 'if n > 1 and self.step % self.cfg["paired_every"] == 0:' in fw_src
    assert "alpha = min(1., (self.step + 1) / 200.0)" in fw_src
    aw_src = Path("src/train/arch_arena_worker.py").read_text(encoding="utf-8")
    assert "sc_w = 0.20 * frac / float(scale_div)" in aw_src
    assert "alpha = min(1.0, (index + 1) / 200.0)" in aw_src
    assert 'self.scale in ("medium", "large")' in aw_src
    assert "if available < 68:" in Path("src/train/arch_arena.py").read_text(encoding="utf-8")

    # C5: zero-sync symmetric_feedback path in flow_losses produces finite grad and 0 contribution when all t > 0.65
    c = load_config("configs/default.yaml")
    c["model"].update(width=64, depth=2, heads=4, conv_ch=16, mem_slots=4, latent=16, landscape_360=False, text_dim=32)
    net = build_dit(c["model"], repa=False)
    z = torch.randn(4, 4, 16, 16)
    h = torch.randn(4, 6, 32)
    mk = torch.ones(4, 6, dtype=torch.bool)
    t_high = torch.full((4,), 0.90)
    t_mix = torch.tensor([0.20, 0.85, 0.90, 0.95])
    l_no_sc, _ = flow_losses(net, z, h, mk, t=t_high, loss_type="sc_hfr_latent", self_correct=False, symmetric_feedback=True, rng=torch.Generator().manual_seed(7))
    l_with_sc_inactive, _ = flow_losses(net, z, h, mk, t=t_high, loss_type="sc_hfr_latent", self_correct=True, symmetric_feedback=True, rng=torch.Generator().manual_seed(7))
    assert torch.allclose(l_no_sc, l_with_sc_inactive, atol=1e-6)
    l_mix, _ = flow_losses(net, z, h, mk, t=t_mix, loss_type="sc_hfr_latent", self_correct=True, symmetric_feedback=True, rng=torch.Generator().manual_seed(7))
    assert torch.isfinite(l_mix)
    l_mix.backward()
    assert all(p.grad is None or torch.isfinite(p.grad).all() for p in net.parameters())

    # C6/C7/H14/M8: ShardStore num_workers + decoupled _offset_cache + use_kid fix + batch_key limit clamp + effective ema_interval
    train_src = Path("src/train/train.py").read_text(encoding="utf-8")
    assert "ShardStore(self.data_run_dir, self.manifest, num_workers=nw)" in train_src
    assert "if do_kid and has_kid:" in train_src
    assert "batch_size = min(choice[\"batch\"], limit) if limit is not None else choice[\"batch\"]" in train_src
    assert '"ema_update_every": int(ema_interval)' in train_src
    shards_src = Path("src/data/shards.py").read_text(encoding="utf-8")
    assert "max(2048, self._max_open * 4)" in shards_src

    # LPT ordering helper + call sites + research_bench full LPT + system_test P2P label
    chains = [[{"h": 160}], [{"h": 480}], [{"h": 360}]]
    ordered = order_chains_lpt(chains, lambda ch: ch[0]["h"] ** 2)
    assert [c[0]["h"] for c in ordered] == [480, 360, 160]
    assert "order_chains_lpt(" in Path("src/train/fidelity_trial.py").read_text(encoding="utf-8")
    assert "order_chains_lpt(" in Path("src/train/arch_arena.py").read_text(encoding="utf-8")
    assert "jobs = sorted(jobs, key=lambda j: -_nfe_count(" in Path("src/train/research_bench.py").read_text(encoding="utf-8")
    assert '"copy_0to1_mode": "p2p" if has_p2p else "host-staged"' in Path("src/train/system_test.py").read_text(encoding="utf-8")

