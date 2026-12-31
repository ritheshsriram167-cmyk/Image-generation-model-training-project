"""Head-to-head research method, architecture, optimizer & image-generation showdown engine.

Covers every paper/method implemented in this repo and catalogued in Full research report/:
  - Losses: L0 MSE, L1 Min-SNR-5, E1 Direction, L3 Dual-Space, L6 Norm-Adaptive,
    SC-HFR Latent (+ no-self-correct ablation & + Min-SNR combo)
  - Architectures: Classic DiT, T4-DiT-v2 (AdaLN-Single/SwiGLU/RMSNorm/RoPE/QK-Norm/fused QKV/reg/pad8),
    T4-DiT-v2 without L_txt=80 padding, E4 without AdaLN-Single, E5 TextAdapter+LongSkip,
    Dual-Stream MMDiT, and T4-DiT-v2 B/2 VRAM probe (on >=14 GiB CUDA)
  - Optimizers & Offload: GPU AdamW (fused/foreach), Muon+AdamW, NAdam, CPUAdamW offload,
    Grad-Checkpointing ON vs OFF, Zero-Sync EMA K=1 vs K=8 vs CPU EMA offload
  - LR Schedules: WSD (70/30), Hold+Cosine (80/20), Full Cosine
  - Image Generation Samplers (matched steps & NFE vs RK4 ground-truth reference):
    Euler, Heun, AB2, AM2-PC (1-NFE/step predictor-corrector), plus CFG / Rescale-CFG /
    Limited-Interval [0.2, 0.8] / Autoguidance / K1 single-pass bypass timing
  - Optional Real-Model Quality Audit (when SD-VAE / TAESD / SigLIP / val_images are present):
    SD-VAE vs TAESD speed+PSNR+CQI, K4 flip commutation dB check, best-of-1 vs 4 SigLIP

Safety:
  - Never fabricates metrics; marks unavailable hardware/models cleanly as SKIP.
  - Never modifies real checkpoints or datasets; never saves raw dataset images.
  - Respects cancel_event cooperatively between candidates and steps.
"""
from __future__ import annotations

import copy
import gc
import math
import time
from pathlib import Path
from typing import Any, Callable

import numpy as np
import torch
from PIL import Image, ImageDraw
from torch import Tensor

from src.config import load_config, read_json
from src.metrics import compute_cqi, compute_latent_cqi
from src.model.dit import build_dit, count_parameters
from src.model.flow import L6Balance, SCHFRCalibration, flow_losses, shift_time
from src.model.sample import _pad_pair, _predict_velocity, _time_grid, decode_latents, sample_latents
from src.train.optim import CPUAdamW, EMAUpdater, build_optimizer
from src.train.schedule import lr_at_step


def _psnr_tensor(pred: Tensor, target: Tensor, *, data_range: float | None = None) -> float:
    p = pred.detach().float()
    t = target.detach().float()
    mse = float((p - t).pow(2).mean().item())
    if mse < 1e-10:
        return 99.0
    dr = data_range if data_range is not None else max(float(t.max().item() - t.min().item()), 1.0)
    return round(10.0 * math.log10((dr * dr) / mse), 2)


def _lap_var_tensor(x: Tensor) -> float:
    xf = x.detach().float()
    if xf.shape[-2] < 3 or xf.shape[-1] < 3:
        return 0.0
    lap = xf[..., :-2, 1:-1] + xf[..., 2:, 1:-1] + xf[..., 1:-1, :-2] + xf[..., 1:-1, 2:] - 4.0 * xf[..., 1:-1, 1:-1]
    return float(lap.var(unbiased=False).item())


def _est_allreduce_mb(n_params: int, world: int = 2) -> float:
    # FP32 ring allreduce bytes transferred per GPU: 2*(W-1)/W * M_bytes
    m_bytes = n_params * 4.0
    factor = 2.0 * (world - 1) / max(1, world)
    return round((m_bytes * factor) / (1024.0 * 1024.0), 2)


def _sync(dev: torch.device) -> None:
    if dev.type == "cuda":
        torch.cuda.synchronize(dev)


def _reset_peak(dev: torch.device) -> None:
    if dev.type == "cuda":
        torch.cuda.reset_peak_memory_stats(dev)


def _peak_gib(dev: torch.device) -> float:
    if dev.type == "cuda":
        return round(torch.cuda.max_memory_allocated(dev) / 2**30, 3)
    return 0.0


def _empty_cache(dev: torch.device) -> None:
    if dev.type == "cuda":
        torch.cuda.empty_cache()


# ---------------------------------------------------------------------------
# Extra prototype flow-matching ODE samplers for head-to-head comparison
# ---------------------------------------------------------------------------

@torch.no_grad()
def am2_pc_sample(
    net,
    noise: Tensor,
    hidden_empty: Tensor,
    mask_empty: Tensor,
    hidden_text: Tensor,
    mask_text: Tensor,
    steps: int = 16,
    guidance: float = 4.0,
    *,
    guidance_interval: tuple[float, float] = (0.0, 1.0),
    rescale_cfg: float = 0.0,
    guide_net=None,
    autoguidance_weight: float = 0.0,
    time_shift: float = 0.0,
) -> Tensor:
    """1-NFE/step predictor-corrector (AB2 predict + trapezoidal AM2 reuse correction)."""
    if type(steps) is not int or steps < 1:
        raise ValueError("steps must be >= 1")
    x = noise.float()
    hidden, mask = _pad_pair(hidden_empty, mask_empty, hidden_text, mask_text)
    grid = list(_time_grid(steps, time_shift))
    v_prev: Tensor | None = None
    x_prev_anchor: Tensor | None = None
    prev_dt: float | None = None
    prev_guided: bool | None = None

    for idx, (t_val, _t_next, dt) in enumerate(grid):
        guided = guidance_interval[0] <= t_val <= guidance_interval[1]
        v_cur = _predict_velocity(
            net, x, t_val, hidden, mask, hidden_empty, mask_empty, hidden_text, mask_text,
            guidance=guidance, guidance_interval=guidance_interval, rescale_cfg=rescale_cfg,
            guide_net=guide_net, autoguidance_weight=autoguidance_weight,
        )
        # Correct prior step using newly evaluated v_cur at ZERO extra NFE (UniPC-style reuse).
        if x_prev_anchor is not None and v_prev is not None and prev_dt is not None and prev_guided == guided:
            x = x_prev_anchor - 0.5 * (v_prev + v_cur) * prev_dt
        x_prev_anchor = x
        # Predictor step to next grid node.
        if v_prev is None or prev_dt is None or prev_guided != guided:
            x = x - v_cur * dt
        else:
            r = dt / (2.0 * max(prev_dt, 1e-8))
            x = x - ((1.0 + r) * v_cur - r * v_prev) * dt
        v_prev = v_cur
        prev_dt = dt
        prev_guided = guided
        if idx + 1 == len(grid):
            break
    if not torch.isfinite(x).all():
        raise ValueError("Non-finite AM2-PC sample.")
    return x


@torch.no_grad()
def rk4_sample(
    net,
    noise: Tensor,
    hidden_empty: Tensor,
    mask_empty: Tensor,
    hidden_text: Tensor,
    mask_text: Tensor,
    steps: int = 24,
    guidance: float = 4.0,
    *,
    guidance_interval: tuple[float, float] = (0.0, 1.0),
    rescale_cfg: float = 0.0,
    guide_net=None,
    autoguidance_weight: float = 0.0,
    time_shift: float = 0.0,
) -> Tensor:
    """Classic 4th-order Runge-Kutta (4 NFE/step) used as exact ODE ground-truth reference."""
    x = noise.float()
    hidden, mask = _pad_pair(hidden_empty, mask_empty, hidden_text, mask_text)
    for t_val, t_next, dt in _time_grid(steps, time_shift):
        t_mid = 0.5 * (t_val + t_next)
        kw = dict(
            guidance=guidance, guidance_interval=guidance_interval, rescale_cfg=rescale_cfg,
            guide_net=guide_net, autoguidance_weight=autoguidance_weight,
        )
        k1 = _predict_velocity(net, x, t_val, hidden, mask, hidden_empty, mask_empty, hidden_text, mask_text, **kw)
        k2 = _predict_velocity(net, x - 0.5 * dt * k1, t_mid, hidden, mask, hidden_empty, mask_empty, hidden_text, mask_text, **kw)
        k3 = _predict_velocity(net, x - 0.5 * dt * k2, t_mid, hidden, mask, hidden_empty, mask_empty, hidden_text, mask_text, **kw)
        k4 = _predict_velocity(net, x - dt * k3, t_next, hidden, mask, hidden_empty, mask_empty, hidden_text, mask_text, **kw)
        x = x - (dt / 6.0) * (k1 + 2.0 * k2 + 2.0 * k3 + k4)
    return x


def _nfe_count(sampler: str, steps: int, guidance: float, interval: tuple[float, float], shift: float) -> int:
    if sampler == "heun":
        mult = 2
    elif sampler == "rk4":
        mult = 4
    else:
        mult = 1
    passes = 0
    for t_val, t_next, _ in _time_grid(steps, shift):
        for tv in ([t_val, t_next] if sampler == "heun" else [t_val]):
            guided = interval[0] <= tv <= interval[1] and guidance not in (0.0, 1.0)
            passes += 2 if guided else 1
        if sampler == "rk4":
            guided = interval[0] <= t_val <= interval[1] and guidance not in (0.0, 1.0)
            passes = steps * 4 * (2 if guided else 1)
            break
    return passes


# ---------------------------------------------------------------------------
# Shared deterministic batch builder (prefers real ShardStore when available!)
# ---------------------------------------------------------------------------

def _load_bench_batches(
    cfg: dict[str, Any],
    data_dir: Path | None,
    dev: torch.device,
    *,
    batch_size: int,
    n_train_batches: int,
    seq_len: int,
    model_cfg: dict[str, Any],
) -> tuple[list[tuple[Tensor, Tensor, Tensor]], tuple[Tensor, Tensor, Tensor], str]:
    lat = int(model_cfg["latent"])
    tdim = int(model_cfg["text_dim"])
    if data_dir and (data_dir / "manifest.json").is_file():
        try:
            from src.data.shards import ShardStore
            manifest = read_json(data_dir / "manifest.json", {}) or {}
            train_items = list(manifest.get("train_items") or [])
            val_items = list(manifest.get("val_items") or train_items)
            scale = float(manifest.get("scaling_factor", 0.18215))
            if len(train_items) >= batch_size and len(val_items) >= min(batch_size, 8):
                store = ShardStore(data_dir, manifest)
                try:
                    def _pack(items: list[dict[str, Any]]) -> tuple[Tensor, Tensor, Tensor]:
                        rows = [store.get_item(it["shard"], it["row"], use_short=False, flipped=False) for it in items]
                        z = torch.stack([r["mean"] for r in rows]).float() * scale
                        if z.shape[-2] != lat or z.shape[-1] != lat:
                            z = torch.nn.functional.interpolate(z, size=(lat, lat), mode="bilinear", align_corners=False)
                        h = torch.zeros((len(rows), seq_len, tdim), dtype=torch.float32)
                        m = torch.zeros((len(rows), seq_len), dtype=torch.bool)
                        for i, r in enumerate(rows):
                            emb = r["emb"].float()
                            n = min(len(emb), seq_len)
                            h[i, :n, : min(emb.shape[-1], tdim)] = emb[:n, :tdim]
                            m[i, :n] = True
                        return z, h, m

                    rng = np.random.default_rng(1337)
                    t_batches = []
                    for _ in range(n_train_batches):
                        idxs = rng.choice(len(train_items), size=batch_size, replace=False)
                        t_batches.append(_pack([train_items[int(k)] for k in idxs]))
                    v_n = min(batch_size, len(val_items))
                    v_batch = _pack(val_items[:v_n])
                    return t_batches, v_batch, "real_shards"
                finally:
                    store.close()
        except Exception:
            pass

    # Deterministic structured synthetic latents + text embeddings (so loss/edge/FFT are meaningful!).
    g = torch.Generator(device="cpu").manual_seed(2026)
    coords_y = torch.linspace(-1.0, 1.0, lat).view(1, 1, lat, 1)
    coords_x = torch.linspace(-1.0, 1.0, lat).view(1, 1, 1, lat)
    def _synth(bs: int) -> tuple[Tensor, Tensor, Tensor]:
        cx = (torch.rand((bs, 1, 1, 1), generator=g) * 1.2 - 0.6)
        cy = (torch.rand((bs, 1, 1, 1), generator=g) * 1.2 - 0.6)
        rad = 0.25 + 0.35 * torch.rand((bs, 1, 1, 1), generator=g)
        blob = torch.exp(-((coords_x - cx).pow(2) + (coords_y - cy).pow(2)) / (2 * rad.pow(2)))
        color = torch.randn((bs, 4, 1, 1), generator=g) * 0.8
        z = (blob * color + 0.08 * torch.randn((bs, 4, lat, lat), generator=g)).float()
        # Condition text vector directly on blob geometry so conditional learning is testable!
        h = torch.randn((bs, seq_len, tdim), generator=g) * 0.25
        h[:, 0, 0] = cx.squeeze()
        h[:, 0, 1] = cy.squeeze()
        h[:, 0, 2] = rad.squeeze()
        h[:, 0, 3:7] = color.squeeze(-1).squeeze(-1)
        m = torch.ones((bs, seq_len), dtype=torch.bool)
        return z, h, m

    t_batches = [_synth(batch_size) for _ in range(n_train_batches)]
    v_batch = _synth(min(batch_size, 16))
    return t_batches, v_batch, "synthetic_structured"


@torch.no_grad()
def _eval_val_metrics(
    net: torch.nn.Module,
    val_batch: tuple[Tensor, Tensor, Tensor],
    dev: torch.device,
    amp: bool,
    time_shift: float = 0.0,
) -> tuple[float, float]:
    """Return (velocity_mse, single_step_latent_lcqi) on identical fixed noise/time draws."""
    z, h, m = [x.to(dev) for x in val_batch]
    g = torch.Generator(device="cpu").manual_seed(9991)
    noise = torch.randn(z.shape, generator=g).to(dev)
    t = torch.empty((z.size(0),), device="cpu").uniform_(0.15, 0.75, generator=g).to(dev)
    if time_shift > 0:
        t = shift_time(t, time_shift)
    tv = t.view(-1, 1, 1, 1)
    x_t = (1.0 - tv) * z + tv * noise
    target = noise - z
    was_train = net.training
    net.eval()
    try:
        with torch.autocast("cuda", enabled=amp, dtype=torch.float16):
            pred = net(x_t, t, h.to(torch.float16 if amp else torch.float32), m)
            if isinstance(pred, tuple):
                pred = pred[0]
        pred_f = pred.float()
        mse = float((pred_f - target).pow(2).mean().item())
        z_hat = x_t - tv * pred_f
        lcqi = compute_latent_cqi(z_hat, z)
    finally:
        net.train(was_train)
    return round(mse, 5), round(lcqi, 2)


# ---------------------------------------------------------------------------
# 1. Loss & Objective Showdown
# ---------------------------------------------------------------------------

def run_loss_showdown(
    cfg: dict[str, Any],
    data_dir: Path | None,
    dev: torch.device,
    *,
    mode: str = "full",
    log_fn: Callable[[str], None] | None = None,
    cancel: Any = None,
) -> dict[str, Any]:
    use_cuda = dev.type == "cuda"
    amp = use_cuda
    m = copy.deepcopy(cfg["model"] if use_cuda else load_config(tiny=True)["model"])
    seq_len = min(int(cfg["text"]["max_tokens"]), 80) if use_cuda else 16
    bs = (16 if mode == "quick" else 32) if use_cuda else 4
    steps = (4 if mode == "quick" else 12) if use_cuda else 6
    lr = 2e-4 if use_cuda else 1.5e-3

    t_batches, v_batch, data_source = _load_bench_batches(
        cfg, data_dir, dev, batch_size=bs, n_train_batches=steps, seq_len=seq_len, model_cfg=m,
    )
    repa = False
    torch.manual_seed(42)
    base_net = build_dit(m, repa=repa).to("cpu")
    base_sd = copy.deepcopy(base_net.state_dict())
    n_params = count_parameters(base_net)
    del base_net

    candidates = [
        {"name": "L0_mse", "paper": "Baseline Rectified Flow", "loss_type": "mse", "min_snr_gamma": 0.0, "direction_loss_weight": 0.0, "self_correct": False},
        {"name": "L1_mse_minsnr5", "paper": "Min-SNR-gamma (ICCV 23)", "loss_type": "mse", "min_snr_gamma": 5.0, "direction_loss_weight": 0.0, "self_correct": False},
        {"name": "E1_mse_dir", "paper": "Velocity Direction (E1)", "loss_type": "mse", "min_snr_gamma": 0.0, "direction_loss_weight": 1.0, "self_correct": False},
        {"name": "L3_dual_space", "paper": "Profile C L3 Dual-Space", "loss_type": "l3_dual_space", "min_snr_gamma": 0.0, "direction_loss_weight": 0.0, "self_correct": False},
        {"name": "L6_norm_adaptive", "paper": "Profile C L6 Adaptive", "loss_type": "l6_norm_adaptive", "min_snr_gamma": 0.0, "direction_loss_weight": 0.0, "self_correct": False},
        {"name": "SC_HFR_no_sc", "paper": "SC-HFR (edge/FFT/SSIM only)", "loss_type": "sc_hfr_latent", "min_snr_gamma": 0.0, "direction_loss_weight": 0.0, "self_correct": False},
        {"name": "SC_HFR_latent", "paper": "SC-HFR Full (+self-correct)", "loss_type": "sc_hfr_latent", "min_snr_gamma": 0.0, "direction_loss_weight": 0.0, "self_correct": True},
        {"name": "SC_HFR_minsnr5", "paper": "SC-HFR + Min-SNR-5", "loss_type": "sc_hfr_latent", "min_snr_gamma": 5.0, "direction_loss_weight": 0.0, "self_correct": True},
    ]
    if mode == "quick":
        candidates = [c for c in candidates if c["name"] in ("L0_mse", "L3_dual_space", "L6_norm_adaptive", "SC_HFR_latent")]

    rows = []
    for cand in candidates:
        if cancel is not None and cancel.is_set():
            break
        if log_fn:
            log_fn(f"  Loss showdown: {cand['name']} ({steps} steps, bs={bs}, src={data_source})…")
        net = build_dit(m, repa=repa).to(dev)
        net.load_state_dict(base_sd)
        opt = torch.optim.AdamW(net.parameters(), lr=lr, weight_decay=0.01, fused=use_cuda)
        scaler = torch.amp.GradScaler("cuda", enabled=amp)
        bal = L6Balance(device=dev) if cand["loss_type"] == "l6_norm_adaptive" else None
        cal = SCHFRCalibration(device=dev) if cand["loss_type"] == "sc_hfr_latent" else None

        val0, lcqi0 = _eval_val_metrics(net, v_batch, dev, amp)
        _empty_cache(dev)
        _reset_peak(dev)
        step_ms_list = []
        gmax = 0.0
        overflows = 0
        last_loss = None
        err = None
        try:
            for si in range(steps):
                z, h, mask = [x.to(dev) for x in t_batches[si]]
                if amp:
                    h = h.to(torch.float16)
                g_rng = torch.Generator(device="cpu").manual_seed(5000 + si)
                t_v = torch.empty((bs,)).uniform_(0.05, 0.90, generator=g_rng).to(dev)
                noise = torch.randn(z.shape, generator=g_rng).to(dev)
                opt.zero_grad(set_to_none=True)
                _sync(dev)
                t0 = time.perf_counter()
                with torch.autocast("cuda", enabled=amp, dtype=torch.float16):
                    loss, _ = flow_losses(
                        net, z, h, mask,
                        loss_type=cand["loss_type"],
                        t=t_v,
                        noise=noise,
                        min_snr_gamma=cand["min_snr_gamma"],
                        direction_weight=cand["direction_loss_weight"],
                        l6_balance=bal,
                        schfr_cal=cal,
                        curriculum_alpha=min(1.0, 0.5 + 0.5 * (si / max(1, steps - 1))),
                        self_correct=bool(cand["self_correct"] and si % 2 == 1),
                        defer_reduce=True,
                    )
                scaler.scale(loss).backward()
                scaler.unscale_(opt)
                gn = float(torch.nn.utils.clip_grad_norm_(net.parameters(), 1.0).item())
                old_sc = float(scaler.get_scale()) if amp else 1.0
                scaler.step(opt)
                scaler.update()
                new_sc = float(scaler.get_scale()) if amp else 1.0
                if amp and new_sc < old_sc:
                    overflows += 1
                    if bal is not None:
                        bal.discard_pending()
                    if cal is not None:
                        cal.discard_pending()
                else:
                    if bal is not None:
                        bal.commit(sync=False)
                    if cal is not None:
                        cal.commit(sync=False)
                _sync(dev)
                if si >= 1:
                    step_ms_list.append((time.perf_counter() - t0) * 1000.0)
                if math.isfinite(gn):
                    gmax = max(gmax, gn)
                else:
                    overflows += 1
                last_loss = float(loss.detach().item())
            val1, lcqi1 = _eval_val_metrics(net, v_batch, dev, amp)
            med_ms = sorted(step_ms_list)[len(step_ms_list) // 2] if step_ms_list else 0.0
            drop_pct = round(100.0 * (val0 - val1) / max(val0, 1e-8), 2)
            rows.append({
                "name": cand["name"],
                "paper": cand["paper"],
                "status": "PASS",
                "params": n_params,
                "step_ms": round(med_ms, 2),
                "img_per_s": round(bs / max(1e-6, med_ms / 1e3), 1) if med_ms > 0 else 0.0,
                "peak_gib": _peak_gib(dev),
                "grad_norm_max": round(gmax, 3),
                "overflow_skips": overflows,
                "train_loss_end": round(last_loss, 4) if last_loss is not None else None,
                "val_mse_start": val0,
                "val_mse_end": val1,
                "val_drop_pct": drop_pct,
                "lcqi_start": lcqi0,
                "lcqi_end": lcqi1,
                "lcqi_gain": round(lcqi1 - lcqi0, 2),
            })
        except Exception as exc:
            err = f"{type(exc).__name__}: {exc}"
            rows.append({"name": cand["name"], "paper": cand["paper"], "status": "FAIL", "error": err})
        finally:
            del net, opt, scaler, bal, cal
            gc.collect()
            _empty_cache(dev)

    ok_rows = [r for r in rows if r.get("status") == "PASS"]
    best_quality = max(ok_rows, key=lambda r: (r["lcqi_end"], r["val_drop_pct"]))["name"] if ok_rows else None
    best_speed = max(ok_rows, key=lambda r: r["img_per_s"])["name"] if ok_rows else None
    return {
        "data_source": data_source,
        "device": str(dev),
        "batch_size": bs,
        "steps": steps,
        "best_quality": best_quality,
        "best_speed": best_speed,
        "rows": rows,
    }


# ---------------------------------------------------------------------------
# 2. Architecture Showdown (T4-DiT-v2 vs Classic DiT vs E5 vs Dual-Stream vs B/2)
# ---------------------------------------------------------------------------

def run_arch_showdown(
    cfg: dict[str, Any],
    data_dir: Path | None,
    dev: torch.device,
    *,
    mode: str = "full",
    log_fn: Callable[[str], None] | None = None,
    cancel: Any = None,
) -> dict[str, Any]:
    use_cuda = dev.type == "cuda"
    amp = use_cuda
    base_m = copy.deepcopy(cfg["model"] if use_cuda else load_config(tiny=True)["model"])
    bs = (16 if mode == "quick" else 32) if use_cuda else 4
    steps = (4 if mode == "quick" else 8) if use_cuda else 4
    base_seq = 80 if use_cuda else 16

    specs = [
        ("Classic_DiT", base_seq, {"swiglu": False, "rmsnorm": False, "rope_2d": False, "qk_norm": False, "adaln_single": False, "fused_qkv": False, "registers": 0, "pad_text_mult": 0, "text_adapter_layers": 0, "long_skip": False, "dual_stream": False}),
        ("T4_DiT_v2", base_seq, {"swiglu": True, "rmsnorm": True, "rope_2d": True, "qk_norm": True, "adaln_single": True, "fused_qkv": True, "registers": 4, "pad_text_mult": 8, "text_adapter_layers": 0, "long_skip": False, "dual_stream": False}),
        ("T4_DiT_v2_no_pad77", 77 if use_cuda else 13, {"swiglu": True, "rmsnorm": True, "rope_2d": True, "qk_norm": True, "adaln_single": True, "fused_qkv": True, "registers": 4, "pad_text_mult": 0, "text_adapter_layers": 0, "long_skip": False, "dual_stream": False}),
        ("E4_no_adaln_single", base_seq, {"swiglu": True, "rmsnorm": True, "rope_2d": True, "qk_norm": True, "adaln_single": False, "fused_qkv": True, "registers": 4, "pad_text_mult": 8, "text_adapter_layers": 0, "long_skip": False, "dual_stream": False}),
        ("E5_adapter_longskip", base_seq, {"swiglu": True, "rmsnorm": True, "rope_2d": True, "qk_norm": True, "adaln_single": True, "fused_qkv": True, "registers": 4, "pad_text_mult": 8, "text_adapter_layers": 1, "long_skip": True, "dual_stream": False}),
        ("Dual_Stream_MMDiT", base_seq, {"swiglu": True, "rmsnorm": True, "rope_2d": True, "qk_norm": True, "adaln_single": True, "fused_qkv": False, "registers": 4, "pad_text_mult": 8, "text_adapter_layers": 0, "long_skip": False, "dual_stream": True}),
    ]
    if use_cuda and mode == "full":
        total_gib = torch.cuda.get_device_properties(dev).total_memory / 2**30
        if total_gib >= 13.5:
            specs.append(("T4_DiT_v2_B2_probe", base_seq, {"width": 768, "depth": 12, "heads": 12, "swiglu": True, "rmsnorm": True, "rope_2d": True, "qk_norm": True, "adaln_single": True, "fused_qkv": True, "registers": 4, "pad_text_mult": 8, "text_adapter_layers": 0, "long_skip": False, "dual_stream": False}))

    if mode == "quick":
        specs = [s for s in specs if s[0] in ("Classic_DiT", "T4_DiT_v2", "E5_adapter_longskip")]

    rows = []
    for name, seq_len, ov in specs:
        if cancel is not None and cancel.is_set():
            break
        m = {**base_m, **ov, "repa": False}
        cur_bs = 16 if ("B2_probe" in name and use_cuda) else bs
        if log_fn:
            log_fn(f"  Arch showdown: {name} (seq={seq_len}, bs={cur_bs})…")
        t_batches, v_batch, _src = _load_bench_batches(cfg, data_dir, dev, batch_size=cur_bs, n_train_batches=steps, seq_len=seq_len, model_cfg=m)
        net = opt = scaler = None
        try:
            net = build_dit(m, repa=False).to(dev)
            n_params = count_parameters(net)
            opt = torch.optim.AdamW(net.parameters(), lr=1e-4, weight_decay=0.01, fused=use_cuda)
            scaler = torch.amp.GradScaler("cuda", enabled=amp)
            norm_dt = []
            h0 = net.blocks[0].norm.register_forward_hook(lambda _mod, inp, _out: norm_dt.append(str(inp[0].dtype)) if not norm_dt and inp else None)
            _empty_cache(dev)
            _reset_peak(dev)
            val0, _ = _eval_val_metrics(net, v_batch, dev, amp)
            step_ms_list = []
            overflows = 0
            for si in range(steps):
                z, h, mask = [x.to(dev) for x in t_batches[si]]
                if amp:
                    h = h.to(torch.float16)
                t_v = torch.empty((cur_bs,), device=dev).uniform_(0.1, 0.85)
                opt.zero_grad(set_to_none=True)
                _sync(dev)
                t0 = time.perf_counter()
                with torch.autocast("cuda", enabled=amp, dtype=torch.float16):
                    loss, _ = flow_losses(net, z, h, mask, loss_type="l3_dual_space", t=t_v, self_correct=False)
                scaler.scale(loss).backward()
                scaler.unscale_(opt)
                torch.nn.utils.clip_grad_norm_(net.parameters(), 1.0)
                old_sc = float(scaler.get_scale()) if amp else 1.0
                scaler.step(opt)
                scaler.update()
                if amp and float(scaler.get_scale()) < old_sc:
                    overflows += 1
                _sync(dev)
                if si >= 1:
                    step_ms_list.append((time.perf_counter() - t0) * 1000.0)
            h0.remove()
            val1, _ = _eval_val_metrics(net, v_batch, dev, amp)
            med_ms = sorted(step_ms_list)[len(step_ms_list) // 2] if step_ms_list else 0.0
            rows.append({
                "name": name,
                "status": "PASS",
                "params": n_params,
                "params_m": round(n_params / 1e6, 2),
                "allreduce_mb_2gpu": _est_allreduce_mb(n_params, world=2),
                "seq_len": seq_len,
                "batch_size": cur_bs,
                "blk0_norm_dtype": norm_dt[0] if norm_dt else "unknown",
                "step_ms": round(med_ms, 2),
                "img_per_s": round(cur_bs / max(1e-6, med_ms / 1e3), 1) if med_ms > 0 else 0.0,
                "peak_gib": _peak_gib(dev),
                "overflow_skips": overflows,
                "val_drop_pct": round(100.0 * (val0 - val1) / max(val0, 1e-8), 2),
            })
        except torch.cuda.OutOfMemoryError:
            rows.append({"name": name, "status": "WARN", "error": "OOM at probe batch size", "batch_size": cur_bs})
        except Exception as exc:
            rows.append({"name": name, "status": "FAIL", "error": f"{type(exc).__name__}: {exc}"})
        finally:
            del net, opt, scaler
            gc.collect()
            _empty_cache(dev)

    ok_rows = [r for r in rows if r.get("status") == "PASS" and "B2_probe" not in r["name"]]
    best_speed = max(ok_rows, key=lambda r: r["img_per_s"])["name"] if ok_rows else None
    smallest = min(ok_rows, key=lambda r: r["params"])["name"] if ok_rows else None
    return {
        "device": str(dev),
        "best_speed": best_speed,
        "smallest_params": smallest,
        "rows": rows,
    }


# ---------------------------------------------------------------------------
# 3. Optimizer, Offload, Grad-Ckpt & Zero-Sync EMA Showdown
# ---------------------------------------------------------------------------

def run_opt_and_memory_showdown(
    cfg: dict[str, Any],
    data_dir: Path | None,
    dev: torch.device,
    *,
    mode: str = "full",
    log_fn: Callable[[str], None] | None = None,
    cancel: Any = None,
) -> dict[str, Any]:
    use_cuda = dev.type == "cuda"
    amp = use_cuda
    m = copy.deepcopy(cfg["model"] if use_cuda else load_config(tiny=True)["model"])
    seq_len = 80 if use_cuda else 16
    bs = (16 if mode == "quick" else 32) if use_cuda else 4
    steps = (4 if mode == "quick" else 8) if use_cuda else 5
    t_batches, v_batch, _src = _load_bench_batches(cfg, data_dir, dev, batch_size=bs, n_train_batches=steps, seq_len=seq_len, model_cfg=m)
    torch.manual_seed(42)
    base_sd = copy.deepcopy(build_dit(m, repa=False).state_dict())

    candidates = [
        {"name": "AdamW_GPU", "kind": "adamw", "lr": 1e-4 if use_cuda else 1e-3, "grad_ckpt": False, "ema_k": 1, "ema_cpu": False},
        {"name": "Muon_AdamW", "kind": "muon", "lr": 1e-4 if use_cuda else 1e-3, "grad_ckpt": False, "ema_k": 1, "ema_cpu": False},
        {"name": "NAdam_GPU", "kind": "nadam", "lr": 2e-4 if use_cuda else 2e-3, "grad_ckpt": False, "ema_k": 1, "ema_cpu": False},
        {"name": "CPUAdamW_offload", "kind": "cpu_adamw", "lr": 1e-4 if use_cuda else 1e-3, "grad_ckpt": False, "ema_k": 1, "ema_cpu": False},
        {"name": "AdamW_GradCkpt_ON", "kind": "adamw", "lr": 1e-4 if use_cuda else 1e-3, "grad_ckpt": True, "ema_k": 1, "ema_cpu": False},
        {"name": "AdamW_ZeroSync_EMA_K8", "kind": "adamw", "lr": 1e-4 if use_cuda else 1e-3, "grad_ckpt": False, "ema_k": 8, "ema_cpu": False},
    ]
    if use_cuda and mode == "full":
        candidates.append({"name": "AdamW_EMA_CPU_K1", "kind": "adamw", "lr": 1e-4, "grad_ckpt": False, "ema_k": 1, "ema_cpu": True})
    if mode == "quick":
        candidates = [c for c in candidates if c["name"] in ("AdamW_GPU", "Muon_AdamW", "AdamW_GradCkpt_ON")]

    rows = []
    for cand in candidates:
        if cancel is not None and cancel.is_set():
            break
        if cand["kind"] == "muon" and not hasattr(torch.optim, "Muon"):
            rows.append({"name": cand["name"], "status": "SKIP", "detail": "PyTorch build lacks torch.optim.Muon."})
            continue
        if log_fn:
            log_fn(f"  Optimizer/memory showdown: {cand['name']}…")
        net = ema_net = ema_up = opt = scaler = None
        try:
            net = build_dit(m, repa=False).to(dev)
            net.load_state_dict(base_sd)
            if cand["grad_ckpt"] and hasattr(net, "set_grad_checkpointing"):
                net.set_grad_checkpointing(True)
            if cand["kind"] == "cpu_adamw":
                opt = CPUAdamW(net.parameters(), lr=cand["lr"], weight_decay=0.01, betas=(0.9, 0.999), foreach=True)
            elif cand["kind"] == "nadam":
                opt = torch.optim.NAdam(net.parameters(), lr=cand["lr"], weight_decay=0.01)
            elif cand["kind"] == "muon":
                opt = build_optimizer(net, {"optimizer": "muon", "weight_decay": 0.01, "muon_lr": cand["lr"], "muon_momentum": 0.95}, cand["lr"], amp=amp)
            else:
                opt = build_optimizer(net, {"optimizer": "adamw", "weight_decay": 0.01}, cand["lr"], amp=amp)
            ema_dev = torch.device("cpu") if cand["ema_cpu"] else dev
            ema_net = build_dit(m, repa=False).to(ema_dev)
            ema_net.load_state_dict(base_sd)
            ema_up = EMAUpdater(net, ema_net, opt)
            scaler = torch.amp.GradScaler("cuda", enabled=amp)
            val0, _ = _eval_val_metrics(net, v_batch, dev, amp)
            _empty_cache(dev)
            _reset_peak(dev)
            step_ms = []
            for si in range(steps):
                z, h, mask = [x.to(dev) for x in t_batches[si]]
                if amp:
                    h = h.to(torch.float16)
                t_v = torch.empty((bs,), device=dev).uniform_(0.1, 0.85)
                opt.zero_grad(set_to_none=True)
                _sync(dev)
                t0 = time.perf_counter()
                with torch.autocast("cuda", enabled=amp, dtype=torch.float16):
                    loss, _ = flow_losses(net, z, h, mask, loss_type="l3_dual_space", t=t_v, self_correct=False)
                scaler.scale(loss).backward()
                scaler.unscale_(opt)
                torch.nn.utils.clip_grad_norm_(net.parameters(), 1.0)
                scaler.step(opt)
                scaler.update()
                if (si + 1) % cand["ema_k"] == 0:
                    ema_up(0.999 ** cand["ema_k"])
                _sync(dev)
                if si >= 1:
                    step_ms.append((time.perf_counter() - t0) * 1000.0)
            val1, _ = _eval_val_metrics(net, v_batch, dev, amp)
            med_ms = sorted(step_ms)[len(step_ms) // 2] if step_ms else 0.0
            rows.append({
                "name": cand["name"],
                "status": "PASS",
                "step_ms": round(med_ms, 2),
                "img_per_s": round(bs / max(1e-6, med_ms / 1e3), 1) if med_ms > 0 else 0.0,
                "peak_gib": _peak_gib(dev),
                "val_drop_pct": round(100.0 * (val0 - val1) / max(val0, 1e-8), 2),
            })
        except Exception as exc:
            rows.append({"name": cand["name"], "status": "FAIL", "error": f"{type(exc).__name__}: {exc}"})
        finally:
            del net, ema_net, ema_up, opt, scaler
            gc.collect()
            _empty_cache(dev)

    # Compute LR schedule milestones summary
    sched_rows = {}
    for pol in ("wsd", "hold_cosine", "cosine"):
        t_cfg = {"total_steps": 1000, "warmup_steps": 50, "lr": 1e-4, "final_lr": 1e-6, "lr_schedule": pol}
        sched_rows[pol] = {
            "step_50": round(lr_at_step(t_cfg, 50), 8),
            "step_500": round(lr_at_step(t_cfg, 500), 8),
            "step_750": round(lr_at_step(t_cfg, 750), 8),
            "step_900": round(lr_at_step(t_cfg, 900), 8),
            "step_1000": round(lr_at_step(t_cfg, 1000), 8),
        }

    ok_rows = [r for r in rows if r.get("status") == "PASS"]
    best_speed = max(ok_rows, key=lambda r: r["img_per_s"])["name"] if ok_rows else None
    gpu_row = next((r for r in ok_rows if r["name"] == "AdamW_GPU"), None)
    cpu_row = next((r for r in ok_rows if r["name"] == "CPUAdamW_offload"), None)
    offload_delta_pct = (
        round(100.0 * (cpu_row["img_per_s"] - gpu_row["img_per_s"]) / max(gpu_row["img_per_s"], 1e-6), 1)
        if gpu_row and cpu_row else None
    )
    return {
        "device": str(dev),
        "best_speed": best_speed,
        "cpu_offload_vs_gpu_pct": offload_delta_pct,
        "schedules": sched_rows,
        "rows": rows,
    }


# ---------------------------------------------------------------------------
# 4. Image Generation Speed & Quality Showdown (Samplers, CFG, Decoders, K4!)
# ---------------------------------------------------------------------------

def _latent_to_pil(z: Tensor) -> list[Image.Image]:
    arr = z.detach().float()
    if arr.ndim == 3:
        arr = arr.unsqueeze(0)
    rgb = arr[:, :3]
    out = []
    for i in range(rgb.size(0)):
        t = rgb[i]
        mn, mx = float(t.min().item()), float(t.max().item())
        norm = ((t - mn) / max(mx - mn, 1e-6) * 255.0).clamp(0, 255).byte().permute(1, 2, 0).cpu().numpy()
        out.append(Image.fromarray(norm).resize((128, 128), Image.Resampling.NEAREST))
    return out


def _save_grid_png(rows: list[list[Image.Image]], labels: list[str], out_path: Path) -> None:
    if not rows or not rows[0]:
        return
    h, w = rows[0][0].height, rows[0][0].width
    lw = 175
    cols = max(len(r) for r in rows)
    canvas = Image.new("RGB", (lw + cols * (w + 6) + 6, len(rows) * (h + 6) + 6), (240, 246, 255))
    draw = ImageDraw.Draw(canvas)
    for ri, row in enumerate(rows):
        y = 6 + ri * (h + 6)
        draw.text((8, y + max(4, h // 2 - 6)), labels[ri][:24], fill=(11, 37, 69))
        for ci, im in enumerate(row):
            tile = im.convert("RGB")
            if tile.size != (w, h):
                tile = tile.resize((w, h), Image.Resampling.NEAREST)
            canvas.paste(tile, (lw + 6 + ci * (w + 6), y))
    canvas.save(out_path)


def run_generation_showdown(
    cfg: dict[str, Any],
    data_dir: Path | None,
    train_dir: Path | None,
    out_dir: Path,
    dev: torch.device,
    *,
    mode: str = "full",
    log_fn: Callable[[str], None] | None = None,
    cancel: Any = None,
) -> dict[str, Any]:
    use_cuda = dev.type == "cuda"
    amp = use_cuda
    m = copy.deepcopy(cfg["model"] if use_cuda else load_config(tiny=True)["model"])
    repa = bool(m.get("repa") or float(cfg["train"].get("repa_weight", 0.0)) > 0.0)
    net = build_dit(m, repa=repa).to(dev).eval()
    ckpt_used = "fresh_seeded_dit"
    if train_dir and train_dir.is_dir():
        from src.config import digest
        expected_hash = digest(m, 20)
        for name in ("best.pt", "last.pt"):
            fp = train_dir / "checkpoints" / name
            if fp.is_file() and not fp.is_symlink():
                try:
                    sd = torch.load(fp, map_location="cpu", weights_only=True, mmap=True)
                    src_sd = sd.get("ema") or sd.get("model")
                    cfg_ok = (not sd.get("model_config_hash")) or sd.get("model_config_hash") == expected_hash
                    if src_sd and cfg_ok:
                        missing, unexpected = net.load_state_dict(src_sd, strict=False)
                        if len(missing) == 0 and len(unexpected) == 0:
                            ckpt_used = f"{name}@step{sd.get('step', '?')}"
                            del sd
                            break
                    del sd
                except Exception:
                    pass

    batch = 4 if use_cuda else 2
    seq_len = 80 if use_cuda else 16
    tdim = int(m["text_dim"])
    lat = int(m["latent"])
    g = torch.Generator(device="cpu").manual_seed(1701)
    noise = torch.randn((batch, 4, lat, lat), generator=g).to(dev)
    h_empty = torch.zeros((batch, seq_len, tdim), device=dev, dtype=torch.float32)
    h_text = (torch.randn((batch, seq_len, tdim), generator=g) * 0.4).to(dev)
    # Force distinct prompt vectors for prompt sensitivity check.
    h_text[1:] = h_text[1:] + 0.6
    m_empty = torch.ones((batch, seq_len), device=dev, dtype=torch.bool)
    m_text = torch.ones((batch, seq_len), device=dev, dtype=torch.bool)
    shift = float(cfg["train"].get("time_shift", 0.0))

    if log_fn:
        log_fn(f"  Generation showdown: computing RK4 reference ODE ({ckpt_used})…")
    ref_steps = 16 if (use_cuda and mode == "full") else (8 if use_cuda else 6)
    with torch.autocast("cuda", enabled=amp, dtype=torch.float16):
        z_ref = rk4_sample(net, noise, h_empty, m_empty, h_text, m_text, steps=ref_steps, guidance=4.0, time_shift=shift)
    _sync(dev)

    # 4a. Sampler sweep (matched steps & NFE!)
    if mode == "quick":
        plan = [("euler", 8), ("heun", 4), ("ab2", 8), ("am2_pc", 8)]
    elif use_cuda:
        plan = [
            ("euler", 8), ("euler", 16), ("euler", 25), ("euler", 40),
            ("heun", 4), ("heun", 8), ("heun", 12), ("heun", 20),
            ("ab2", 4), ("ab2", 8), ("ab2", 16), ("ab2", 25),
            ("am2_pc", 4), ("am2_pc", 8), ("am2_pc", 16), ("am2_pc", 25),
        ]
    else:
        plan = [("euler", 4), ("euler", 8), ("heun", 4), ("ab2", 4), ("ab2", 8), ("am2_pc", 4), ("am2_pc", 8)]

    sampler_rows = []
    grid_rows: list[list[Image.Image]] = []
    grid_labels: list[str] = []
    for sampler, steps in plan:
        if cancel is not None and cancel.is_set():
            break
        nfe = _nfe_count(sampler, steps, 4.0, (0.0, 1.0), shift)
        _reset_peak(dev)
        _sync(dev)
        t0 = time.perf_counter()
        try:
            with torch.autocast("cuda", enabled=amp, dtype=torch.float16):
                if sampler == "am2_pc":
                    z = am2_pc_sample(net, noise, h_empty, m_empty, h_text, m_text, steps=steps, guidance=4.0, time_shift=shift)
                else:
                    z = sample_latents(net, noise, h_empty, m_empty, h_text, m_text, steps=steps, guidance=4.0, sampler=sampler, time_shift=shift)
            _sync(dev)
            dt_ms = (time.perf_counter() - t0) * 1000.0
            psnr_ref = _psnr_tensor(z, z_ref)
            lcqi_ref = compute_latent_cqi(z, z_ref)
            sharp = round(_lap_var_tensor(z), 4)
            prompt_diff = round(float((z[0] - z[1]).abs().mean().item()), 4) if batch >= 2 else 0.0
            sampler_rows.append({
                "sampler": sampler,
                "steps": steps,
                "nfe": nfe,
                "total_ms": round(dt_ms, 1),
                "ms_per_img": round(dt_ms / batch, 1),
                "ms_per_nfe": round(dt_ms / max(1, nfe), 2),
                "peak_gib": _peak_gib(dev),
                "psnr_vs_rk4_db": psnr_ref,
                "lcqi_vs_rk4": lcqi_ref,
                "sharpness": sharp,
                "prompt_diff": prompt_diff,
                "status": "PASS",
            })
            if steps in (8, 16) and len(grid_rows) < 6:
                grid_rows.append(_latent_to_pil(z[:2]))
                grid_labels.append(f"{sampler} s={steps} ({round(dt_ms / batch)}ms)")
        except Exception as exc:
            sampler_rows.append({"sampler": sampler, "steps": steps, "nfe": nfe, "status": "FAIL", "error": f"{type(exc).__name__}: {exc}"})

    # 4b. Guidance & CFG tricks showdown (K1 single-pass bypass + Rescale-CFG + Limited-Interval!)
    cfg_specs = [
        ("CFG_1.0_K1_bypass", 1.0, 0.0, (0.0, 1.0)),
        ("CFG_1.5", 1.5, 0.0, (0.0, 1.0)),
        ("CFG_4.0_raw", 4.0, 0.0, (0.0, 1.0)),
        ("CFG_4.0_Rescale0.5", 4.0, 0.5, (0.0, 1.0)),
        ("CFG_4.0_Interval_0.2_0.8", 4.0, 0.0, (0.2, 0.8)),
        ("CFG_4.0_Rescale0.7_Int", 4.0, 0.7, (0.2, 0.8)),
    ]
    if mode == "quick":
        cfg_specs = cfg_specs[:4]
    g_steps = 16 if use_cuda else 6
    cfg_rows = []
    z_cfg4 = None
    for cname, gv, phi, iv in cfg_specs:
        if cancel is not None and cancel.is_set():
            break
        nfe = _nfe_count("ab2", g_steps, gv, iv, shift)
        _sync(dev)
        t0 = time.perf_counter()
        try:
            with torch.autocast("cuda", enabled=amp, dtype=torch.float16):
                z = sample_latents(
                    net, noise, h_empty, m_empty, h_text, m_text,
                    steps=g_steps, guidance=gv, sampler="ab2",
                    guidance_interval=iv, rescale_cfg=phi, time_shift=shift,
                )
            _sync(dev)
            dt_ms = (time.perf_counter() - t0) * 1000.0
            if cname == "CFG_4.0_raw":
                z_cfg4 = z
            clip_frac = round(100.0 * float((z.abs() > 4.0).float().mean().item()), 2)
            cfg_rows.append({
                "name": cname,
                "guidance": gv,
                "rescale_phi": phi,
                "interval": list(iv),
                "nfe": nfe,
                "ms_per_img": round(dt_ms / batch, 1),
                "latent_std": round(float(z.std().item()), 3),
                "clip_gt4_pct": clip_frac,
                "lcqi_vs_cfg4": compute_latent_cqi(z, z_cfg4) if z_cfg4 is not None else None,
                "status": "PASS",
            })
        except Exception as exc:
            cfg_rows.append({"name": cname, "status": "FAIL", "error": f"{type(exc).__name__}: {exc}"})

    # 4c. Real Decoder (SD-VAE vs TAESD) & K4 Flip Commutation Check (only on CUDA with real models).
    decoder_audit: dict[str, Any] = {"status": "SKIP", "reason": "Requires CUDA & HF SD-VAE/TAESD weights."}
    if use_cuda and not cfg.get("tiny") and mode == "full" and not (cancel is not None and cancel.is_set()):
        if log_fn:
            log_fn("  Generation showdown: checking SD-VAE vs TAESD speed/PSNR/CQI and K4 flip delta…")
        try:
            from src.data.worker import RealTAESD, RealVAE
            vae = RealVAE(cfg, dev)
            taesd = None
            try:
                taesd = RealTAESD(cfg, dev)
            except Exception as exc:
                decoder_audit["taesd_error"] = f"{type(exc).__name__}: {exc}"
            scale = float(vae.config.scaling_factor)

            # Decode sampled latent batch
            _sync(dev)
            t0 = time.perf_counter()
            sd_imgs = decode_latents(vae, z_ref)
            _sync(dev)
            sd_ms = (time.perf_counter() - t0) * 1000.0 / batch
            res: dict[str, Any] = {"status": "PASS", "sd_decode_ms_per_img": round(sd_ms, 1)}
            if taesd is not None:
                _sync(dev)
                t1 = time.perf_counter()
                ta_imgs = decode_latents(taesd, z_ref)
                _sync(dev)
                ta_ms = (time.perf_counter() - t1) * 1000.0 / batch
                psnrs = [_psnr_tensor(
                    torch.from_numpy(np.asarray(a, dtype=np.float32) / 255.0),
                    torch.from_numpy(np.asarray(b, dtype=np.float32) / 255.0),
                    data_range=1.0,
                ) for a, b in zip(ta_imgs, sd_imgs)]
                cqis = [compute_cqi(a, b) for a, b in zip(ta_imgs, sd_imgs)]
                res.update(
                    taesd_decode_ms_per_img=round(ta_ms, 1),
                    taesd_speedup_x=round(sd_ms / max(ta_ms, 1e-6), 2),
                    taesd_vs_sd_psnr_db=round(sum(psnrs) / len(psnrs), 2),
                    taesd_vs_sd_cqi=round(sum(cqis) / len(cqis), 2),
                )
                grid_rows = [sd_imgs[:2], ta_imgs[:2]]
                grid_labels = [f"SD-VAE ({sd_ms:.0f}ms)", f"TAESD ({ta_ms:.0f}ms)"]

            # K4 Flip commutation check on up to 4 real validation images (if available; zero raw images saved!).
            val_dir = (data_dir / "val_images") if data_dir else None
            if val_dir and val_dir.is_dir():
                val_files = sorted(val_dir.glob("*.png"))[:4]
                if val_files:
                    orig_x = []
                    for vp in val_files:
                        with Image.open(vp) as im:
                            orig_x.append(torch.from_numpy(np.asarray(im.convert("RGB"), dtype=np.uint8).copy()).permute(2, 0, 1))
                    xb = torch.stack(orig_x)
                    xb_flip = torch.flip(xb, dims=[-1])
                    m_orig, _ = vae.encode(xb)
                    m_flip_rgb, _ = vae.encode(xb_flip)
                    m_flip_lat = torch.flip(m_orig, dims=[-1])
                    rec_orig = decode_latents(vae, m_orig.to(dev) * scale)
                    rec_rgb = decode_latents(vae, m_flip_rgb.to(dev) * scale)
                    rec_lat = decode_latents(vae, m_flip_lat.to(dev) * scale)
                    p_orig = [_psnr_tensor(torch.from_numpy(np.asarray(r, dtype=np.float32) / 255.0), x.permute(1, 2, 0).float() / 255.0, data_range=1.0) for r, x in zip(rec_orig, xb)]
                    p_rgb = [_psnr_tensor(torch.from_numpy(np.asarray(r, dtype=np.float32) / 255.0), x.permute(1, 2, 0).float() / 255.0, data_range=1.0) for r, x in zip(rec_rgb, xb_flip)]
                    p_lat = [_psnr_tensor(torch.from_numpy(np.asarray(r, dtype=np.float32) / 255.0), x.permute(1, 2, 0).float() / 255.0, data_range=1.0) for r, x in zip(rec_lat, xb_flip)]
                    res["k4_sd_roundtrip_psnr_db"] = round(sum(p_orig) / len(p_orig), 2)
                    res["k4_flip_rgb_psnr_db"] = round(sum(p_rgb) / len(p_rgb), 2)
                    res["k4_flip_latent_psnr_db"] = round(sum(p_lat) / len(p_lat), 2)
                    res["k4_latent_flip_loss_db"] = round(res["k4_flip_latent_psnr_db"] - res["k4_flip_rgb_psnr_db"], 2)
            decoder_audit = res
            del vae, taesd
            _empty_cache(dev)
        except Exception as exc:
            decoder_audit = {"status": "WARN", "reason": f"Real decoder check skipped: {type(exc).__name__}: {exc}"}

    if grid_rows:
        try:
            _save_grid_png(grid_rows, grid_labels, out_dir / "gen_comparison_grid.png")
        except Exception:
            pass

    ok_samplers = [r for r in sampler_rows if r.get("status") == "PASS"]
    best_acc = max(ok_samplers, key=lambda r: (r["lcqi_vs_rk4"], r["psnr_vs_rk4_db"])) if ok_samplers else None
    best_fast = min(ok_samplers, key=lambda r: r["ms_per_img"]) if ok_samplers else None
    # Best efficiency: highest L-CQI under reasonable latency (<= median ms) or L-CQI / log(1 + ms)
    best_eff = max(ok_samplers, key=lambda r: r["lcqi_vs_rk4"] / max(1.0, math.log1p(r["ms_per_img"]))) if ok_samplers else None

    del net
    gc.collect()
    _empty_cache(dev)
    return {
        "device": str(dev),
        "checkpoint_used": ckpt_used,
        "rk4_ref_steps": ref_steps,
        "best_quality_sampler": f"{best_acc['sampler']}@{best_acc['steps']}" if best_acc else None,
        "best_fastest_sampler": f"{best_fast['sampler']}@{best_fast['steps']}" if best_fast else None,
        "best_balanced_sampler": f"{best_eff['sampler']}@{best_eff['steps']}" if best_eff else None,
        "samplers": sampler_rows,
        "guidance_tricks": cfg_rows,
        "decoder_audit": decoder_audit,
    }


# ---------------------------------------------------------------------------
# 5. Comparison Chart Generator (Matplotlib Agg -> PNGs in bundle.zip)
# ---------------------------------------------------------------------------

def generate_comparison_charts(telemetry: dict[str, Any], out_dir: Path) -> list[str]:
    saved: list[str] = []
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except Exception:
        return saved

    def _finish(fig, name: str) -> None:
        fp = out_dir / name
        fig.tight_layout()
        fig.savefig(fp, dpi=120, bbox_inches="tight", facecolor="#f7fbff")
        plt.close(fig)
        saved.append(name)

    try:
        losses = (telemetry.get("loss_showdown") or {}).get("rows") or []
        ok = [r for r in losses if r.get("status") == "PASS"]
        if ok:
            names = [r["name"] for r in ok]
            fig, (a1, a2) = plt.subplots(1, 2, figsize=(11, 4.2))
            a1.barh(names, [r["img_per_s"] for r in ok], color="#0b72e7")
            a1.set_title("Loss Showdown: Throughput (img/s)")
            a1.invert_yaxis()
            a2.barh(names, [r["lcqi_end"] for r in ok], color="#0f6c4f")
            a2.set_title("Loss Showdown: Val Single-Step L-CQI (%)")
            a2.invert_yaxis()
            _finish(fig, "chart_losses.png")
    except Exception:
        pass

    try:
        archs = (telemetry.get("arch_showdown") or {}).get("rows") or []
        ok = [r for r in archs if r.get("status") == "PASS"]
        if ok:
            names = [r["name"] for r in ok]
            fig, (a1, a2) = plt.subplots(1, 2, figsize=(11, 4.2))
            a1.barh(names, [r["img_per_s"] for r in ok], color="#0b72e7")
            a1.set_title("Architecture: Throughput (img/s)")
            a1.invert_yaxis()
            a2.barh(names, [r["params_m"] for r in ok], color="#52618c")
            a2.set_title("Architecture: Params (M)")
            a2.invert_yaxis()
            _finish(fig, "chart_architecture.png")
    except Exception:
        pass

    try:
        opts = (telemetry.get("opt_showdown") or {}).get("rows") or []
        ok = [r for r in opts if r.get("status") == "PASS"]
        if ok:
            names = [r["name"] for r in ok]
            fig, (a1, a2) = plt.subplots(1, 2, figsize=(11, 4.0))
            a1.barh(names, [r["img_per_s"] for r in ok], color="#0b72e7")
            a1.set_title("Optimizer & Offload: Throughput (img/s)")
            a1.invert_yaxis()
            a2.barh(names, [r["peak_gib"] for r in ok], color="#b46e00")
            a2.set_title("Peak VRAM (GiB)")
            a2.invert_yaxis()
            _finish(fig, "chart_optimizers.png")
    except Exception:
        pass

    try:
        samps = (telemetry.get("generation_showdown") or {}).get("samplers") or []
        ok = [r for r in samps if r.get("status") == "PASS"]
        if ok:
            fig, ax = plt.subplots(figsize=(8.5, 4.8))
            colors = {"euler": "#52618c", "heun": "#b46e00", "ab2": "#0b72e7", "am2_pc": "#0f6c4f"}
            for sname in ("euler", "heun", "ab2", "am2_pc"):
                pts = sorted([r for r in ok if r["sampler"] == sname], key=lambda x: x["ms_per_img"])
                if pts:
                    ax.plot([p["ms_per_img"] for p in pts], [p["lcqi_vs_rk4"] for p in pts],
                            marker="o", linewidth=2, color=colors.get(sname, "#0b72e7"), label=sname)
                    for p in pts:
                        ax.annotate(f"s={p['steps']}", (p["ms_per_img"], p["lcqi_vs_rk4"]), fontsize=8, xytext=(4, 2), textcoords="offset points")
            ax.set_xlabel("Latency (ms / image)")
            ax.set_ylabel("L-CQI vs RK4 reference (%)")
            ax.set_title("Sampler Pareto Frontier: Quality vs Speed")
            ax.grid(True, alpha=0.3)
            ax.legend()
            _finish(fig, "chart_samplers.png")
    except Exception:
        pass

    return saved
