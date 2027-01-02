"""Head-to-head research method, architecture, optimizer & image-generation showdown engine.

All training benchmarks use Fixed SC-HFR.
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
import threading
from concurrent.futures import ThreadPoolExecutor
from contextlib import nullcontext
from queue import Empty, SimpleQueue
import time
from pathlib import Path
from typing import Any, Callable

import numpy as np
import torch
from PIL import Image, ImageDraw
from torch import Tensor

from src.config import latent_hw, legacy_model, load_config, read_json
from src.metrics import compute_cqi, compute_latent_cqi
from src.model.dit import build_dit, count_parameters
from src.model.flow import flow_losses, shift_time
from src.model.sample import _pad_pair, _predict_velocity, _time_grid, am2_pc_sample, decode_latents, sample_latents
from src.train.optim import CPUAdamW, EMAUpdater, build_optimizer
from src.train.schedule import lr_at_step


_INIT_LOCK = threading.Lock()


def _reference_dit(config, *, repa=False):
    # Both benchmark threads construct modules on CPU. Isolate model initialization
    # without resetting any other thread's CUDA generators.
    with _INIT_LOCK, torch.random.fork_rng(devices=[]):
        torch.default_generator.manual_seed(42)
        return build_dit(config, repa=repa)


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

# am2_pc_sample is promoted into src.model.sample and imported above.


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
    passes = 0
    for t_val, t_next, dt in _time_grid(steps, shift):
        if sampler == "rk4":
            t_mid = t_val - 0.5 * dt
            pts = (t_val, t_mid, t_mid, t_next)
        elif sampler == "heun":
            pts = (t_val, t_next)
        else:
            pts = (t_val,)
        for tv in pts:
            guided = interval[0] <= tv <= interval[1] and guidance not in (0.0, 1.0)
            passes += 2 if guided else 1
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
    lat_h, lat_w = latent_hw(model_cfg)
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
                        rows = [store.get_item(it["shard"], it["row"], flipped=False) for it in items]
                        z = torch.stack([r["mean"] for r in rows]).float() * scale
                        if z.shape[-2] != lat_h or z.shape[-1] != lat_w:
                            z = torch.nn.functional.interpolate(z, size=(lat_h, lat_w), mode="bilinear", align_corners=False)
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
    coords_y = torch.linspace(-1.0, 1.0, lat_h).view(1, 1, lat_h, 1)
    coords_x = torch.linspace(-1.0, 1.0, lat_w).view(1, 1, 1, lat_w)
    def _synth(bs: int) -> tuple[Tensor, Tensor, Tensor]:
        cx = (torch.rand((bs, 1, 1, 1), generator=g) * 1.2 - 0.6)
        cy = (torch.rand((bs, 1, 1, 1), generator=g) * 1.2 - 0.6)
        rad = 0.25 + 0.35 * torch.rand((bs, 1, 1, 1), generator=g)
        blob = torch.exp(-((coords_x - cx).pow(2) + (coords_y - cy).pow(2)) / (2 * rad.pow(2)))
        color = torch.randn((bs, 4, 1, 1), generator=g) * 0.8
        z = (blob * color + 0.08 * torch.randn((bs, 4, lat_h, lat_w), generator=g)).float()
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
    base_m = copy.deepcopy(cfg["model"] if (use_cuda and not cfg.get("tiny")) else legacy_model(load_config(tiny=True)["model"]))
    is_nn4 = base_m.get("architecture") == "nn4_umem"
    lat_h, lat_w = latent_hw(base_m)
    is_landscape = lat_h != lat_w
    bs = ((2 if mode == "quick" else 4) if is_nn4 else (16 if mode == "quick" else 32)) if use_cuda else 4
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
    if is_nn4:
        specs.append(("NN4_UMemDiT", base_seq, {"architecture": "nn4_umem"}))
    if use_cuda and mode == "full":
        total_gib = torch.cuda.get_device_properties(dev).total_memory / 2**30
        if total_gib >= 13.5:
            specs.append(("T4_DiT_v2_B2_probe", base_seq, {"width": 768, "depth": 12, "heads": 12, "swiglu": True, "rmsnorm": True, "rope_2d": True, "qk_norm": True, "adaln_single": True, "fused_qkv": True, "registers": 4, "pad_text_mult": 8, "text_adapter_layers": 0, "long_skip": False, "dual_stream": False}))

    if mode == "quick":
        keep = ("Classic_DiT", "T4_DiT_v2", "E5_adapter_longskip", "NN4_UMemDiT")
        specs = [s for s in specs if s[0] in keep]

    rows = []
    batch_cache: dict[tuple[int, int], tuple] = {}
    for name, seq_len, ov in specs:
        if cancel is not None and cancel.is_set():
            break
        if name == "Classic_DiT" and is_landscape:
            rows.append({"name": name, "status": "SKIP", "detail": f"Fixed 2D positional embedding requires square latent grid (skipped for {lat_h}x{lat_w})."})
            continue
        m = {**base_m, **ov, "repa": False}
        if name != "NN4_UMemDiT":
            for k in ("architecture", "conv_ch", "mem_slots", "mlp_ratio"):
                m.pop(k, None)
        cur_bs = bs if is_nn4 else (16 if ("B2_probe" in name and use_cuda) else bs)
        if log_fn:
            log_fn(f"  Arch showdown: {name} (seq={seq_len}, bs={cur_bs})…")
        ck = (seq_len, cur_bs)
        if ck not in batch_cache:
            batch_cache[ck] = _load_bench_batches(cfg, data_dir, dev, batch_size=cur_bs, n_train_batches=steps, seq_len=seq_len, model_cfg=m)
        t_batches, v_batch, _src = batch_cache[ck]
        net = opt = scaler = None
        try:
            net = _reference_dit(m).to(dev)
            if is_nn4 and use_cuda:
                net.grad_checkpointing = bool(cfg["train"].get("grad_checkpointing", True))
            n_params = count_parameters(net)
            opt = torch.optim.AdamW(net.parameters(), lr=1e-4, weight_decay=0.01, fused=use_cuda)
            scaler = torch.amp.GradScaler("cuda", init_scale=1024.0, enabled=amp)
            bench_rng = torch.Generator(device=dev).manual_seed(123)
            norm_dt = []
            norm_mod = getattr(net.blocks[0], "norm", None) or getattr(net.blocks[0], "norm1", None)
            h0 = norm_mod.register_forward_hook(lambda _mod, inp, _out: norm_dt.append(str(inp[0].dtype)) if not norm_dt and inp else None) if norm_mod is not None else None
            _empty_cache(dev)
            _reset_peak(dev)
            val0, _ = _eval_val_metrics(net, v_batch, dev, amp)
            step_ms_list = []
            overflows = 0
            try:
                for si in range(steps):
                    z, h, mask = [x.to(dev) for x in t_batches[si]]
                    if amp:
                        h = h.to(torch.float16)
                    t_v = torch.empty((cur_bs,), device=dev).uniform_(0.1, 0.85, generator=bench_rng)
                    opt.zero_grad(set_to_none=True)
                    _sync(dev)
                    t0 = time.perf_counter()
                    with torch.autocast("cuda", enabled=amp, dtype=torch.float16):
                        loss, _ = flow_losses(net, z, h, mask, rng=bench_rng, loss_type="sc_hfr_latent", t=t_v, self_correct=False)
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
            finally:
                if h0 is not None:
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
    m = copy.deepcopy(cfg["model"] if (use_cuda and not cfg.get("tiny")) else legacy_model(load_config(tiny=True)["model"]))
    is_nn4 = m.get("architecture") == "nn4_umem"
    seq_len = 80 if use_cuda else 16
    bs = ((2 if mode == "quick" else 4) if is_nn4 else (16 if mode == "quick" else 32)) if use_cuda else 4
    steps = (4 if mode == "quick" else 8) if use_cuda else 5
    t_batches, v_batch, _src = _load_bench_batches(cfg, data_dir, dev, batch_size=bs, n_train_batches=steps, seq_len=seq_len, model_cfg=m)
    base_sd = _reference_dit(m).state_dict()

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
            net = _reference_dit(m).to(dev)
            net.load_state_dict(base_sd)
            if cand["grad_ckpt"]:
                net.grad_checkpointing = True
            if cand["kind"] == "cpu_adamw":
                opt = CPUAdamW(net.parameters(), lr=cand["lr"], weight_decay=0.01, betas=(0.9, 0.999), foreach=True)
            elif cand["kind"] == "nadam":
                opt = torch.optim.NAdam(net.parameters(), lr=cand["lr"], weight_decay=0.01)
            elif cand["kind"] == "muon":
                opt = build_optimizer(net, {"optimizer": "muon", "weight_decay": 0.01, "muon_lr": cand["lr"], "muon_momentum": 0.95}, cand["lr"], amp=amp)
            else:
                opt = build_optimizer(net, {"optimizer": "adamw", "weight_decay": 0.01}, cand["lr"], amp=amp)
            ema_dev = torch.device("cpu") if cand["ema_cpu"] else dev
            ema_net = _reference_dit(m).to(ema_dev)
            ema_net.load_state_dict(base_sd)
            ema_up = EMAUpdater(net, ema_net, opt)
            scaler = torch.amp.GradScaler("cuda", init_scale=1024.0, enabled=amp)
            val0, _ = _eval_val_metrics(net, v_batch, dev, amp)
            _empty_cache(dev)
            _reset_peak(dev)
            step_ms = []
            overflows = 0
            t_gen = torch.Generator(device=dev).manual_seed(1701 + steps)
            for si in range(steps):
                z, h, mask = [x.to(dev) for x in t_batches[si]]
                if amp:
                    h = h.to(torch.float16)
                t_v = torch.empty((bs,), device=dev).uniform_(0.1, 0.85, generator=t_gen)
                opt.zero_grad(set_to_none=True)
                _sync(dev)
                t0 = time.perf_counter()
                with torch.autocast("cuda", enabled=amp, dtype=torch.float16):
                    loss, _ = flow_losses(net, z, h, mask, loss_type="sc_hfr_latent", t=t_v, rng=t_gen, self_correct=False)
                scaler.scale(loss).backward()
                scaler.unscale_(opt)
                torch.nn.utils.clip_grad_norm_(net.parameters(), 1.0)
                old_sc = float(scaler.get_scale()) if amp else 1.0
                scaler.step(opt)
                scaler.update()
                skipped = bool(amp and float(scaler.get_scale()) < old_sc)
                if skipped:
                    overflows += 1
                elif (si + 1) % cand["ema_k"] == 0:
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
                "overflow_skips": overflows,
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
    lh, lw = rgb.shape[-2:]
    long_side = 256 if lh != lw else 128
    tw = max(1, round(long_side * lw / max(lh, lw)))
    th = max(1, round(long_side * lh / max(lh, lw)))
    out = []
    for i in range(rgb.size(0)):
        t = rgb[i]
        mn, mx = float(t.min().item()), float(t.max().item())
        norm = ((t - mn) / max(mx - mn, 1e-6) * 255.0).clamp(0, 255).byte().permute(1, 2, 0).cpu().numpy()
        out.append(Image.fromarray(norm).resize((tw, th), Image.Resampling.NEAREST))
    return out


def _save_grid_png(rows: list[list[Image.Image]], labels: list[str], out_path: Path) -> None:
    if not rows or not any(rows):
        return
    lw = 175
    row_heights = [max((im.height for im in row), default=0) for row in rows]
    max_row_w = max((sum(im.width + 6 for im in row) for row in rows), default=0)
    total_h = sum(rh + 6 for rh in row_heights) + 6
    canvas = Image.new("RGB", (lw + max_row_w + 6, total_h), (240, 246, 255))
    draw = ImageDraw.Draw(canvas)
    y = 6
    for ri, row in enumerate(rows):
        rh = row_heights[ri]
        draw.text((8, y + max(4, rh // 2 - 6)), labels[ri][:24], fill=(11, 37, 69))
        x = lw + 6
        for im in row:
            tile = im.convert("RGB")
            canvas.paste(tile, (x, y + (rh - tile.height) // 2))
            x += tile.width + 6
        y += rh + 6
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
    m = copy.deepcopy(cfg["model"] if (use_cuda and not cfg.get("tiny")) else legacy_model(load_config(tiny=True)["model"]))
    repa = bool(m.get("repa") or (m.get("architecture") != "nn4_umem" and float(cfg["train"].get("repa_weight", 0.0)) > 0.0))
    net = _reference_dit(m, repa=repa).to(dev).eval()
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
                        expected = net.state_dict()
                        if src_sd.keys() == expected.keys() and all(src_sd[k].shape == v.shape for k, v in expected.items()):
                            net.load_state_dict(src_sd, strict=True)
                            ckpt_used = f"{name}@step{sd.get('step', '?')}"
                            del sd
                            break
                    del sd
                except Exception:
                    pass

    batch = 4 if use_cuda else 2
    seq_len = 80 if use_cuda else 16
    tdim = int(m["text_dim"])
    lat_h, lat_w = latent_hw(m)
    g = torch.Generator(device="cpu").manual_seed(1701)
    # Shared initial noise across batch items so prompt_diff measures prompt conditioning, not random noise deltas.
    noise = torch.randn((1, 4, lat_h, lat_w), generator=g).expand(batch, -1, -1, -1).contiguous().to(dev)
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
    cfg_sampler = str(cfg.get("sample", {}).get("sampler", "am2_pc"))
    if cfg_sampler not in ("euler", "heun", "ab2", "am2_pc"):
        cfg_sampler = "am2_pc"
    # All jobs share one reference, weights, noise, prompts and ordering. Each device
    # owns its module, stream and timing counters for the entire sweep.
    jobs = [(sampler, steps, 4., 0., (0., 1.), None) for sampler, steps in plan]
    jobs += [(cfg_sampler, g_steps, gv, phi, iv, name) for name, gv, phi, iv in cfg_specs]
    inputs = (noise, h_empty, m_empty, h_text, m_text)
    lanes = [(dev, net, inputs, z_ref)]
    clone = peer_inputs = reference = None
    peer_devs: list[torch.device] = []
    if use_cuda and torch.cuda.device_count() > 1 and dev.index in (0, None):
        peer = torch.device("cuda", 1)
        if torch.cuda.get_device_name(dev) == torch.cuda.get_device_name(peer):
            try:
                with torch.cuda.device(peer):
                    clone = copy.deepcopy(net).to(peer).eval()
                    clone._rope_cache.clear()
                    peer_inputs = tuple(t.to(peer) for t in inputs)
                    reference = z_ref.to(peer)
                    with torch.no_grad(), torch.autocast("cuda", dtype=torch.float16):
                        sample_latents(clone, *peer_inputs, steps=1, guidance=4., sampler="euler", time_shift=shift)
                    _sync(peer)
                    lanes.append((peer, clone, peer_inputs, reference))
                    peer_devs.append(peer)
            except (RuntimeError, MemoryError) as exc:
                clone = peer_inputs = reference = None
                gc.collect()
                with torch.cuda.device(peer):
                    _empty_cache(peer)
                if log_fn:
                    log_fn(f"Second sampler GPU unavailable ({type(exc).__name__}). Using GPU 0.")
    if log_fn:
        log_fn(f"Sampling {len(jobs)} configurations on {len(lanes)} device(s)")
    results = [None] * len(jobs)
    pending = SimpleQueue()
    # Reserve one job per device, then let the next idle worker take the most expensive remaining job.
    for index in sorted(range(len(lanes), len(jobs)), key=lambda j: -_nfe_count(
            jobs[j][0], jobs[j][1], jobs[j][2], jobs[j][4], shift)):
        pending.put(index)

    @torch.no_grad()
    def run_lane(index):
        device, model, args, ref = lanes[index]
        with torch.cuda.device(device) if use_cuda else nullcontext():
            while cancel is None or not cancel.is_set():
                sampler, steps, gv, phi, iv, name = jobs[index]
                nfe = _nfe_count(sampler, steps, gv, iv, shift)
                row = {"device": str(device), "nfe": nfe, "steps": steps}
                if name is None:
                    row["sampler"] = sampler
                else:
                    row.update(name=name, guidance=gv, rescale_phi=phi, interval=list(iv))
                try:
                    _reset_peak(device)
                    _sync(device)
                    t0 = time.perf_counter()
                    with torch.autocast("cuda", enabled=amp, dtype=torch.float16):
                        if sampler == "am2_pc":
                            z = am2_pc_sample(
                                model, *args, steps=steps, guidance=gv,
                                guidance_interval=iv, rescale_cfg=phi, time_shift=shift,
                            )
                        else:
                            z = sample_latents(model, *args, steps=steps, guidance=gv, sampler=sampler,
                                               guidance_interval=iv, rescale_cfg=phi, time_shift=shift)
                    _sync(device)
                    dt_ms = (time.perf_counter()-t0)*1000
                    row.update(status="PASS", ms_per_img=round(dt_ms/batch, 1))
                    if name is None:
                        row.update(total_ms=round(dt_ms, 1), ms_per_nfe=round(dt_ms/max(1, nfe), 2),
                                   peak_gib=_peak_gib(device), psnr_vs_rk4_db=_psnr_tensor(z, ref),
                                   lcqi_vs_rk4=compute_latent_cqi(z, ref), sharpness=round(_lap_var_tensor(z), 4),
                                   prompt_diff=round(float((z[0]-z[1]).abs().mean().item()), 4))
                        preview = _latent_to_pil(z[:2]) if steps in (8, 16) else None
                    else:
                        row.update(latent_std=round(float(z.std().item()), 3),
                                   clip_gt4_pct=round(100*float((z.abs()>4.).float().mean().item()), 2),
                                   lcqi_vs_cfg4=None)
                        preview = z.to(dev)
                    results[index] = row, preview
                except Exception as exc:
                    row.update(status="FAIL", error=f"{type(exc).__name__}: {exc}")
                    results[index] = row, None
                try:
                    index = pending.get_nowait()
                except Empty:
                    break

    try:
        if len(lanes) == 2:
            with ThreadPoolExecutor(max_workers=2) as pool:
                list(pool.map(run_lane, range(2)))
        else:
            run_lane(0)
    finally:
        lanes.clear()
        clone = peer_inputs = reference = None
        if peer_devs:
            gc.collect()
            for pd in peer_devs:
                with torch.cuda.device(pd):
                    _empty_cache(pd)
    sampler_rows, grid_rows, grid_labels, cfg_rows, cfg_latents = [], [], [], [], {}
    for item in results:
        if item is None:
            continue
        row, preview = item
        if "sampler" in row:
            sampler_rows.append(row)
            if preview is not None and len(grid_rows) < 6:
                grid_rows.append(preview)
                grid_labels.append(f"{row['sampler']} s={row['steps']} ({round(row['ms_per_img'])}ms)")
        else:
            cfg_rows.append(row)
            if preview is not None:
                cfg_latents[row["name"]] = preview
    z_cfg4 = cfg_latents.get("CFG_4.0_raw")
    # Backfill lcqi_vs_cfg4 for ALL rows (including CFG_1.0 and CFG_1.5 run before CFG_4.0_raw!).
    if z_cfg4 is not None:
        for row in cfg_rows:
            if row.get("status") == "PASS" and row["name"] in cfg_latents:
                row["lcqi_vs_cfg4"] = compute_latent_cqi(cfg_latents[row["name"]], z_cfg4)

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

            # Warm up SD-VAE & TAESD once so allocator/cuDNN init doesn't skew taesd_speedup_x.
            _ = decode_latents(vae, z_ref[:1])
            _sync(dev)
            t0 = time.perf_counter()
            sd_imgs = decode_latents(vae, z_ref)
            _sync(dev)
            sd_ms = (time.perf_counter() - t0) * 1000.0 / batch
            res: dict[str, Any] = {"status": "PASS", "sd_decode_ms_per_img": round(sd_ms, 1)}
            if taesd is not None:
                _ = decode_latents(taesd, z_ref[:1])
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
                # Append decoder comparison rows instead of overwriting the sampler grid!
                grid_rows.extend([sd_imgs[:2], ta_imgs[:2]])
                grid_labels.extend([f"SD-VAE ({sd_ms:.0f}ms)", f"TAESD ({ta_ms:.0f}ms)"])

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
