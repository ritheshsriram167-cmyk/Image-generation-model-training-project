"""Calibrated quality metrics & exact-zero research losses (from Full research report).

Implements:
- Cancellation-free FP32 two-pass MS-SSIM error (bitwise 0.0 at equality, even on pure black).
- reflect16 exact-zero complex FFT loss (Parseval Hermitian weights + radial soft cutoff).
- Calibrated Pixel CQI (0-100%): S^0.25 * C^0.25 * E^0.20 * P^0.15 * L^0.15.
- Calibrated Latent L-CQI (0-100%): 4-channel latent structural/color/edge/phase/sharpness index.
"""
from __future__ import annotations

import math
import threading

import numpy as np
import torch
from PIL import Image
from torch import Tensor
from torch.nn import functional as F


def _to_bchw01(img: Image.Image | np.ndarray | Tensor) -> Tensor:
    if isinstance(img, Image.Image):
        arr = np.asarray(img.convert("RGB"), dtype=np.float32) / 255.0
        return torch.from_numpy(arr).permute(2, 0, 1).unsqueeze(0)
    if isinstance(img, np.ndarray):
        arr = img.astype(np.float32)
        if img.dtype == np.uint8:
            arr = arr / 255.0
        elif arr.size > 0 and arr.min() < -0.05:
            arr = (np.clip(arr, -1.0, 1.0) + 1.0) * 0.5
        elif arr.size > 0 and arr.max() > 1.5:
            arr = arr / 255.0
        t = torch.from_numpy(np.clip(arr, 0.0, 1.0))
        if t.ndim == 2:
            return t.unsqueeze(0).unsqueeze(0).expand(1, 3, -1, -1).contiguous()
        if t.ndim == 3:
            if t.shape[-1] in (1, 3, 4):
                t = t[..., :3].permute(2, 0, 1)
                if t.shape[0] == 1:
                    t = t.expand(3, -1, -1)
            elif t.shape[0] == 1:
                t = t.expand(3, -1, -1)
            return t.unsqueeze(0).contiguous()
        if t.ndim == 4:
            if t.shape[-1] in (1, 3, 4) and t.shape[1] not in (1, 3, 4):
                t = t[..., :3].permute(0, 3, 1, 2)
            if t.shape[1] == 1:
                t = t.expand(-1, 3, -1, -1)
            return t.contiguous()
        raise ValueError(f"Unsupported image array shape: {tuple(img.shape)}")
    t = img.detach().float()
    if t.ndim == 2:
        t = t.unsqueeze(0).unsqueeze(0).expand(1, 3, -1, -1)
    elif t.ndim == 3:
        t = t.unsqueeze(0)
    if t.ndim != 4:
        raise ValueError(f"Unsupported image tensor shape: {tuple(img.shape)}")
    if t.shape[1] == 4:
        t = t[:, :3]
    elif t.shape[1] == 1:
        t = t.expand(-1, 3, -1, -1)
    if img.dtype == torch.uint8:
        return (t / 255.0).contiguous()
    if t.numel() > 0 and t.min() < -0.05:
        t = (t.clamp(-1.0, 1.0) + 1.0) * 0.5
    elif t.numel() > 0 and t.max() > 1.5:
        t = t / 255.0
    return t.clamp(0.0, 1.0).contiguous()


_GAUSS_KERNEL_CACHE: dict[tuple[int, int, float, str], Tensor] = {}
_GAUSS_CACHE_LOCK = threading.Lock()


def _gauss_kernel(channels: int, k: int, sigma: float, device: torch.device) -> Tensor:
    key = (int(channels), int(k), round(float(sigma), 4), str(device))
    with _GAUSS_CACHE_LOCK:
        cached = _GAUSS_KERNEL_CACHE.get(key)
        if cached is not None:
            return cached
    coords = torch.arange(-(k // 2), k // 2 + 1, dtype=torch.float32, device=device)
    g = torch.exp(-0.5 * (coords / max(sigma, 1e-4)) ** 2)
    g = g / g.sum()
    k2 = (g[:, None] * g[None, :]).view(1, 1, k, k)
    kernel = k2.expand(channels, 1, k, k).contiguous()
    with _GAUSS_CACHE_LOCK:
        if len(_GAUSS_KERNEL_CACHE) > 64:
            _GAUSS_KERNEL_CACHE.clear()
        _GAUSS_KERNEL_CACHE[key] = kernel
    return kernel


def ssim_2pass_components(
    pred: Tensor,
    target: Tensor,
    *,
    k: int = 5,
    sigma: float = 1.0,
    data_range: float | Tensor = 1.0,
) -> tuple[Tensor, Tensor]:
    """FP32 cancellation-free two-pass SSIM score and error map (0.0/0.0 at equality)."""
    p = pred.float()
    t = target.float()
    c = p.shape[1]
    pad = k // 2
    if p.shape[-2] <= pad or p.shape[-1] <= pad:
        diff = (p - t).pow(2).mean(dim=(1, 2, 3))
        return torch.exp(-diff), diff
    w = _gauss_kernel(c, k, sigma, p.device)
    c1 = (0.01 * data_range) ** 2
    c2 = (0.03 * data_range) ** 2

    mp = p.mean(dim=(-2, -1), keepdim=True)
    mt = t.mean(dim=(-2, -1), keepdim=True)
    dp = p - mp
    dt = t - mt

    def _blur(x: Tensor) -> Tensor:
        with torch.autocast(device_type=x.device.type, enabled=False):
            return F.conv2d(F.pad(x.float(), (pad, pad, pad, pad), mode="reflect"), w, groups=c)

    with torch.autocast(device_type=p.device.type, enabled=False):
        mu_p = _blur(p)
        mu_t = _blur(t)
        delta_p = mu_p - mp
        delta_t = mu_t - mt
        var_p = (_blur(dp * dp) - delta_p * delta_p).clamp_min(0.0)
        var_t = (_blur(dt * dt) - delta_t * delta_t).clamp_min(0.0)
        diff_sq = (_blur((dp - dt) * (dp - dt)) - (delta_p - delta_t) * (delta_p - delta_t)).clamp_min(0.0)

        lum_den = mu_p * mu_p + mu_t * mu_t + c1
        lum_err = ((mu_p - mu_t) * (mu_p - mu_t)) / lum_den
        # Clamp lum_sim >= 0 so zero-centered signed SD-VAE latents with opposite signs (p=-t)
        # cannot flip the sign of cs_err and report near-zero error / ~96% similarity.
        lum_sim = ((2.0 * mu_p * mu_t + c1) / lum_den).clamp_min(0.0)
        cs_den = var_p + var_t + c2
        cs_err = diff_sq / cs_den
        err = (lum_err + lum_sim * cs_err).mean(dim=(1, 2, 3))
        score = (1.0 - (lum_err + lum_sim * cs_err)).clamp(0.0, 1.0).mean(dim=(1, 2, 3))
    return score, err


def reflect16_fft_loss(pred: Tensor, target: Tensor, *, r_cut: float = 0.85, eps: float = 1e-4) -> Tensor:
    """Exact-zero complex progressive FFT loss with reflect padding and Hermitian weights (FP32).

    Note: radial frequency uses unnormalized [0, sqrt(2)] (unlike src.model.flow's [0, 1] corner-normalized grid).
    """
    with torch.autocast(device_type=pred.device.type, enabled=False):
        p = pred.float()
        t = target.float()
        h, w = p.shape[-2], p.shape[-1]
        pad = min(16, max(0, min(h, w) - 1))
        if pad > 0:
            p = F.pad(p, (pad, pad, pad, pad), mode="reflect")
            t = F.pad(t, (pad, pad, pad, pad), mode="reflect")
        hp, wp = p.shape[-2], p.shape[-1]
        fp = torch.fft.rfft2(p, norm="ortho")
        ft = torch.fft.rfft2(t, norm="ortho")
        diff = fp - ft
        mag = torch.sqrt((diff.real.pow(2) + diff.imag.pow(2) + eps * eps)).sub(eps).clamp_min(0.0)
        err = torch.log1p(mag)

        wf = wp // 2 + 1
        mult = torch.full((hp, wf), 2.0, device=p.device, dtype=torch.float32)
        mult[:, 0] = 1.0
        if wp % 2 == 0:
            mult[:, -1] = 1.0
        fy = torch.fft.fftfreq(hp, device=p.device, dtype=torch.float32).view(hp, 1) * 2.0
        fx = torch.fft.rfftfreq(wp, device=p.device, dtype=torch.float32).view(1, wf) * 2.0
        rad = torch.sqrt(fy * fy + fx * fx)
        cutoff = torch.sigmoid((r_cut - rad) / 0.08)
        weights = (mult * cutoff).view(1, 1, hp, wf)
        return ((err * weights).sum() / (weights.sum() * p.shape[0] * p.shape[1]).clamp_min(1e-8))


def _sobel_grads(x: Tensor) -> tuple[Tensor, Tensor]:
    c = x.shape[1]
    kx = torch.tensor([[-1.0, 0.0, 1.0], [-2.0, 0.0, 2.0], [-1.0, 0.0, 1.0]], device=x.device, dtype=torch.float32) / 8.0
    ky = kx.T.contiguous()
    w = torch.stack((kx, ky))[:, None].repeat(c, 1, 1, 1)
    out = F.conv2d(F.pad(x, (1, 1, 1, 1), mode="reflect"), w, groups=c)
    return out[:, 0::2], out[:, 1::2]


def _fft_phase_coherence_per_sample(p: Tensor, t: Tensor) -> Tensor:
    fp = torch.fft.rfft2(p, norm="ortho")
    ft = torch.fft.rfft2(t, norm="ortho")
    cross = fp * torch.conj(ft)
    amp_p = torch.abs(fp)
    amp_t = torch.abs(ft)
    mask = torch.ones_like(amp_t)
    mask[..., 0, 0] = 0.0
    hp, wf = amp_t.shape[-2], amp_t.shape[-1]
    mult = torch.full((wf,), 2.0, device=p.device, dtype=torch.float32)
    mult[0] = 1.0
    if p.shape[-1] % 2 == 0 and wf > 1:
        mult[-1] = 1.0
    mult_mask = mask * mult.view(1, 1, 1, wf)
    num = ((cross.real / (amp_p * amp_t + 1e-8)) * amp_t * mult_mask).sum(dim=(1, 2, 3))
    den = (amp_t * mult_mask).sum(dim=(1, 2, 3)).clamp_min(1e-8)
    p_coh = (num / den).clamp(0.0, 1.0)
    # Smoothly approach 1.0 when both images are near-constant (no non-DC variance cliff).
    p_energy = (amp_p.pow(2) * mask).mean(dim=(1, 2, 3))
    t_energy = (amp_t.pow(2) * mask).mean(dim=(1, 2, 3))
    eps_var = 1e-6
    w_flat = eps_var / (p_energy + t_energy + eps_var)
    return (w_flat + (1.0 - w_flat) * p_coh).clamp(0.0, 1.0)


def _fft_phase_coherence(p: Tensor, t: Tensor) -> float:
    return float(_fft_phase_coherence_per_sample(p, t).mean().item())


def _lap_var_per_sample(x: Tensor) -> Tensor:
    if x.shape[-2] < 3 or x.shape[-1] < 3:
        return torch.zeros((x.shape[0],), device=x.device, dtype=torch.float32)
    lap = x[..., :-2, 1:-1] + x[..., 2:, 1:-1] + x[..., 1:-1, :-2] + x[..., 1:-1, 2:] - 4.0 * x[..., 1:-1, 1:-1]
    return lap.var(dim=(1, 2, 3), unbiased=False)


def _lap_var(x: Tensor) -> float:
    return float(_lap_var_per_sample(x).mean().item())


def _ms_ssim_score_per_sample(p: Tensor, t: Tensor, *, data_range: float | Tensor = 1.0) -> Tensor:
    weights = [0.3474, 0.3651, 0.2875]
    scores: list[Tensor] = []
    cp, ct = p, t
    for i, _w in enumerate(weights):
        s, _ = ssim_2pass_components(cp, ct, k=5, sigma=1.0, data_range=data_range)
        scores.append(s.clamp(0.0, 1.0))
        if i + 1 < len(weights) and cp.shape[-2] >= 10 and cp.shape[-1] >= 10:
            cp = F.avg_pool2d(cp, 2)
            ct = F.avg_pool2d(ct, 2)
        else:
            break
    ws = weights[: len(scores)]
    wsum = sum(ws)
    prod = torch.ones((p.shape[0],), device=p.device, dtype=torch.float32)
    for s, w in zip(scores, ws):
        prod = prod * s.clamp_min(0.0).pow(w / wsum)
    return prod


def _ms_ssim_score(p: Tensor, t: Tensor, *, data_range: float | Tensor = 1.0) -> float:
    return float(_ms_ssim_score_per_sample(p, t, data_range=data_range).mean().item())


def _rgb_to_ycbcr255(x: Tensor) -> Tensor:
    r, g, b = x[:, 0] * 255.0, x[:, 1] * 255.0, x[:, 2] * 255.0
    y = 0.299 * r + 0.587 * g + 0.114 * b
    cb = 128.0 - 0.168736 * r - 0.331264 * g + 0.5 * b
    cr = 128.0 + 0.5 * r - 0.418688 * g - 0.081312 * b
    return torch.stack([y, cb, cr], dim=1)


def compute_cqi(pred: Image.Image | np.ndarray | Tensor, target: Image.Image | np.ndarray | Tensor,
                *, round_score: bool = True) -> float:
    """Calibrated pixel Composite Quality Index in [0, 100] (exact=100, pure noise ~0.7)."""
    p = _to_bchw01(pred)
    t = _to_bchw01(target)
    if t.device != p.device:
        t = t.to(p.device)
    if p.shape[0] == 0 or t.shape[0] == 0:
        raise ValueError("compute_cqi requires a non-empty batch")
    if p.shape[0] != t.shape[0] or p.shape[1] != t.shape[1]:
        raise ValueError(f"compute_cqi shape mismatch: pred={tuple(p.shape)} target={tuple(t.shape)}")
    if p.shape[-2:] != t.shape[-2:]:
        t = F.interpolate(t, size=p.shape[-2:], mode="bilinear", align_corners=False)
    exact = (p - t).abs().amax(dim=(1, 2, 3)) < 1e-7
    s_b = _ms_ssim_score_per_sample(p, t, data_range=1.0)
    de_b = (_rgb_to_ycbcr255(p) - _rgb_to_ycbcr255(t)).pow(2).sum(dim=1).sqrt().mean(dim=(1, 2))
    c_b = torch.exp(-de_b / 35.0)
    pgx, pgy = _sobel_grads(p)
    tgx, tgy = _sobel_grads(t)
    dot_b = (pgx * tgx + pgy * tgy).mean(dim=(1, 2, 3))
    p_ms_b = (pgx * pgx + pgy * pgy).mean(dim=(1, 2, 3))
    t_ms_b = (tgx * tgx + tgy * tgy).mean(dim=(1, 2, 3))
    eps_g = 1e-4
    cos_b = ((dot_b + eps_g * eps_g) / (torch.sqrt(p_ms_b + eps_g * eps_g) * torch.sqrt(t_ms_b + eps_g * eps_g))).clamp(0.0, 1.0)
    p_mag = torch.sqrt(pgx * pgx + pgy * pgy + 1e-12)
    t_mag = torch.sqrt(tgx * tgx + tgy * tgy + 1e-12)
    mag_err_b = (p_mag - t_mag).abs().mean(dim=(1, 2, 3))
    mag_ref_b = t_mag.mean(dim=(1, 2, 3)).clamp_min(0.05)
    e_b = cos_b * torch.exp(-mag_err_b / mag_ref_b)
    p_b = _fft_phase_coherence_per_sample(p, t)
    vp_b = _lap_var_per_sample(p.mean(dim=1, keepdim=True))
    vt_b = _lap_var_per_sample(t.mean(dim=1, keepdim=True))
    l_b = torch.exp(-0.5 * torch.abs(torch.log((vp_b + 1e-6) / (vt_b + 1e-6))))
    score_b = 100.0 * (s_b ** 0.25) * (c_b ** 0.25) * (e_b ** 0.20) * (p_b ** 0.15) * (l_b ** 0.15)
    score_b = torch.where(exact, torch.full_like(score_b, 100.0), score_b)
    score = float(score_b.mean().item())
    return round(score, 2) if round_score else score


def compute_latent_cqi(pred: Tensor, target: Tensor) -> float:
    """Calibrated 4-channel Latent Quality Index (L-CQI) in [0, 100] (exact=100, noise ~1.3)."""
    p = pred.detach().float()
    t = target.detach().float()
    if p.ndim == 3:
        p = p.unsqueeze(0)
    if t.ndim == 3:
        t = t.unsqueeze(0)
    if p.ndim != 4 or t.ndim != 4 or p.shape != t.shape:
        raise ValueError(f"compute_latent_cqi requires matching 3D/4D shapes, got {tuple(p.shape)} vs {tuple(t.shape)}")
    if p.shape[0] == 0:
        raise ValueError("compute_latent_cqi requires a non-empty batch")
    if t.device != p.device:
        t = t.to(p.device)
    exact = (p - t).abs().amax(dim=(1, 2, 3)) < 1e-7
    data_range = (t.std(dim=(1, 2, 3), keepdim=True) * 6.0).clamp_min(1.0)
    s_b = _ms_ssim_score_per_sample(p, t, data_range=data_range)
    pf = p.flatten(2) - p.flatten(2).mean(dim=-1, keepdim=True)
    tf = t.flatten(2) - t.flatten(2).mean(dim=-1, keepdim=True)
    eps_c = 1e-3
    pf_ms = pf.pow(2).mean(dim=-1)
    tf_ms = tf.pow(2).mean(dim=-1)
    cov = (pf * tf).mean(dim=-1)
    corr = ((cov + eps_c * eps_c) / (torch.sqrt(pf_ms + eps_c * eps_c) * torch.sqrt(tf_ms + eps_c * eps_c))).clamp(0.0, 1.0)
    c_b = corr.mean(dim=-1)
    pgx, pgy = _sobel_grads(p)
    tgx, tgy = _sobel_grads(t)
    dot_b = (pgx * tgx + pgy * tgy).mean(dim=(1, 2, 3))
    p_ms_b = (pgx * pgx + pgy * pgy).mean(dim=(1, 2, 3))
    t_ms_b = (tgx * tgx + tgy * tgy).mean(dim=(1, 2, 3))
    eps_g = 1e-4
    cos_b = ((dot_b + eps_g * eps_g) / (torch.sqrt(p_ms_b + eps_g * eps_g) * torch.sqrt(t_ms_b + eps_g * eps_g))).clamp(0.0, 1.0)
    pm = torch.sqrt(pgx * pgx + pgy * pgy + 1e-12)
    tm = torch.sqrt(tgx * tgx + tgy * tgy + 1e-12)
    e_b = cos_b * torch.exp(-(pm - tm).abs().mean(dim=(1, 2, 3)) / tm.mean(dim=(1, 2, 3)).clamp_min(0.05))
    p_b = _fft_phase_coherence_per_sample(p, t)
    vp_b = _lap_var_per_sample(p)
    vt_b = _lap_var_per_sample(t)
    h_b = torch.exp(-0.5 * torch.abs(torch.log((vp_b + 1e-6) / (vt_b + 1e-6))))
    score_b = 100.0 * (s_b ** 0.25) * (c_b ** 0.20) * (e_b ** 0.20) * (p_b ** 0.15) * (h_b ** 0.20)
    score_b = torch.where(exact, torch.full_like(score_b, 100.0), score_b)
    return round(float(score_b.mean().item()), 2)
