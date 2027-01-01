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
        if img.dtype == np.uint8 or arr.max() > 1.5:
            arr = arr / 255.0
        t = torch.from_numpy(arr)
        if t.ndim == 3 and t.shape[-1] in (1, 3, 4):
            t = t[..., :3].permute(2, 0, 1)
        return t.unsqueeze(0) if t.ndim == 3 else t
    t = img.detach().float()
    if t.ndim == 3:
        t = t.unsqueeze(0)
    if img.dtype == torch.uint8:
        return t / 255.0
    if t.min() < -0.05:
        t = (t.clamp(-1.0, 1.0) + 1.0) * 0.5
    elif t.max() > 1.5:
        t = t / 255.0
    return t.clamp(0.0, 1.0)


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
    """Exact-zero complex progressive FFT loss with reflect padding and Hermitian weights (FP32)."""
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


def _fft_phase_coherence(p: Tensor, t: Tensor) -> float:
    fp = torch.fft.rfft2(p, norm="ortho")
    ft = torch.fft.rfft2(t, norm="ortho")
    cross = fp * torch.conj(ft)
    amp_p = torch.abs(fp)
    amp_t = torch.abs(ft)
    mask = torch.ones_like(amp_t)
    mask[..., 0, 0] = 0.0
    num = (cross.real / (amp_p * amp_t + 1e-8)) * amp_t * mask
    den = (amp_t * mask).sum().clamp_min(1e-8)
    return float((num.sum() / den).clamp(0.0, 1.0).item())


def _lap_var(x: Tensor) -> float:
    if x.shape[-2] < 3 or x.shape[-1] < 3:
        return 0.0
    lap = x[..., :-2, 1:-1] + x[..., 2:, 1:-1] + x[..., 1:-1, :-2] + x[..., 1:-1, 2:] - 4.0 * x[..., 1:-1, 1:-1]
    return float(lap.var(unbiased=False).item())


def _ms_ssim_score(p: Tensor, t: Tensor, *, data_range: float = 1.0) -> float:
    weights = [0.3474, 0.3651, 0.2875]
    scores = []
    cp, ct = p, t
    for i, _w in enumerate(weights):
        s, _ = ssim_2pass_components(cp, ct, k=5, sigma=1.0, data_range=data_range)
        scores.append(float(s.mean().clamp(0.0, 1.0).item()))
        if i + 1 < len(weights) and cp.shape[-2] >= 10 and cp.shape[-1] >= 10:
            cp = F.avg_pool2d(cp, 2)
            ct = F.avg_pool2d(ct, 2)
        else:
            break
    ws = weights[: len(scores)]
    wsum = sum(ws)
    prod = 1.0
    for s, w in zip(scores, ws):
        prod *= max(s, 0.0) ** (w / wsum)
    return float(prod)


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
    if p.shape != t.shape:
        t = F.interpolate(t, size=p.shape[-2:], mode="bilinear", align_corners=False)
    if float((p - t).abs().max().item()) < 1e-7:
        return 100.0
    s_val = _ms_ssim_score(p, t, data_range=1.0)
    de = float((_rgb_to_ycbcr255(p) - _rgb_to_ycbcr255(t)).pow(2).sum(dim=1).sqrt().mean().item())
    c_val = math.exp(-de / 35.0)
    pgx, pgy = _sobel_grads(p)
    tgx, tgy = _sobel_grads(t)
    dot = (pgx * tgx + pgy * tgy).sum()
    p_mag = torch.sqrt(pgx * pgx + pgy * pgy + 1e-12)
    t_mag = torch.sqrt(tgx * tgx + tgy * tgy + 1e-12)
    cos = float((dot / (p_mag.pow(2).sum().sqrt() * t_mag.pow(2).sum().sqrt() + 1e-8)).clamp(0.0, 1.0).item())
    mag_err = float((p_mag - t_mag).abs().mean().item())
    mag_ref = max(float(t_mag.mean().item()), 0.05)
    e_val = cos * math.exp(-mag_err / mag_ref)
    p_val = _fft_phase_coherence(p, t)
    vp, vt = _lap_var(p.mean(dim=1, keepdim=True)), _lap_var(t.mean(dim=1, keepdim=True))
    l_val = math.exp(-0.5 * abs(math.log((vp + 1e-6) / (vt + 1e-6))))
    score = 100.0 * (s_val ** 0.25) * (c_val ** 0.25) * (e_val ** 0.20) * (p_val ** 0.15) * (l_val ** 0.15)
    return round(score, 2) if round_score else score


def compute_latent_cqi(pred: Tensor, target: Tensor) -> float:
    """Calibrated 4-channel Latent Quality Index (L-CQI) in [0, 100] (exact=100, noise ~1.3)."""
    p = pred.detach().float()
    t = target.detach().float()
    if p.ndim == 3:
        p = p.unsqueeze(0)
    if t.ndim == 3:
        t = t.unsqueeze(0)
    if float((p - t).abs().max().item()) < 1e-7:
        return 100.0
    data_range = (t.std(dim=(1, 2, 3), keepdim=True) * 6.0).clamp_min(1.0)
    s_val = _ms_ssim_score(p, t, data_range=data_range)
    pf = p.flatten(2) - p.flatten(2).mean(dim=-1, keepdim=True)
    tf = t.flatten(2) - t.flatten(2).mean(dim=-1, keepdim=True)
    corr = (pf * tf).sum(dim=-1) / (pf.norm(dim=-1) * tf.norm(dim=-1) + 1e-8)
    c_val = float(corr.mean().clamp(0.0, 1.0).item())
    pgx, pgy = _sobel_grads(p)
    tgx, tgy = _sobel_grads(t)
    pm = torch.sqrt(pgx * pgx + pgy * pgy + 1e-12)
    tm = torch.sqrt(tgx * tgx + tgy * tgy + 1e-12)
    cos = float(((pgx * tgx + pgy * tgy).sum() / (pm.pow(2).sum().sqrt() * tm.pow(2).sum().sqrt() + 1e-8)).clamp(0.0, 1.0).item())
    e_val = cos * math.exp(-float((pm - tm).abs().mean().item()) / max(float(tm.mean().item()), 0.05))
    p_val = _fft_phase_coherence(p, t)
    vp, vt = _lap_var(p), _lap_var(t)
    h_val = math.exp(-0.5 * abs(math.log((vp + 1e-6) / (vt + 1e-6))))
    return round(100.0 * (s_val ** 0.25) * (c_val ** 0.20) * (e_val ** 0.20) * (p_val ** 0.15) * (h_val ** 0.20), 2)
