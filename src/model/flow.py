"""Rectified flow objective (t=0 data, t=1 noise) with research losses (L0 MSE, L3 dual-space hybrid,
L6 time-bin balancing, SC-HFR latent hierarchical self-correcting flow, SNR weighting, SD3 time shift,
velocity direction & REPA)."""
import math
from typing import Any

import torch
import torch.distributed as dist
from torch import Tensor
from torch.nn import functional as F


def pseudo_charbonnier(err: Tensor, delta: float = 0.5) -> Tensor:
    d = float(delta)
    # Rationalized 2d * (sqrt(e^2 + d^2) - d) avoids cancellation near zero.
    squared = err.square()
    return (2.0 * d) * squared / (torch.sqrt(squared + d * d) + d)


_LOSS_KERNEL_CACHE: dict[tuple[Any, ...], Any] = {}


def _get_bin_arange(bins: int, device: torch.device) -> Tensor:
    key = ("bin_arange", int(bins), str(device))
    cached = _LOSS_KERNEL_CACHE.get(key)
    if cached is not None:
        return cached
    ar = torch.arange(int(bins), device=device, dtype=torch.long)
    if len(_LOSS_KERNEL_CACHE) > 64:
        _LOSS_KERNEL_CACHE.clear()
    _LOSS_KERNEL_CACHE[key] = ar
    return ar


class L6Balance:
    """Causal time-bin statistics. Commit only after a successful optimizer update."""

    def __init__(self, device, saved=None, *, distributed=False):
        self.distributed = distributed
        self.history = torch.ones(17, device=device, dtype=torch.float32)
        self.pending = torch.zeros((2, 16), device=device, dtype=torch.float32)
        self.restore(saved)

    @torch.no_grad()
    def restore(self, saved=None):
        self.pending.zero_()
        if saved is None:
            self.history.fill_(1.0)
        else:
            self.history.copy_(saved)

    def snapshot(self):
        return self.history.detach().to("cpu", copy=True)

    @torch.no_grad()
    def weights(self, ell, t):
        # The research script bins clean fraction s. The lab clocks time from data to noise.
        bins = ((1.0 - t) * 16).long().clamp_(0, 15)
        u = self.history[bins].clamp_min(1e-4).log().clamp_(-0.8, 1.5)
        w = torch.rsqrt(1.0 + (ell / (3.0 * self.history[-1]).clamp_min(1e-4)).square())
        # Tiny dense reduction also avoids per-bin host synchronization on CUDA.
        members = (bins[:, None] == _get_bin_arange(16, t.device)).float()
        totals = torch.cat(((members * ell[:, None]).sum(0), members.sum(0), w.sum().view(1)))
        if self.distributed:
            dist.all_reduce(totals)
        self.pending.add_(totals[:32].view(2, 16))
        return w / (totals[-1] / totals[16:32].sum() + 1e-6) * torch.exp(-u), u + 0.8

    @torch.no_grad()
    def commit(self):
        sums, counts = self.pending.unbind()
        means = (sums / counts.clamp_min(1)).clamp_(1e-4, 1e3)
        current = self.history[:16]
        current.lerp_(torch.where(counts > 0, means, current), 0.05)
        self.history[-1].lerp_((sums.sum() / counts.sum().clamp_min(1)).clamp_(1e-4, 1e3), 0.05)
        self.pending.zero_()


# ---------------------------------------------------------------------------
# SC-HFR Latent: Hierarchical Self-Correcting Flow Refinement + Calibration
# ---------------------------------------------------------------------------


def _get_gauss_kernel(c: int, sigma: float, device: torch.device) -> tuple[Tensor, int]:
    radius = min(2, max(1, int(math.ceil(2.0 * sigma))))
    key = ("gauss", c, radius, round(float(sigma), 3), str(device))
    cached = _LOSS_KERNEL_CACHE.get(key)
    if cached is not None:
        return cached
    coords = torch.arange(-radius, radius + 1, device=device, dtype=torch.float32)
    g1d = torch.exp(-(coords * coords) / (2.0 * max(sigma, 1e-4) ** 2))
    g1d = g1d / g1d.sum()
    k2d = (g1d[:, None] * g1d[None, :]).view(1, 1, 2 * radius + 1, 2 * radius + 1)
    kernel = k2d.expand(c, 1, -1, -1).contiguous()
    if len(_LOSS_KERNEL_CACHE) > 64:
        _LOSS_KERNEL_CACHE.clear()
    _LOSS_KERNEL_CACHE[key] = (kernel, radius)
    return kernel, radius


def _autocast_state(device_type: str) -> tuple[bool, torch.dtype | None]:
    """Capture caller autocast state across PyTorch 2.x versions."""
    try:
        enabled = bool(torch.is_autocast_enabled(device_type))
    except TypeError:
        enabled = bool(torch.is_autocast_enabled()) if device_type == "cuda" else False
    if not enabled:
        return False, None
    try:
        dtype = torch.get_autocast_dtype(device_type)
    except (AttributeError, TypeError):
        dtype = torch.get_autocast_gpu_dtype() if device_type == "cuda" else None
    return True, dtype


def _gaussian_blur_2d(x: Tensor, sigma: float) -> Tensor:
    if sigma <= 0.15 or min(x.shape[-2:]) < 3:
        return x.float()
    kernel, radius = _get_gauss_kernel(x.size(1), sigma, x.device)
    with torch.autocast(device_type=x.device.type, enabled=False):
        xf = x.float()
        return F.conv2d(F.pad(xf, (radius, radius, radius, radius), mode="reflect"), kernel, groups=xf.size(1))


def _get_sobel_kernel(c: int, device: torch.device) -> Tensor:
    key = ("sobel_interleaved", c, str(device))
    k = _LOSS_KERNEL_CACHE.get(key)
    if k is not None:
        return k
    kx = torch.tensor([[-1.0, 0.0, 1.0], [-2.0, 0.0, 2.0], [-1.0, 0.0, 1.0]], device=device, dtype=torch.float32) / 8.0
    ky = kx.t().contiguous()
    # Interleaved [kx, ky] per channel lets groups=c compute both axes without sp.repeat(1, 2, 1, 1).
    k = torch.stack((kx, ky), dim=0)[:, None].repeat(c, 1, 1, 1).contiguous()
    if len(_LOSS_KERNEL_CACHE) > 64:
        _LOSS_KERNEL_CACHE.clear()
    _LOSS_KERNEL_CACHE[key] = k
    return k


def _latent_sobel_pyramid(pred: Tensor, target: Tensor, scales: int = 3) -> Tensor:
    """Multi-scale cached depthwise Sobel + Charbonnier edge pyramid in latent space (zero per-step alloc, FP32)."""
    with torch.autocast(device_type=pred.device.type, enabled=False):
        p = pred.float()
        tgt = target.float()
        c = p.size(1)
        kernel = _get_sobel_kernel(c, p.device)
        total = torch.zeros((), device=p.device, dtype=torch.float32)
        w_sum = 0.0
        for s in range(scales):
            if min(p.shape[-2:]) < 2:
                break
            w = 1.0 / (2.0 ** s)
            l1 = pseudo_charbonnier(p - tgt, delta=0.35).mean()
            b = p.size(0)
            stacked = torch.cat([p, tgt], dim=0)
            sp = F.pad(stacked, (1, 1, 1, 1), mode="reflect")
            g_all = F.conv2d(sp, kernel, groups=c)
            edge = (g_all[:b] - g_all[b:]).abs().mean() * 2.0
            total = total + w * (0.50 * l1 + 0.50 * edge)
            w_sum += w
            if min(p.shape[-2:]) >= 8 and s + 1 < scales:
                p = F.avg_pool2d(p, 2)
                tgt = F.avg_pool2d(tgt, 2)
            else:
                break
        return total / max(w_sum, 1e-6)


def _get_laplacian_kernel(c: int, device: torch.device) -> Tensor:
    key = ("lap8", c, str(device))
    k = _LOSS_KERNEL_CACHE.get(key)
    if k is not None:
        return k
    base = torch.tensor([[1.0, 1.0, 1.0], [1.0, -8.0, 1.0], [1.0, 1.0, 1.0]], device=device, dtype=torch.float32) / 8.0
    k = base.view(1, 1, 3, 3).expand(c, 1, 3, 3).contiguous()
    _LOSS_KERNEL_CACHE[key] = k
    return k


def _latent_laplacian_loss(pred: Tensor, target: Tensor, scales: int = 2) -> Tensor:
    """Isotropic 8-neighbor 2nd-order Laplacian curvature loss (cached kernel, FP32)."""
    with torch.autocast(device_type=pred.device.type, enabled=False):
        p = pred.float()
        tgt = target.float()
        c = p.size(1)
        kernel = _get_laplacian_kernel(c, p.device)
        total = torch.zeros((), device=p.device, dtype=torch.float32)
        w_sum = 0.0
        for s in range(scales):
            if min(p.shape[-2:]) < 2:
                break
            w = 1.0 / (2.0 ** s)
            b = p.size(0)
            both = F.conv2d(F.pad(torch.cat([p, tgt], dim=0), (1, 1, 1, 1), mode="reflect"), kernel, groups=c)
            total = total + w * pseudo_charbonnier(both[:b] - both[b:], delta=0.25).mean()
            w_sum += w
            if min(p.shape[-2:]) >= 8 and s + 1 < scales:
                p = F.avg_pool2d(p, 2)
                tgt = F.avg_pool2d(tgt, 2)
            else:
                break
        return total / max(w_sum, 1e-6)


def _get_fft_grid(hp: int, wp: int, device: torch.device) -> tuple[Tensor, Tensor]:
    key = ("fft_grid", hp, wp, str(device))
    cached = _LOSS_KERNEL_CACHE.get(key)
    if cached is not None:
        return cached
    wf = wp // 2 + 1
    mult = torch.full((hp, wf), 2.0, device=device, dtype=torch.float32)
    mult[:, 0] = 1.0
    if wp % 2 == 0:
        mult[:, -1] = 1.0
    fy = torch.fft.fftfreq(hp, device=device, dtype=torch.float32).view(hp, 1) * 2.0
    fx = torch.fft.rfftfreq(wp, device=device, dtype=torch.float32).view(1, wf) * 2.0
    r_grid = (torch.sqrt(fy * fy + fx * fx) / math.sqrt(2.0)).clamp(0.0, 1.0)
    _LOSS_KERNEL_CACHE[key] = (mult, r_grid)
    return mult, r_grid


def _latent_progressive_fft_loss(pred: Tensor, target: Tensor, progress: float = 1.0) -> Tensor:
    """Reflect-padded Parseval-weighted progressive 2D complex FFT loss (cached grid, FP32)."""
    with torch.autocast(device_type=pred.device.type, enabled=False):
        p = pred.float()
        tgt = target.float()
        h, w = p.shape[-2], p.shape[-1]
        pad = min(8, max(0, min(h, w) - 1))
        if pad > 0:
            p = F.pad(p, (pad, pad, pad, pad), mode="reflect")
            tgt = F.pad(tgt, (pad, pad, pad, pad), mode="reflect")
        hp, wp = p.shape[-2], p.shape[-1]
        fp = torch.fft.rfft2(p, norm="ortho")
        ft = torch.fft.rfft2(tgt, norm="ortho")
        dr = fp.real - ft.real
        di = fp.imag - ft.imag
        eps = 1e-4
        mag = (torch.sqrt(dr * dr + di * di + eps * eps) - eps).clamp_min(0.0)
        err = torch.log1p(mag)

        mult, r_grid = _get_fft_grid(hp, wp, p.device)
        frac = min(1.0, max(0.0, float(progress) / 0.80))
        r_cut = 0.20 + (1.08 - 0.20) * frac
        mask = torch.sigmoid((r_cut - r_grid) / 0.10) * mult
        denom = float(p.size(0) * p.size(1)) * mask.sum().clamp_min(1.0)
        return (err * mask[None, None, :, :]).sum() / denom


def _latent_ssim_err(pred: Tensor, target: Tensor) -> Tensor:
    """Cancellation-free FP32 two-pass Gaussian SSIM error for latents (zero GPU->CPU sync!)."""
    if min(pred.shape[-2:]) < 6:
        return torch.zeros((), device=pred.device, dtype=torch.float32)
    from src.metrics import ssim_2pass_components
    data_range = (target.detach().float().std() * 6.0).clamp_min(1.0)
    _score, err = ssim_2pass_components(pred.float(), target.float(), k=5, sigma=1.0, data_range=data_range)
    return err.mean()


class SCHFRCalibration:
    """Causal 16-bin adaptive timestep error & curriculum calibration state for SC-HFR latent.

    Saved inside checkpoints and exported separately to MEGA `calibration/` JSON so every
    restart calibrates timestep importance and curriculum state instead of starting cold.
    """

    def __init__(self, device, saved: dict | torch.Tensor | None = None, *, distributed: bool = False, bins: int = 16):
        self.device = device
        self.distributed = distributed
        self.bins = int(bins)
        self.bin_errors = torch.ones(self.bins, device=device, dtype=torch.float32)
        self.global_error = torch.ones((), device=device, dtype=torch.float32)
        self.pending = torch.zeros((2, self.bins), device=device, dtype=torch.float32)
        self.curriculum_alpha = 1.0
        self.updates = 0
        self.restore(saved)

    @torch.no_grad()
    def restore(self, saved: dict | torch.Tensor | None = None):
        self.pending.zero_()
        if saved is None:
            self.bin_errors.fill_(1.0)
            self.global_error.fill_(1.0)
            self.curriculum_alpha = 1.0
            self.updates = 0
        elif isinstance(saved, torch.Tensor) and saved.shape == (self.bins + 1,):
            self.bin_errors.copy_(saved[: self.bins].to(self.device, dtype=torch.float32).clamp_min(1e-4))
            self.global_error.copy_(saved[-1].to(self.device, dtype=torch.float32).clamp_min(1e-4))
        elif isinstance(saved, dict):
            be = saved.get("bin_errors")
            if be is not None:
                ten = torch.as_tensor(be, device=self.device, dtype=torch.float32)
                if ten.shape == (self.bins,) and torch.isfinite(ten).all() and (ten > 0).all():
                    self.bin_errors.copy_(ten.clamp(1e-4, 1e3))
            ge = saved.get("global_error")
            if ge is not None and math.isfinite(float(ge)) and float(ge) > 0:
                self.global_error.fill_(min(1e3, max(1e-4, float(ge))))
            ca = saved.get("curriculum_alpha")
            if ca is not None and math.isfinite(float(ca)):
                self.curriculum_alpha = min(1.0, max(0.0, float(ca)))
            up = saved.get("updates")
            if up is not None and int(up) >= 0:
                self.updates = int(up)

    def bin_probs(self, mix: float = 0.35, gamma: float = 0.6) -> Tensor:
        """Bounded importance weights [0.5/B, 1.8/B] preventing pure-noise bin oversampling."""
        unif = torch.full((self.bins,), 1.0 / self.bins, device=self.device, dtype=torch.float32)
        w = self.bin_errors.clamp(1e-4, 1e3).pow(gamma)
        w = w / w.sum().clamp_min(1e-6)
        p = (1.0 - mix) * unif + mix * w
        p = p.clamp(0.5 / self.bins, 1.8 / self.bins)
        return p / p.sum().clamp_min(1e-6)

    @torch.no_grad()
    def sample_timesteps(self, batch_size: int, generator: torch.Generator | None = None, shift: float = 0.0) -> Tensor:
        probs = self.bin_probs(mix=0.35, gamma=0.6)
        bins = torch.multinomial(probs, num_samples=batch_size, replacement=True, generator=generator)
        u = torch.rand(batch_size, device=self.device, dtype=torch.float32, generator=generator)
        s = (bins.float() + u) / float(self.bins)  # clean fraction in [0, 1]
        t = (1.0 - s).clamp(1e-3, 0.999)
        return sd3_time_shift(t, shift) if shift > 0.0 else t

    @torch.no_grad()
    def weights(self, err_per_sample: Tensor, t: Tensor) -> Tensor:
        bins = ((1.0 - t) * self.bins).long().clamp_(0, self.bins - 1)
        members = (bins[:, None] == _get_bin_arange(self.bins, t.device)).float()
        # Mild inverse outlier damping anchored on prior global error history.
        ref = (3.0 * self.global_error).clamp_min(1e-4)
        w = torch.rsqrt(1.0 + (err_per_sample / ref).square())
        # Single fused all_reduce cuts DDP collective latency in half vs two separate reductions.
        totals = torch.cat(((members * err_per_sample[:, None]).sum(0), members.sum(0), w.sum().view(1)))
        if self.distributed:
            dist.all_reduce(totals)
        self.pending.add_(totals[: 2 * self.bins].view(2, self.bins))
        w_sum = totals[-1]
        cnt = totals[self.bins : 2 * self.bins].sum()
        return w / (w_sum / cnt.clamp_min(1.0) + 1e-6)

    @torch.no_grad()
    def commit(self, curriculum_alpha: float = 1.0):
        sums, counts = self.pending.unbind()
        means = (sums / counts.clamp_min(1.0)).clamp_(1e-4, 1e3)
        self.bin_errors.lerp_(torch.where(counts > 0, means, self.bin_errors), 0.05)
        self.global_error.lerp_((sums.sum() / counts.sum().clamp_min(1.0)).clamp_(1e-4, 1e3), 0.05)
        self.pending.zero_()
        self.curriculum_alpha = float(min(1.0, max(0.0, curriculum_alpha)))
        self.updates += 1

    def snapshot_tensor(self) -> torch.Tensor:
        return torch.cat((self.bin_errors.detach(), self.global_error.detach().view(1))).to("cpu", copy=True)

    def to_dict(self) -> dict[str, Any]:
        return {
            "bins": self.bins,
            "bin_errors": [round(float(x), 6) for x in self.bin_errors.detach().cpu().tolist()],
            "bin_probs": [round(float(x), 6) for x in self.bin_probs().detach().cpu().tolist()],
            "global_error": round(float(self.global_error.detach().cpu().item()), 6),
            "curriculum_alpha": round(float(self.curriculum_alpha), 4),
            "updates": int(self.updates),
        }


def shift_time(t: Tensor | float, shift: float):
    """Esser et al., Eq. 23. Zero disables shifting. Preserve both ODE endpoints."""
    a = float(shift)
    if not math.isfinite(a) or a < 0:
        raise ValueError("time_shift must be finite and nonnegative")
    if a in (0.0, 1.0):
        return t
    return a * t / ((1.0 - t) + a * t)


def sd3_time_shift(t: Tensor, shift: float) -> Tensor:
    """Keep training draws away from the singular endpoints."""
    return shift_time(t, shift).clamp(1e-3, 0.999)


def min_snr_weight(t: Tensor, gamma: float = 5.0, floor: float = 0.20) -> Tensor:
    """Project-specific capped (1 + SNR) weight, normalized for uniform flow time."""
    g = float(gamma)
    if not math.isfinite(g) or g < 0:
        raise ValueError("min_snr_gamma must be finite and nonnegative")
    if g <= 1:
        return torch.ones_like(t)
    root = math.sqrt(g - 1)
    norm = 1.0 + 2.0 * (root - math.log1p(root))
    t = t.float().clamp(1.0 / (1.0 + root), 1.0)
    snr = ((1.0 - t) / t) ** 2
    return (torch.clamp(1.0 + snr, max=g) / norm).clamp_min(floor)


def flow_losses(
    net,
    latent: Tensor,
    hidden: Tensor,
    mask: Tensor,
    *,
    dino_feats: Tensor | None = None,
    l6_balance: L6Balance | None = None,
    schfr_cal: SCHFRCalibration | None = None,
    curriculum_alpha: float = 1.0,
    progress: float = 1.0,
    self_correct: bool = False,
    sc_net=None,
    t: Tensor | None = None,
    noise: Tensor | None = None,
    rng: torch.Generator | None = None,
    loss_type: str = "mse",
    min_snr_gamma: float = 0.0,
    time_shift: float = 0.0,
    direction_weight: float = 0.0,
    repa_weight: float = 0.0,
    use_repa: bool = False,
) -> tuple[Tensor, dict[str, Tensor]]:
    """Straight path: x_t = (1 - t) * z + t * noise, target = noise - z.

    Supported loss_type values:
      - "mse" (L0 baseline velocity MSE)
      - "l3_dual_space" (experimental velocity + damped clean x1 Charbonnier)
      - "l6_norm_adaptive" (experimental causal time-bin EMA and detached outlier damping)
      - "sc_hfr_latent" (hierarchical self-correcting flow refinement in latent space:
         dual-space clean z_hat + Sobel edge pyramid + Laplacian curvature + progressive
         complex FFT + FP32 2-pass SSIM + calibrated timestep focus + reflective self-correction)
    """
    z = latent.float()
    if noise is None:
        noise = torch.randn(z.shape, device=z.device, dtype=torch.float32, generator=rng)
    else:
        noise = noise.float()
    if t is None:
        draw = torch.randn(z.size(0), device=z.device, dtype=torch.float32, generator=rng).sigmoid()
        t = sd3_time_shift(draw, time_shift)
    else:
        t = t.float().clamp(1e-3, 0.999)
    t_view = t[:, None, None, None]
    x_t = (1.0 - t_view) * z + t_view * noise
    target = noise - z

    want_proj = use_repa and repa_weight > 0
    if want_proj:
        out = net(x_t, t, hidden, mask, return_proj=True)
        if isinstance(out, tuple):
            pred, proj = out
        else:
            pred, proj = out, None
    else:
        pred = net(x_t, t, hidden, mask)
        proj = None

    amp_on, amp_dtype = _autocast_state(z.device.type)
    pred = pred.float()
    # Keep all loss math (conv2d Sobel/Laplacian/blur, FFT, 2-pass SSIM, lerp) strictly in FP32
    # so CUDA FP16 autocast never causes Half/Float mismatches or destroys numerical precision.
    with torch.autocast(device_type=z.device.type, enabled=False):
        err = pred - target
        mse = (err * err).mean()

        lt = str(loss_type or "mse").lower()
        if lt == "l3_dual_space":
            # Exact dual-space hybrid from 02_kaggle-t4-research-center:
            # s = 1 - t (0 noise -> 1 data), x1_hat = x_t - t * pred, g_c = s^2 / (t^2 + 0.10^2)
            s = 1.0 - t
            # x1_hat - z = -t * (pred - target), with an even penalty.
            g_c = (s * s) / (t * t + 0.01)
            l_v = pseudo_charbonnier(err, delta=0.5).mean(dim=(1, 2, 3))
            l_x1 = pseudo_charbonnier(t_view * err, delta=0.35).mean(dim=(1, 2, 3))
            per_sample = 0.70 * l_v + 0.55 * g_c * l_x1
            if min_snr_gamma > 0.0:
                per_sample = per_sample * min_snr_weight(t, gamma=min_snr_gamma, floor=0.20)
            base_loss = per_sample.mean()
        elif lt == "l6_norm_adaptive":
            ell = pseudo_charbonnier(err, delta=0.5).mean(dim=(1, 2, 3))
            balance = l6_balance if l6_balance is not None else L6Balance(ell.device)
            weight, offset = balance.weights(ell.detach(), t.detach())
            damped = weight * ell + offset
            if min_snr_gamma > 0.0:
                damped = damped * min_snr_weight(t, gamma=min_snr_gamma, floor=0.20)
            base_loss = damped.mean()
        elif lt == "sc_hfr_latent":
            # Pillar A: Clean latent reconstruction z_hat = x_t - t * pred (error = -t * err).
            s = 1.0 - t
            g_c = (s * s) / (t * t + 0.01)
            z_hat = (x_t - t_view * pred).float()
            alpha = min(1.0, max(0.0, float(curriculum_alpha)))
            if alpha >= 0.995:
                z_target = z
            else:
                z_blur = _gaussian_blur_2d(z, 1.0 * (1.0 - alpha)).float()
                z_target = torch.lerp(z_blur, z, alpha)
            l_v = pseudo_charbonnier(err, delta=0.5).mean(dim=(1, 2, 3))
            l_z = pseudo_charbonnier(z_hat - z_target, delta=0.35).mean(dim=(1, 2, 3))
            per_sample = 0.65 * l_v + 0.50 * g_c * l_z
            if min_snr_gamma > 0.0:
                per_sample = per_sample * min_snr_weight(t, gamma=min_snr_gamma, floor=0.20)
            if schfr_cal is not None:
                cal_w = schfr_cal.weights((0.5 * l_v + 0.5 * l_z).detach(), t.detach())
                core_loss = (per_sample * cal_w).mean()
            else:
                core_loss = per_sample.mean()
            # Pillar C: Hierarchical multi-scale edge pyramid + 2nd-order Laplacian + progressive FFT + SSIM.
            loss_edge = _latent_sobel_pyramid(z_hat, z_target, scales=3)
            loss_lap = _latent_laplacian_loss(z_hat, z_target, scales=2)
            loss_fft = _latent_progressive_fft_loss(z_hat, z_target, progress=progress)
            loss_ssim = _latent_ssim_err(z_hat, z_target)
            # Gate structural high-frequency penalties softly at near-pure noise batches (zero GPU->CPU sync!).
            s_gate = (s.mean() / 0.40).clamp(0.0, 1.0).square()
            base_loss = core_loss + (0.20 * loss_edge + 0.12 * loss_lap + 0.06 * loss_fft + 0.10 * loss_ssim) * (0.25 + 0.75 * s_gate)
            # Pillar E: Optional reflective self-correction error-residual pass (cures exposure bias).
            if self_correct and z.size(0) >= 1:
                k = min(z.size(0), 2)
                pick = torch.randperm(z.size(0), device=z.device, generator=rng)[:k]
                own_guess = z_hat[pick].detach()
                # Keep feedback bounded relative to true latent norm to prevent diverging residuals.
                z_std = z[pick].detach().std(dim=(1, 2, 3), keepdim=True).clamp_min(0.5)
                own_guess = own_guess.clamp(-4.0 * z_std, 4.0 * z_std)
                eps2 = torch.randn(own_guess.shape, device=z.device, dtype=torch.float32, generator=rng)
                t2 = 0.15 + 0.45 * torch.rand(k, device=z.device, dtype=torch.float32, generator=rng)
                t2_v = t2[:, None, None, None]
                x_fb = (1.0 - t2_v) * own_guess + t2_v * eps2
                target_net = sc_net if sc_net is not None else net
                with torch.autocast(device_type=z.device.type, dtype=amp_dtype, enabled=amp_on):
                    pred_fb = target_net(x_fb, t2, hidden[pick], mask[pick])
                pred_fb = pred_fb.float()
                z_corr = x_fb - t2_v * pred_fb
                l_sc = 0.65 * pseudo_charbonnier(z_corr - z_target[pick], delta=0.35).mean() + 0.35 * _latent_sobel_pyramid(z_corr, z_target[pick], scales=2)
                base_loss = base_loss + 0.20 * l_sc
        elif lt == "mse":
            if min_snr_gamma > 0.0:
                per_sample = err.square().mean(dim=(1, 2, 3)) * min_snr_weight(t, gamma=min_snr_gamma, floor=0.20)
                base_loss = per_sample.mean()
            else:
                base_loss = mse
        else:
            raise ValueError(f"Unknown flow loss: {lt}")

        if direction_weight > 0.0:
            direction = (1.0 - F.cosine_similarity(pred, target, dim=1, eps=1e-6)).mean()
        else:
            direction = torch.zeros((), device=z.device, dtype=torch.float32)

        if use_repa and repa_weight > 0 and (proj is None or dino_feats is None or proj.shape != dino_feats.shape):
            raise ValueError("REPA requires aligned projector and DINO patch features of the same shape")
        if use_repa and repa_weight > 0:
            align = -F.cosine_similarity(proj.float(), dino_feats.float(), dim=-1, eps=1e-6).mean()
            total = base_loss + float(direction_weight) * direction + float(repa_weight) * align
        else:
            align = torch.zeros((), device=z.device, dtype=torch.float32)
            total = base_loss + float(direction_weight) * direction
    return total, {"mse": mse, "base": base_loss, "direction": direction, "align": align}


def flow_loss(
    net,
    latent: Tensor,
    hidden: Tensor,
    mask: Tensor,
    *,
    t: Tensor | None = None,
    noise: Tensor | None = None,
    rng: torch.Generator | None = None,
    loss_type: str = "mse",
    min_snr_gamma: float = 0.0,
    time_shift: float = 0.0,
    direction_weight: float = 0.0,
) -> Tensor:
    total, _parts = flow_losses(
        net,
        latent,
        hidden,
        mask,
        t=t,
        noise=noise,
        rng=rng,
        loss_type=loss_type,
        min_snr_gamma=min_snr_gamma,
        time_shift=time_shift,
        direction_weight=direction_weight,
    )
    return total
