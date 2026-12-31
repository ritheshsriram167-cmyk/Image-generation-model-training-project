"""Rectified flow objective (t=0 data, t=1 noise) with research losses (L0 MSE, L3 dual-space hybrid,
L6 time-bin balancing, SC-HFR latent hierarchical self-correcting flow, SNR weighting, SD3 time shift,
velocity direction & REPA)."""
import math
from typing import Any

import torch
import torch.distributed as dist
from torch import Tensor
from torch.nn import functional as F

from src.metrics import ssim_2pass_components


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


def shift_time(t: Tensor | float, shift: float):
    """Esser et al., Eq. 23. Zero disables shifting. Preserve both ODE endpoints."""
    a = float(shift)
    if not math.isfinite(a) or a < 0:
        raise ValueError("time_shift must be finite and nonnegative")
    if a in (0.0, 1.0):
        return t
    return a * t / ((1.0 - t) + a * t)


def inverse_shift_time(t: Tensor, shift: float) -> Tensor:
    """Exact inverse of Esser et al., Eq. 23, so bin stats match pre-shift sampling bins."""
    a = float(shift)
    if not math.isfinite(a) or a < 0:
        raise ValueError("time_shift must be finite and nonnegative")
    if a in (0.0, 1.0):
        return t
    return (t / (a - (a - 1.0) * t)).clamp(0.0, 1.0)


def sd3_time_shift(t: Tensor, shift: float) -> Tensor:
    """Keep training draws away from the singular endpoints."""
    return shift_time(t, shift).clamp(1e-3, 0.999)


class L6Balance:
    """Causal time-bin statistics. Commit only after a successful optimizer update."""

    def __init__(self, device, saved=None, *, distributed=False):
        self.distributed = distributed
        self.history = torch.ones(17, device=device, dtype=torch.float32)
        self.pending = torch.zeros((2, 16), device=device, dtype=torch.float32)
        self._w_pending = torch.zeros(2, device=device, dtype=torch.float32)
        self._w_mean = torch.ones((), device=device, dtype=torch.float32)
        self.restore(saved)

    @torch.no_grad()
    def restore(self, saved=None, *, w_mean: float | None = None):
        self.pending.zero_()
        self._w_pending.zero_()
        if w_mean is not None and math.isfinite(float(w_mean)) and float(w_mean) > 0:
            self._w_mean.fill_(float(w_mean))
        else:
            self._w_mean.fill_(1.0)
        if saved is None:
            self.history.fill_(1.0)
        else:
            self.history.copy_(saved)

    def snapshot(self):
        return self.history.detach().to("cpu", copy=True)

    @torch.no_grad()
    def weights(self, ell, t, *, shift: float = 0.0, defer_reduce: bool = False):
        # Bin unshifted clean fraction s consistently across time_shift settings.
        t_bin = inverse_shift_time(t, shift) if shift > 0.0 else t
        bins = ((1.0 - t_bin) * 16).long().clamp_(0, 15)
        u = self.history[bins].clamp_min(1e-4).log().clamp_(-0.8, 1.5)
        w = torch.rsqrt(1.0 + (ell / (3.0 * self.history[-1]).clamp_min(1e-4)).square())
        members = (bins[:, None] == _get_bin_arange(16, t.device)).float()
        sums_b = (members * ell[:, None]).sum(0)
        cnts_b = members.sum(0)
        if defer_reduce:
            self.pending[0].add_(sums_b)
            self.pending[1].add_(cnts_b)
            self._w_pending[0].add_(w.sum())
            self._w_pending[1].add_(cnts_b.sum())
            return w / (self._w_mean + 1e-6) * torch.exp(-u), u + 0.8
        # Single dense reduction avoids per-bin host synchronization when called directly.
        totals = torch.cat((sums_b, cnts_b, w.sum().view(1)))
        if self.distributed:
            dist.all_reduce(totals)
        self.pending.add_(totals[:32].view(2, 16))
        self._w_pending[0].add_(totals[-1])
        self._w_pending[1].add_(totals[16:32].sum())
        return w / (totals[-1] / totals[16:32].sum().clamp_min(1.0) + 1e-6) * torch.exp(-u), u + 0.8

    @torch.no_grad()
    def discard_pending(self):
        self.pending.zero_()
        self._w_pending.zero_()

    @torch.no_grad()
    def commit(self, *, sync: bool = False):
        if sync and self.distributed:
            buf = torch.cat((self.pending.reshape(-1), self._w_pending))
            dist.all_reduce(buf)
            self.pending.copy_(buf[:32].view(2, 16))
            self._w_pending.copy_(buf[32:])
        sums, counts = self.pending.unbind()
        means = (sums / counts.clamp_min(1)).clamp_(1e-4, 1e3)
        current = self.history[:16]
        current.lerp_(torch.where(counts > 0, means, current), 0.05)
        self.history[-1].lerp_((sums.sum() / counts.sum().clamp_min(1)).clamp_(1e-4, 1e3), 0.05)
        if self._w_pending[1].item() > 0:
            w_m = (self._w_pending[0] / self._w_pending[1].clamp_min(1.0)).clamp(0.1, 10.0)
            self._w_mean.lerp_(w_m, 0.1)
        self.pending.zero_()
        self._w_pending.zero_()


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


def _latent_sobel_pyramid(
    pred: Tensor,
    target: Tensor,
    scales: int = 3,
    *,
    per_sample: bool = False,
    target_grads: list[Tensor] | None = None,
) -> Tensor:
    """Multi-scale cached depthwise Sobel + Charbonnier edge pyramid in latent space (FP32)."""
    with torch.autocast(device_type=pred.device.type, enabled=False):
        p = pred.float()
        tgt = target.float()
        c = p.size(1)
        kernel = _get_sobel_kernel(c, p.device)
        total = torch.zeros((p.size(0),), device=p.device, dtype=torch.float32) if per_sample else torch.zeros((), device=p.device, dtype=torch.float32)
        w_sum = 0.0
        for s in range(scales):
            if min(p.shape[-2:]) < 2:
                break
            w = 1.0 / (2.0 ** s)
            if per_sample:
                l1 = pseudo_charbonnier(p - tgt, delta=0.35).mean(dim=(1, 2, 3))
            else:
                l1 = pseudo_charbonnier(p - tgt, delta=0.35).mean()
            if target_grads is not None and s < len(target_grads):
                g_pred = F.conv2d(F.pad(p, (1, 1, 1, 1), mode="reflect"), kernel, groups=c)
                diff = (g_pred - target_grads[s]).abs()
            else:
                b = p.size(0)
                sp = F.pad(torch.cat([p, tgt], dim=0), (1, 1, 1, 1), mode="reflect")
                g_all = F.conv2d(sp, kernel, groups=c)
                diff = (g_all[:b] - g_all[b:]).abs()
                if target_grads is not None:
                    target_grads.append(g_all[b:].detach())
            edge = (diff.mean(dim=(1, 2, 3)) if per_sample else diff.mean()) * 2.0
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


def _latent_laplacian_loss(pred: Tensor, target: Tensor, scales: int = 2, *, per_sample: bool = False) -> Tensor:
    """Isotropic 8-neighbor 2nd-order Laplacian curvature loss (cached kernel, FP32)."""
    with torch.autocast(device_type=pred.device.type, enabled=False):
        p = pred.float()
        tgt = target.float()
        c = p.size(1)
        kernel = _get_laplacian_kernel(c, p.device)
        total = torch.zeros((p.size(0),), device=p.device, dtype=torch.float32) if per_sample else torch.zeros((), device=p.device, dtype=torch.float32)
        w_sum = 0.0
        for s in range(scales):
            if min(p.shape[-2:]) < 2:
                break
            w = 1.0 / (2.0 ** s)
            b = p.size(0)
            both = F.conv2d(F.pad(torch.cat([p, tgt], dim=0), (1, 1, 1, 1), mode="reflect"), kernel, groups=c)
            term = pseudo_charbonnier(both[:b] - both[b:], delta=0.25)
            total = total + w * (term.mean(dim=(1, 2, 3)) if per_sample else term.mean())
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


def _latent_progressive_fft_loss(pred: Tensor, target: Tensor, progress: float = 1.0, *, per_sample: bool = False) -> Tensor:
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
        denom = float(p.size(1)) * mask.sum().clamp_min(1.0)
        weighted = (err * mask[None, None, :, :]).sum(dim=(1, 2, 3)) / denom
        return weighted if per_sample else weighted.mean()


def _latent_ssim_err(pred: Tensor, target: Tensor, *, per_sample: bool = False) -> Tensor:
    """Cancellation-free FP32 two-pass Gaussian SSIM error for latents (zero GPU->CPU sync!)."""
    if min(pred.shape[-2:]) < 6:
        return torch.zeros((pred.size(0),), device=pred.device, dtype=torch.float32) if per_sample else torch.zeros((), device=pred.device, dtype=torch.float32)
    data_range = (target.detach().float().std() * 6.0).clamp_min(1.0)
    _score, err = ssim_2pass_components(pred.float(), target.float(), k=5, sigma=1.0, data_range=data_range)
    return err if per_sample else err.mean()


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
        self._w_pending = torch.zeros(2, device=device, dtype=torch.float32)
        self._w_mean = torch.ones((), device=device, dtype=torch.float32)
        self.curriculum_alpha = 0.0
        self.updates = 0
        self.restore(saved)

    @torch.no_grad()
    def restore(self, saved: dict | torch.Tensor | None = None):
        self.pending.zero_()
        self._w_pending.zero_()
        self._w_mean.fill_(1.0)
        if saved is None:
            self.bin_errors.fill_(1.0)
            self.global_error.fill_(1.0)
            self.curriculum_alpha = 0.0
            self.updates = 0
        elif isinstance(saved, torch.Tensor) and saved.shape in ((self.bins + 1,), (self.bins + 3,), (self.bins + 4,)):
            self.bin_errors.copy_(saved[: self.bins].to(self.device, dtype=torch.float32).clamp_min(1e-4))
            self.global_error.copy_(saved[self.bins].to(self.device, dtype=torch.float32).clamp_min(1e-4))
            if saved.shape[0] >= self.bins + 3:
                ca = float(saved[self.bins + 1].item())
                up = float(saved[self.bins + 2].item())
                if math.isfinite(ca):
                    self.curriculum_alpha = min(1.0, max(0.0, ca))
                if math.isfinite(up) and up >= 0:
                    self.updates = int(round(up))
            if saved.shape[0] == self.bins + 4:
                wm = float(saved[self.bins + 3].item())
                if math.isfinite(wm) and wm > 0:
                    self._w_mean.fill_(wm)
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

    def bin_probs(self, mix: float = 0.35, gamma: float = 0.6, *, warmup_updates: int = 50) -> Tensor:
        """Bounded importance weights [0.5/B, 1.8/B] with smooth uniform warm-up ramp."""
        unif = torch.full((self.bins,), 1.0 / self.bins, device=self.device, dtype=torch.float32)
        eff_mix = float(mix) * min(1.0, float(self.updates) / max(1, int(warmup_updates))) if warmup_updates > 0 else float(mix)
        if eff_mix <= 0.0:
            return unif
        w = self.bin_errors.clamp(1e-4, 1e3).pow(gamma)
        w = w / w.sum().clamp_min(1e-6)
        p = (1.0 - eff_mix) * unif + eff_mix * w
        p = p.clamp(0.5 / self.bins, 1.8 / self.bins)
        return p / p.sum().clamp_min(1e-6)

    @torch.no_grad()
    def sample_timesteps(
        self,
        batch_size: int,
        generator: torch.Generator | None = None,
        shift: float = 0.0,
        *,
        warmup_updates: int = 50,
    ) -> Tensor:
        probs = self.bin_probs(mix=0.35, gamma=0.6, warmup_updates=warmup_updates)
        bins = torch.multinomial(probs, num_samples=batch_size, replacement=True, generator=generator)
        u = torch.rand(batch_size, device=self.device, dtype=torch.float32, generator=generator)
        s = (bins.float() + u) / float(self.bins)  # unshifted clean fraction in [0, 1]
        t = (1.0 - s).clamp(1e-3, 0.999)
        return sd3_time_shift(t, shift) if shift > 0.0 else t

    @torch.no_grad()
    def importance_weight(self, t: Tensor, *, shift: float = 0.0, warmup_updates: int = 50) -> Tensor:
        """Debias non-uniform timestep sampling via bounded 1 / (B * p(bin))."""
        probs = self.bin_probs(mix=0.35, gamma=0.6, warmup_updates=warmup_updates)
        t_bin = inverse_shift_time(t, shift) if shift > 0.0 else t
        bins = ((1.0 - t_bin) * self.bins).long().clamp_(0, self.bins - 1)
        return (1.0 / (self.bins * probs[bins]).clamp_min(1e-6)).clamp(0.5, 2.0)

    @torch.no_grad()
    def weights(
        self,
        err_per_sample: Tensor,
        t: Tensor,
        *,
        shift: float = 0.0,
        defer_reduce: bool = False,
    ) -> Tensor:
        t_bin = inverse_shift_time(t, shift) if shift > 0.0 else t
        bins = ((1.0 - t_bin) * self.bins).long().clamp_(0, self.bins - 1)
        members = (bins[:, None] == _get_bin_arange(self.bins, t.device)).float()
        # Mild inverse outlier damping anchored on prior global error history.
        ref = (3.0 * self.global_error).clamp_min(1e-4)
        w = torch.rsqrt(1.0 + (err_per_sample / ref).square())
        sums_b = (members * err_per_sample[:, None]).sum(0)
        cnts_b = members.sum(0)
        if defer_reduce:
            self.pending[0].add_(sums_b)
            self.pending[1].add_(cnts_b)
            self._w_pending[0].add_(w.sum())
            self._w_pending[1].add_(cnts_b.sum())
            return w / (self._w_mean + 1e-6)
        # Single fused all_reduce cuts DDP collective latency when called directly.
        totals = torch.cat((sums_b, cnts_b, w.sum().view(1)))
        if self.distributed:
            dist.all_reduce(totals)
        self.pending.add_(totals[: 2 * self.bins].view(2, self.bins))
        self._w_pending[0].add_(totals[-1])
        self._w_pending[1].add_(totals[self.bins : 2 * self.bins].sum())
        w_sum = totals[-1]
        cnt = totals[self.bins : 2 * self.bins].sum()
        return w / (w_sum / cnt.clamp_min(1.0) + 1e-6)

    @torch.no_grad()
    def discard_pending(self):
        self.pending.zero_()
        self._w_pending.zero_()

    @torch.no_grad()
    def commit(self, curriculum_alpha: float = 1.0, *, sync: bool = False):
        if sync and self.distributed:
            buf = torch.cat((self.pending.reshape(-1), self._w_pending))
            dist.all_reduce(buf)
            self.pending.copy_(buf[: 2 * self.bins].view(2, self.bins))
            self._w_pending.copy_(buf[2 * self.bins :])
        sums, counts = self.pending.unbind()
        means = (sums / counts.clamp_min(1.0)).clamp_(1e-4, 1e3)
        self.bin_errors.lerp_(torch.where(counts > 0, means, self.bin_errors), 0.05)
        self.global_error.lerp_((sums.sum() / counts.sum().clamp_min(1.0)).clamp_(1e-4, 1e3), 0.05)
        if self._w_pending[1].item() > 0:
            w_m = (self._w_pending[0] / self._w_pending[1].clamp_min(1.0)).clamp(0.1, 10.0)
            self._w_mean.lerp_(w_m, 0.1)
        self.pending.zero_()
        self._w_pending.zero_()
        self.curriculum_alpha = float(min(1.0, max(self.curriculum_alpha, max(0.0, curriculum_alpha))))
        self.updates += 1

    def snapshot_tensor(self) -> torch.Tensor:
        return torch.cat((
            self.bin_errors.detach(),
            self.global_error.detach().view(1),
            torch.tensor([float(self.curriculum_alpha), float(self.updates)], device=self.device, dtype=torch.float32),
            self._w_mean.detach().view(1),
        )).to("cpu", copy=True)

    def to_dict(self) -> dict[str, Any]:
        return {
            "bins": self.bins,
            "bin_errors": [round(float(x), 6) for x in self.bin_errors.detach().cpu().tolist()],
            "bin_probs": [round(float(x), 6) for x in self.bin_probs().detach().cpu().tolist()],
            "global_error": round(float(self.global_error.detach().cpu().item()), 6),
            "curriculum_alpha": round(float(self.curriculum_alpha), 4),
            "updates": int(self.updates),
        }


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


def compute_sc_loss(
    net,
    x_fb: Tensor,
    t2: Tensor,
    h_fb: Tensor,
    m_fb: Tensor,
    z_tgt_fb: Tensor,
    *,
    amp_on: bool = False,
    amp_dtype: torch.dtype | None = None,
    target_sobel_cache: list[Tensor] | None = None,
) -> Tensor:
    """Reflective self-correction loss run strictly through `net` (DDP/compile compatible)."""
    with torch.autocast(device_type=x_fb.device.type, dtype=amp_dtype, enabled=amp_on):
        pred_fb = net(x_fb, t2, h_fb, m_fb)
    with torch.autocast(device_type=x_fb.device.type, enabled=False):
        t2_v = t2.float()[:, None, None, None]
        z_corr = x_fb.float() - t2_v * pred_fb.float()
        zt = z_tgt_fb.float()
        return (
            0.65 * pseudo_charbonnier(z_corr - zt, delta=0.35).mean()
            + 0.35 * _latent_sobel_pyramid(z_corr, zt, scales=2, target_grads=target_sobel_cache)
        )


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
    defer_self_correct: bool = False,
    defer_reduce: bool = False,
    use_iw: bool = False,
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
) -> tuple[Tensor, dict[str, Any]]:
    """Straight path: x_t = (1 - t) * z_target + t * noise, target = noise - z_target.

    For `sc_hfr_latent`, `z_target` is constructed FIRST so `l_v`, `l_z`, Sobel, Laplacian,
    FFT, SSIM, direction, and `l_sc` share one exact target (zero loss & grad at pred=target
    for all alpha in [0, 1] and all t in [1e-3, 0.999]).
    """
    lt = str(loss_type or "mse").lower()
    amp_on, amp_dtype = _autocast_state(latent.device.type)
    with torch.autocast(device_type=latent.device.type, enabled=False):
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
        if lt == "sc_hfr_latent":
            alpha = min(1.0, max(0.0, float(curriculum_alpha)))
            if alpha >= 0.995:
                z_target = z
            else:
                z_blur = _gaussian_blur_2d(z, 1.0 * (1.0 - alpha)).float()
                z_target = torch.lerp(z_blur, z, alpha)
        else:
            z_target = z
        x_t = (1.0 - t_view) * z_target + t_view * noise
        target = noise - z_target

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

    pred = pred.float()
    sc_batch = None
    # Keep all loss math (conv2d Sobel/Laplacian/blur, FFT, 2-pass SSIM, lerp) strictly in FP32
    # so CUDA FP16 autocast never causes Half/Float mismatches or destroys numerical precision.
    with torch.autocast(device_type=z.device.type, enabled=False):
        err = pred - target
        mse = (err * err).mean()

        if lt == "l3_dual_space":
            s = 1.0 - t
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
            weight, offset = balance.weights(ell.detach(), t.detach(), shift=time_shift, defer_reduce=defer_reduce)
            damped = weight * ell + offset
            if min_snr_gamma > 0.0:
                damped = damped * min_snr_weight(t, gamma=min_snr_gamma, floor=0.20)
            base_loss = damped.mean()
        elif lt == "sc_hfr_latent":
            s = 1.0 - t
            g_c = (s * s) / (t * t + 0.01)
            z_hat = (x_t - t_view * pred).float()
            l_v = pseudo_charbonnier(err, delta=0.5).mean(dim=(1, 2, 3))
            l_z = pseudo_charbonnier(z_hat - z_target, delta=0.35).mean(dim=(1, 2, 3))
            per_sample = 0.65 * l_v + 0.50 * g_c * l_z
            if min_snr_gamma > 0.0:
                per_sample = per_sample * min_snr_weight(t, gamma=min_snr_gamma, floor=0.20)
            if schfr_cal is not None:
                cal_w = schfr_cal.weights((0.5 * l_v + 0.5 * l_z).detach(), t.detach(), shift=time_shift, defer_reduce=defer_reduce)
                if use_iw:
                    cal_w = cal_w * schfr_cal.importance_weight(t.detach(), shift=time_shift)
                core_loss = (per_sample * cal_w).mean()
            else:
                core_loss = per_sample.mean()
            # Pillar C: Per-sample multi-scale edge pyramid + Laplacian + progressive FFT + SSIM.
            t_sobel_cache: list[Tensor] | None = [] if self_correct else None
            loss_edge = _latent_sobel_pyramid(z_hat, z_target, scales=3, per_sample=True, target_grads=t_sobel_cache)
            loss_lap = _latent_laplacian_loss(z_hat, z_target, scales=2, per_sample=True)
            loss_fft = _latent_progressive_fft_loss(z_hat, z_target, progress=progress, per_sample=True)
            loss_ssim = _latent_ssim_err(z_hat, z_target, per_sample=True)
            # Gate structural high-frequency penalties per sample so pure-noise rows stay damped.
            s_gate = (s / 0.40).clamp(0.0, 1.0).square()
            struct_loss = ((0.20 * loss_edge + 0.12 * loss_lap + 0.06 * loss_fft + 0.10 * loss_ssim) * (0.25 + 0.75 * s_gate)).mean()
            base_loss = core_loss + struct_loss
            # Pillar E: Reflective self-correction strictly on low/mid-noise guesses (t <= 0.65).
            if self_correct and z.size(0) >= 1:
                eligible = (t <= 0.65).nonzero(as_tuple=False).squeeze(-1)
                if eligible.numel() > 0:
                    k = min(int(eligible.numel()), 2)
                    order = torch.randperm(int(eligible.numel()), device=z.device, generator=rng)[:k]
                    pick = eligible[order]
                    own_guess = z_hat[pick].detach()
                    z_std = z_target[pick].detach().std(dim=(1, 2, 3), keepdim=True).clamp_min(0.5)
                    own_guess = own_guess.clamp(-4.0 * z_std, 4.0 * z_std)
                    eps2 = torch.randn(own_guess.shape, device=z.device, dtype=torch.float32, generator=rng)
                    t2 = 0.15 + 0.45 * torch.rand(k, device=z.device, dtype=torch.float32, generator=rng)
                    t2_v = t2[:, None, None, None]
                    x_fb = (1.0 - t2_v) * own_guess + t2_v * eps2
                    pick_sobel = [g[pick] for g in t_sobel_cache[:2]] if (t_sobel_cache and len(t_sobel_cache) >= 1) else None
                    if defer_self_correct:
                        sc_batch = (x_fb, t2, hidden[pick], mask[pick], z_target[pick], pick_sobel, amp_on, amp_dtype)
                    else:
                        target_net = sc_net if sc_net is not None else net
                        l_sc = compute_sc_loss(
                            target_net, x_fb, t2, hidden[pick], mask[pick], z_target[pick],
                            amp_on=amp_on, amp_dtype=amp_dtype, target_sobel_cache=pick_sobel,
                        )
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
            # Compute cosine direction loss in FP32 with clamped norms so zero-init predictions
            # and FP16 autocast never produce NaN/Inf gradients (fixing E1 overflow storm).
            p_f = pred.float()
            t_f = target.float()
            p_norm = p_f.pow(2).sum(dim=1, keepdim=True).clamp_min(1e-8).sqrt()
            t_norm = t_f.pow(2).sum(dim=1, keepdim=True).clamp_min(1e-8).sqrt()
            cos = ((p_f * t_f).sum(dim=1, keepdim=True) / (p_norm * t_norm)).clamp(-1.0, 1.0)
            direction = (1.0 - cos).mean()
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
    parts: dict[str, Any] = {"mse": mse, "base": base_loss, "direction": direction, "align": align}
    if sc_batch is not None:
        parts["sc_batch"] = sc_batch
    return total, parts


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
