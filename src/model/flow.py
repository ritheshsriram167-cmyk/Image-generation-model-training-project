"""Fixed SC-HFR rectified flow with t=0 at data and t=1 at noise."""
import math
import threading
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
_LOSS_CACHE_LOCK = threading.Lock()


def _get_bin_arange(bins: int, device: torch.device) -> Tensor:
    key = ("bin_arange", int(bins), str(device))
    with _LOSS_CACHE_LOCK:
        cached = _LOSS_KERNEL_CACHE.get(key)
        if cached is not None:
            return cached
    ar = torch.arange(int(bins), device=device, dtype=torch.long)
    with _LOSS_CACHE_LOCK:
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


# ---------------------------------------------------------------------------
# SC-HFR Latent: Hierarchical Self-Correcting Flow Refinement + Calibration
# ---------------------------------------------------------------------------


def _get_gauss_kernel(c: int, sigma: float, device: torch.device) -> tuple[Tensor, int]:
    radius = min(2, max(1, int(math.ceil(2.0 * sigma))))
    key = ("gauss", c, radius, round(float(sigma), 3), str(device))
    with _LOSS_CACHE_LOCK:
        cached = _LOSS_KERNEL_CACHE.get(key)
        if cached is not None:
            return cached
    coords = torch.arange(-radius, radius + 1, device=device, dtype=torch.float32)
    g1d = torch.exp(-(coords * coords) / (2.0 * max(sigma, 1e-4) ** 2))
    g1d = g1d / g1d.sum()
    k2d = (g1d[:, None] * g1d[None, :]).view(1, 1, 2 * radius + 1, 2 * radius + 1)
    kernel = k2d.expand(c, 1, -1, -1).contiguous()
    with _LOSS_CACHE_LOCK:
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
    with _LOSS_CACHE_LOCK:
        k = _LOSS_KERNEL_CACHE.get(key)
        if k is not None:
            return k
    kx = torch.tensor([[-1.0, 0.0, 1.0], [-2.0, 0.0, 2.0], [-1.0, 0.0, 1.0]], device=device, dtype=torch.float32) / 8.0
    ky = kx.t().contiguous()
    # Interleaved [kx, ky] per channel lets groups=c compute both axes without sp.repeat(1, 2, 1, 1).
    k = torch.stack((kx, ky), dim=0)[:, None].repeat(c, 1, 1, 1).contiguous()
    with _LOSS_CACHE_LOCK:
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
    with _LOSS_CACHE_LOCK:
        k = _LOSS_KERNEL_CACHE.get(key)
        if k is not None:
            return k
    base = torch.tensor([[1.0, 1.0, 1.0], [1.0, -8.0, 1.0], [1.0, 1.0, 1.0]], device=device, dtype=torch.float32) / 8.0
    k = base.view(1, 1, 3, 3).expand(c, 1, 3, 3).contiguous()
    with _LOSS_CACHE_LOCK:
        if len(_LOSS_KERNEL_CACHE) > 64:
            _LOSS_KERNEL_CACHE.clear()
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
    with _LOSS_CACHE_LOCK:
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
    with _LOSS_CACHE_LOCK:
        if len(_LOSS_KERNEL_CACHE) > 64:
            _LOSS_KERNEL_CACHE.clear()
        _LOSS_KERNEL_CACHE[key] = (mult, r_grid)
    return mult, r_grid


def _latent_progressive_fft_loss(pred: Tensor, target: Tensor, progress: float = 1.0, *, per_sample: bool = False) -> Tensor:
    """Reflect-padded Parseval-weighted progressive 2D complex FFT loss (cached grid, FP32).

    Uses radial frequency normalized to [0, 1] at the Nyquist corner (unlike src.metrics.reflect16_fft_loss,
    which keeps unnormalized [0, sqrt(2)] radius).
    """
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
    data_range = (target.detach().float().std(dim=(1, 2, 3), keepdim=True) * 6.0).clamp_min(1.0)
    _score, err = ssim_2pass_components(pred.float(), target.float(), k=5, sigma=1.0, data_range=data_range)
    return err if per_sample else err.mean()


class SCHFRCalibration:
    """Causal 16-bin adaptive timestep error & curriculum calibration state for SC-HFR latent.

    Saved inside checkpoints and exported separately to Hugging Face Hub `calibration/` JSON so every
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
        self._reduced_pending = torch.zeros((2, self.bins), device=device, dtype=torch.float32)
        self._reduced_w_pending = torch.zeros(2, device=device, dtype=torch.float32)
        self._w_mean = torch.ones((), device=device, dtype=torch.float32)
        self._already_reduced = False
        self._has_unreduced = False
        self.curriculum_alpha = 0.0
        self.updates = 0
        self.restore(saved)

    @torch.no_grad()
    def restore(self, saved: dict | torch.Tensor | None = None):
        self.pending.zero_()
        self._w_pending.zero_()
        self._reduced_pending.zero_()
        self._reduced_w_pending.zero_()
        self._already_reduced = False
        self._has_unreduced = False
        self._w_mean.fill_(1.0)
        self.bin_errors.fill_(1.0)
        self.global_error.fill_(1.0)
        self.curriculum_alpha = 0.0
        self.updates = 0
        if saved is None:
            return
        if isinstance(saved, torch.Tensor) and saved.shape in ((self.bins + 1,), (self.bins + 3,), (self.bins + 4,)):
            self.bin_errors.copy_(saved[: self.bins].to(self.device, dtype=torch.float32).clamp(1e-4, 1e3))
            self.global_error.copy_(saved[self.bins].to(self.device, dtype=torch.float32).clamp(1e-4, 1e3))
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
                    self._w_mean.fill_(min(10.0, max(0.1, wm)))
        elif isinstance(saved, dict):
            be = saved.get("bin_errors")
            if be is not None:
                ten = torch.as_tensor(be, device=self.device, dtype=torch.float32)
                if ten.shape == (self.bins,) and torch.isfinite(ten).all() and (ten > 0).all():
                    self.bin_errors.copy_(ten.clamp(1e-4, 1e3))
            ge = saved.get("global_error")
            if ge is not None and math.isfinite(float(ge)) and float(ge) > 0:
                self.global_error.fill_(min(1e3, max(1e-4, float(ge))))
            if "w_mean" in saved and math.isfinite(float(saved["w_mean"])) and float(saved["w_mean"]) > 0:
                self._w_mean.fill_(min(10.0, max(0.1, float(saved["w_mean"]))))
            ca = saved.get("curriculum_alpha")
            if ca is not None and math.isfinite(float(ca)):
                self.curriculum_alpha = min(1.0, max(0.0, float(ca)))
            up = saved.get("updates")
            if up is not None and int(up) >= 0:
                self.updates = int(up)

    def bin_probs(self, mix: float = 0.35, gamma: float = 0.6, *, warmup_updates: int = 50) -> Tensor:
        """Bounded importance weights [0.5/B, 1.8/B] summing to 1 with smooth uniform warm-up ramp."""
        unif = torch.full((self.bins,), 1.0 / self.bins, device=self.device, dtype=torch.float32)
        eff_mix = float(mix) * min(1.0, float(self.updates) / max(1, int(warmup_updates))) if warmup_updates > 0 else float(mix)
        if eff_mix <= 0.0:
            return unif
        w = self.bin_errors.clamp(1e-4, 1e3).pow(gamma)
        w = w / w.sum().clamp_min(1e-6)
        p = (1.0 - eff_mix) * unif + eff_mix * w
        # Redistribute clipping error in proportion to remaining capacity.
        # Both branches stay on device, including for very skewed bins.
        lo, hi = 0.5 / self.bins, 1.8 / self.bins
        p = p.clamp(lo, hi)
        residual = 1.0 - p.sum()
        room = torch.where(residual >= 0, hi - p, p - lo)
        return p + residual * room / room.sum().clamp_min(1e-7)

    @torch.no_grad()
    def sample_timesteps(
        self,
        batch_size: int,
        generator: torch.Generator | None = None,
        shift: float = 0.0,
        *,
        warmup_updates: int = 50,
    ) -> Tensor:
        """Sample stratified timesteps via bin_probs (debiased to uniform by importance_weight).

        The trainer uses these draws from the first update. Sampling starts
        uniformly and moves continuously toward the error-weighted bins.
        """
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
        # Mild inverse outlier damping anchored on prior global error history; cap ratio before squaring to prevent FP32 overflow.
        ref = (3.0 * self.global_error).clamp_min(1e-4)
        err_f = err_per_sample.float().clamp_min(0.0)
        ratio = torch.minimum(err_f, 1e6 * ref) / ref
        w = torch.rsqrt(1.0 + ratio.square())
        sums_b = (members * err_f[:, None]).sum(0)
        cnts_b = members.sum(0)
        if defer_reduce:
            self.pending[0].add_(sums_b)
            self.pending[1].add_(cnts_b)
            self._w_pending[0].add_(w.sum())
            self._w_pending[1].add_(cnts_b.sum())
            if self.distributed:
                self._has_unreduced = True
                self._already_reduced = False
            return w / (self._w_mean + 1e-6)
        # Single fused all_reduce cuts DDP collective latency when called directly.
        # Store already-reduced stats separately so mixing defer_reduce=True/False before commit()
        # never skips all_reduce on pending unreduced stats or double-reduces already-reduced ones.
        totals = torch.cat((sums_b, cnts_b, w.sum().view(1)))
        if self.distributed:
            dist.all_reduce(totals)
            self._reduced_pending.add_(totals[: 2 * self.bins].view(2, self.bins))
            self._reduced_w_pending[0].add_(totals[-1])
            self._reduced_w_pending[1].add_(totals[self.bins : 2 * self.bins].sum())
            if not self._has_unreduced:
                self._already_reduced = True
        else:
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
        self._reduced_pending.zero_()
        self._reduced_w_pending.zero_()
        self._already_reduced = False
        self._has_unreduced = False

    @torch.no_grad()
    def commit(self, curriculum_alpha: float = 1.0, *, sync: bool = False):
        if sync and self.distributed and not self._already_reduced:
            buf = torch.cat((self.pending.reshape(-1), self._w_pending))
            dist.all_reduce(buf)
            self.pending.copy_(buf[: 2 * self.bins].view(2, self.bins))
            self._w_pending.copy_(buf[2 * self.bins :])
        self._already_reduced = False
        self._has_unreduced = False
        sums, counts = (self.pending + self._reduced_pending).unbind()
        w_pend = self._w_pending + self._reduced_w_pending
        total_cnt = counts.sum()
        has_data = total_cnt > 0
        means = (sums / counts.clamp_min(1.0)).clamp_(1e-4, 1e3)
        self.bin_errors.lerp_(torch.where(counts > 0, means, self.bin_errors), 0.05)
        global_cand = (sums.sum() / total_cnt.clamp_min(1.0)).clamp_(1e-4, 1e3)
        self.global_error.lerp_(torch.where(has_data, global_cand, self.global_error), 0.05)
        w_cnt = w_pend[1]
        w_m = (w_pend[0] / w_cnt.clamp_min(1.0)).clamp(0.1, 10.0)
        self._w_mean.lerp_(torch.where(w_cnt > 0, w_m, self._w_mean), 0.1)
        self.pending.zero_()
        self._w_pending.zero_()
        self._reduced_pending.zero_()
        self._reduced_w_pending.zero_()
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
            "w_mean": round(float(self._w_mean.detach().cpu().item()), 6),
            "curriculum_alpha": round(float(self.curriculum_alpha), 4),
            "updates": int(self.updates),
        }


def min_snr_weight(t: Tensor, gamma: float = 5.0, floor: float = 0.0) -> Tensor:
    """Bounded velocity weighting from Hang et al. (arXiv:2303.09556), using flow-time SNR."""
    g = float(gamma)
    if not math.isfinite(g) or g < 0:
        raise ValueError("min_snr_gamma must be finite and nonnegative")
    if g == 0:
        return torch.ones_like(t)
    t = t.float().clamp(0, 1)
    signal, noise = (1 - t).square(), t.square()
    # min(SNR, gamma) / (1 + SNR), including the finite endpoint limits.
    return (torch.minimum(signal, noise * g) / (signal + noise)).clamp_min(floor)


def _legacy_flow_cap(t: Tensor, gamma: float, floor: float = 0.20) -> Tensor:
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
    """Reflective self-correction loss run through `net` (returns 0 on empty feedback batches)."""
    if x_fb.size(0) == 0:
        return torch.zeros((), device=x_fb.device, dtype=torch.float32)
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


@torch.no_grad()
def _caption_pairs(hidden: Tensor, mask: Tensor) -> tuple[Tensor, Tensor]:
    """Find disjoint, similar, distinct captions on the current GPU without a host sync."""
    n = hidden.shape[0]
    idx = torch.arange(n, device=hidden.device)
    if mask.shape[1] == 0:
        return idx, torch.zeros(n, device=hidden.device, dtype=torch.bool)
    # Cached T5 rows end in EOS. Empty or classifier-free rows contain only EOS.
    m = mask.bool().contiguous()
    lengths = m.long().sum(1)
    content = m & (torch.arange(m.shape[1], device=m.device)[None] < lengths[:, None] - 1)
    text = F.normalize((hidden.float() * content.unsqueeze(-1)).sum(1), dim=-1)
    sim = text @ text.T
    valid = (lengths > 1)[:, None] & (lengths > 1)[None, :]
    valid &= (idx[:, None] != idx[None, :]) & (sim >= 0.70) & (sim < 0.99999)
    strength, other = sim.masked_fill(~valid, -1.0).max(dim=1)
    mutual = (strength > 0) & (other[other] == idx)
    return torch.where(mutual, other, idx), mutual


class TrainingObjective(torch.nn.Module):
    """Keep all passes for a microbatch inside a single DDP forward."""

    def __init__(self, net, *, distributed=False):
        super().__init__()
        self.net = net
        self.distributed = distributed

    def forward(self, z, hidden, mask, **options):
        return flow_losses(self.net, z, hidden, mask, symmetric_feedback=self.distributed, **options)


def flow_losses(
    net,
    latent: Tensor,
    hidden: Tensor,
    mask: Tensor,
    *,
    dino_feats: Tensor | None = None,
    schfr_cal: SCHFRCalibration | None = None,
    curriculum_alpha: float = 1.0,
    progress: float = 1.0,
    self_correct: bool = False,
    defer_self_correct: bool = False,
    caption_delta_weight: float = 0.0,
    defer_reduce: bool = False,
    use_iw: bool = False,
    sc_net=None,
    symmetric_feedback: bool = False,
    t: Tensor | None = None,
    noise: Tensor | None = None,
    rng: torch.Generator | None = None,
    loss_type: str = "sc_hfr_latent",
    min_snr_gamma: float = 0.0,
    legacy_snr: bool = False,
    time_shift: float = 0.0,
    direction_weight: float = 0.0,
    repa_weight: float = 0.0,
    use_repa: bool = False,
) -> tuple[Tensor, dict[str, Any]]:
    """Straight path: x_t = (1 - t) * z_target + t * noise, target = noise - z_target.

    For `sc_hfr_latent`, `z_target` is constructed FIRST so `l_v`, `l_z`, Sobel, Laplacian,
    FFT, SSIM, direction, and `l_sc` share one exact target (zero loss & grad at pred=target
    for all alpha in [0, 1] and all t in [1e-3, 0.999]). When `sc_net` is supplied it is used
    for the inline self-correction forward pass. DDP wraps TrainingObjective as one operation.
    """
    if loss_type != "sc_hfr_latent":
        raise ValueError("Only Fixed SC-HFR is supported for training.")
    amp_on, amp_dtype = _autocast_state(latent.device.type)
    with torch.autocast(device_type=latent.device.type, enabled=False):
        z = latent.float()
        if noise is None:
            noise = torch.randn(z.shape, device=z.device, dtype=torch.float32, generator=rng)
        else:
            noise = noise.float()
        if t is None:
            if use_iw:
                raise ValueError("use_iw=True requires t sampled from schfr_cal.sample_timesteps()")
            draw = torch.randn(z.size(0), device=z.device, dtype=torch.float32, generator=rng).sigmoid()
            t = sd3_time_shift(draw, time_shift)
        else:
            t = t.float().clamp(1e-3, 0.999)
        pair = None
        if caption_delta_weight > 0 and z.shape[0] > 1:
            pair, paired = _caption_pairs(hidden, mask)
            # Identical noise and time cancel the noise term in velocity differences.
            # Unpaired examples keep their independent draws.
            anchor = torch.minimum(pair, torch.arange(z.shape[0], device=z.device))
            noise, t = noise[anchor], t[anchor]
        t_view = t[:, None, None, None]
        alpha = min(1.0, max(0.0, float(curriculum_alpha)))
        if alpha >= 0.995:
            z_target = z
        else:
            z_blur = _gaussian_blur_2d(z, 1.0 * (1.0 - alpha)).float()
            z_target = torch.lerp(z_blur, z, alpha)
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

        s = 1.0 - t
        g_c = (s * s) / (t * t + 0.01)
        z_hat = (x_t - t_view * pred).float()
        l_v = pseudo_charbonnier(err, delta=0.5).mean(dim=(1, 2, 3))
        l_z = pseudo_charbonnier(z_hat - z_target, delta=0.35).mean(dim=(1, 2, 3))
        if min_snr_gamma > 0.0 and not legacy_snr:
            # Weight the two targets independently. Do not apply a second SNR
            # multiplier on top of the clean-latent reconstruction weight.
            velocity_w = min_snr_weight(t, gamma=min_snr_gamma)
            g_c = (s / t.clamp_min(1e-6)).square().clamp_max(float(min_snr_gamma))
            per_sample = 0.65 * velocity_w * l_v + 0.50 * g_c * l_z
        else:
            per_sample = 0.65 * l_v + 0.50 * g_c * l_z
            if legacy_snr and min_snr_gamma > 0.0:
                per_sample = per_sample * _legacy_flow_cap(t, gamma=min_snr_gamma)
        iw_vec: Tensor | None = None
        if schfr_cal is not None:
            cal_err = (0.5 * l_v + 0.5 * g_c * l_z).detach()
            cal_w = schfr_cal.weights(cal_err, t.detach(), shift=time_shift, defer_reduce=defer_reduce)
            if use_iw:
                iw_vec = schfr_cal.importance_weight(t.detach(), shift=time_shift)
                cal_w = cal_w * iw_vec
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
        struct_vec = (0.20 * loss_edge + 0.12 * loss_lap + 0.06 * loss_fft + 0.10 * loss_ssim) * (0.25 + 0.75 * s_gate)
        struct_loss = (struct_vec * iw_vec).mean() if iw_vec is not None else struct_vec.mean()
        base_loss = core_loss + struct_loss
        if pair is not None:
            # (v_i - v_j) should match z_j - z_i. Use both directions once on
            # average, with most weight at high noise where the caption matters.
            delta_err = err - err[pair]
            abs_err = delta_err.abs()
            penalty = torch.where(abs_err < 1.0, 0.5 * delta_err.square(), abs_err - 0.5)
            paired_f = paired.float()
            row_w = t.square() * paired_f
            if iw_vec is not None:
                row_w = row_w * iw_vec
            delta = (penalty.reshape(z.size(0), -1).mean(1) * row_w).sum() / paired_f.sum().clamp_min(1.0)
            base_loss = base_loss + caption_delta_weight * delta
        # Pillar E: Reflective self-correction strictly on low/mid-noise guesses (t <= 0.65).
        if self_correct and z.size(0) >= 1:
            if symmetric_feedback and not defer_self_correct:
                # Zero-sync fixed-shape selection (avoids .nonzero() implicit CUDA stream sync on DDP steps).
                elig_mask = t <= 0.65
                k_req = min(int(z.size(0)), 2)
                rand_score = torch.rand(z.size(0), device=z.device, dtype=torch.float32, generator=rng)
                prio = torch.where(elig_mask, rand_score, torch.full_like(rand_score, -1.0))
                top_vals, top_idx = torch.topk(prio, k_req, sorted=False)
                active_mask = top_vals >= 0.0
                best_ok = prio.argmax().expand_as(top_idx)
                pick = torch.where(active_mask, top_idx, best_ok)
                any_active = active_mask.any().float()
                own_guess = z_hat[pick].detach()
                z_pick = z_target[pick].detach()
                z_mean = z_pick.mean(dim=(1, 2, 3), keepdim=True)
                z_std = z_pick.std(dim=(1, 2, 3), keepdim=True).clamp_min(0.5)
                own_guess = own_guess.clamp(z_mean - 4.0 * z_std, z_mean + 4.0 * z_std)
                eps2 = torch.randn(own_guess.shape, device=z.device, dtype=torch.float32, generator=rng)
                t2 = 0.15 + 0.45 * torch.rand(k_req, device=z.device, dtype=torch.float32, generator=rng)
                t2_v = t2[:, None, None, None]
                x_fb = (1.0 - t2_v) * own_guess + t2_v * eps2
                pick_sobel = [g[pick] for g in t_sobel_cache[:2]] if (t_sobel_cache and len(t_sobel_cache) >= 1) else None
                sc_iw = iw_vec[pick].mean().detach() if iw_vec is not None else None
                target_net = sc_net if sc_net is not None else net
                l_sc = compute_sc_loss(
                    target_net, x_fb, t2, hidden[pick], mask[pick], z_target[pick],
                    amp_on=amp_on, amp_dtype=amp_dtype, target_sobel_cache=pick_sobel,
                )
                if sc_iw is not None:
                    l_sc = l_sc * sc_iw
                base_loss = base_loss + 0.20 * (l_sc * any_active)
            else:
                eligible = (t <= 0.65).nonzero(as_tuple=False).reshape(-1)
                # Peers with no eligible examples still execute the second forward
                # with a zero loss contribution. No extra collective or backward.
                inactive = eligible.numel() == 0
                if inactive and symmetric_feedback:
                    eligible = torch.zeros(1, device=z.device, dtype=torch.long)
                if eligible.numel() > 0:
                    k = min(int(eligible.numel()), 2)
                    order = torch.randperm(int(eligible.numel()), device=z.device, generator=rng)[:k]
                    pick = eligible[order]
                    own_guess = z_hat[pick].detach()
                    z_pick = z_target[pick].detach()
                    z_mean = z_pick.mean(dim=(1, 2, 3), keepdim=True)
                    z_std = z_pick.std(dim=(1, 2, 3), keepdim=True).clamp_min(0.5)
                    own_guess = own_guess.clamp(z_mean - 4.0 * z_std, z_mean + 4.0 * z_std)
                    eps2 = torch.randn(own_guess.shape, device=z.device, dtype=torch.float32, generator=rng)
                    t2 = 0.15 + 0.45 * torch.rand(k, device=z.device, dtype=torch.float32, generator=rng)
                    t2_v = t2[:, None, None, None]
                    x_fb = (1.0 - t2_v) * own_guess + t2_v * eps2
                    pick_sobel = [g[pick] for g in t_sobel_cache[:2]] if (t_sobel_cache and len(t_sobel_cache) >= 1) else None
                    sc_iw = iw_vec[pick].mean().detach() if iw_vec is not None else None
                    if defer_self_correct:
                        sc_batch = (x_fb, t2, hidden[pick], mask[pick], z_target[pick], pick_sobel, amp_on, amp_dtype)
                    else:
                        target_net = sc_net if sc_net is not None else net
                        l_sc = compute_sc_loss(
                            target_net, x_fb, t2, hidden[pick], mask[pick], z_target[pick],
                            amp_on=amp_on, amp_dtype=amp_dtype, target_sobel_cache=pick_sobel,
                        )
                        if sc_iw is not None:
                            l_sc = l_sc * sc_iw
                        if inactive:
                            l_sc = l_sc * 0.0
                        base_loss = base_loss + 0.20 * l_sc

        if direction_weight > 0.0:
            # Smooth augmented-vector cosine cos([p, eps], [t, eps]) in FP32:
            # exact 0 loss & grad at pred == target (even for target == 0), and bounded
            # step-0 gradient (|d(cos)/dp| <= 1/eps) at zero-init pred == 0 so GradScaler never overflows FP16.
            p_f = pred.float()
            t_f = target.float()
            eps = 0.25
            eps_sq = eps * eps
            p_norm = torch.sqrt(p_f.pow(2).sum(dim=1, keepdim=True) + eps_sq)
            t_norm = torch.sqrt(t_f.pow(2).sum(dim=1, keepdim=True) + eps_sq)
            cos = (((p_f * t_f).sum(dim=1, keepdim=True) + eps_sq) / (p_norm * t_norm)).clamp(-1.0, 1.0)
            dir_vec = (1.0 - cos).mean(dim=(1, 2, 3))
            direction = (dir_vec * iw_vec).mean() if iw_vec is not None else dir_vec.mean()
        else:
            direction = torch.zeros((), device=z.device, dtype=torch.float32)

        if use_repa and repa_weight > 0 and (
            proj is None or dino_feats is None or proj.shape != dino_feats.shape
        ):
            p_sh = None if proj is None else tuple(proj.shape)
            d_sh = None if dino_feats is None else tuple(dino_feats.shape)
            raise ValueError(
                f"REPA requires aligned projector and DINO patch features of the same shape (got {p_sh} vs {d_sh})"
            )
        if use_repa and repa_weight > 0:
            align_vec = -F.cosine_similarity(proj.float(), dino_feats.float(), dim=-1, eps=1e-6).mean(dim=-1)
            align = (align_vec * iw_vec).mean() if iw_vec is not None else align_vec.mean()
            total = base_loss + float(direction_weight) * direction + float(repa_weight) * align
        else:
            align = torch.zeros((), device=z.device, dtype=torch.float32)
            total = base_loss + float(direction_weight) * direction
    parts: dict[str, Any] = {"mse": mse, "base": base_loss, "direction": direction, "align": align}
    if pair is not None:
        parts.update(caption_delta=delta.detach(), paired_images=paired.sum())
    if sc_batch is not None:
        parts["sc_batch"] = sc_batch
    return total, parts


@torch.no_grad()
def validation_velocity_mse(
    net, latent: Tensor, hidden: Tensor, mask: Tensor, *,
    t: Tensor | None = None, noise: Tensor | None = None, rng: torch.Generator | None = None,
    time_shift: float = 0.0,
) -> Tensor:
    """Preserve the validation metric independently of the SC-HFR training objective.

    When `t` is omitted, draws use logit-normal time with the configured shift (zero for legacy validation).
    """
    z = latent.float()
    if noise is None:
        noise = torch.randn(z.shape, device=z.device, dtype=torch.float32, generator=rng)
    if t is None:
        t = sd3_time_shift(torch.randn(z.size(0), device=z.device, generator=rng).sigmoid(), time_shift)
    t = t.float().clamp(1e-3, .999)
    fraction = t[:, None, None, None]
    pred = net((1 - fraction) * z + fraction * noise, t, hidden, mask)
    return (pred.float() - (noise - z)).square().mean()


def flow_loss(
    net,
    latent: Tensor,
    hidden: Tensor,
    mask: Tensor,
    *,
    dino_feats: Tensor | None = None,
    schfr_cal: SCHFRCalibration | None = None,
    curriculum_alpha: float = 1.0,
    progress: float = 1.0,
    self_correct: bool = False,
    caption_delta_weight: float = 0.0,
    use_iw: bool = False,
    t: Tensor | None = None,
    noise: Tensor | None = None,
    rng: torch.Generator | None = None,
    loss_type: str = "sc_hfr_latent",
    min_snr_gamma: float = 0.0,
    legacy_snr: bool = False,
    time_shift: float = 0.0,
    direction_weight: float = 0.0,
    repa_weight: float = 0.0,
    use_repa: bool = False,
) -> Tensor:
    total, _parts = flow_losses(
        net,
        latent,
        hidden,
        mask,
        dino_feats=dino_feats,
        schfr_cal=schfr_cal,
        curriculum_alpha=curriculum_alpha,
        progress=progress,
        self_correct=self_correct,
        caption_delta_weight=caption_delta_weight,
        use_iw=use_iw,
        t=t,
        noise=noise,
        rng=rng,
        loss_type=loss_type,
        min_snr_gamma=min_snr_gamma,
        legacy_snr=legacy_snr,
        time_shift=time_shift,
        direction_weight=direction_weight,
        repa_weight=repa_weight,
        use_repa=use_repa,
    )
    return total
