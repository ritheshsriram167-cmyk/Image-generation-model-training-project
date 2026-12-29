"""Rectified flow objective (t=0 data, t=1 noise) with research losses (L0 MSE, L3 dual-space hybrid,
L6 time-bin balancing, SNR weighting, SD3 time shift, velocity direction & REPA)."""
import math

import torch
import torch.distributed as dist
from torch import Tensor
from torch.nn import functional as F


def pseudo_charbonnier(err: Tensor, delta: float = 0.5) -> Tensor:
    d = float(delta)
    # Rationalized 2d * (sqrt(e^2 + d^2) - d) avoids cancellation near zero.
    squared = err.square()
    return (2.0 * d) * squared / (torch.sqrt(squared + d * d) + d)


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
        members = (bins[:, None] == torch.arange(16, device=t.device)).float()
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

    pred = pred.float()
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
