"""Rectified flow objective (t=0 data, t=1 noise) with research losses (L0 MSE, L3 dual-space hybrid,
L6 adaptive log-var, Min-SNR-gamma, SD3 time shift, velocity direction & REPA)."""
import math

import torch
from torch import Tensor
from torch.nn import functional as F


def pseudo_charbonnier(err: Tensor, delta: float = 0.5) -> Tensor:
    d = float(delta)
    return torch.sqrt(err * err + d * d) - d


def sd3_time_shift(t: Tensor, shift: float) -> Tensor:
    """Shift flow time (t=0 data, t=1 noise) toward higher noise when shift > 0.

    Matches corrected SD3 formula in research time s = 1 - t:
        s' = s / (1 + shift * (1 - s)),  t' = 1 - s'
    """
    a = float(shift)
    if a <= 0.0:
        return t
    s = 1.0 - t
    s_new = s / (1.0 + a * (1.0 - s)).clamp_min(1e-6)
    return (1.0 - s_new).clamp(1e-3, 0.999)


def min_snr_weight(t: Tensor, gamma: float = 5.0, floor: float = 0.20) -> Tensor:
    """Exact-normalized Min-SNR-gamma weight for rectified flow (t=0 data, t=1 noise)."""
    g = float(gamma)
    s = (1.0 - t).clamp(0.0, 1.0)
    snr = (s / t.clamp_min(0.02)) ** 2
    # Exact uniform mean of min(1 + snr, 5) is 5 - 2*ln(3) ~= 2.802775
    norm = (5.0 - 2.0 * math.log(3.0)) if abs(g - 5.0) < 1e-6 else max(1.0, g * 0.56)
    return (torch.clamp(1.0 + snr, max=g) / norm).clamp_min(floor)


def flow_losses(
    net,
    latent: Tensor,
    hidden: Tensor,
    mask: Tensor,
    *,
    dino_feats: Tensor | None = None,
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
      - "l3_dual_space" (winning dual-space velocity + damped clean x1 Charbonnier)
      - "l6_norm_adaptive" (stateless bounded Cauchy-damped Charbonnier safe for DDP)
    """
    z = latent.float()
    if noise is None:
        noise = torch.randn(z.shape, device=z.device, dtype=torch.float32, generator=rng)
    else:
        noise = noise.float()
    if t is None:
        t = torch.randn(z.size(0), device=z.device, dtype=torch.float32, generator=rng).sigmoid().clamp(1e-3, 0.999)
        if time_shift > 0.0:
            t = sd3_time_shift(t, time_shift)
    else:
        t = t.float().clamp(1e-3, 0.999)
    t_view = t[:, None, None, None]
    x_t = (1.0 - t_view) * z + t_view * noise
    target = noise - z

    want_proj = bool(
        getattr(net, "repa_enabled", False)
        or getattr(getattr(net, "module", None), "repa_enabled", False)
        or getattr(getattr(net, "_orig_mod", None), "repa_enabled", False)
    )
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
        x1_hat = x_t - t_view * pred
        g_c = (s * s) / (t * t + 0.01)
        l_v = pseudo_charbonnier(err, delta=0.5).mean(dim=(1, 2, 3))
        l_x1 = pseudo_charbonnier(x1_hat - z, delta=0.35).mean(dim=(1, 2, 3))
        per_sample = 0.70 * l_v + 0.55 * g_c * l_x1
        if min_snr_gamma > 0.0:
            per_sample = per_sample * min_snr_weight(t, gamma=min_snr_gamma, floor=0.20)
        base_loss = per_sample.mean()
    elif lt == "l6_norm_adaptive":
        # Bounded non-negative DDP-safe variance-normalized Charbonnier (no collapsing -2.0 floor).
        ell = pseudo_charbonnier(err, delta=0.5).mean(dim=(1, 2, 3))
        denom = ell.detach().mean().clamp_min(1e-2)
        rel = (ell / denom).clamp(0.0, 9.0)
        damped = denom * torch.log1p(rel / 3.0) * 3.0
        if min_snr_gamma > 0.0:
            damped = damped * min_snr_weight(t, gamma=min_snr_gamma, floor=0.20)
        base_loss = damped.mean()
    else:
        if min_snr_gamma > 0.0:
            per_sample = (err * err).mean(dim=(1, 2, 3)) * min_snr_weight(t, gamma=min_snr_gamma, floor=0.20)
            base_loss = per_sample.mean()
        else:
            base_loss = mse

    if direction_weight > 0.0:
        direction = (1.0 - F.cosine_similarity(pred, target, dim=1, eps=1e-6)).mean()
    else:
        direction = torch.zeros((), device=z.device, dtype=torch.float32)

    if proj is not None and dino_feats is not None:
        align = -F.cosine_similarity(proj.float(), dino_feats.float(), dim=-1, eps=1e-6).mean()
        w_repa = float(repa_weight) if use_repa else 0.0
        total = base_loss + float(direction_weight) * direction + w_repa * align
    elif proj is not None:
        # Keep REPA projector parameters connected with zero loss contribution when dino_feats is absent.
        align = torch.zeros((), device=z.device, dtype=torch.float32)
        total = base_loss + float(direction_weight) * direction + 0.0 * proj.float().sum()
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
