"""Rectified flow objective (t=0 data, t=1 noise) with optional velocity direction & REPA losses."""
import torch
from torch import Tensor
from torch.nn import functional as F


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
    direction_weight: float = 0.0,
    repa_weight: float = 0.0,
    use_repa: bool = False,
) -> tuple[Tensor, dict[str, Tensor]]:
    """Straight path: x_t = (1 - t) * z + t * noise, target = noise - z.

    Returns (total_loss, {"mse": mse, "direction": direction, "align": align}).
    When REPA is enabled on the model, keeping weight=0 (rather than skipping the projector)
    prevents DDP unused-parameter errors after repa_off_after.
    """
    z = latent.float()
    if noise is None:
        noise = torch.randn(z.shape, device=z.device, dtype=torch.float32, generator=rng)
    else:
        noise = noise.float()
    if t is None:
        t = torch.randn(z.size(0), device=z.device, dtype=torch.float32, generator=rng).sigmoid()
    else:
        t = t.float()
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
    mse = F.mse_loss(pred, target)
    if direction_weight > 0.0:
        direction = (1.0 - F.cosine_similarity(pred, target, dim=1, eps=1e-6)).mean()
    else:
        direction = torch.zeros((), device=z.device, dtype=torch.float32)

    if proj is not None and dino_feats is not None:
        align = -F.cosine_similarity(proj.float(), dino_feats.float(), dim=-1, eps=1e-6).mean()
        w_repa = float(repa_weight) if use_repa else 0.0
        total = mse + float(direction_weight) * direction + w_repa * align
    elif proj is not None:
        # Keep REPA projector parameters connected with zero loss contribution when dino_feats is absent.
        align = torch.zeros((), device=z.device, dtype=torch.float32)
        total = mse + float(direction_weight) * direction + 0.0 * proj.float().sum()
    else:
        align = torch.zeros((), device=z.device, dtype=torch.float32)
        total = mse + float(direction_weight) * direction
    return total, {"mse": mse, "direction": direction, "align": align}


def flow_loss(
    net,
    latent: Tensor,
    hidden: Tensor,
    mask: Tensor,
    *,
    t: Tensor | None = None,
    noise: Tensor | None = None,
    rng: torch.Generator | None = None,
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
        direction_weight=direction_weight,
    )
    return total
