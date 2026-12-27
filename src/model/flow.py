import torch
from torch import Tensor
from torch.nn import functional as F


def objective(net, z: Tensor, hidden: Tensor, mask: Tensor, rng: torch.Generator) -> Tensor:
    """Straight path from independent Gaussian noise at t=0 to data at t=1."""
    noise = torch.randn(z.shape, device=z.device, generator=rng)
    t = torch.randn(z.size(0), device=z.device, generator=rng).sigmoid()
    mixed = torch.lerp(noise, z.float(), t[:, None, None, None])
    prediction = net(mixed, t, hidden, mask)
    return F.mse_loss(prediction.float(), z.float() - noise)


@torch.no_grad()
def integrate(net, z: Tensor, hidden: Tensor, mask: Tensor, steps: int, cfg: float) -> Tensor:
    for i in range(steps):
        time = torch.full((2 * len(z),), i / steps, device=z.device)
        v0, v1 = net(torch.cat([z, z]), time, hidden, mask).float().chunk(2)
        z = z + (v0 + cfg * (v1-v0)) / steps
    if not torch.isfinite(z).all():
        raise ValueError("Non-finite sample. Lower guidance or check the checkpoint.")
    return z
