# Private research snapshot of Fixed SC-HFR, source revision 93cc405.
import torch
from torch import Tensor
from .flow import shift_time

def _time_grid(steps: int, shift: float):
    times = [shift_time((steps - i) / steps, shift) for i in range(steps + 1)]
    for start, end in zip(times, times[1:]):
        if start <= end:
            raise ValueError("The time shift produces indistinguishable sampling steps")
        yield start, end, start - end


def _pad_pair(
    hidden_empty: Tensor,
    mask_empty: Tensor,
    hidden_text: Tensor,
    mask_text: Tensor,
) -> tuple[Tensor, Tensor]:
    max_len = max(hidden_empty.shape[1], hidden_text.shape[1])
    if hidden_empty.shape[1] < max_len:
        pad = max_len - hidden_empty.shape[1]
        hidden_empty = torch.nn.functional.pad(hidden_empty, (0, 0, 0, pad))
        mask_empty = torch.nn.functional.pad(mask_empty, (0, pad), value=False)
    if hidden_text.shape[1] < max_len:
        pad = max_len - hidden_text.shape[1]
        hidden_text = torch.nn.functional.pad(hidden_text, (0, 0, 0, pad))
        mask_text = torch.nn.functional.pad(mask_text, (0, pad), value=False)
    return torch.cat([hidden_empty, hidden_text], dim=0), torch.cat([mask_empty, mask_text], dim=0)


def _apply_rescale_cfg(v_cfg: Tensor, v_cond: Tensor, phi: float) -> Tensor:
    if phi <= 0.0:
        return v_cfg
    std_cfg = v_cfg.flatten(1).std(dim=1, keepdim=True).view(-1, 1, 1, 1).clamp_min(1e-6)
    std_cond = v_cond.flatten(1).std(dim=1, keepdim=True).view(-1, 1, 1, 1)
    v_scaled = v_cfg * (std_cond / std_cfg)
    return phi * v_scaled + (1.0 - phi) * v_cfg


def _predict_velocity(
    net,
    x: Tensor,
    t_val: float,
    hidden: Tensor,
    mask: Tensor,
    hidden_empty: Tensor,
    mask_empty: Tensor,
    hidden_text: Tensor,
    mask_text: Tensor,
    *,
    guidance: float,
    guidance_interval: tuple[float, float],
    rescale_cfg: float = 0.0,
    guide_net=None,
    autoguidance_weight: float = 0.0,
) -> Tensor:
    batch = x.size(0)
    lo, hi = guidance_interval
    if not lo <= t_val <= hi:
        t = torch.full((batch,), t_val, device=x.device, dtype=torch.float32)
        return net(x, t, hidden_text, mask_text).float()
    if guide_net is not None and autoguidance_weight > 0.0:
        t = torch.full((batch,), t_val, device=x.device, dtype=torch.float32)
        v_final = net(x, t, hidden_text, mask_text).float()
        v_early = guide_net(x, t, hidden_text, mask_text).float()
        v_ag = v_early + float(autoguidance_weight) * (v_final - v_early)
        return _apply_rescale_cfg(v_ag, v_final, float(rescale_cfg))

    # K1 fix: single-pass bypass at guidance=1.0 (conditional-only) and guidance=0.0 (unconditional-only).
    if guidance == 0.0:
        t = torch.full((batch,), t_val, device=x.device, dtype=torch.float32)
        return net(x, t, hidden_empty, mask_empty).float()
    if guidance == 1.0:
        t = torch.full((batch,), t_val, device=x.device, dtype=torch.float32)
        return net(x, t, hidden_text, mask_text).float()
    t = torch.full((2 * batch,), t_val, device=x.device, dtype=torch.float32)
    v_empty, v_text = net(torch.cat([x, x], dim=0), t, hidden, mask).float().chunk(2, dim=0)
    v_cfg = v_empty + guidance * (v_text - v_empty)
    return _apply_rescale_cfg(v_cfg, v_text, float(rescale_cfg))


@torch.no_grad()
def am2_pc_sample(
    net,
    noise: Tensor,
    hidden_empty: Tensor,
    mask_empty: Tensor,
    hidden_text: Tensor,
    mask_text: Tensor,
    steps: int = 16,
    guidance: float = 4.0,
    *,
    guidance_interval: tuple[float, float] = (0.0, 1.0),
    rescale_cfg: float = 0.0,
    guide_net=None,
    autoguidance_weight: float = 0.0,
    time_shift: float = 0.0,
) -> Tensor:
    """1-NFE/step predictor-corrector (AB2 predict + zero-extra-NFE trapezoidal AM2 reuse)."""
    if type(steps) is not int or steps < 1:
        raise ValueError("steps must be a positive integer >= 1")
    x = noise.float()
    hidden, mask = _pad_pair(hidden_empty, mask_empty, hidden_text, mask_text)
    grid = list(_time_grid(steps, time_shift))
    v_prev: Tensor | None = None
    x_prev_anchor: Tensor | None = None
    prev_dt: float | None = None
    prev_guided: bool | None = None
    for idx, (t_val, _t_next, dt) in enumerate(grid):
        guided = guidance_interval[0] <= t_val <= guidance_interval[1]
        v_cur = _predict_velocity(
            net, x, t_val, hidden, mask, hidden_empty, mask_empty, hidden_text, mask_text,
            guidance=guidance, guidance_interval=guidance_interval, rescale_cfg=rescale_cfg,
            guide_net=guide_net, autoguidance_weight=autoguidance_weight,
        )
        if x_prev_anchor is not None and v_prev is not None and prev_dt is not None and prev_guided == guided:
            x = x_prev_anchor - 0.5 * (v_prev + v_cur) * prev_dt
        x_prev_anchor = x
        if v_prev is None or prev_dt is None or prev_guided != guided:
            x = x - v_cur * dt
        else:
            ratio = dt / (2.0 * max(prev_dt, 1e-8))
            x = x - ((1.0 + ratio) * v_cur - ratio * v_prev) * dt
        v_prev = v_cur
        prev_dt, prev_guided = dt, guided
        if idx + 1 == len(grid):
            break
    if not torch.isfinite(x).all():
        raise ValueError("Non-finite sample encountered. Lower guidance or check checkpoint health.")
    return x
