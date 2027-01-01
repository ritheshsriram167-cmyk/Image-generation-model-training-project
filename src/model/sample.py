"""Deterministic Euler / Heun / AB2 / AM2-PC samplers (t=1 noise -> t=0 data) with K1 single-pass
CFG bypass, Rescale-CFG, limited-interval CFG, autoguidance, best-of-N, and TAESD/SD-VAE decode."""
import base64
import io

import torch
from PIL import Image
from torch import Tensor
from src.config import latent_hw
from src.model.flow import shift_time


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
        if autoguidance_weight == 1.0:
            return _apply_rescale_cfg(v_final, v_final, float(rescale_cfg))
        v_early = guide_net(x, t, hidden_text, mask_text).float()
        v_ag = v_early + float(autoguidance_weight) * (v_final - v_early)
        return _apply_rescale_cfg(v_ag, v_final, float(rescale_cfg))

    # K1 fix: single-pass bypass at guidance=1.0 (conditional-only) and guidance=0.0 (unconditional-only).
    if guidance == 0.0:
        t = torch.full((batch,), t_val, device=x.device, dtype=torch.float32)
        v_empty = net(x, t, hidden_empty, mask_empty).float()
        if rescale_cfg > 0.0:
            v_text = net(x, t, hidden_text, mask_text).float()
            return _apply_rescale_cfg(v_empty, v_text, float(rescale_cfg))
        return v_empty
    if guidance == 1.0:
        t = torch.full((batch,), t_val, device=x.device, dtype=torch.float32)
        return net(x, t, hidden_text, mask_text).float()
    t = torch.full((2 * batch,), t_val, device=x.device, dtype=torch.float32)
    v_empty, v_text = net(torch.cat([x, x], dim=0), t, hidden, mask).float().chunk(2, dim=0)
    v_cfg = v_empty + guidance * (v_text - v_empty)
    return _apply_rescale_cfg(v_cfg, v_text, float(rescale_cfg))


@torch.no_grad()
def euler_sample(
    net,
    noise: Tensor,
    hidden_empty: Tensor,
    mask_empty: Tensor,
    hidden_text: Tensor,
    mask_text: Tensor,
    steps: int = 40,
    guidance: float = 5.0,
    *,
    guidance_interval: tuple[float, float] = (0.0, 1.0),
    rescale_cfg: float = 0.0,
    guide_net=None,
    autoguidance_weight: float = 0.0,
    time_shift: float = 0.0,
) -> Tensor:
    """Integrate dx/dt = v(x, t) from t=1 down to t=0 using Euler steps."""
    if type(steps) is not int or steps < 1:
        raise ValueError("steps must be a positive integer >= 1")
    x = noise.float()
    hidden, mask = _pad_pair(hidden_empty, mask_empty, hidden_text, mask_text)
    for t_val, _, dt in _time_grid(steps, time_shift):
        v = _predict_velocity(
            net, x, t_val, hidden, mask, hidden_empty, mask_empty, hidden_text, mask_text,
            guidance=guidance, guidance_interval=guidance_interval, rescale_cfg=rescale_cfg,
            guide_net=guide_net, autoguidance_weight=autoguidance_weight,
        )
        x = x - v * dt
    if not torch.isfinite(x).all():
        raise ValueError("Non-finite sample encountered. Lower guidance or check checkpoint health.")
    return x


@torch.no_grad()
def heun_sample(
    net,
    noise: Tensor,
    hidden_empty: Tensor,
    mask_empty: Tensor,
    hidden_text: Tensor,
    mask_text: Tensor,
    steps: int = 40,
    guidance: float = 5.0,
    *,
    guidance_interval: tuple[float, float] = (0.0, 1.0),
    rescale_cfg: float = 0.0,
    guide_net=None,
    autoguidance_weight: float = 0.0,
    time_shift: float = 0.0,
) -> Tensor:
    """2nd-order Heun predictor-corrector sampler from t=1 (noise) to t=0 (data)."""
    if type(steps) is not int or steps < 1:
        raise ValueError("steps must be a positive integer >= 1")
    x = noise.float()
    hidden, mask = _pad_pair(hidden_empty, mask_empty, hidden_text, mask_text)
    for t_val, t_next, dt in _time_grid(steps, time_shift):
        v1 = _predict_velocity(
            net, x, t_val, hidden, mask, hidden_empty, mask_empty, hidden_text, mask_text,
            guidance=guidance, guidance_interval=guidance_interval, rescale_cfg=rescale_cfg,
            guide_net=guide_net, autoguidance_weight=autoguidance_weight,
        )
        x_pred = x - v1 * dt
        v2 = _predict_velocity(
            net, x_pred, t_next, hidden, mask, hidden_empty, mask_empty, hidden_text, mask_text,
            guidance=guidance, guidance_interval=guidance_interval, rescale_cfg=rescale_cfg,
            guide_net=guide_net, autoguidance_weight=autoguidance_weight,
        )
        x = x - 0.5 * (v1 + v2) * dt
    if not torch.isfinite(x).all():
        raise ValueError("Non-finite sample encountered. Lower guidance or check checkpoint health.")
    return x


@torch.no_grad()
def ab2_sample(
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
    """Adams-Bashforth 2nd-order multistep ODE solver (1 NFE/step; Euler startup)."""
    if type(steps) is not int or steps < 1:
        raise ValueError("steps must be a positive integer >= 1")
    x = noise.float()
    hidden, mask = _pad_pair(hidden_empty, mask_empty, hidden_text, mask_text)
    v_prev: Tensor | None = None
    previous_dt = previous_guided = None
    for t_val, _, dt in _time_grid(steps, time_shift):
        guided = guidance_interval[0] <= t_val <= guidance_interval[1]
        v_cur = _predict_velocity(
            net, x, t_val, hidden, mask, hidden_empty, mask_empty, hidden_text, mask_text,
            guidance=guidance, guidance_interval=guidance_interval, rescale_cfg=rescale_cfg,
            guide_net=guide_net, autoguidance_weight=autoguidance_weight,
        )
        if v_prev is None or previous_guided != guided:
            x = x - v_cur * dt
        else:
            ratio = dt / (2.0 * previous_dt)
            x = x - ((1.0 + ratio) * v_cur - ratio * v_prev) * dt
        v_prev = v_cur
        previous_dt, previous_guided = dt, guided
    if not torch.isfinite(x).all():
        raise ValueError("Non-finite sample encountered. Lower guidance or check checkpoint health.")
    return x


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


@torch.no_grad()
def sample_latents(
    net,
    noise: Tensor,
    hidden_empty: Tensor,
    mask_empty: Tensor,
    hidden_text: Tensor,
    mask_text: Tensor,
    *,
    steps: int = 40,
    guidance: float = 5.0,
    sampler: str = "euler",
    guidance_interval: tuple[float, float] = (0.0, 1.0),
    rescale_cfg: float = 0.0,
    guide_net=None,
    autoguidance_weight: float = 0.0,
    time_shift: float = 0.0,
) -> Tensor:
    if sampler == "heun":
        fn = heun_sample
    elif sampler == "ab2":
        fn = ab2_sample
    elif sampler == "am2_pc":
        fn = am2_pc_sample
    elif sampler == "euler":
        fn = euler_sample
    else:
        raise ValueError(f"Unknown sampler: {sampler}")
    return fn(
        net,
        noise,
        hidden_empty,
        mask_empty,
        hidden_text,
        mask_text,
        steps=steps,
        guidance=guidance,
        guidance_interval=guidance_interval,
        rescale_cfg=rescale_cfg,
        time_shift=time_shift,
        guide_net=guide_net,
        autoguidance_weight=autoguidance_weight,
    )


@torch.no_grad()
def decode_latents(vae, latents: Tensor) -> list[Image.Image]:
    """Decode scaled latents with SD-VAE (divides by scaling_factor) or TAESD (direct)."""
    if getattr(vae, "is_taesd", False):
        z = latents
    else:
        scale = float(vae.config.scaling_factor)
        z = latents / scale
    raw = vae.decode(z)
    sample = raw.sample if hasattr(raw, "sample") else raw
    if not torch.isfinite(sample).all():
        raise ValueError("Non-finite decoded image pixels.")
    arr = ((sample.clamp(-1.0, 1.0) + 1.0) * 127.5).round().byte().permute(0, 2, 3, 1).cpu().numpy()
    return [Image.fromarray(img) for img in arr]


@torch.no_grad()
def generate_images(
    c: dict,
    net,
    text_enc,
    vae,
    prompts: list[str],
    *,
    seed: int = 42,
    steps: int | None = None,
    guidance: float | None = None,
    sampler: str | None = None,
    guidance_interval: tuple[float, float] | None = None,
    rescale_cfg: float | None = None,
    guide_net=None,
    autoguidance_weight: float | None = None,
    best_of: int = 1,
    rank_fn=None,
    shared_noise: bool = False,
    device: torch.device | None = None,
) -> list[Image.Image]:
    dev = device or next(net.parameters()).device
    s_cfg = c.get("sample", {})
    if steps is None:
        steps = int(s_cfg.get("steps", 4))
    if guidance is None:
        guidance = float(s_cfg.get("guidance", 4.0))
    use_sampler = sampler or s_cfg.get("sampler", "am2_pc")
    raw_iv = s_cfg.get("guidance_interval")
    iv = guidance_interval if guidance_interval is not None else (tuple(raw_iv) if raw_iv is not None else (0.0, 1.0))
    r_cfg = float(s_cfg.get("rescale_cfg", 0.5) if rescale_cfg is None else rescale_cfg)
    ag_w = float(s_cfg.get("autoguidance_weight", 0.0) if autoguidance_weight is None else autoguidance_weight)
    batch = len(prompts)
    shape = latent_hw(c["model"])

    if hasattr(text_enc, "encode_padded"):
        h_all, m_all = text_enc.encode_padded([""] * batch + prompts)
    else:
        seqs = text_enc.encode([""] * batch + prompts)
        max_len = max(s.shape[0] for s in seqs)
        dim = seqs[0].shape[-1]
        h_all = torch.zeros((2 * batch, max_len, dim), dtype=torch.float32, device=dev)
        m_all = torch.zeros((2 * batch, max_len), dtype=torch.bool, device=dev)
        for i, seq in enumerate(seqs):
            n = seq.shape[0]
            h_all[i, :n] = seq.to(dev)
            m_all[i, :n] = True
    h_empty, h_text = h_all[:batch].to(dev), h_all[batch:].to(dev)
    m_empty, m_text = m_all[:batch].to(dev), m_all[batch:].to(dev)

    n_cand = max(1, int(best_of)) if (rank_fn is not None and int(best_of) > 1) else 1
    candidates: list[list[Image.Image]] = []
    for k in range(n_cand):
        gen = torch.Generator(device=dev).manual_seed(int(seed) + k * 9973)
        noise = torch.randn((1 if shared_noise else batch, 4, *shape), device=dev, dtype=torch.float32, generator=gen)
        if shared_noise:
            noise = noise.expand(batch, -1, -1, -1).contiguous()
        with torch.autocast("cuda", enabled=(dev.type == "cuda"), dtype=torch.float16):
            z = sample_latents(
                net, noise, h_empty, m_empty, h_text, m_text,
                steps=steps, guidance=guidance, sampler=use_sampler,
                time_shift=float(c.get("train", {}).get("time_shift", 0.0)),
                guidance_interval=iv, rescale_cfg=r_cfg,
                guide_net=guide_net, autoguidance_weight=ag_w,
            )
        candidates.append(decode_latents(vae, z))

    if n_cand == 1:
        return candidates[0]
    winners: list[Image.Image] = []
    for idx, prompt in enumerate(prompts):
        group = [cand[idx] for cand in candidates]
        scores = rank_fn([prompt] * n_cand, group)
        best_i = max(range(n_cand), key=lambda k: float(scores[k]))
        winners.append(group[best_i])
    return winners


def image_to_data_url(im: Image.Image) -> str:
    buf = io.BytesIO()
    im.save(buf, format="PNG")
    return "data:image/png;base64," + base64.b64encode(buf.getvalue()).decode("ascii")
