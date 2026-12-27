"""Deterministic Euler / Heun samplers (t=1 noise -> t=0 data) with limited-interval CFG,
autoguidance, optional best-of-N SigLIP selection, and FP32 VAE decoding."""
import base64
import io

import torch
from PIL import Image
from torch import Tensor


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


def _predict_velocity(
    net,
    x: Tensor,
    t_val: float,
    hidden: Tensor,
    mask: Tensor,
    hidden_text: Tensor,
    mask_text: Tensor,
    *,
    guidance: float,
    guidance_interval: tuple[float, float],
    guide_net=None,
    autoguidance_weight: float = 0.0,
) -> Tensor:
    batch = x.size(0)
    if guide_net is not None and autoguidance_weight > 0.0:
        t = torch.full((batch,), t_val, device=x.device, dtype=torch.float32)
        v_final = net(x, t, hidden_text, mask_text).float()
        v_early = guide_net(x, t, hidden_text, mask_text).float()
        return v_early + float(autoguidance_weight) * (v_final - v_early)

    lo, hi = float(guidance_interval[0]), float(guidance_interval[1])
    use_cfg = (guidance != 1.0) and (lo <= t_val <= hi)
    if not use_cfg:
        t = torch.full((batch,), t_val, device=x.device, dtype=torch.float32)
        return net(x, t, hidden_text, mask_text).float()
    t = torch.full((2 * batch,), t_val, device=x.device, dtype=torch.float32)
    v_empty, v_text = net(torch.cat([x, x], dim=0), t, hidden, mask).float().chunk(2, dim=0)
    return v_empty + guidance * (v_text - v_empty)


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
    guide_net=None,
    autoguidance_weight: float = 0.0,
) -> Tensor:
    """Integrate dx/dt = v(x, t) from t=1 down to t=0 using Euler steps."""
    if steps < 1:
        raise ValueError("steps must be >= 1")
    x = noise.float()
    dt = 1.0 / steps
    hidden, mask = _pad_pair(hidden_empty, mask_empty, hidden_text, mask_text)
    for i in range(steps):
        t_val = 1.0 - i * dt
        v = _predict_velocity(
            net, x, t_val, hidden, mask, hidden_text, mask_text,
            guidance=guidance, guidance_interval=guidance_interval,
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
    guide_net=None,
    autoguidance_weight: float = 0.0,
) -> Tensor:
    """2nd-order Heun predictor-corrector sampler from t=1 (noise) to t=0 (data)."""
    if steps < 1:
        raise ValueError("steps must be >= 1")
    x = noise.float()
    dt = 1.0 / steps
    hidden, mask = _pad_pair(hidden_empty, mask_empty, hidden_text, mask_text)
    for i in range(steps):
        t_val = 1.0 - i * dt
        t_next = max(0.0, t_val - dt)
        v1 = _predict_velocity(
            net, x, t_val, hidden, mask, hidden_text, mask_text,
            guidance=guidance, guidance_interval=guidance_interval,
            guide_net=guide_net, autoguidance_weight=autoguidance_weight,
        )
        x_pred = x - v1 * dt
        if i + 1 == steps:
            x = x_pred
        else:
            v2 = _predict_velocity(
                net, x_pred, t_next, hidden, mask, hidden_text, mask_text,
                guidance=guidance, guidance_interval=guidance_interval,
                guide_net=guide_net, autoguidance_weight=autoguidance_weight,
            )
            x = x - 0.5 * (v1 + v2) * dt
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
    guide_net=None,
    autoguidance_weight: float = 0.0,
) -> Tensor:
    fn = heun_sample if sampler == "heun" else euler_sample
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
        guide_net=guide_net,
        autoguidance_weight=autoguidance_weight,
    )


@torch.no_grad()
def decode_latents(vae, latents: Tensor) -> list[Image.Image]:
    """Divide by VAE scaling_factor, decode to RGB images in [0, 255]."""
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
    steps: int = 40,
    guidance: float = 5.0,
    sampler: str | None = None,
    guidance_interval: tuple[float, float] | None = None,
    guide_net=None,
    autoguidance_weight: float | None = None,
    best_of: int = 1,
    rank_fn=None,
    device: torch.device | None = None,
) -> list[Image.Image]:
    dev = device or next(net.parameters()).device
    s_cfg = c.get("sample", {})
    use_sampler = sampler or s_cfg.get("sampler", "euler")
    iv = guidance_interval if guidance_interval is not None else tuple(s_cfg.get("guidance_interval", (0.0, 1.0)))
    ag_w = float(s_cfg.get("autoguidance_weight", 0.0) if autoguidance_weight is None else autoguidance_weight)
    batch = len(prompts)
    size = int(c["model"]["latent"])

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
        noise = torch.randn((batch, 4, size, size), device=dev, dtype=torch.float32, generator=gen)
        with torch.autocast("cuda", enabled=(dev.type == "cuda"), dtype=torch.float16):
            z = sample_latents(
                net, noise, h_empty, m_empty, h_text, m_text,
                steps=steps, guidance=guidance, sampler=use_sampler,
                guidance_interval=iv, guide_net=guide_net, autoguidance_weight=ag_w,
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
