"""From-scratch 360p neural network architecture zoo (all strictly <= 5.0 GB FP32 checkpoint cap).

Every architecture exposes the exact same interface as `src.model.dit.DiT`:
    vel = net(z, t, hidden, mask)  # or (vel, proj) if return_proj=True

Architectures:
  - nn1_dit  (NN1: Standard T4-DiT)     Baseline uniform cross-attention DiT with AdaLN-Single,
                                        SwiGLU, RMSNorm, 2D RoPE, QK-Norm, fused QKV, registers.
  - nn2_ddt  (NN2: DDT-Asym)            Decoupled Diffusion Transformer (Wang et al., arXiv 2025):
                                        deep semantic condition encoder + lightweight high-freq
                                        velocity decoder fed fresh noisy latents + gated condition.
  - nn3_sana (NN3: Sana-LinearConv)     Linear Diffusion Transformer with Mix-FFN (ICLR 2025 Oral):
                                        O(N) FP32-safe ReLU linear self-attention + 3x3 depthwise
                                        conv Mix-FFN (NoPE) + standard text cross-attention.
  - nn4_umem (NN4: U-MemDiT)            Researched hybrid for sharp 360p recall & anti-ghosting:
                                        2-stage residual latent conv stem/head + U-Net gated long
                                        skips + ResFormer value residual (V-Res) + learnable visual
                                        memory slots + Mix-FFN + 2D RoPE + QK-Norm.
"""
from __future__ import annotations

import math
from typing import Any

import torch
from torch import Tensor, nn
from torch.nn import functional as F
from torch.utils.checkpoint import checkpoint

from src.model.dit import (
    Attention,
    DiTBlock,
    RMSNorm,
    _apply_rope,
    build_dit,
    count_parameters,
    zero_init,
)

FIVE_GB_BYTES = 5_000_000_000
TARGET_360P_SIZE = (640, 360)
TARGET_360P_LATENT = (45, 80)  # 360/8 x 640/8 (pads to 46x80 for patch=2 -> 920 tokens)
TARGET_480P_LATENT = (60, 107)
TARGET_720P_LATENT = (90, 160)

ARCH_ORDER: tuple[str, ...] = ("nn1_dit", "nn2_ddt", "nn3_sana", "nn4_umem")
SCALE_ORDER: tuple[str, ...] = ("screen", "medium", "large", "max_5gb")

ARCH_META: dict[str, dict[str, str]] = {
    "nn1_dit": {
        "code": "NN1",
        "label": "Standard T4-DiT",
        "short": "T4-DiT",
        "paper": "DiT + AdaLN-Single + 2D RoPE + QK-Norm (repo baseline)",
        "color": "#0360c4",
        "why": "Proven baseline control; hit 89.25% 1x360p CQI in prior Kaggle run.",
    },
    "nn2_ddt": {
        "code": "NN2",
        "label": "DDT-Asym",
        "short": "DDT-Asym",
        "paper": "Decoupled Diffusion Transformer (Wang et al., arXiv 2025)",
        "color": "#d95f02",
        "why": "Deep semantic encoder + light fresh-latent velocity decoder separates prompt identity from sharp detail.",
    },
    "nn3_sana": {
        "code": "NN3",
        "label": "Sana-LinearConv",
        "short": "Sana-Lin",
        "paper": "Sana Linear DiT + Mix-FFN (NVIDIA / MIT, ICLR 2025 Oral)",
        "color": "#1b9e77",
        "why": "O(N) FP32-safe ReLU linear attention + 3x3 DWConv Mix-FFN scales cleanly to large 360p/480p/720p models.",
    },
    "nn4_umem": {
        "code": "NN4",
        "label": "U-MemDiT",
        "short": "U-MemDiT",
        "paper": "Researched hybrid: Conv-Stem/Head + Gated U-Skips + V-Res + Visual Memory Slots + Mix-FFN",
        "color": "#7b2cbf",
        "why": "Targets patch seams, multi-image ghosting, and exact detail recall via local convs, skips, value residual & memory.",
    },
}

# Scale presets tightly param-matched per tier so every comparison is apples-to-apples,
# and EVERY architecture stays strictly <= 5.0 GB even in full FP32 weights.
# (text_dim=512 matches google/flan-t5-small; hidden=4ch SD-VAE at /8.)
SCALE_SPECS: dict[str, dict[str, dict[str, Any]]] = {
    "screen": {
        "nn1_dit": dict(width=384, depth=12, heads=6, patch=2, registers=4),
        "nn2_ddt": dict(width=384, enc_depth=8, dec_depth=4, heads=6, patch=2, registers=4),
        "nn3_sana": dict(width=384, depth=12, heads=6, patch=2, registers=4, mlp_ratio=2.5),
        "nn4_umem": dict(width=384, depth=12, heads=6, patch=2, registers=4, mem_slots=16, conv_ch=64, mlp_ratio=2.5),
    },
    "medium": {
        "nn1_dit": dict(width=768, depth=14, heads=12, patch=2, registers=4),
        "nn2_ddt": dict(width=768, enc_depth=10, dec_depth=4, heads=12, patch=2, registers=4),
        "nn3_sana": dict(width=768, depth=14, heads=12, patch=2, registers=4, mlp_ratio=2.5),
        "nn4_umem": dict(width=768, depth=14, heads=12, patch=2, registers=4, mem_slots=24, conv_ch=96, mlp_ratio=2.5),
    },
    "large": {
        "nn1_dit": dict(width=1024, depth=20, heads=16, patch=2, registers=4),
        "nn2_ddt": dict(width=1024, enc_depth=16, dec_depth=4, heads=16, patch=2, registers=4),
        "nn3_sana": dict(width=1024, depth=20, heads=16, patch=2, registers=4, mlp_ratio=2.5),
        "nn4_umem": dict(width=1024, depth=20, heads=16, patch=2, registers=4, mem_slots=32, conv_ch=128, mlp_ratio=2.5),
    },
    # Largest blueprints staying strictly under 5.0 GB EVEN in FP32 (~1.1B params = ~4.4-4.7 GB FP32 / ~2.2-2.35 GB FP16).
    "max_5gb": {
        "nn1_dit": dict(width=1536, depth=28, heads=24, patch=2, registers=4),
        "nn2_ddt": dict(width=1536, enc_depth=22, dec_depth=6, heads=24, patch=2, registers=4),
        "nn3_sana": dict(width=1536, depth=28, heads=24, patch=2, registers=4, mlp_ratio=2.5),
        "nn4_umem": dict(width=1536, depth=28, heads=24, patch=2, registers=4, mem_slots=48, conv_ch=128, mlp_ratio=2.5),
    },
}


def _pad_text_for_turing(h: Tensor, mask: Tensor, mult: int) -> tuple[Tensor, Tensor]:
    m = mask.bool()
    if mult > 1:
        rem = h.shape[1] % mult
        if rem != 0:
            pad_len = mult - rem
            h = F.pad(h, (0, 0, 0, pad_len))
            m = F.pad(m, (0, pad_len), value=False)
    return h, m


def _make_2d_rope(gh: int, gw: int, head_dim: int, device: torch.device, cache: dict) -> tuple[Tensor, Tensor]:
    if head_dim % 4 != 0:
        raise ValueError(f"2D RoPE requires head_dim divisible by 4, got {head_dim}")
    key = (gh, gw, head_dim, str(device))
    hit = cache.get(key)
    if hit is not None:
        return hit
    quarter = head_dim // 4
    inv = 1.0 / (10000.0 ** (torch.arange(quarter, device=device, dtype=torch.float32) / max(1, quarter)))
    yy, xx = torch.meshgrid(
        torch.arange(gh, device=device, dtype=torch.float32),
        torch.arange(gw, device=device, dtype=torch.float32),
        indexing="ij",
    )
    ang = torch.cat([yy.flatten()[:, None] * inv[None, :], xx.flatten()[:, None] * inv[None, :]], dim=-1)
    ang = torch.cat([ang, ang], dim=-1)
    pair = (ang.cos(), ang.sin())
    if len(cache) > 24:
        cache.clear()
    cache[key] = pair
    return pair


def _time_embed(t: Tensor, inv_freq: Tensor, proj: nn.Sequential, act_dtype: torch.dtype) -> Tensor:
    angles = (t.float() * 1000.0).unsqueeze(-1) * inv_freq
    t_feat = torch.cat([angles.cos(), angles.sin()], dim=-1).to(act_dtype)
    return proj(t_feat)


# ---------------------------------------------------------------------------
# Shared Sana-style Mix-FFN (3x3 DWConv + GLU) & FP32-safe ReLU Linear Attention
# ---------------------------------------------------------------------------

class MixFFN(nn.Module):
    """Inverted residual Gated Mix-FFN with 3x3 depthwise convolution on the 2D token grid."""

    def __init__(self, width: int, mlp_ratio: float = 2.5):
        super().__init__()
        hidden = max(64, ((int(width * mlp_ratio) + 63) // 64) * 64)
        self.hidden = hidden
        self.w12 = nn.Linear(width, 2 * hidden)
        self.dwconv = nn.Conv2d(hidden, hidden, kernel_size=3, stride=1, padding=1, groups=hidden)
        # Token-major input produces channels-last depthwise gradients. Set the
        # singleton channel stride before DDP builds its bucket views.
        self.dwconv.to(memory_format=torch.channels_last)
        self.w3 = nn.Linear(hidden, width)

    def forward(self, x: Tensor, gh: int, gw: int, n_registers: int = 0) -> Tensor:
        a, b = self.w12(x).chunk(2, dim=-1)
        if n_registers > 0:
            a_reg, a_sp = a[:, :n_registers], a[:, n_registers:]
            bsz = a_sp.shape[0]
            sp_2d = a_sp.transpose(1, 2).reshape(bsz, self.hidden, gh, gw)
            sp_2d = self.dwconv(sp_2d)
            a_sp = sp_2d.flatten(2).transpose(1, 2)
            a = torch.cat([a_reg, a_sp], dim=1)
        else:
            bsz = a.shape[0]
            sp_2d = a.transpose(1, 2).reshape(bsz, self.hidden, gh, gw)
            a = self.dwconv(sp_2d).flatten(2).transpose(1, 2)
        return self.w3(a * F.silu(b))


class ReLULinearAttention(nn.Module):
    """O(N) kernelized ReLU Linear Attention with FP32 accumulation (Turing FP16 safe)."""

    def __init__(self, width: int, heads: int, *, qk_pre_norm: bool = True):
        super().__init__()
        self.heads = heads
        self.head_dim = width // heads
        self.qkv = nn.Linear(width, 3 * width, bias=False)
        self.q_norm = RMSNorm(self.head_dim, elementwise_affine=True) if qk_pre_norm else None
        self.k_norm = RMSNorm(self.head_dim, elementwise_affine=True) if qk_pre_norm else None
        self.out = nn.Linear(width, width)

    def _split(self, z: Tensor) -> Tensor:
        return z.reshape(z.shape[0], z.shape[1], self.heads, self.head_dim).transpose(1, 2)

    def forward(self, x: Tensor) -> Tensor:
        q, k, v = self.qkv(x).chunk(3, dim=-1)
        q, k, v = self._split(q), self._split(k), self._split(v)
        if self.q_norm is not None:
            q = self.q_norm(q)
            k = self.k_norm(k)
        # Keep non-negative kernel contraction & denominator strictly in FP32 to avoid FP16 Inf/NaN.
        with torch.autocast(device_type=x.device.type, enabled=False):
            qf = F.relu(q.float())
            kf = F.relu(k.float())
            vf = v.float()
            # (B, H, D, N) @ (B, H, N, D) -> (B, H, D, D); normalize by N and add smooth eps in FP32
            # so small queries never hit a clamp_min cliff or FP16 backward gradient spike.
            n_scale = 1.0 / max(1.0, float(kf.shape[2]))
            kf_s = kf * n_scale
            kv = torch.matmul(kf_s.transpose(-1, -2), vf)
            k_sum = kf_s.sum(dim=-2, keepdim=True).transpose(-1, -2)
            num = torch.matmul(qf, kv)
            den = torch.matmul(qf, k_sum) + 1e-2
            out = (num / den).to(x.dtype)
        return self.out(out.transpose(1, 2).reshape_as(x))


# ---------------------------------------------------------------------------
# NN2: Decoupled Diffusion Transformer (DDT-Asym, Wang et al., arXiv 2025)
# ---------------------------------------------------------------------------

class DDTModel(nn.Module):
    """Encoder-heavy semantic condition extractor + compact fresh-latent velocity decoder."""

    def __init__(
        self,
        width: int = 384,
        enc_depth: int = 10,
        dec_depth: int = 4,
        heads: int = 6,
        patch: int = 2,
        text_dim: int = 512,
        latent: int = 32,
        *,
        registers: int = 4,
        pad_text_mult: int = 8,
    ):
        super().__init__()
        self.width = width
        self.enc_depth = enc_depth
        self.dec_depth = dec_depth
        self.depth = enc_depth + dec_depth
        self.heads = heads
        self.patch = patch
        self.latent = latent
        self.registers = max(0, int(registers))
        self.pad_text_mult = max(0, int(pad_text_mult))
        self.grad_checkpointing = False
        self._rope_cache: dict = {}

        self.enc_patches = nn.Conv2d(4, width, kernel_size=patch, stride=patch)
        self.dec_patches = nn.Conv2d(4, width, kernel_size=patch, stride=patch)
        self.reg_tokens = nn.Parameter(torch.randn(1, self.registers, width) * 0.02) if self.registers > 0 else None

        inv_freq = torch.arange(width // 2, dtype=torch.float32) * (-math.log(10000.0) * 2.0 / width)
        self.register_buffer("time_inv_freq", torch.exp(inv_freq), persistent=False)
        self.time_enc = nn.Sequential(nn.Linear(width, width), nn.SiLU(), nn.Linear(width, width))
        self.time_dec = nn.Sequential(nn.Linear(width, width), nn.SiLU(), nn.Linear(width, width))
        self.text = nn.Sequential(nn.LayerNorm(text_dim), nn.Linear(text_dim, width))

        self.adaln_enc = nn.Sequential(nn.SiLU(), zero_init(nn.Linear(width, 6 * width)))
        self.adaln_dec = nn.Sequential(nn.SiLU(), zero_init(nn.Linear(width, 6 * width)))

        self.encoder = nn.ModuleList(
            DiTBlock(width, heads, swiglu=True, rmsnorm=True, qk_norm=True, adaln_single=True, fused_qkv=True)
            for _ in range(enc_depth)
        )
        # Semantic condition fusion into freshly patchified noisy latents (preserves high-freq edges!).
        self.cond_norm = RMSNorm(width, elementwise_affine=True)
        self.cond_proj = nn.Linear(width, width)
        # Initialize gate at 1.0 (not 0.25) so the deep encoder receives full gradient flow from step 0.
        self.cond_gate = nn.Parameter(torch.full((1, 1, width), 1.0))
        self.dec_time_gate = nn.Sequential(nn.SiLU(), zero_init(nn.Linear(width, width)))

        self.decoder = nn.ModuleList(
            DiTBlock(width, heads, swiglu=True, rmsnorm=True, qk_norm=True, adaln_single=True, fused_qkv=True)
            for _ in range(dec_depth)
        )
        self.norm = RMSNorm(width, elementwise_affine=False)
        self.final_table = nn.Parameter(torch.zeros(2, width))
        self.out = zero_init(nn.Linear(width, 4 * patch * patch))

    def encode_condition(
        self,
        z_pad: Tensor,
        t: Tensor,
        ctx: Tensor,
        attn_mask: Tensor,
        rope: tuple[Tensor, Tensor],
    ) -> Tensor:
        b = z_pad.shape[0]
        x = self.enc_patches(z_pad).flatten(2).transpose(1, 2)
        act_dtype = x.dtype
        if self.reg_tokens is not None:
            x = torch.cat([self.reg_tokens.to(act_dtype).expand(b, -1, -1), x], dim=1)
        t_emb = _time_embed(t, self.time_inv_freq, self.time_enc, act_dtype)
        mod_in = self.adaln_enc(t_emb).reshape(b, 6, self.width)
        n_reg = self.registers
        for blk in self.encoder:
            if self.training and self.grad_checkpointing:
                x = checkpoint(blk, x, mod_in, ctx, attn_mask, rope, n_reg, use_reentrant=False)
            else:
                x = blk(x, mod_in, ctx, attn_mask, rope=rope, n_registers=n_reg)
        return x

    def forward(
        self,
        z: Tensor,
        t: Tensor,
        hidden: Tensor,
        mask: Tensor,
        *,
        cached_cond: Tensor | None = None,
        return_cond: bool = False,
        return_proj: bool = False,
    ) -> Tensor | tuple[Tensor, Tensor | None]:
        b, _, h, w = z.shape
        p = self.patch
        pad_h, pad_w = (-h) % p, (-w) % p
        z_pad = F.pad(z, (0, pad_w, 0, pad_h), mode="replicate") if (pad_h or pad_w) else z
        ph, pw = z_pad.shape[-2:]
        gh, gw = ph // p, pw // p

        x_dec = self.dec_patches(z_pad).flatten(2).transpose(1, 2)
        act_dtype = x_dec.dtype
        rc, rs = _make_2d_rope(gh, gw, self.width // self.heads, z.device, self._rope_cache)
        rope = (rc[None, None].to(act_dtype), rs[None, None].to(act_dtype))

        h_in, m_in = _pad_text_for_turing(hidden, mask, self.pad_text_mult)
        ctx = self.text(h_in.to(act_dtype))
        attn_mask = m_in[:, None, None, :]

        if return_cond and return_proj:
            raise ValueError("return_cond and return_proj cannot both be True")
        n_reg = self.registers
        if cached_cond is None:
            cond_all = self.encode_condition(z_pad, t, ctx, attn_mask, rope)
        else:
            valid_lens = (x_dec.shape[1], x_dec.shape[1] + n_reg) if n_reg > 0 else (x_dec.shape[1],)
            if (
                cached_cond.ndim != 3
                or cached_cond.shape[0] != b
                or cached_cond.shape[1] not in valid_lens
                or cached_cond.shape[2] != self.width
            ):
                raise ValueError(
                    f"cached_cond shape {tuple(cached_cond.shape)} does not match expected "
                    f"({b}, {valid_lens}, {self.width})"
                )
            cond_all = cached_cond.to(act_dtype)
        if n_reg > 0 and cond_all.shape[1] == x_dec.shape[1] + n_reg:
            enc_reg, cond = cond_all[:, :n_reg], cond_all[:, n_reg:]
        else:
            enc_reg, cond = None, cond_all

        t_dec = _time_embed(t, self.time_inv_freq, self.time_dec, act_dtype)
        mod_dec = self.adaln_dec(t_dec).reshape(b, 6, self.width)
        # Fuse deep semantic condition into freshly projected noisy latent tokens & preserve global registers.
        s_proj = self.cond_proj(self.cond_norm(cond))
        time_scale = 1.0 + 0.25 * torch.tanh(self.dec_time_gate(t_dec)).unsqueeze(1)
        x = x_dec + (self.cond_gate.to(act_dtype) * time_scale) * s_proj
        dec_reg = n_reg if enc_reg is not None else 0
        if enc_reg is not None:
            x = torch.cat([enc_reg, x], dim=1)

        for blk in self.decoder:
            if self.training and self.grad_checkpointing:
                x = checkpoint(blk, x, mod_dec, ctx, attn_mask, rope, dec_reg, use_reentrant=False)
            else:
                x = blk(x, mod_dec, ctx, attn_mask, rope=rope, n_registers=dec_reg)

        if dec_reg > 0:
            x = x[:, dec_reg:]
        fm = mod_dec[:, :2] + self.final_table.to(mod_dec.dtype).unsqueeze(0)
        scale, shift = fm[:, 0:1], fm[:, 1:2]
        y = self.out(self.norm(x) * (1.0 + scale) + shift)
        vel = y.reshape(b, gh, gw, 4, p, p).permute(0, 3, 1, 4, 2, 5).reshape(b, 4, ph, pw)
        if pad_h or pad_w:
            vel = vel[:, :, :h, :w]
        if return_cond:
            return vel, cond_all
        if return_proj:
            return vel, None
        return vel


# ---------------------------------------------------------------------------
# NN3: Sana-LinearConv (ReLU Linear Attention + 3x3 DWConv Mix-FFN, NoPE)
# ---------------------------------------------------------------------------

class SanaBlock(nn.Module):
    def __init__(self, width: int, heads: int, *, mlp_ratio: float = 2.5):
        super().__init__()
        self.norm = RMSNorm(width, elementwise_affine=False)
        self.self_attn = ReLULinearAttention(width, heads, qk_pre_norm=True)
        self.cross = Attention(width, heads, cross=True, qk_norm=True)
        self.ffn = MixFFN(width, mlp_ratio=mlp_ratio)
        self.adaln_table = nn.Parameter(torch.zeros(6, width))

    def forward(self, x: Tensor, mod_in: Tensor, ctx: Tensor, mask: Tensor, gh: int, gw: int, n_reg: int) -> Tensor:
        mods = mod_in + self.adaln_table.to(mod_in.dtype).unsqueeze(0)
        a, b, gate, c, d, gain = mods.unsqueeze(2).unbind(dim=1)
        y = self.norm(x) * (1.0 + a) + b
        x = x + gate * self.self_attn(y)
        x = x + self.cross(self.norm(x), ctx, mask)
        return x + gain * self.ffn(self.norm(x) * (1.0 + c) + d, gh, gw, n_registers=n_reg)


class SanaLinearDiT(nn.Module):
    """O(N) Linear Diffusion Transformer with Mix-FFN (NoPE — local context via 3x3 DWConv)."""

    def __init__(
        self,
        width: int = 384,
        depth: int = 12,
        heads: int = 6,
        patch: int = 2,
        text_dim: int = 512,
        latent: int = 32,
        *,
        registers: int = 4,
        mlp_ratio: float = 2.5,
        pad_text_mult: int = 8,
    ):
        super().__init__()
        self.width = width
        self.depth = depth
        self.heads = heads
        self.patch = patch
        self.latent = latent
        self.registers = max(0, int(registers))
        self.pad_text_mult = max(0, int(pad_text_mult))
        self.grad_checkpointing = False

        self.patches = nn.Conv2d(4, width, kernel_size=patch, stride=patch)
        self.reg_tokens = nn.Parameter(torch.randn(1, self.registers, width) * 0.02) if self.registers > 0 else None
        inv_freq = torch.arange(width // 2, dtype=torch.float32) * (-math.log(10000.0) * 2.0 / width)
        self.register_buffer("time_inv_freq", torch.exp(inv_freq), persistent=False)
        self.time = nn.Sequential(nn.Linear(width, width), nn.SiLU(), nn.Linear(width, width))
        self.adaln_shared = nn.Sequential(nn.SiLU(), zero_init(nn.Linear(width, 6 * width)))
        self.text = nn.Sequential(nn.LayerNorm(text_dim), nn.Linear(text_dim, width))

        self.blocks = nn.ModuleList(SanaBlock(width, heads, mlp_ratio=mlp_ratio) for _ in range(depth))
        self.norm = RMSNorm(width, elementwise_affine=False)
        self.final_table = nn.Parameter(torch.zeros(2, width))
        self.out = zero_init(nn.Linear(width, 4 * patch * patch))

    def forward(
        self,
        z: Tensor,
        t: Tensor,
        hidden: Tensor,
        mask: Tensor,
        *,
        return_proj: bool = False,
    ) -> Tensor | tuple[Tensor, Tensor | None]:
        b, _, h, w = z.shape
        p = self.patch
        pad_h, pad_w = (-h) % p, (-w) % p
        z_pad = F.pad(z, (0, pad_w, 0, pad_h), mode="replicate") if (pad_h or pad_w) else z
        ph, pw = z_pad.shape[-2:]
        gh, gw = ph // p, pw // p

        x = self.patches(z_pad).flatten(2).transpose(1, 2)
        act_dtype = x.dtype
        if self.reg_tokens is not None:
            x = torch.cat([self.reg_tokens.to(act_dtype).expand(b, -1, -1), x], dim=1)
        t_emb = _time_embed(t, self.time_inv_freq, self.time, act_dtype)
        mod_in = self.adaln_shared(t_emb).reshape(b, 6, self.width)
        h_in, m_in = _pad_text_for_turing(hidden, mask, self.pad_text_mult)
        ctx = self.text(h_in.to(act_dtype))
        attn_mask = m_in[:, None, None, :]
        n_reg = self.registers

        for blk in self.blocks:
            if self.training and self.grad_checkpointing:
                x = checkpoint(blk, x, mod_in, ctx, attn_mask, gh, gw, n_reg, use_reentrant=False)
            else:
                x = blk(x, mod_in, ctx, attn_mask, gh, gw, n_reg)

        if n_reg > 0:
            x = x[:, n_reg:]
        fm = mod_in[:, :2] + self.final_table.to(mod_in.dtype).unsqueeze(0)
        scale, shift = fm[:, 0:1], fm[:, 1:2]
        y = self.out(self.norm(x) * (1.0 + scale) + shift)
        vel = y.reshape(b, gh, gw, 4, p, p).permute(0, 3, 1, 4, 2, 5).reshape(b, 4, ph, pw)
        if pad_h or pad_w:
            vel = vel[:, :, :h, :w]
        return (vel, None) if return_proj else vel


# ---------------------------------------------------------------------------
# NN4: U-MemDiT (Conv-Stem/Head + Gated U-Skips + V-Res + Visual Memory + Mix-FFN)
# ---------------------------------------------------------------------------

class ValueResAttention(nn.Module):
    """Self-attention with ResFormer-style per-head Value Residual mixing with layer-0 V0."""

    def __init__(self, width: int, heads: int, *, use_v_res: bool = False):
        super().__init__()
        self.heads = heads
        self.head_dim = width // heads
        self.qkv = nn.Linear(width, 3 * width, bias=False)
        self.q_norm = RMSNorm(self.head_dim, elementwise_affine=True)
        self.k_norm = RMSNorm(self.head_dim, elementwise_affine=True)
        self.out = nn.Linear(width, width)
        self.v_res_logit = nn.Parameter(torch.full((1, heads, 1, 1), -1.5)) if use_v_res else None

    def _split(self, z: Tensor) -> Tensor:
        return z.reshape(z.shape[0], z.shape[1], self.heads, self.head_dim).transpose(1, 2)

    def forward(
        self,
        x: Tensor,
        rope: tuple[Tensor, Tensor],
        n_reg: int,
        v0: Tensor | None,
    ) -> tuple[Tensor, Tensor]:
        q, k, v = self.qkv(x).chunk(3, dim=-1)
        q, k, v = self._split(q), self._split(k), self._split(v)
        q = self.q_norm(q)
        k = self.k_norm(k)
        v_raw = v
        if self.v_res_logit is not None and v0 is not None:
            lam = torch.sigmoid(self.v_res_logit.to(v.dtype))
            v = (1.0 - lam) * v + lam * v0.to(v.dtype)
        if n_reg > 0:
            q = torch.cat([q[:, :, :n_reg], _apply_rope(q[:, :, n_reg:], rope[0], rope[1])], dim=2)
            k = torch.cat([k[:, :, :n_reg], _apply_rope(k[:, :, n_reg:], rope[0], rope[1])], dim=2)
        else:
            q = _apply_rope(q, rope[0], rope[1])
            k = _apply_rope(k, rope[0], rope[1])
        out = F.scaled_dot_product_attention(q, k, v)
        return self.out(out.transpose(1, 2).reshape_as(x)), v_raw


class UMemBlock(nn.Module):
    def __init__(self, width: int, heads: int, *, use_v_res: bool, mlp_ratio: float = 2.5):
        super().__init__()
        self.norm = RMSNorm(width, elementwise_affine=False)
        self.self_attn = ValueResAttention(width, heads, use_v_res=use_v_res)
        self.cross = Attention(width, heads, cross=True, qk_norm=True)
        self.ffn = MixFFN(width, mlp_ratio=mlp_ratio)
        self.adaln_table = nn.Parameter(torch.zeros(6, width))

    def forward(
        self,
        x: Tensor,
        mod_in: Tensor,
        ctx_mem: Tensor,
        mask_mem: Tensor,
        rope: tuple[Tensor, Tensor],
        gh: int,
        gw: int,
        n_reg: int,
        v0: Tensor | None,
    ) -> tuple[Tensor, Tensor]:
        mods = mod_in + self.adaln_table.to(mod_in.dtype).unsqueeze(0)
        a, b, gate, c, d, gain = mods.unsqueeze(2).unbind(dim=1)
        y = self.norm(x) * (1.0 + a) + b
        attn_out, v_raw = self.self_attn(y, rope, n_reg, v0)
        x = x + gate * attn_out
        x = x + self.cross(self.norm(x), ctx_mem, mask_mem)
        x = x + gain * self.ffn(self.norm(x) * (1.0 + c) + d, gh, gw, n_registers=n_reg)
        return x, v_raw


class UMemDiT(nn.Module):
    """Hybrid 360p architecture: Conv-Stem/Head + Gated U-Skips + V-Res + Visual Memory Slots + Mix-FFN."""

    def __init__(
        self,
        width: int = 384,
        depth: int = 10,
        heads: int = 6,
        patch: int = 2,
        text_dim: int = 512,
        latent: int = 32,
        *,
        registers: int = 4,
        mem_slots: int = 16,
        conv_ch: int = 64,
        mlp_ratio: float = 2.5,
        pad_text_mult: int = 8,
    ):
        super().__init__()
        self.width = width
        self.depth = depth
        self.heads = heads
        self.patch = patch
        self.latent = latent
        self.registers = max(0, int(registers))
        self.mem_slots = max(0, int(mem_slots))
        self.pad_text_mult = max(0, int(pad_text_mult))
        self.grad_checkpointing = False
        self._rope_cache: dict = {}

        # Residual 2-stage latent Conv-Stem removes 2x2 patchify seam artifacts.
        gn_groups = next((g for g in (8, 4, 2, 1) if conv_ch % g == 0 and g <= max(1, conv_ch // 4)), 1)
        self.conv_stem = nn.Sequential(
            nn.Conv2d(4, conv_ch, kernel_size=3, padding=1, padding_mode="replicate"),
            nn.GroupNorm(gn_groups, conv_ch),
            nn.SiLU(),
            nn.Conv2d(conv_ch, 4, kernel_size=3, padding=1, padding_mode="replicate"),
        )
        nn.init.zeros_(self.conv_stem[-1].weight)
        nn.init.zeros_(self.conv_stem[-1].bias)

        self.patches = nn.Conv2d(4, width, kernel_size=patch, stride=patch)
        self.reg_tokens = nn.Parameter(torch.randn(1, self.registers, width) * 0.02) if self.registers > 0 else None
        # Learnable visual memory bank concatenated to cross-attention KV (reusable structural prototypes).
        self.memory_bank = nn.Parameter(torch.randn(1, self.mem_slots, width) * 0.02) if self.mem_slots > 0 else None

        inv_freq = torch.arange(width // 2, dtype=torch.float32) * (-math.log(10000.0) * 2.0 / width)
        self.register_buffer("time_inv_freq", torch.exp(inv_freq), persistent=False)
        self.time = nn.Sequential(nn.Linear(width, width), nn.SiLU(), nn.Linear(width, width))
        self.adaln_shared = nn.Sequential(nn.SiLU(), zero_init(nn.Linear(width, 6 * width)))
        self.text = nn.Sequential(nn.LayerNorm(text_dim), nn.Linear(text_dim, width))

        half = depth // 2
        self.blocks = nn.ModuleList(
            UMemBlock(width, heads, use_v_res=(i > 0), mlp_ratio=mlp_ratio)
            for i in range(depth)
        )
        self.skip_projs = nn.ModuleList(nn.Linear(2 * width, width) for _ in range(half))
        self.skip_gates = nn.ParameterList(nn.Parameter(torch.full((1,), 0.15)) for _ in range(half))

        self.norm = RMSNorm(width, elementwise_affine=False)
        self.final_table = nn.Parameter(torch.zeros(2, width))
        self.out = zero_init(nn.Linear(width, 4 * patch * patch))

        # Residual latent refinement head smooths patch boundaries before velocity prediction exits.
        self.conv_head = nn.Sequential(
            nn.Conv2d(4, conv_ch, kernel_size=3, padding=1, padding_mode="replicate"),
            nn.GroupNorm(gn_groups, conv_ch),
            nn.SiLU(),
            nn.Conv2d(conv_ch, 4, kernel_size=3, padding=1, padding_mode="replicate"),
        )
        nn.init.zeros_(self.conv_head[-1].weight)
        nn.init.zeros_(self.conv_head[-1].bias)

    def forward(
        self,
        z: Tensor,
        t: Tensor,
        hidden: Tensor,
        mask: Tensor,
        *,
        return_proj: bool = False,
    ) -> Tensor | tuple[Tensor, Tensor | None]:
        b, _, h, w = z.shape
        p = self.patch
        pad_h, pad_w = (-h) % p, (-w) % p
        z_pad = F.pad(z, (0, pad_w, 0, pad_h), mode="replicate") if (pad_h or pad_w) else z
        ph, pw = z_pad.shape[-2:]
        gh, gw = ph // p, pw // p

        z_stem = z_pad + self.conv_stem(z_pad).to(z_pad.dtype)
        x = self.patches(z_stem).flatten(2).transpose(1, 2)
        act_dtype = x.dtype
        rc, rs = _make_2d_rope(gh, gw, self.width // self.heads, z.device, self._rope_cache)
        rope = (rc[None, None].to(act_dtype), rs[None, None].to(act_dtype))

        if self.reg_tokens is not None:
            x = torch.cat([self.reg_tokens.to(act_dtype).expand(b, -1, -1), x], dim=1)
        t_emb = _time_embed(t, self.time_inv_freq, self.time, act_dtype)
        mod_in = self.adaln_shared(t_emb).reshape(b, 6, self.width)

        ctx = self.text(hidden.to(act_dtype))
        m_in = mask.bool()
        if self.memory_bank is not None:
            mem = self.memory_bank.to(act_dtype).expand(b, -1, -1)
            ctx_mem = torch.cat([mem, ctx], dim=1)
            mem_mask = torch.ones((b, self.mem_slots), device=z.device, dtype=torch.bool)
            m_mem = torch.cat([mem_mask, m_in], dim=1)
        else:
            ctx_mem, m_mem = ctx, m_in
        ctx_mem, m_mem = _pad_text_for_turing(ctx_mem, m_mem, self.pad_text_mult)
        attn_mask = m_mem[:, None, None, :]

        half = self.depth // 2
        skips: list[Tensor] = []
        v0: Tensor | None = None
        n_reg = self.registers

        for idx, blk in enumerate(self.blocks):
            if idx >= self.depth - half and skips:
                s_idx = idx - (self.depth - half)
                skip = skips.pop()
                g = torch.tanh(self.skip_gates[s_idx]).to(x.dtype)
                x = x + g * (self.skip_projs[s_idx](torch.cat([x, skip], dim=-1)) - x)
            if self.training and self.grad_checkpointing and idx > 0 and v0 is not None:
                x, _v_cur = checkpoint(blk, x, mod_in, ctx_mem, attn_mask, rope, gh, gw, n_reg, v0, use_reentrant=False)
            else:
                x, v_cur = blk(x, mod_in, ctx_mem, attn_mask, rope, gh, gw, n_reg, v0)
                if idx == 0:
                    v0 = v_cur
            if idx < half:
                skips.append(x)

        if n_reg > 0:
            x = x[:, n_reg:]
        fm = mod_in[:, :2] + self.final_table.to(mod_in.dtype).unsqueeze(0)
        scale, shift = fm[:, 0:1], fm[:, 1:2]
        y = self.out(self.norm(x) * (1.0 + scale) + shift)
        vel = y.reshape(b, gh, gw, 4, p, p).permute(0, 3, 1, 4, 2, 5).reshape(b, 4, ph, pw)
        vel = vel + self.conv_head(vel).to(vel.dtype)
        if pad_h or pad_w:
            vel = vel[:, :, :h, :w]
        return (vel, None) if return_proj else vel


# ---------------------------------------------------------------------------
# Builder & parameter / size helpers
# ---------------------------------------------------------------------------

def arch_spec(arch_id: str, scale: str = "screen", *, text_dim: int = 512, latent: int = 45) -> dict[str, Any]:
    if arch_id not in ARCH_META:
        raise ValueError(f"Unknown architecture '{arch_id}'. Choose from {ARCH_ORDER}.")
    if scale not in SCALE_SPECS:
        raise ValueError(f"Unknown scale '{scale}'. Choose from {SCALE_ORDER}.")
    return {**SCALE_SPECS[scale][arch_id], "text_dim": int(text_dim), "latent": int(latent)}


def build_architecture(
    arch_id: str,
    scale: str = "screen",
    *,
    text_dim: int = 512,
    latent: int = 45,
    overrides: dict[str, Any] | None = None,
) -> nn.Module:
    """Instantiate any NN1-NN4 architecture from scratch."""
    sp = arch_spec(arch_id, scale, text_dim=text_dim, latent=latent)
    if overrides:
        sp.update(overrides)
    if arch_id == "nn1_dit":
        dit_cfg = {
            **sp,
            "swiglu": True,
            "rmsnorm": True,
            "rope_2d": True,
            "qk_norm": True,
            "adaln_single": True,
            "fused_qkv": True,
            "pad_text_mult": 8,
            "repa": False,
        }
        return build_dit(dit_cfg, repa=False)
    if arch_id == "nn2_ddt":
        return DDTModel(**sp)
    if arch_id == "nn3_sana":
        return SanaLinearDiT(**sp)
    if arch_id == "nn4_umem":
        return UMemDiT(**sp)
    raise ValueError(f"Unhandled arch_id: {arch_id}")


def model_size_report(model: nn.Module) -> dict[str, Any]:
    n_params = count_parameters(model)
    fp16_bytes = n_params * 2
    fp32_bytes = n_params * 4
    return {
        "params": n_params,
        "params_m": round(n_params / 1e6, 2),
        "fp16_gb": round(fp16_bytes / 1e9, 4),
        "fp32_gb": round(fp32_bytes / 1e9, 4),
        "fp16_mb": round(fp16_bytes / 1e6, 1),
        "fp32_mb": round(fp32_bytes / 1e6, 1),
        "passes_5gb_fp32": fp32_bytes <= FIVE_GB_BYTES,
        "passes_5gb_fp16": fp16_bytes <= FIVE_GB_BYTES,
        "allreduce_mb_2gpu": round((fp32_bytes * 1.0) / (1024 * 1024), 2),
    }


__all__ = [
    "ARCH_META",
    "ARCH_ORDER",
    "DDTModel",
    "FIVE_GB_BYTES",
    "SCALE_ORDER",
    "SCALE_SPECS",
    "SanaLinearDiT",
    "TARGET_360P_LATENT",
    "TARGET_360P_SIZE",
    "TARGET_480P_LATENT",
    "TARGET_720P_LATENT",
    "UMemDiT",
    "arch_spec",
    "build_architecture",
    "model_size_report",
]
