"""Cross-attention / dual-stream DiT with adaLN-Zero and optional SwiGLU, RMSNorm, 2D RoPE, QK-Norm,
text adapter, long skip connections, and REPA block-4 projector."""
import math

import torch
from torch import Tensor, nn
from torch.nn import functional as F
from torch.utils.checkpoint import checkpoint
from src.config import patch_grid


def sinusoid(x: Tensor, dim: int) -> Tensor:
    if dim % 2 != 0:
        raise ValueError(f"sinusoid dim must be even, got {dim}")
    freq = torch.arange(dim // 2, device=x.device, dtype=torch.float32) * (-math.log(10000.0) * 2.0 / dim)
    angles = x.float().unsqueeze(-1) * torch.exp(freq)
    return torch.cat([angles.cos(), angles.sin()], dim=-1)


def zero_init(layer: nn.Linear) -> nn.Linear:
    nn.init.zeros_(layer.weight)
    nn.init.zeros_(layer.bias)
    return layer


class RMSNorm(nn.Module):
    """FP32-accumulated RMSNorm preventing Turing FP16 overflow (u^2 > 65504 -> Inf -> 0.0)."""

    def __init__(self, dim: int, *, elementwise_affine: bool = True, eps: float = 1e-6):
        super().__init__()
        self.eps = eps
        self.weight = nn.Parameter(torch.ones(dim)) if elementwise_affine else None

    def forward(self, x: Tensor) -> Tensor:
        if hasattr(F, "rms_norm"):
            w = self.weight.to(x.dtype) if self.weight is not None else None
            return F.rms_norm(x, (x.shape[-1],), w, eps=self.eps)
        with torch.autocast(device_type=x.device.type, enabled=False):
            xf = x.float()
            normed = xf * torch.rsqrt(xf.pow(2).mean(dim=-1, keepdim=True) + self.eps)
            if self.weight is not None:
                normed = normed * self.weight.float()
        return normed.to(x.dtype)


def _make_norm(dim: int, *, rmsnorm: bool, elementwise_affine: bool = False, eps: float = 1e-6) -> nn.Module:
    if rmsnorm:
        return RMSNorm(dim, elementwise_affine=elementwise_affine, eps=eps)
    return nn.LayerNorm(dim, elementwise_affine=elementwise_affine, eps=eps)


def _rope_2d_freqs(grid_size: int, head_dim: int) -> tuple[Tensor, Tensor]:
    """Precompute 2D rotary cos/sin tables of shape [N, head_dim] where N = grid_size * grid_size."""
    half = head_dim // 2
    quarter = half // 2
    inv = 1.0 / (10000.0 ** (torch.arange(quarter, dtype=torch.float32) / max(1, quarter)))
    coords = torch.arange(grid_size, dtype=torch.float32)
    yy, xx = torch.meshgrid(coords, coords, indexing="ij")
    ang_y = yy.flatten()[:, None] * inv[None, :]
    ang_x = xx.flatten()[:, None] * inv[None, :]
    ang = torch.cat([ang_y, ang_x], dim=-1)  # [N, head_dim // 2]
    ang = torch.cat([ang, ang], dim=-1)      # [N, head_dim]
    return ang.cos(), ang.sin()


def _apply_rope(x: Tensor, cos: Tensor, sin: Tensor) -> Tensor:
    # x: [B, H, N, D]; exploit repeated half-tables from _rope_2d_freqs to avoid cat([-x2, x1]).
    half = x.shape[-1] // 2
    x1, x2 = x[..., :half], x[..., half:]
    n = x.shape[2]
    c = cos[:, :, :n, :] if cos.ndim == 4 else cos[None, None, :n, :]
    s = sin[:, :, :n, :] if sin.ndim == 4 else sin[None, None, :n, :]
    if c.dtype != x.dtype:
        c = c.to(x.dtype)
        s = s.to(x.dtype)
    c1, c2 = c[..., :half], c[..., half:]
    s1, s2 = s[..., :half], s[..., half:]
    return torch.cat((x1 * c1 - x2 * s1, x2 * c2 + x1 * s2), dim=-1)


class SwiGLU(nn.Module):
    def __init__(self, width: int):
        super().__init__()
        hidden = max(64, ((int(width * 8 / 3) + 63) // 64) * 64)
        self.w12 = nn.Linear(width, 2 * hidden)
        self.w3 = nn.Linear(hidden, width)

    def forward(self, x: Tensor) -> Tensor:
        a, b = self.w12(x).chunk(2, dim=-1)
        return self.w3(F.silu(a) * b)


class TextAdapterBlock(nn.Module):
    """Lightweight pre-norm self-attention + FFN block over projected T5 states."""

    def __init__(self, width: int, heads: int, *, rmsnorm: bool = False, swiglu: bool = False, qk_norm: bool = False):
        super().__init__()
        self.norm1 = _make_norm(width, rmsnorm=rmsnorm, elementwise_affine=True)
        self.attn = Attention(width, heads, cross=False, qk_norm=qk_norm)
        self.norm2 = _make_norm(width, rmsnorm=rmsnorm, elementwise_affine=True)
        self.mlp = SwiGLU(width) if swiglu else nn.Sequential(
            nn.Linear(width, 4 * width),
            nn.GELU(approximate="tanh"),
            nn.Linear(4 * width, width),
        )

    def forward(self, ctx: Tensor, mask: Tensor) -> Tensor:
        y = self.norm1(ctx)
        ctx = ctx + self.attn(y, y, mask=mask)
        return ctx + self.mlp(self.norm2(ctx))


class Attention(nn.Module):
    def __init__(self, width: int, heads: int, *, cross: bool = False, qk_norm: bool = False, fused_qkv: bool = False):
        super().__init__()
        self.heads = heads
        self.head_dim = width // heads
        self.fused_qkv = bool(fused_qkv and not cross)
        if self.fused_qkv:
            self.qkv = nn.Linear(width, 3 * width, bias=False)
            self.q = self.kv = None
        else:
            self.qkv = None
            self.q = nn.Linear(width, width)
            self.kv = nn.Linear(width, 2 * width)
        self.out = nn.Linear(width, width)
        self.q_norm = RMSNorm(self.head_dim, elementwise_affine=True) if qk_norm else None
        self.k_norm = RMSNorm(self.head_dim, elementwise_affine=True) if qk_norm else None
        if cross:
            zero_init(self.out)

    def _split(self, z: Tensor) -> Tensor:
        return z.reshape(z.shape[0], z.shape[1], self.heads, self.head_dim).transpose(1, 2)

    def forward(
        self,
        x: Tensor,
        context: Tensor,
        mask: Tensor | None = None,
        rope: tuple[Tensor, Tensor] | None = None,
        n_registers: int = 0,
    ) -> Tensor:
        if self.fused_qkv and self.qkv is not None:
            q, k, v = self.qkv(x).chunk(3, dim=-1)
            q, k, v = self._split(q), self._split(k), self._split(v)
        else:
            q = self._split(self.q(x))
            k, v = self.kv(context).chunk(2, dim=-1)
            k = self._split(k)
            v = self._split(v)
        if self.q_norm is not None:
            q = self.q_norm(q)
            k = self.k_norm(k)
        if rope is not None:
            if n_registers > 0:
                q = torch.cat([q[:, :, :n_registers], _apply_rope(q[:, :, n_registers:], rope[0], rope[1])], dim=2)
                k = torch.cat([k[:, :, :n_registers], _apply_rope(k[:, :, n_registers:], rope[0], rope[1])], dim=2)
            else:
                q = _apply_rope(q, rope[0], rope[1])
                k = _apply_rope(k, rope[0], rope[1])
        out = F.scaled_dot_product_attention(q, k, v, attn_mask=mask)
        return self.out(out.transpose(1, 2).reshape_as(x))


class DiTBlock(nn.Module):
    def __init__(
        self,
        width: int,
        heads: int,
        *,
        swiglu: bool = False,
        rmsnorm: bool = False,
        qk_norm: bool = False,
        dual_stream: bool = False,
        update_text: bool = True,
        adaln_single: bool = False,
        fused_qkv: bool = False,
    ):
        super().__init__()
        self.dual_stream = dual_stream
        self.update_text = bool(update_text)
        self.adaln_single = bool(adaln_single)
        self.norm = _make_norm(width, rmsnorm=rmsnorm, elementwise_affine=False)
        self.self_attn = Attention(width, heads, cross=False, qk_norm=qk_norm, fused_qkv=(fused_qkv and not dual_stream))
        self.cross = None if dual_stream else Attention(width, heads, cross=True, qk_norm=qk_norm)
        self.mlp = SwiGLU(width) if swiglu else nn.Sequential(
            nn.Linear(width, 4 * width),
            nn.GELU(approximate="tanh"),
            nn.Linear(4 * width, width),
        )
        if self.adaln_single:
            self.modulate = None
            self.adaln_table = nn.Parameter(torch.zeros(6, width))
        else:
            self.modulate = nn.Sequential(nn.SiLU(), zero_init(nn.Linear(width, 6 * width)))
            self.adaln_table = None
        if dual_stream:
            self.txt_norm = _make_norm(width, rmsnorm=rmsnorm, elementwise_affine=False)
            if self.update_text:
                self.txt_mlp = SwiGLU(width) if swiglu else nn.Sequential(
                    nn.Linear(width, 4 * width),
                    nn.GELU(approximate="tanh"),
                    nn.Linear(4 * width, width),
                )
                self.txt_modulate = nn.Sequential(nn.SiLU(), zero_init(nn.Linear(width, 6 * width)))
            else:
                self.txt_mlp = None
                self.txt_modulate = None

    def forward(
        self,
        x: Tensor,
        t_emb: Tensor,
        text: Tensor,
        mask: Tensor,
        rope: tuple[Tensor, Tensor] | None = None,
        n_registers: int = 0,
        img_mask: Tensor | None = None,
        t_vec: Tensor | None = None,
    ) -> Tensor | tuple[Tensor, Tensor]:
        if self.adaln_single and self.adaln_table is not None:
            mods = t_emb + self.adaln_table.to(t_emb.dtype).unsqueeze(0)
            a, b, gate, c, d, gain = mods.unsqueeze(2).unbind(dim=1)
        else:
            a, b, gate, c, d, gain = self.modulate(t_emb).unsqueeze(1).chunk(6, dim=-1)
        y = self.norm(x) * (1.0 + a) + b
        if not self.dual_stream:
            x = x + gate * self.self_attn(y, y, rope=rope, n_registers=n_registers)
            x = x + self.cross(self.norm(x), text, mask)
            return x + gain * self.mlp(self.norm(x) * (1.0 + c) + d)
        if self.update_text and self.txt_modulate is not None and self.txt_mlp is not None:
            t_in = t_vec if t_vec is not None else (t_emb.mean(dim=1) if (self.adaln_single and t_emb.ndim == 3) else t_emb)
            ta, tb, tgate, tc, td, tgain = self.txt_modulate(t_in).unsqueeze(1).chunk(6, dim=-1)
            ty = self.txt_norm(text) * (1.0 + ta) + tb
            q_txt = self.self_attn._split(self.self_attn.q(ty))
        else:
            ty = self.txt_norm(text)
            q_txt = None
        n_img = y.shape[1]
        q_img = self.self_attn._split(self.self_attn.q(y))
        k_img, v_img = self.self_attn.kv(y).chunk(2, dim=-1)
        k_txt, v_txt = self.self_attn.kv(ty).chunk(2, dim=-1)
        k_img, v_img = self.self_attn._split(k_img), self.self_attn._split(v_img)
        k_txt, v_txt = self.self_attn._split(k_txt), self.self_attn._split(v_txt)
        if self.self_attn.q_norm is not None:
            q_img = self.self_attn.q_norm(q_img)
            if q_txt is not None:
                q_txt = self.self_attn.q_norm(q_txt)
            k_img = self.self_attn.k_norm(k_img)
            k_txt = self.self_attn.k_norm(k_txt)
        if rope is not None:
            if n_registers > 0:
                q_img = torch.cat([q_img[:, :, :n_registers], _apply_rope(q_img[:, :, n_registers:], rope[0], rope[1])], dim=2)
                k_img = torch.cat([k_img[:, :, :n_registers], _apply_rope(k_img[:, :, n_registers:], rope[0], rope[1])], dim=2)
            else:
                q_img = _apply_rope(q_img, rope[0], rope[1])
                k_img = _apply_rope(k_img, rope[0], rope[1])
        q = torch.cat([q_img, q_txt], dim=2) if q_txt is not None else q_img
        k = torch.cat([k_img, k_txt], dim=2)
        v = torch.cat([v_img, v_txt], dim=2)
        joint_mask = torch.cat(
            [img_mask if img_mask is not None else torch.ones((y.shape[0], 1, 1, n_img), device=y.device, dtype=torch.bool), mask],
            dim=-1,
        )
        attn_out = F.scaled_dot_product_attention(q, k, v, attn_mask=joint_mask)
        if q_txt is not None:
            img_attn, txt_attn = attn_out[:, :, :n_img], attn_out[:, :, n_img:]
            x = x + gate * self.self_attn.out(img_attn.transpose(1, 2).reshape_as(x))
            text = text + tgate * self.self_attn.out(txt_attn.transpose(1, 2).reshape_as(text))
            text = text + tgain * self.txt_mlp(self.txt_norm(text) * (1.0 + tc) + td)
        else:
            x = x + gate * self.self_attn.out(attn_out.transpose(1, 2).reshape_as(x))
        x = x + gain * self.mlp(self.norm(x) * (1.0 + c) + d)
        return x, text


class REPAProjector(nn.Module):
    """3-layer MLP projecting DiT block-4 hidden tokens to clean DINOv2 patch dimension."""

    def __init__(self, in_dim: int, out_dim: int):
        super().__init__()
        mid = max(in_dim, out_dim)
        self.net = nn.Sequential(
            nn.Linear(in_dim, mid),
            nn.SiLU(),
            nn.Linear(mid, mid),
            nn.SiLU(),
            nn.Linear(mid, out_dim),
        )

    def forward(self, x: Tensor) -> Tensor:
        return self.net(x)


class DiT(nn.Module):
    def __init__(
        self,
        width: int = 384,
        depth: int = 12,
        heads: int = 6,
        patch: int = 2,
        text_dim: int = 512,
        latent: int = 32,
        *,
        swiglu: bool = False,
        rmsnorm: bool = False,
        rope_2d: bool = False,
        qk_norm: bool = False,
        text_adapter_layers: int = 0,
        long_skip: bool = False,
        dual_stream: bool = False,
        repa: bool = False,
        repa_block: int = 4,
        repa_dim: int = 768,
        adaln_single: bool = False,
        fused_qkv: bool = False,
        registers: int = 0,
        pad_text_mult: int = 0,
    ):
        super().__init__()
        self.patch = patch
        self.width = width
        self.heads = heads
        self.latent = latent
        self.depth = depth
        self.rope_2d = bool(rope_2d)
        if self.rope_2d and (width // heads) % 4 != 0:
            raise ValueError(f"rope_2d requires head_dim divisible by 4, got {width // heads}")
        self.long_skip = bool(long_skip)
        self.dual_stream = bool(dual_stream)
        self.adaln_single = bool(adaln_single)
        self.registers = max(0, int(registers))
        self.pad_text_mult = max(0, int(pad_text_mult))
        self.repa_enabled = bool(repa)
        self.repa_block = max(1, min(int(repa_block), depth))
        self.grad_checkpointing = False
        self._rope_cache: dict[tuple[int, int, str], tuple[Tensor, Tensor]] = {}

        grid_size = patch_grid(latent, patch)
        self.grid_size = grid_size
        self.edge_pad = grid_size * patch - latent
        self.patches = nn.Conv2d(4, width, kernel_size=patch, stride=patch)
        if self.registers > 0:
            self.reg_tokens = nn.Parameter(torch.randn(1, self.registers, width) * 0.02)
        else:
            self.reg_tokens = None
        grid = torch.arange(grid_size)
        pos = torch.cat(
            [sinusoid(axis.flatten(), width // 2) for axis in torch.meshgrid(grid, grid, indexing="ij")],
            dim=-1,
        )
        self.register_buffer("position", pos, persistent=False)
        inv_freq = torch.arange(width // 2, dtype=torch.float32) * (-math.log(10000.0) * 2.0 / width)
        self.register_buffer("time_inv_freq", torch.exp(inv_freq), persistent=False)
        if self.rope_2d:
            cos, sin = _rope_2d_freqs(grid_size, width // heads)
            self.register_buffer("rope_cos", cos, persistent=False)
            self.register_buffer("rope_sin", sin, persistent=False)
        self.time = nn.Sequential(nn.Linear(width, width), nn.SiLU(), nn.Linear(width, width))
        self.text = nn.Sequential(nn.LayerNorm(text_dim), nn.Linear(text_dim, width))
        if int(text_adapter_layers) > 0:
            self.text_adapter = nn.ModuleList(
                TextAdapterBlock(width, heads, rmsnorm=rmsnorm, swiglu=swiglu, qk_norm=qk_norm)
                for _ in range(int(text_adapter_layers))
            )
        else:
            self.text_adapter = None
        self.blocks = nn.ModuleList(
            DiTBlock(
                width, heads, swiglu=swiglu, rmsnorm=rmsnorm, qk_norm=qk_norm,
                dual_stream=dual_stream, update_text=(idx < depth - 1),
                adaln_single=self.adaln_single, fused_qkv=fused_qkv,
            )
            for idx in range(depth)
        )
        if self.long_skip:
            self.skip_projs = nn.ModuleList(
                nn.Linear(2 * width, width) for _ in range(depth // 2)
            )
        else:
            self.skip_projs = None
        self.repa_proj = REPAProjector(width, int(repa_dim)) if self.repa_enabled else None
        self.norm = _make_norm(width, rmsnorm=rmsnorm, elementwise_affine=False)
        if self.adaln_single:
            self.adaln_shared = nn.Sequential(nn.SiLU(), zero_init(nn.Linear(width, 6 * width)))
            self.final_table = nn.Parameter(torch.zeros(2, width))
            self.final_mod = None
        else:
            self.adaln_shared = None
            self.final_table = None
            self.final_mod = nn.Sequential(nn.SiLU(), zero_init(nn.Linear(width, 2 * width)))
        self.out = zero_init(nn.Linear(width, 4 * patch * patch))

    def _get_rope(self, grid_h: int, grid_w: int, device: torch.device) -> tuple[Tensor, Tensor]:
        if grid_h == grid_w == self.grid_size:
            return self.rope_cos, self.rope_sin
        key = (grid_h, grid_w, str(device))
        cached = self._rope_cache.get(key)
        if cached is not None:
            return cached
        head_dim = self.width // self.heads
        quarter = head_dim // 4
        inv = 1.0 / (10000.0 ** (torch.arange(quarter, device=device, dtype=torch.float32) / max(1, quarter)))
        yy, xx = torch.meshgrid(
            torch.arange(grid_h, device=device, dtype=torch.float32),
            torch.arange(grid_w, device=device, dtype=torch.float32),
            indexing="ij",
        )
        ang = torch.cat([yy.flatten()[:, None] * inv[None, :], xx.flatten()[:, None] * inv[None, :]], dim=-1)
        ang = torch.cat([ang, ang], dim=-1)
        pair = (ang.cos(), ang.sin())
        if len(self._rope_cache) > 16:
            self._rope_cache.clear()
        self._rope_cache[key] = pair
        return pair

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
        if pad_h or pad_w:
            z = F.pad(z, (0, pad_w, 0, pad_h), mode="replicate")
        x = self.patches(z).flatten(2).transpose(1, 2)
        act_dtype = x.dtype
        if not self.rope_2d:
            if z.shape[-2:] != (self.grid_size * p, self.grid_size * p):
                raise ValueError("Fixed positional embeddings require the configured patch grid")
            x = x + self.position.to(act_dtype)
        ph, pw = z.shape[-2:]
        if self.rope_2d:
            rc, rs = self._get_rope(ph // p, pw // p, z.device)
            rope = (rc[None, None].to(act_dtype), rs[None, None].to(act_dtype))
        else:
            rope = None
        if self.reg_tokens is not None:
            x = torch.cat([self.reg_tokens.to(act_dtype).expand(b, -1, -1), x], dim=1)
        angles = (t.float() * 1000.0).unsqueeze(-1) * self.time_inv_freq
        t_feat = torch.cat([angles.cos(), angles.sin()], dim=-1).to(act_dtype)
        t_emb = self.time(t_feat)
        mod_in = self.adaln_shared(t_emb).reshape(b, 6, self.width) if (self.adaln_single and self.adaln_shared is not None) else t_emb

        # Pad text length to a multiple of pad_text_mult (e.g. 8) for Turing Cutlass mem_efficient_sdp,
        # and also ensure concatenated (image + register + text) length is aligned when dual_stream=True.
        h_in = hidden
        m_in = mask.bool()
        if self.pad_text_mult > 1:
            mult = self.pad_text_mult
            rem_txt = h_in.shape[1] % mult
            if rem_txt != 0:
                pad_len = mult - rem_txt
                h_in = F.pad(h_in, (0, 0, 0, pad_len))
                m_in = F.pad(m_in, (0, pad_len), value=False)
        ctx = self.text(h_in.to(act_dtype))
        attn_mask = m_in[:, None, None, :]
        if self.text_adapter is not None:
            for ablk in self.text_adapter:
                ctx = ablk(ctx, attn_mask)
        if self.dual_stream and self.pad_text_mult > 1:
            mult = self.pad_text_mult
            rem_joint = (x.shape[1] + ctx.shape[1]) % mult
            if rem_joint != 0:
                pad_len = mult - rem_joint
                ctx = F.pad(ctx, (0, 0, 0, pad_len))
                m_in = F.pad(m_in, (0, pad_len), value=False)
                attn_mask = m_in[:, None, None, :]

        skips: list[Tensor] = []
        proj: Tensor | None = None
        half = self.depth // 2
        n_reg = self.registers
        img_mask = torch.ones((b, 1, 1, x.shape[1]), device=z.device, dtype=torch.bool) if self.dual_stream else None
        for idx, blk in enumerate(self.blocks):
            if self.long_skip and idx >= self.depth - half and skips:
                skip = skips.pop()
                x = self.skip_projs[idx - (self.depth - half)](torch.cat([x, skip], dim=-1))
            if self.dual_stream:
                if self.training and self.grad_checkpointing:
                    x, ctx = checkpoint(blk, x, mod_in, ctx, attn_mask, rope, n_reg, img_mask, t_emb, use_reentrant=False)
                else:
                    x, ctx = blk(x, mod_in, ctx, attn_mask, rope=rope, n_registers=n_reg, img_mask=img_mask, t_vec=t_emb)
            else:
                if self.training and self.grad_checkpointing:
                    x = checkpoint(blk, x, mod_in, ctx, attn_mask, rope, n_reg, use_reentrant=False)
                else:
                    x = blk(x, mod_in, ctx, attn_mask, rope=rope, n_registers=n_reg)
            if self.long_skip and idx < half:
                skips.append(x)
            if (idx + 1) == self.repa_block and self.repa_proj is not None and return_proj:
                x_sp = x[:, n_reg:] if n_reg > 0 else x
                proj = self.repa_proj(x_sp)

        if n_reg > 0:
            x = x[:, n_reg:]
        if self.adaln_single and self.final_table is not None:
            fm = mod_in[:, :2] + self.final_table.to(mod_in.dtype).unsqueeze(0)
            scale, shift = fm[:, 0:1], fm[:, 1:2]
        else:
            scale, shift = self.final_mod(t_emb).unsqueeze(1).chunk(2, dim=-1)
        y = self.out(self.norm(x) * (1.0 + scale) + shift)
        y = y.reshape(b, ph // p, pw // p, 4, p, p)
        vel = y.permute(0, 3, 1, 4, 2, 5).reshape(b, 4, ph, pw)
        if pad_h or pad_w:
            vel = vel[:, :, :h, :w]
        if return_proj:
            return vel, proj
        if self.training and self.repa_proj is not None and torch.is_grad_enabled():
            # Keep DDP gradient hooks active without running the unused patch projector.
            vel = vel + sum(p.reshape(-1)[0] * 0.0 for p in self.repa_proj.parameters())
        return vel


def build_dit(m: dict, *, repa: bool = False) -> nn.Module:
    """Instantiate DiT from config['model'] preserving backward compatibility with legacy configs."""
    if m.get("architecture") == "nn4_umem":
        from src.model.architectures import UMemDiT
        if repa or m.get("repa"):
            raise ValueError("NN4 does not have a REPA projection head")
        return UMemDiT(**{k: m[k] for k in (
            "width", "depth", "heads", "patch", "text_dim", "latent",
            "registers", "mem_slots", "conv_ch", "mlp_ratio", "pad_text_mult"
        ) if k in m})
    return DiT(
        m["width"],
        m["depth"],
        m["heads"],
        m["patch"],
        m["text_dim"],
        m["latent"],
        swiglu=bool(m.get("swiglu", False)),
        rmsnorm=bool(m.get("rmsnorm", False)),
        rope_2d=bool(m.get("rope_2d", False)),
        qk_norm=bool(m.get("qk_norm", False)),
        text_adapter_layers=int(m.get("text_adapter_layers", 0)),
        long_skip=bool(m.get("long_skip", False)),
        dual_stream=bool(m.get("dual_stream", False)),
        repa=bool(repa or m.get("repa", False)),
        repa_block=int(m.get("repa_block", 4)),
        repa_dim=int(m.get("repa_dim", 768)),
        adaln_single=bool(m.get("adaln_single", False)),
        fused_qkv=bool(m.get("fused_qkv", False)),
        registers=int(m.get("registers", 0)),
        pad_text_mult=int(m.get("pad_text_mult", 0)),
    )


def count_parameters(model: nn.Module) -> int:
    return sum(p.numel() for p in model.parameters())
