"""Cross-attention / dual-stream DiT with adaLN-Zero and optional SwiGLU, RMSNorm, 2D RoPE, QK-Norm,
text adapter, long skip connections, and REPA block-4 projector."""
import math

import torch
from torch import Tensor, nn
from torch.nn import functional as F
from torch.utils.checkpoint import checkpoint
from src.config import patch_grid


def sinusoid(x: Tensor, dim: int) -> Tensor:
    freq = torch.arange(dim // 2, device=x.device, dtype=torch.float32) * (-math.log(10000.0) * 2.0 / dim)
    angles = x.float().unsqueeze(-1) * torch.exp(freq)
    return torch.cat([angles.cos(), angles.sin()], dim=-1)


def zero_init(layer: nn.Linear) -> nn.Linear:
    nn.init.zeros_(layer.weight)
    nn.init.zeros_(layer.bias)
    return layer


class RMSNorm(nn.Module):
    def __init__(self, dim: int, *, elementwise_affine: bool = True, eps: float = 1e-6):
        super().__init__()
        self.eps = eps
        self.weight = nn.Parameter(torch.ones(dim)) if elementwise_affine else None

    def forward(self, x: Tensor) -> Tensor:
        normed = x.float() * torch.rsqrt(x.float().pow(2).mean(dim=-1, keepdim=True) + self.eps)
        out = normed.to(x.dtype)
        return out * self.weight if self.weight is not None else out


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
    # x: [B, H, N, D]
    half = x.shape[-1] // 2
    x1, x2 = x[..., :half], x[..., half:]
    rot = torch.cat([-x2, x1], dim=-1)
    c = cos[None, None, : x.shape[2], :].to(x.dtype)
    s = sin[None, None, : x.shape[2], :].to(x.dtype)
    return x * c + rot * s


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
    def __init__(self, width: int, heads: int, *, cross: bool = False, qk_norm: bool = False):
        super().__init__()
        self.heads = heads
        self.head_dim = width // heads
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
    ) -> Tensor:
        q = self._split(self.q(x))
        k, v = self.kv(context).chunk(2, dim=-1)
        k = self._split(k)
        v = self._split(v)
        if self.q_norm is not None:
            q = self.q_norm(q)
            k = self.k_norm(k)
        if rope is not None:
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
    ):
        super().__init__()
        self.dual_stream = dual_stream
        self.update_text = bool(update_text)
        self.norm = _make_norm(width, rmsnorm=rmsnorm, elementwise_affine=False)
        self.self_attn = Attention(width, heads, cross=False, qk_norm=qk_norm)
        self.cross = None if dual_stream else Attention(width, heads, cross=True, qk_norm=qk_norm)
        self.mlp = SwiGLU(width) if swiglu else nn.Sequential(
            nn.Linear(width, 4 * width),
            nn.GELU(approximate="tanh"),
            nn.Linear(4 * width, width),
        )
        self.modulate = nn.Sequential(nn.SiLU(), zero_init(nn.Linear(width, 6 * width)))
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
    ) -> Tensor | tuple[Tensor, Tensor]:
        a, b, gate, c, d, gain = self.modulate(t_emb).unsqueeze(1).chunk(6, dim=-1)
        y = self.norm(x) * (1.0 + a) + b
        if not self.dual_stream:
            x = x + gate * self.self_attn(y, y, rope=rope)
            x = x + self.cross(self.norm(x), text, mask)
            return x + gain * self.mlp(self.norm(x) * (1.0 + c) + d)
        if self.update_text and self.txt_modulate is not None and self.txt_mlp is not None:
            ta, tb, tgate, tc, td, tgain = self.txt_modulate(t_emb).unsqueeze(1).chunk(6, dim=-1)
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
            q_img = _apply_rope(q_img, rope[0], rope[1])
            k_img = _apply_rope(k_img, rope[0], rope[1])
        q = torch.cat([q_img, q_txt], dim=2) if q_txt is not None else q_img
        k = torch.cat([k_img, k_txt], dim=2)
        v = torch.cat([v_img, v_txt], dim=2)
        img_mask = torch.ones((y.shape[0], 1, 1, n_img), device=y.device, dtype=torch.bool)
        joint_mask = torch.cat([img_mask, mask], dim=-1)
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
    ):
        super().__init__()
        self.patch = patch
        self.width = width
        self.latent = latent
        self.depth = depth
        self.rope_2d = bool(rope_2d)
        self.long_skip = bool(long_skip)
        self.dual_stream = bool(dual_stream)
        self.repa_enabled = bool(repa)
        self.repa_block = max(1, min(int(repa_block), depth))
        self.grad_checkpointing = False

        grid_size = patch_grid(latent, patch)
        self.edge_pad = grid_size * patch - latent
        self.patches = nn.Conv2d(4, width, kernel_size=patch, stride=patch)
        grid = torch.arange(grid_size)
        pos = torch.cat(
            [sinusoid(axis.flatten(), width // 2) for axis in torch.meshgrid(grid, grid, indexing="ij")],
            dim=-1,
        )
        self.register_buffer("position", pos, persistent=False)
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
        self.final_mod = nn.Sequential(nn.SiLU(), zero_init(nn.Linear(width, 2 * width)))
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
        if self.edge_pad:
            z = F.pad(z, (0, self.edge_pad, 0, self.edge_pad))
        x = self.patches(z).flatten(2).transpose(1, 2)
        if not self.rope_2d:
            x = x + self.position.to(z.dtype)
        rope = (self.rope_cos, self.rope_sin) if self.rope_2d else None
        t_emb = self.time(sinusoid(t * 1000.0, self.width).to(z.dtype))
        ctx = self.text(hidden.to(z.dtype))
        attn_mask = mask[:, None, None, :].bool()
        if self.text_adapter is not None:
            for ablk in self.text_adapter:
                ctx = ablk(ctx, attn_mask)

        skips: list[Tensor] = []
        proj: Tensor | None = None
        half = self.depth // 2
        for idx, blk in enumerate(self.blocks):
            if self.long_skip and idx >= self.depth - half and skips:
                skip = skips.pop()
                x = self.skip_projs[idx - (self.depth - half)](torch.cat([x, skip], dim=-1))
            if self.dual_stream:
                if self.training and self.grad_checkpointing:
                    x, ctx = checkpoint(blk, x, t_emb, ctx, attn_mask, rope, use_reentrant=False)
                else:
                    x, ctx = blk(x, t_emb, ctx, attn_mask, rope=rope)
            else:
                if self.training and self.grad_checkpointing:
                    x = checkpoint(blk, x, t_emb, ctx, attn_mask, rope, use_reentrant=False)
                else:
                    x = blk(x, t_emb, ctx, attn_mask, rope=rope)
            if self.long_skip and idx < half:
                skips.append(x)
            if (idx + 1) == self.repa_block and self.repa_proj is not None and return_proj:
                proj = self.repa_proj(x)

        scale, shift = self.final_mod(t_emb).unsqueeze(1).chunk(2, dim=-1)
        y = self.out(self.norm(x) * (1.0 + scale) + shift)
        ph, pw = z.shape[-2:]
        y = y.reshape(b, ph // p, pw // p, 4, p, p)
        vel = y.permute(0, 3, 1, 4, 2, 5).reshape(b, 4, ph, pw)
        if self.edge_pad:
            vel = vel[:, :, :h, :w]
        if return_proj:
            return vel, proj
        return vel


def build_dit(m: dict, *, repa: bool = False) -> DiT:
    """Instantiate DiT from config['model'] preserving backward compatibility with legacy configs."""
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
    )


def count_parameters(model: nn.Module) -> int:
    return sum(p.numel() for p in model.parameters())
