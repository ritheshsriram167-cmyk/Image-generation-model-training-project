import math

import torch
from torch import Tensor, nn
from torch.nn import functional as F
from torch.utils.checkpoint import checkpoint


def sinusoid(x: Tensor, dim: int) -> Tensor:
    freq = torch.arange(dim // 2, device=x.device).float() * (-math.log(10000) * 2 / dim)
    angles = x.float().unsqueeze(-1) * torch.exp(freq)
    return torch.cat([angles.cos(), angles.sin()], dim=-1)


def zero(layer: nn.Linear) -> nn.Linear:
    nn.init.zeros_(layer.weight)
    nn.init.zeros_(layer.bias)
    return layer


class Attention(nn.Module):
    def __init__(self, width: int, heads: int, cross: bool):
        super().__init__()
        self.heads = heads
        self.q = nn.Linear(width, width)
        self.kv = nn.Linear(width, 2 * width)
        self.out = nn.Linear(width, width)
        if cross:
            zero(self.out)

    def forward(self, x: Tensor, context: Tensor, mask: Tensor | None = None) -> Tensor:
        def split(z: Tensor) -> Tensor:
            return z.reshape(z.shape[0], z.shape[1], self.heads, -1).transpose(1, 2)
        q = split(self.q(x))
        k, v = self.kv(context).chunk(2, dim=-1)
        a = F.scaled_dot_product_attention(q, split(k), split(v), attn_mask=mask)
        return self.out(a.transpose(1, 2).reshape_as(x))


class Block(nn.Module):
    def __init__(self, w: int, heads: int):
        super().__init__()
        self.norm = nn.LayerNorm(w, elementwise_affine=False, eps=1e-6)
        self.self_attn = Attention(w, heads, False)
        self.cross = Attention(w, heads, True)
        self.mlp = nn.Sequential(nn.Linear(w, 4*w), nn.GELU(approximate="tanh"), nn.Linear(4*w, w))
        self.modulate = nn.Sequential(nn.SiLU(), zero(nn.Linear(w, 6*w)))

    def forward(self, x: Tensor, time: Tensor, text: Tensor, mask: Tensor) -> Tensor:
        a, b, gate, c, d, gain = self.modulate(time).unsqueeze(1).chunk(6, -1)
        y = self.norm(x) * (1 + a) + b
        x = x + gate * self.self_attn(y, y)
        x = x + self.cross(self.norm(x), text, mask)
        return x + gain * self.mlp(self.norm(x) * (1 + c) + d)


class DiT(nn.Module):
    def __init__(self, width: int, depth: int, heads: int, patch: int, text_dim: int, latent: int):
        super().__init__()
        self.patch, self.width = patch, width
        self.checkpoint_blocks = False
        self.patches = nn.Conv2d(4, width, patch, stride=patch)
        grid = torch.arange(latent // patch)
        position = torch.cat([sinusoid(axis.flatten(), width//2)
                              for axis in torch.meshgrid(grid, grid, indexing="ij")], -1)
        self.register_buffer("position", position, persistent=False)
        self.time = nn.Sequential(nn.Linear(width, width), nn.SiLU(), nn.Linear(width, width))
        self.text = nn.Sequential(nn.LayerNorm(text_dim), nn.Linear(text_dim, width))
        self.blocks = nn.ModuleList(Block(width, heads) for _ in range(depth))
        self.norm = nn.LayerNorm(width, elementwise_affine=False)
        self.final_mod = nn.Sequential(nn.SiLU(), zero(nn.Linear(width, 2 * width)))
        self.out = zero(nn.Linear(width, 4 * patch * patch))

    def forward(self, z: Tensor, t: Tensor, hidden: Tensor, mask: Tensor) -> Tensor:
        b, _, h, w = z.shape
        p = self.patch
        x = self.patches(z).flatten(2).transpose(1, 2) + self.position
        time, text = self.time(sinusoid(t * 1000, self.width)), self.text(hidden)
        mask = mask[:, None, None, :].bool()
        for block in self.blocks:
            if self.training and self.checkpoint_blocks:
                x = checkpoint(block, x, time, text, mask, use_reentrant=False)
            else:
                x = block(x, time, text, mask)
        scale, shift = self.final_mod(time).unsqueeze(1).chunk(2, -1)
        y = self.out(self.norm(x) * (1 + scale) + shift)
        y = y.reshape(b, h//p, w//p, 4, p, p)
        return y.permute(0, 3, 1, 4, 2, 5).reshape(b, 4, h, w)
