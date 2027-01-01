"""Training-only guidance for the frozen reference implementation of SC-HFR."""
import math

import torch
from torch import nn
from torch.nn import functional as F

from common import GRID
from core.flow import flow_losses


def weight(fraction):
    """Ramp in over 3%, release from 25% through 45%, then remove the teacher."""
    phase = min(1., max(0., (fraction-.25)/.20))
    return .12 * min(1., fraction/.03) * .5 * (1. + math.cos(math.pi * phase)) if fraction < .45 else 0.


def cosine_error(a, b):
    return 1 - F.cosine_similarity(a.float(), b.float(), dim=-1, eps=1e-6)


class EarlyAlignment(nn.Module):
    """Project 45 pooled visual tokens, the image mean and caption into DINOv2 space."""

    def __init__(self):
        super().__init__()

        def head():
            return nn.Sequential(nn.LayerNorm(384), nn.Linear(384, 384), nn.SiLU(), nn.Linear(384, 384))
        self.local_head, self.scene_head, self.text_head = head(), head(), head()

    def forward(self, net, z, text, mask, *, teacher, conditional, strength, **kwargs):
        # Only the main denoising pass participates. SC-HFR may call net a second time
        # with a smaller correction batch. Never keep activations on the reference net.
        capture = {}

        def save_first(name):
            def hook(_module, _args, output):
                if name not in capture:
                    capture[name] = output
            return hook

        block = net.blocks[3].register_forward_hook(save_first("image"))
        caption = net.text.register_forward_hook(save_first("text"))
        time = net.register_forward_pre_hook(self._time_hook(capture))
        try:
            base, parts = flow_losses(net, z, text, mask, **kwargs)
        finally:
            block.remove()
            caption.remove()
            time.remove()

        # De-emphasize fine local supervision when little clean input remains.
        # Caption embeddings only receive semantic targets when conditioning is present.
        x = capture["image"][:, net.registers:]
        gh, gw = ((size+net.patch-1)//net.patch for size in z.shape[-2:])
        image = x.transpose(1, 2).reshape(len(x), -1, gh, gw)
        local = F.adaptive_avg_pool2d(image.float(), GRID).flatten(2).transpose(1, 2)
        m = mask.unsqueeze(-1).float()
        pooled = (capture["text"][:, :mask.size(1)].float()*m).sum(1) / m.sum(1).clamp_min(1.)
        patch_err = cosine_error(self.local_head(local), teacher[:, 1:]).mean(1)
        scene_err = cosine_error(self.scene_head(x.float().mean(1)), teacher[:, 0])
        text_err = cosine_error(self.text_head(pooled), teacher[:, 0])
        t = capture["t"].float()
        visible = 1.-t
        cond = conditional.float()
        image_loss = (.55 * visible * patch_err + (.30 + .25*t) * (visible + cond*t) * scene_err).mean()
        text_loss = (text_err * cond).sum()/cond.sum().clamp_min(1.)
        aux = image_loss + .25*text_loss
        parts["auxiliary"] = aux.detach()
        return base + strength*aux, parts

    @staticmethod
    def _time_hook(capture):
        def hook(_module, args):
            if "t" not in capture:
                capture["t"] = args[1].detach()
        return hook
