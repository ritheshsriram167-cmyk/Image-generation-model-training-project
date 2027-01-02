"""Deterministic CPU stand-in models for --tiny offline end-to-end verification."""
import hashlib

import numpy as np
import torch
from PIL import Image

from src.config import image_wh, latent_hw


class TinyCaptioner:
    """Produces repeatable color/layout captions from image pixel statistics."""

    def __init__(self, c: dict, device: torch.device | None = None):
        self.device = device or torch.device("cpu")
        self.batch_size = int(c["caption"]["batch_size"]) if str(c["caption"]["batch_size"]).isdigit() else 8

    def caption_batch(self, images: list[Image.Image], *, num_beams: int = 1) -> list[str]:
        out = []
        for im in images:
            arr = np.asarray(im.resize((8, 8)).convert("RGB"), dtype=np.float32)
            r, g, b = arr.mean(axis=(0, 1))
            if r > g + 20 and r > b + 20:
                hue = "red"
            elif g > r + 20 and g > b + 20:
                hue = "green"
            elif b > r + 20 and b > g + 20:
                hue = "blue"
            elif r > 180 and g > 180 and b < 100:
                hue = "yellow"
            else:
                hue = "neutral"
            brightness = "bright" if arr.mean() > 140 else "dark"
            seed_tag = hashlib.sha1(arr.astype(np.uint8).tobytes()).hexdigest()[:4]
            out.append(f"The image shows a {brightness} {hue} scene pattern {seed_tag}. Clean minimalist composition.")
        return out

    def caption_multi_batch(self, images: list[Image.Image], *, num_beams: int = 1) -> list[tuple[str, str, str]]:
        """Return deterministic (short, medium, long) caption triples per image."""
        longs = self.caption_batch(images, num_beams=num_beams)
        triples: list[tuple[str, str, str]] = []
        for raw in longs:
            # raw: "The image shows a {brightness} {hue} scene pattern {seed_tag}. Clean minimalist composition."
            body = raw.replace("The image shows ", "", 1)
            parts = body.split(". ")
            medium = parts[0].strip()
            words = medium.split()
            # Keep short focused on core subject/color: e.g. "bright red scene"
            toks = [w for w in words if w.lower() not in ("a", "an", "the", "pattern")]
            short = " ".join(toks[:3] if len(toks) > 3 else toks)[:48].strip()
            triples.append((short or medium, medium, raw))
        return triples


class TinyTextEncoder:
    """Maps strings to deterministic embeddings of shape [len, text_dim] in FP32."""

    def __init__(self, c: dict, device: torch.device | None = None):
        self.device = device or torch.device("cpu")
        self.dim = int(c["model"]["text_dim"])
        self.max_tokens = int(c["text"]["max_tokens"])

    def _word_vec(self, token: str) -> torch.Tensor:
        h = hashlib.sha256(token.lower().encode("utf8")).digest()
        seed = int.from_bytes(h[:8], "little")
        rng = torch.Generator().manual_seed(seed)
        return torch.randn(self.dim, generator=rng, dtype=torch.float32) * 0.5

    @torch.inference_mode()
    def encode(self, texts: list[str]) -> list[torch.Tensor]:
        results = []
        cap = max(0, self.max_tokens - 1)
        for text in texts:
            words = [w for w in text.strip().split() if w][:cap]
            # Append trailing EOS token matching the T5 contract expected by _caption_pairs.
            words.append("</s>")
            embs = torch.stack([self._word_vec(w) for w in words], dim=0)
            results.append(embs.cpu())
        return results

    @torch.inference_mode()
    def encode_padded(self, texts: list[str]) -> tuple[torch.Tensor, torch.Tensor]:
        seqs = self.encode(texts)
        if not seqs:
            return (
                torch.empty((0, 0, self.dim), dtype=torch.float32, device=self.device),
                torch.empty((0, 0), dtype=torch.bool, device=self.device),
            )
        max_len = max(s.shape[0] for s in seqs)
        hidden = torch.zeros((len(seqs), max_len, self.dim), dtype=torch.float32, device=self.device)
        mask = torch.zeros((len(seqs), max_len), dtype=torch.bool, device=self.device)
        for i, seq in enumerate(seqs):
            n = seq.shape[0]
            hidden[i, :n] = seq.to(self.device)
            mask[i, :n] = True
        return hidden, mask


class TinyVAE:
    """Deterministic spatial downsampling VAE surrogate with 4-channel latent space."""

    scaling_factor = 0.5

    def __init__(self, c: dict, device: torch.device | None = None):
        self.device = device or torch.device("cpu")
        self.latent_h, self.latent_w = latent_hw(c["model"])
        self.latent = self.latent_h  # backwards-compatible alias for square configs
        self.image_w, self.image_h = image_wh(c)
        self.image_size = self.image_h
        self.config = type("Cfg", (), {"scaling_factor": self.scaling_factor})()

    @torch.inference_mode()
    def encode(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        # Accepts [B, 3, H, W] (or NHWC) in uint8/float [0, 255], float [0, 1], or normalized [-1, 1].
        if x.ndim == 4 and x.shape[-1] == 3 and x.shape[1] != 3:
            x = x.permute(0, 3, 1, 2).contiguous()
        xf = x.float()
        if x.dtype == torch.uint8 or (xf.numel() > 0 and xf.max() > 1.5):
            xf = xf / 127.5 - 1.0
        elif xf.numel() > 0 and xf.min() >= 0.0:
            xf = xf * 2.0 - 1.0
        pooled = torch.nn.functional.adaptive_avg_pool2d(xf, (self.latent_h, self.latent_w))
        lum = pooled.mean(dim=1, keepdim=True)
        mean = torch.cat([pooled, lum], dim=1) * 1.2
        logvar = torch.full_like(mean, -6.0)
        return mean.to(self.device), logvar.to(self.device)

    @torch.inference_mode()
    def decode(self, z: torch.Tensor) -> torch.Tensor:
        # z: [B, 4, latent_h, latent_w] already divided by scaling_factor
        rgb = z[:, :3].float() / 1.2
        return torch.nn.functional.interpolate(
            rgb, size=(self.image_h, self.image_w), mode="bilinear", align_corners=False
        ).clamp(-1.0, 1.0)


class TinyScorer:
    """Lightweight deterministic prompt-match scorer for --tiny mode."""

    def __init__(self, c: dict, device: torch.device | None = None):
        self.device = device or torch.device("cpu")

    def score(self, prompts: list[str], images: list[Image.Image]) -> float:
        vals = []
        for p, im in zip(prompts, images):
            arr = np.asarray(im.resize((8, 8)).convert("RGB"), dtype=np.float32) / 255.0
            r, g, b = arr.mean(axis=(0, 1))
            pl = p.lower()
            s = 0.5
            if "red" in pl:
                s += 0.3 * (r - 0.5 * (g + b))
            elif "green" in pl:
                s += 0.3 * (g - 0.5 * (r + b))
            elif "blue" in pl:
                s += 0.3 * (b - 0.5 * (r + g))
            elif "yellow" in pl:
                s += 0.3 * (0.5 * (r + g) - b)
            vals.append(float(np.clip(s, 0.0, 1.0)))
        return sum(vals) / max(1, len(vals))
