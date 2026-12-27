import base64
import io
import math
from pathlib import Path

import torch
from PIL import Image

from src.core import read, write
from src.data.encoding import load_images
from src.data.prepare import picture
from src.model.flow import integrate, objective
from src.train.batches import Batches, Text


def png(image: Image.Image) -> str:
    buf = io.BytesIO()
    image.save(buf, format="PNG")
    return "data:image/png;base64," + base64.b64encode(buf.getvalue()).decode()


def kid(x: torch.Tensor, y: torch.Tensor) -> float:
    """Unbiased degree-3 polynomial MMD on Inception features."""
    x, y = x.double(), y.double()

    def kernel(a, b):
        return (a @ b.T / a.shape[1] + 1).pow(3)

    def off_diagonal(k):
        return (k.sum() - k.trace()) / (len(k) * (len(k)-1))

    return (off_diagonal(kernel(x, x)) + off_diagonal(kernel(y, y)) - 2*kernel(x, y).mean()).item()


class Evaluation:
    def __init__(self, c: dict, text: Text):
        self.c, self.text, self.device = c, text, text.device
        self.vae = self.score = self.inception = None

    @torch.no_grad()
    def generate(self, net, prompts: list[str], seed: int, steps: int, cfg: float) -> list[Image.Image]:
        if self.vae is None:
            from diffusers import AutoencoderKL
            self.vae = AutoencoderKL.from_pretrained(self.c["models"]["vae"], use_safetensors=True)
            self.vae.eval().requires_grad_(False)
            self.vae.enable_slicing()
        hidden, mask = self.text(self.text.ids([""] * len(prompts) + prompts))
        size = self.c["network"]["latent"]
        noise = torch.randn((len(prompts), 4, size, size), device=self.device,
                            generator=torch.Generator(device=self.device).manual_seed(seed))
        with torch.autocast("cuda", enabled=self.device.type == "cuda", dtype=torch.float16):
            z = integrate(net, noise, hidden, mask, steps, cfg)
        try:
            x = self.vae.to(self.device).decode(z / self.vae.config.scaling_factor).sample
            if not torch.isfinite(x).all():
                raise ValueError("Non-finite decoded image")
            x = ((x.clamp(-1, 1) + 1) * 127.5).round().byte().permute(0, 2, 3, 1)
            return [Image.fromarray(a) for a in x.cpu().numpy()]
        finally:
            self.vae.cpu()

    def siglip(self, prompts: list[str], images: list) -> float:
        if self.score is None:
            from transformers import AutoProcessor, SiglipModel
            name = self.c["models"]["score"]
            self.processor = AutoProcessor.from_pretrained(name)
            self.score = SiglipModel.from_pretrained(name, use_safetensors=True).eval().requires_grad_(False)
        inputs = self.processor(text=prompts, images=images, padding="max_length", max_length=64,
                                truncation=True, return_tensors="pt").to(self.device)
        try:
            with torch.autocast("cuda", enabled=self.device.type == "cuda", dtype=torch.float16):
                logits = self.score.to(self.device)(**inputs).logits_per_image
            return logits.float().diagonal().sigmoid().mean().item()
        finally:
            self.score.cpu()

    def distribution(self, net, data: Batches) -> float | None:
        e = self.c["eval"]
        indices = data.val[:e["kid_images"]].tolist()
        if len(indices) < 2:
            return None
        pairs = data.pairs(indices)
        real, fake = [], []
        for start in range(0, len(indices), 4):
            rows = pairs[start:start+4]
            real.extend(load_images([picture(data.folder, i) for i, _ in rows]))
            fake.extend(self.generate(net, [s for _, s in rows], e["seed"]+start, e["steps"], e["guidance"]))
        if self.inception is None:
            from torchvision.models import Inception_V3_Weights, inception_v3
            weights = Inception_V3_Weights.DEFAULT
            self.transform = weights.transforms()
            self.inception = inception_v3(weights=weights).eval().requires_grad_(False)
            self.inception.fc = torch.nn.Identity()

        def features(images):
            with torch.autocast("cuda", enabled=self.device.type == "cuda", dtype=torch.float16):
                return torch.cat([self.inception(torch.stack([self.transform(im) for im in images[i:i+8]])
                                                 .to(self.device)).float().cpu() for i in range(0, len(images), 8)])
        try:
            self.inception.to(self.device)
            return kid(features(real), features(fake))
        finally:
            self.inception.cpu()

    @torch.no_grad()
    def report(self, net, data: Batches, run: Path, step: int) -> dict:
        e = self.c["eval"]
        rng = torch.Generator(device=self.device).manual_seed(e["seed"])
        val = data.val[:e["validation_images"]].tolist()
        total = 0.
        for i in range(0, len(val), 4):
            group = val[i:i+4]
            with torch.autocast("cuda", enabled=self.device.type == "cuda", dtype=torch.float16):
                total += objective(net, *data.get(group, self.text), rng).item() * len(group)
        prompts = e["prompts"]
        if self.c["train"]["overfit"]:
            prompts = [text for _, text in data.pairs(data.train[:4].tolist())]
        images = self.generate(net, prompts, e["seed"], e["steps"], e["guidance"])
        write(run / "samples.json", dict(step=step, samples=list(map(png, images)), prompts=prompts))
        val_loss = total / len(val)
        result = dict(val=val_loss if math.isfinite(val_loss) else None)
        try:
            clip_score = self.siglip(prompts, images)
            if math.isfinite(clip_score):
                result["clip"] = clip_score
            if e["kid_every"] and step % e["kid_every"] == 0:
                kid_score = self.distribution(net, data)
                if kid_score is not None and math.isfinite(kid_score):
                    result["kid"] = kid_score
        except Exception as exc:
            print(f"Scoring unavailable: {exc}", flush=True)
        return result

    def serve(self, net, run: Path) -> None:
        for job in sorted(run.glob("request-*.json"))[:1]:
            try:
                body = read(job)
                prompt = body.pop("prompt")
                result = dict(image=png(self.generate(net, [prompt], **body)[0]))
            except Exception as exc:
                result = dict(error=str(exc))
            finally:
                if self.device.type == "cuda":
                    torch.cuda.empty_cache()
            write(run / job.name.replace("request-", "reply-"), result)
            job.unlink(missing_ok=True)
