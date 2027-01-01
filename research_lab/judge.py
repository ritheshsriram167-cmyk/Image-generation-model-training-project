"""Generate from noise and score prompts with a model excluded from both training losses."""
import time

import numpy as np
import torch
from PIL import Image
from torch.nn import functional as F

from common import GROUP, MODELS, TOKENS, read, write
from core.sample import am2_pc_sample


def features(value):
    v = value.pooler_output if hasattr(value, "pooler_output") else value
    v = F.normalize(v.float(), dim=-1)
    if not torch.isfinite(v).all():
        raise FloatingPointError("Non-finite SigLIP features")
    return v


def prompts(cache, indices):
    h = torch.from_numpy(cache["text"][indices]).to("cuda")
    lengths = torch.from_numpy(cache["length"][indices]).to("cuda")
    return h, torch.arange(TOKENS, device="cuda")[None, :] < lengths[:, None]


def rankings(images, captions):
    tables = images.reshape(-1, GROUP, images.shape[-1]) @ captions.reshape(-1, GROUP, captions.shape[-1]).transpose(1, 2)
    correct = tables.diagonal(dim1=1, dim2=2)
    best_wrong = tables.masked_fill(torch.eye(GROUP, device=tables.device, dtype=torch.bool), -torch.inf).amax(2)
    # Positive margin means strict top-1. A collapsed model cannot win ties.
    margin = correct - best_wrong
    return dict(hits=(margin > 0).int().flatten().tolist(), cosine=correct.flatten().tolist(),
                margin=margin.flatten().tolist())


class Judge:
    def __init__(self, root, c, cache):
        from diffusers import AutoencoderKL
        from transformers import AutoProcessor, SiglipModel

        self.c, self.cache = c, cache
        self.vae = AutoencoderKL.from_pretrained(MODELS["vae"]).eval().requires_grad_(False).to("cuda")
        self.model = SiglipModel.from_pretrained(MODELS["judge"]).eval().requires_grad_(False).to("cuda")
        self.proc = AutoProcessor.from_pretrained(MODELS["judge"])
        self.scale = read(root/"ready.json")["scale"]
        self.rows = read(root/"manifest.json")[:2*c["holdout"]]
        self.banks = {}

    @torch.inference_mode()
    def bank(self, part):
        if part in self.banks:
            return self.banks[part]
        n = self.c["holdout"]
        start = n if part == "test" else 0
        ids = np.arange(start, start+n)
        labels = [self.rows[i]["caption"].lower() for i in ids]
        words, real = [], []
        for i in range(0, n, 16):
            tokens = self.proc.tokenizer(labels[i:i+16], padding="max_length", truncation=True,
                                         max_length=TOKENS, return_tensors="pt")
            words.append(features(self.model.get_text_features(input_ids=tokens.input_ids.to("cuda"))))
            photos = [Image.fromarray(p) for p in self.cache["reference"][ids[i:i+16]]]
            real.append(self.vision(photos))
        captions = torch.cat(words)
        ref = rankings(torch.cat(real), captions)
        self.banks[part] = ids, captions, float(np.mean(ref["hits"]))
        return self.banks[part]

    def vision(self, images):
        pixels = self.proc.image_processor(images=images, return_tensors="pt").pixel_values.to("cuda")
        return features(self.model.get_image_features(pixel_values=pixels))

    @torch.inference_mode()
    def evaluate(self, ema, out, stage, part, seed):
        ids, captions, real_accuracy = self.bank(part)
        c = self.c
        rng = torch.Generator(device="cuda").manual_seed(1_000_003+seed+(part == "test"))
        generated, errors = [], []
        sample_s = 0.
        gallery = out/f"{stage}-{part}"
        gallery.mkdir(exist_ok=True)
        for i in range(0, len(ids), 2):
            idx = ids[i:i+2]
            text, mask = prompts(self.cache, idx)
            empty, pad = prompts(self.cache, np.full(len(idx), -1))
            z = torch.from_numpy(self.cache["latent"][idx, :4]).to("cuda").float()*self.scale
            noise = torch.randn(z.shape, device="cuda", generator=rng)
            # Separate diagnostic on clean held-out latents. No teacher, no target photo
            # or latent enters the sampler. Identical random streams across arms.
            with torch.autocast("cuda", dtype=torch.float16):
                per_t = []
                for tau in (.2, .5, .8):
                    t = z.new_full((len(z),), tau)
                    pred = ema(z*(1.-tau) + tau*noise, t, text, mask).float()
                    per_t.append((pred-(noise-z)).square().flatten(1).mean(1))
                errors.extend(torch.stack(per_t).mean(0).tolist())
                torch.cuda.synchronize()
                start = time.monotonic()
                latent = am2_pc_sample(ema, noise, empty, pad, text, mask,
                                       steps=c["sample_steps"], guidance=4., rescale_cfg=.5)
            rgb = self.vae.decode(latent.float()/self.scale).sample
            left = (rgb.shape[-1]-c["display_width"])//2
            rgb = rgb[:, :, :, left:left+c["display_width"]]
            if not torch.isfinite(rgb).all():
                raise FloatingPointError("Non-finite decode")
            pixels = ((rgb.clamp(-1, 1)+1)*127.5).round().byte().permute(0, 2, 3, 1).cpu().numpy()
            sample_s += time.monotonic()-start
            images = [Image.fromarray(a) for a in pixels]
            generated.append(self.vision(images))
            for j, image in enumerate(images):
                if i+j < c["previews"]:
                    image.save(gallery/f"{i+j:04d}.png", compress_level=2)
        embeddings = torch.cat(generated)
        result = rankings(embeddings, captions)
        # Mean pairwise cosine distance via the squared norm of the embedding sum.
        n = len(ids)
        diversity = ((n*n-embeddings.sum(dim=0).square().sum())/(n*(n-1))).item()
        result.update(split=part, step=stage, accuracy=float(np.mean(result["hits"])), n=n,
                      mean_cosine=float(np.mean(result["cosine"])), mean_margin=float(np.mean(result["margin"])),
                      velocity_mse=float(np.mean(errors)), diversity=diversity, real_accuracy=real_accuracy,
                      sample_ms=1000*sample_s/n, scorer_revision=getattr(self.model.config, "_commit_hash", None))
        write(out/f"{stage}-{part}.json", result)
        return result
