import re
from collections import Counter
from pathlib import Path

import numpy as np
import torch
from PIL import Image


def caption_ok(text: str) -> bool:
    words = re.findall(r"\w+", text.lower())
    grams = Counter(zip(words, words[1:], words[2:]))
    return (len(words) >= 3 and len(set(words)) >= 3
            and max(grams.values(), default=0) < 4
            and len(set(words)) / len(words) >= 0.24)


def short_caption(text: str) -> str:
    first = re.split(r"[.!?]\s+", text)[0]
    return " ".join(re.sub(r"^(the image shows|this is|the picture shows) ", "",
                           first, flags=re.I).split()[:18]) or text


def flippable(text: str) -> bool:
    return not re.search(r"""\b(left|right|letters?|words?|text|signs?|writing|written|logos?|labels?|numbers?|reads?|says?|clock|printed|watermark|typography|font|headlines?|banners?|license plate|jersey)\b|["“”0-9]""", text, re.I)


def load_images(paths: list[Path]) -> list[Image.Image]:
    images = []
    for path in paths:
        with Image.open(path) as im:
            images.append(im.convert("RGB"))
    return images


class Captioner:
    def __init__(self, c: dict):
        from transformers import AutoProcessor, Florence2ForConditionalGeneration
        name = c["models"]["caption"]
        self.processor = AutoProcessor.from_pretrained(name)
        self.net = Florence2ForConditionalGeneration.from_pretrained(
            name, dtype=torch.float16, attn_implementation="eager").eval().requires_grad_(False).cuda()
        self.tokens = c["data"]["caption_tokens"]

    @torch.inference_mode()
    def __call__(self, files: list[Path]) -> list[str]:
        task = "<DETAILED_CAPTION>"
        inputs = self.processor(text=[task] * len(files), images=load_images(files),
                                padding=True, return_tensors="pt").to("cuda", torch.float16)
        result = self.net.generate(**inputs, max_new_tokens=self.tokens, num_beams=3,
                                   do_sample=False, no_repeat_ngram_size=4)
        return [s.strip() for s in self.processor.batch_decode(result, skip_special_tokens=True)]


def tokenize(tok, texts: list[str], length: int) -> torch.Tensor:
    return tok(texts, max_length=length, truncation=True, padding="max_length",
               return_tensors="pt").input_ids.int()


class Encoder:
    def __init__(self, c: dict):
        from diffusers import AutoencoderKL
        from transformers import AutoTokenizer
        self.tok = AutoTokenizer.from_pretrained(c["models"]["text"])
        self.vae = AutoencoderKL.from_pretrained(c["models"]["vae"], use_safetensors=True)
        self.vae.eval().requires_grad_(False).cuda()
        self.d = c["data"]

    @torch.inference_mode()
    def __call__(self, files: list[Path], texts: list[str]) -> dict:
        ids = tokenize(self.tok, texts, self.d["tokens"])
        short = tokenize(self.tok, list(map(short_caption, texts)), self.d["tokens"])
        latents = []
        batch = self.d["vae_batch"]
        for i in range(0, len(files), batch):
            x = np.stack([np.asarray(im) for im in load_images(files[i:i+batch])])
            x = torch.from_numpy(x).permute(0, 3, 1, 2).cuda().float() / 127.5 - 1
            z = self.vae.encode(x).latent_dist.mode() * self.vae.config.scaling_factor
            latents.append(z.half().cpu())
        return {"latent": torch.cat(latents).contiguous(), "ids": ids, "short": short,
                "flip": torch.tensor(list(map(flippable, texts)))}
