import gc
import re
from collections import Counter
from pathlib import Path

import numpy as np
import torch
from PIL import Image


def normalize_caption(text: str) -> str:
    text = re.sub(r"<(?:/?s|pad|loc_\d+|[^<>]*CAPTION)>", "", text)
    text = " ".join(text.split())
    return re.sub(r"^(?:the|this) (?:image|picture|photo) (?:shows|depicts|features) ", "",
                  text, flags=re.I).strip()


def caption_ok(text: str) -> bool:
    words = re.findall(r"\w+", text.lower())
    grams = Counter(zip(words, words[1:], words[2:]))
    return (len(words) >= 3 and len(set(words)) >= 3 and "�" not in text
            and not re.search(r"\b(\w+)(?:\W+\1){2,}\b", text, re.I)
            and max(grams.values(), default=0) < 4
            and len(set(words)) / len(words) >= 0.24)


def short_caption(text: str) -> str:
    first = re.split(r"[.!?]\s+", text)[0]
    return " ".join(re.sub(r"^(the image shows|this is|the picture shows) ", "",
                           first, flags=re.I).split()[:18]) or text


def flippable(text: str) -> bool:
    return not re.search(r"""\b(left|right|letters?|words?|text|signs?|writing|written|logos?|labels?|numbers?|reads?|says?|clock|printed|watermark|typography|font|headlines?|banners?|license plate|jersey)\b|["“”0-9]""", text, re.I)


def adaptive_batches(files: list[Path], batch: int, process, label: str):
    """Release the failed traceback before retrying. Never skip or duplicate a row."""
    start = 0
    while start < len(files):
        group = files[start:start+batch]
        try:
            result = process(group)
        except torch.cuda.OutOfMemoryError:
            if len(group) == 1:
                raise RuntimeError(f"{label} ran out of memory on one image. Free GPU memory and resume.") from None
            result = None
        if result is None:
            batch = max(1, len(group)//2)
            gc.collect()
            torch.cuda.empty_cache()
            print(f"{label} reduced batch size to {batch} after CUDA OOM", flush=True)
            continue
        yield result, batch
        start += len(group)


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
        self.beams = c["data"]["caption_beams"]
        self.retry = c["data"]["retry_captions"]
        self.batch = c["data"]["caption_batch"]
        self.recovered = 0

    @torch.inference_mode()
    def generate(self, files: list[Path], task: str) -> list[str]:
        inputs = self.processor(text=[task] * len(files), images=load_images(files),
                                padding=True, return_tensors="pt").to("cuda", torch.float16)
        result = self.net.generate(**inputs, max_new_tokens=self.tokens, num_beams=self.beams,
                                   do_sample=False, no_repeat_ngram_size=4)
        return [normalize_caption(s) for s in self.processor.batch_decode(result, skip_special_tokens=True)]

    def __call__(self, files: list[Path]) -> list[str]:
        captions = []
        for result, self.batch in adaptive_batches(
                files, self.batch, lambda part: self.generate(part, "<DETAILED_CAPTION>"), "Florence"):
            captions.extend(result)
        if self.retry:
            for i, text in enumerate(captions):
                if not caption_ok(text):
                    second = self.generate([files[i]], "<CAPTION>")[0]
                    if caption_ok(second):
                        captions[i] = second
                        self.recovered += 1
        return captions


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
        self.batch = self.d["vae_batch"]

    @torch.inference_mode()
    def encode(self, part: list[Path]) -> torch.Tensor:
        x = np.stack([np.asarray(im) for im in load_images(part)])
        x = torch.from_numpy(x).permute(0, 3, 1, 2).cuda().float() / 127.5 - 1
        z = self.vae.encode(x).latent_dist.mode() * self.vae.config.scaling_factor
        return z.half().cpu()

    @torch.inference_mode()
    def __call__(self, files: list[Path], texts: list[str]) -> dict:
        ids = tokenize(self.tok, texts, self.d["tokens"])
        short = tokenize(self.tok, list(map(short_caption, texts)), self.d["tokens"])
        latents = []
        for z, self.batch in adaptive_batches(files, self.batch, self.encode, "VAE"):
            latents.append(z)
        return {"latent": torch.cat(latents).contiguous(), "ids": ids, "short": short,
                "flip": torch.tensor(list(map(flippable, texts)))}
