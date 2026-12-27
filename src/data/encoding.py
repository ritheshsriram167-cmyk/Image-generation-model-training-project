import gc
import re
from collections import Counter, deque
from concurrent.futures import ThreadPoolExecutor
from contextlib import closing
from itertools import islice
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


def is_oom(exc: BaseException) -> bool:
    if isinstance(exc, torch.cuda.OutOfMemoryError):
        return True
    if isinstance(exc, RuntimeError):
        msg = str(exc).lower()
        return ("out of memory" in msg or "cublas_status_alloc_failed" in msg
                or "cuda error: out of memory" in msg)
    return False


def adaptive_batches(files, batch: int, process, label: str, *, isolate_errors: bool = False):
    """Release the failed traceback before retrying. Never skip or duplicate a row."""
    start = 0
    while start < len(files):
        group = files[start:start+batch]
        try:
            result = process(group)
        except Exception as exc:
            if is_oom(exc):
                if len(group) == 1:
                    raise RuntimeError(f"{label} ran out of memory on one image. Free GPU memory and resume.") from None
                result = None
            elif isolate_errors:
                if len(group) == 1:
                    print(f"{label} skipped one failing item: {type(exc).__name__}: {exc}", flush=True)
                    result = [""]
                else:
                    batch = max(1, len(group)//2)
                    print(f"{label} hit {type(exc).__name__}; isolating with batch size {batch}", flush=True)
                    continue
            else:
                raise
        if result is None:
            batch = max(1, len(group)//2)
            gc.collect()
            torch.cuda.empty_cache()
            print(f"{label} reduced batch size to {batch} after CUDA OOM", flush=True)
            continue
        yield result, batch
        start += len(group)


def lookahead(items, loader, workers=1):
    """Decode the next group while inference handles the current one."""
    stream = iter(items)
    with ThreadPoolExecutor(workers) as pool:
        queue = deque(pool.submit(loader, item) for item in islice(stream, workers))
        while queue:
            result = queue.popleft().result()
            item = next(stream, None)
            if item is not None:
                queue.append(pool.submit(loader, item))
            yield result


def _slice_inputs(inputs: dict, start: int, end: int, total: int) -> dict:
    return {k: (v[start:end] if torch.is_tensor(v) and v.ndim > 0 and v.shape[0] == total else v)
            for k, v in inputs.items()}


def load_image(path: Path) -> Image.Image:
    with Image.open(path) as im:
        im.load()
        out = im.convert("RGB") if im.mode != "RGB" else im.copy()
        out.info.clear()
        return out


def load_images(paths: list[Path]) -> list[Image.Image]:
    return [load_image(path) for path in paths]


class Captioner:
    preload = staticmethod(load_images)

    def __init__(self, c: dict):
        from transformers import AutoProcessor, Florence2ForConditionalGeneration
        name = c["models"]["caption"]
        self.device = torch.device("cuda", torch.cuda.current_device())
        try:
            self.processor = AutoProcessor.from_pretrained(name, use_fast=True)
        except Exception:
            self.processor = AutoProcessor.from_pretrained(name)
        net = None
        for attn in ("sdpa", "eager"):
            for dtype_kw in ({"dtype": torch.float16}, {"torch_dtype": torch.float16}):
                try:
                    net = Florence2ForConditionalGeneration.from_pretrained(
                        name, attn_implementation=attn, **dtype_kw)
                    break
                except TypeError:
                    continue
                except (ValueError, AttributeError, NotImplementedError):
                    break
            if net is not None:
                break
        if net is None:
            net = Florence2ForConditionalGeneration.from_pretrained(
                name, torch_dtype=torch.float16, attn_implementation="eager")
        self.net = net.eval().requires_grad_(False).to(self.device)
        self.tokens = c["data"]["caption_tokens"]
        self.beams = c["data"]["caption_beams"]
        self.retry_beams = max(self.beams, 3)
        self.retry = c["data"]["retry_captions"]
        self.batch = c["data"]["caption_batch"]
        self.recovered = 0
        print(f"Florence ready on {self.device} (batch={self.batch}, beams={self.beams}, tokens={self.tokens})", flush=True)

    def preprocess(self, files, task: str = "<DETAILED_CAPTION>") -> dict:
        """Run CPU image resizing/tokenization ahead of GPU execution and pin host tensors."""
        images = files if isinstance(files[0], Image.Image) else load_images(files)
        inputs = self.processor(text=[task] * len(images), images=images,
                                padding=True, return_tensors="pt")
        device = getattr(self, "device", None)
        if device is not None and device.type == "cuda":
            pinned = {}
            with torch.cuda.device(device):
                for k, v in inputs.items():
                    if torch.is_tensor(v):
                        t = v.to(torch.float16) if v.is_floating_point() else v
                        pinned[k] = t.pin_memory()
                    else:
                        pinned[k] = v
            return pinned
        return dict(inputs)

    @torch.inference_mode()
    def _generate_inputs(self, inputs: dict, beams: int) -> list[str]:
        device = getattr(self, "device", torch.device("cuda"))
        moved = {k: (v.to(device, dtype=torch.float16 if v.is_floating_point() else v.dtype, non_blocking=True)
                     if torch.is_tensor(v) else v)
                 for k, v in inputs.items()}
        result = self.net.generate(**moved, max_new_tokens=self.tokens, num_beams=beams,
                                   do_sample=False, no_repeat_ngram_size=4, use_cache=True)
        return [normalize_caption(s) for s in self.processor.batch_decode(result.cpu(), skip_special_tokens=True)]

    @torch.inference_mode()
    def generate(self, files, task: str, *, beams: int | None = None) -> list[str]:
        inputs = self.preprocess(files, task)
        return self._generate_inputs(inputs, self.beams if beams is None else beams)

    def __call__(self, files: list[Path] | list[Image.Image], *, prepared: dict | None = None) -> list[str]:
        if not files:
            return []
        captions = []
        if prepared is not None:
            total = len(files)
            offsets = list(range(total))
            def run_prepared(idx):
                return self._generate_inputs(_slice_inputs(prepared, idx[0], idx[-1] + 1, total), self.beams)
            for result, self.batch in adaptive_batches(
                    offsets, self.batch, run_prepared, "Florence", isolate_errors=True):
                captions.extend(result)
        else:
            for result, self.batch in adaptive_batches(
                    files, self.batch, lambda part: self.generate(part, "<DETAILED_CAPTION>"),
                    "Florence", isolate_errors=True):
                captions.extend(result)
        if self.retry:
            bad = [i for i, text in enumerate(captions) if not caption_ok(text)]
            if bad:
                retry_beams = getattr(self, "retry_beams", 3)
                cursor = 0
                def run_retry(part):
                    try:
                        return self.generate(part, "<CAPTION>", beams=retry_beams)
                    except TypeError:
                        return self.generate(part, "<CAPTION>")
                for group, self.batch in adaptive_batches(
                        [files[i] for i in bad], self.batch, run_retry,
                        "Florence", isolate_errors=True):
                    for second in group:
                        i = bad[cursor]
                        cursor += 1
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
        self.device = torch.device("cuda", torch.cuda.current_device())
        self.tok = AutoTokenizer.from_pretrained(c["models"]["text"])
        self.vae = AutoencoderKL.from_pretrained(c["models"]["vae"], use_safetensors=True)
        self.vae.eval().requires_grad_(False).to(self.device)
        self.d = c["data"]
        self.batch = self.d["vae_batch"]

    @torch.inference_mode()
    def encode(self, part: torch.Tensor) -> torch.Tensor:
        device = getattr(self, "device", torch.device("cuda"))
        x = part.permute(0, 3, 1, 2).to(device, non_blocking=True).float() / 127.5 - 1
        if device.type == "cuda":
            with torch.autocast("cuda", dtype=torch.float16):
                z = self.vae.encode(x).latent_dist.mode() * self.vae.config.scaling_factor
            if torch.isfinite(z).all():
                return z.half().cpu()
            # Rare bright-highlight FP16 overflow: retry cleanly in FP32.
            z = self.vae.encode(x).latent_dist.mode() * self.vae.config.scaling_factor
            return z.half().cpu()
        z = self.vae.encode(x).latent_dist.mode() * self.vae.config.scaling_factor
        return z.half().cpu()

    @torch.inference_mode()
    def __call__(self, files: list[Path], texts: list[str]) -> dict:
        ids = tokenize(self.tok, texts, self.d["tokens"])
        short = tokenize(self.tok, list(map(short_caption, texts)), self.d["tokens"])
        latents = []
        device = torch.cuda.current_device()
        expected = self.d.get("size")

        def pixels(paths):
            loaded = load_images(paths)
            if expected:
                for im, p in zip(loaded, paths):
                    if im.size != (expected, expected):
                        raise ValueError(f"Unexpected crop dimensions {im.size} for {p}")
            x = np.stack([np.asarray(im) for im in loaded])
            with torch.cuda.device(device):
                return torch.from_numpy(x).pin_memory()

        size = max(1, self.batch)
        groups = (files[i:i+size] for i in range(0, len(files), size))
        with closing(lookahead(groups, pixels, workers=2)) as decoded:
            for images in decoded:
                for z, self.batch in adaptive_batches(images, self.batch, self.encode, "VAE"):
                    latents.append(z)
        return {"latent": torch.cat(latents).contiguous(), "ids": ids, "short": short,
                "flip": torch.tensor(list(map(flippable, texts)))}
