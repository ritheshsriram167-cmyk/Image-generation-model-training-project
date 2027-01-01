"""Deterministic, disjoint image/prompt splits and shared disk-backed features."""
import csv
import hashlib
import heapq
import json
import os
import shutil
import sys
import time
import unicodedata
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import torch
from PIL import Image, ImageOps
from torch.nn import functional as F

from common import GRID, MODELS, TOKENS, arrays, digest, layouts, progress, read, write


def log(message):
    progress("prepare", message)


def clean(text):
    return " ".join(unicodedata.normalize("NFKC", str(text or "")).split())[:1500]


def caption_key(text):
    return "".join(ch for ch in clean(text).casefold() if ch.isalnum())[:160]


def metadata(folder):
    result = {}
    for name in ("metadata.jsonl", "metadata.csv", "captions.csv"):
        path = folder/name
        if not path.is_file():
            continue
        with path.open(encoding="utf-8-sig", newline="") as fp:
            rows = csv.DictReader(fp) if name.endswith(".csv") else (json.loads(x) for x in fp if x.strip())
            for row in rows:
                file = row.get("file_name") or row.get("image") or row.get("filename")
                text = clean(row.get("text") or row.get("caption") or row.get("description"))
                if file and text:
                    result[str(file).replace("\\", "/").removeprefix("./")] = text
    return result


def candidates(folder, count, seed):
    def paths():
        for parent, dirs, files in os.walk(folder):
            dirs[:] = [d for d in dirs if not d.startswith(".")]
            for name in files:
                p = Path(parent)/name
                if p.suffix.lower() in {".jpg", ".jpeg", ".png", ".webp", ".bmp", ".tif", ".tiff"} and not p.is_symlink():
                    rel = p.relative_to(folder).as_posix()
                    yield digest([seed, rel]), rel
    return [rel for _, rel in heapq.nsmallest(count, paths())]


def photo(path, shape):
    with Image.open(path) as src:
        if src.width * src.height > 40_000_000:
            raise ValueError("large image")
        img = ImageOps.exif_transpose(src)
        if img.mode in ("RGBA", "LA") or "transparency" in img.info:
            rgba = img.convert("RGBA")
            img = Image.new("RGB", rgba.size, "white")
            img.paste(rgba, mask=rgba.getchannel("A"))
        return ImageOps.fit(img.convert("RGB"), shape, method=Image.Resampling.LANCZOS)


class Captions:
    model = None

    @torch.inference_mode()
    def __call__(self, images):
        if self.model is None:
            from transformers import BlipForConditionalGeneration, BlipProcessor
            name = MODELS["caption"]
            log("Missing captions. Generating descriptions once with BLIP.")
            self.proc = BlipProcessor.from_pretrained(name)
            self.model = BlipForConditionalGeneration.from_pretrained(name).eval().to("cuda", torch.float16)
        batch = self.proc(images=images, return_tensors="pt").pixel_values.to("cuda", torch.float16)
        tokens = self.model.generate(pixel_values=batch, max_new_tokens=40, num_beams=1, do_sample=False)
        return [clean(t) for t in self.proc.batch_decode(tokens, skip_special_tokens=True)]


def select(c, pool):
    from transformers import AutoTokenizer
    folder = Path(c["data"])
    shape = c["width"], c["height"]
    meta = metadata(folder)
    wanted = max(c["sizes"]) + 2*c["holdout"]
    order = candidates(folder, max(4096, wanted*3), c["split_seed"])
    if len(order) < wanted:
        raise ValueError(f"Found {len(order)} loose images. Need at least {wanted}. "
                         "Choose a larger folder or reduce sizes and holdout.")
    log(f"Selecting {wanted} photos from up to {len(order)} candidates")
    auto = Captions()
    t5 = AutoTokenizer.from_pretrained(MODELS["text"])
    judge = AutoTokenizer.from_pretrained(MODELS["judge"])
    rows, seen, reserved = [], set(), set()
    counts = Counter()

    def inspect(rel):
        path = folder/rel
        try:
            img = photo(path, shape)
            text = meta.get(rel, "")
            if not text:
                for side in (path.with_suffix(".txt"), path.with_suffix(".caption")):
                    if side.is_file():
                        text = clean(side.read_text(encoding="utf-8-sig", errors="replace"))
                        if text:
                            break
            # Collapse identical resized views even under unrelated filenames.
            key = hashlib.sha256(img.resize((48, 27)).tobytes()).hexdigest()
            return rel, img, text, key
        except (OSError, ValueError, Image.DecompressionBombError):
            return None

    for i in range(0, len(order), 16):
        chunk = []
        for row in pool.map(inspect, order[i:i+16]):
            if row is None:
                counts["unreadable"] += 1
            elif row[3] in seen:
                counts["duplicate_view"] += 1
            else:
                seen.add(row[3])
                chunk.append(row)
        missing = [img for _, img, text, _ in chunk if not text]
        generated = iter(auto(missing) if missing and c["auto_caption"] else ())
        texts = [text or next(generated, "") for _, _, text, _ in chunk]
        if not texts:
            continue
        keys = [tok([s.lower() for s in texts], max_length=TOKENS, truncation=True)["input_ids"]
                for tok in (t5, judge)]
        for (rel, _, original, key), text, a, b in zip(chunk, texts, *keys, strict=True):
            prompt = caption_key(text)
            ids = (prompt, ("t5", *a), ("judge", *b))
            if not prompt:
                counts["uncaptioned"] += 1
                continue
            if reserved.intersection(ids):
                counts["reserved_prompt"] += 1
                continue
            if len(rows) < 2*c["holdout"]:
                reserved.update(ids)
            rows.append(dict(file=rel, caption=text, view=key, automatic=not original))
            if len(rows) == wanted:
                return rows, dict(counts)
        if i % 512 == 0:
            log(f"Selected {len(rows)}/{wanted} · skipped {dict(counts)}")
    raise ValueError(f"Collected {len(rows)}/{wanted}. Skipped {dict(counts)}. "
                     "Supply more varied image captions, more files or a smaller experiment.")


@torch.inference_mode()
def encode(root, c, pool, rows, skipped, started):
    from diffusers import AutoencoderKL
    from transformers import AutoTokenizer, Dinov2Model, T5EncoderModel

    sizes = {k: np.dtype(dtype).itemsize * int(np.prod(shape)) for k, (dtype, shape) in layouts(c).items()}
    needed = sum(sizes.values())
    free = shutil.disk_usage(root).free
    saved = read(root/"encoding.json") if (root/"encoding.json").exists() else None
    if saved:
        if saved["fingerprint"] != digest(rows) or any((root/(k+".bin")).stat().st_size != s for k, s in sizes.items()):
            raise RuntimeError("Partial feature cache does not match its manifest. Use a fresh run ID.")
    if free < (0 if saved else needed) + 4*2**30:
        raise OSError(f"Cache size {needed/2**30:.2f} GiB plus 4 GiB reserve, {free/2**30:.2f} GiB free.")
    cache = arrays(root, c, "r+" if saved else "w+")
    log(f"Encoding {len(rows)} images · cache {needed/2**30:.2f} GiB")
    if saved:
        revision = {"text": saved["revision"]["text"]}
    else:
        tok = AutoTokenizer.from_pretrained(MODELS["text"])
        text = T5EncoderModel.from_pretrained(MODELS["text"]).eval().to("cuda")
        captions = [r["caption"] for r in rows] + [""]
        for i in range(0, len(captions), 64):
            batch = tok(captions[i:i+64], padding="max_length", truncation=True,
                        max_length=TOKENS, return_tensors="pt").to("cuda")
            h = text(**batch).last_hidden_state.half()
            if not torch.isfinite(h).all():
                raise FloatingPointError("Non-finite text features")
            cache["text"][i:i+len(h)] = h.cpu().numpy()
            cache["length"][i:i+len(h)] = batch.attention_mask.sum(-1).cpu().numpy()
        revision = {"text": getattr(text.config, "_commit_hash", None)}
        del text
        torch.cuda.empty_cache()
    vae = AutoencoderKL.from_pretrained(MODELS["vae"]).eval().to("cuda")
    scale = float(vae.config.scaling_factor)
    start = time.monotonic()
    dual = torch.cuda.device_count() > 1
    teacher_device = torch.device("cuda", 1 if dual else 0)
    log(f"VAE on GPU 0 · vision teacher on GPU {teacher_device.index}")
    teacher = Dinov2Model.from_pretrained(MODELS["vision"]).eval().to(teacher_device)
    revision["vision"] = getattr(teacher.config, "_commit_hash", None)
    mu = torch.tensor([.485, .456, .406], device=teacher_device)[None, :, None, None]
    sd = torch.tensor([.229, .224, .225], device=teacher_device)[None, :, None, None]
    teacher_s = time.monotonic() - start + (saved["teacher_seconds"] if saved else 0.)
    if saved:
        if saved["revision"] != revision or saved["scale"] != scale:
            raise RuntimeError("Model versions changed during encoding. Use a fresh run ID.")
        started -= saved["preparation_seconds"]
    offset = 2*c["holdout"]
    fingerprint = digest(rows)

    def retrieve(r):
        img = photo(Path(c["data"])/r["file"], (c["width"], c["height"]))
        if hashlib.sha256(img.resize((48, 27)).tobytes()).hexdigest() != r["view"]:
            raise ValueError("Source photo changed since the split was created. Use a new run ID.")
        return img

    @torch.inference_mode()
    def features(rgb):
        with torch.cuda.device(teacher_device):
            pixels = rgb.to(teacher_device).permute(0, 3, 1, 2).float()/255
            start = time.monotonic()
            # 10 x 18 DINO patches, pooled to 5 x 9 to keep cache and projector small.
            resized = F.interpolate(pixels, (140, 252), mode="bicubic", antialias=True).clamp(0, 1)
            with torch.autocast("cuda", dtype=torch.float16):
                f = teacher(pixel_values=(resized-mu)/sd).last_hidden_state.float()
            patches = F.adaptive_avg_pool2d(f[:, 1:].transpose(1, 2).reshape(len(rgb), 384, 10, 18), GRID)
            targets = torch.cat((f[:, :1], patches.flatten(2).transpose(1, 2)), 1).half()
            if not torch.isfinite(targets).all():
                raise FloatingPointError("Non-finite teacher features")
            output = targets.cpu().numpy()
            return output, time.monotonic()-start

    def prefetch(index):
        return [pool.submit(retrieve, r) for r in rows[index:index+4]]

    first = saved["next"] if saved else 0
    pending = prefetch(first)
    for i in range(first, len(rows), 4):
        imgs = [future.result() for future in pending]
        rgb = torch.from_numpy(np.stack([np.asarray(p) for p in imgs]))
        aux = pool.submit(features, rgb) if dual and i >= offset else None
        pending = prefetch(i+4)
        pixels = rgb.to("cuda").permute(0, 3, 1, 2).float()/255
        dist = vae.encode(2*pixels-1).latent_dist
        posterior = torch.cat([dist.mean, dist.logvar], dim=1).half()
        if not torch.isfinite(posterior).all():
            raise FloatingPointError("Non-finite VAE features")
        cache["latent"][i:i+len(imgs)] = posterior.cpu().numpy()
        if i < offset:
            cache["reference"][i:i+len(imgs)] = np.stack([np.asarray(p.resize((224, 224), Image.Resampling.BICUBIC))
                                                         for p in imgs])
        else:
            targets, elapsed = aux.result() if aux else features(rgb)
            cache["teacher"][i-offset:i-offset+len(imgs)] = targets
            teacher_s += elapsed
        if i % 128 == 0 or i+4 >= len(rows):
            log(f"Cached {i+len(imgs)}/{len(rows)}")
        paused = (root/"PAUSE").exists()
        if (i+4) % 512 == 0 or paused:
            for item in cache.values():
                item.flush()
            write(root/"encoding.json", dict(next=i+len(imgs), revision=revision, scale=scale,
                  fingerprint=fingerprint, teacher_seconds=teacher_s, preparation_seconds=time.monotonic()-started))
            if paused:
                return
    for item in cache.values():
        item.flush()
    write(root/"ready.json", dict(count=len(rows), skipped=skipped, fingerprint=digest(rows),
          automatic=sum(r["automatic"] for r in rows), cache_bytes=needed, model_revisions=revision,
          teacher_seconds=teacher_s, preparation_seconds=time.monotonic()-started, scale=scale))


if __name__ == "__main__":
    started = time.monotonic()
    root = Path(sys.argv[1])
    c = read(root/"config.json")
    torch.set_num_threads(1)
    with ThreadPoolExecutor(max_workers=min(6, os.cpu_count() or 2)) as pool:
        if (root/"manifest.json").exists():
            rows, skipped = read(root/"manifest.json"), read(root/"skipped.json")
        else:
            rows, skipped = select(c, pool)
            write(root/"skipped.json", skipped)
            write(root/"manifest.json", rows)
        torch.cuda.empty_cache()
        if not (root/"PAUSE").exists():
            encode(root, c, pool, rows, skipped, started)
