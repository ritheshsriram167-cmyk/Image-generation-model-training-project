"""GPU worker: persistent CPU decode/preprocess pool, Florence-2, SD-VAE (encode+decode), T5 FP32->FP16."""
import gc
import hashlib
import io
import math
import os
import struct
import threading
import time
import zlib
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from functools import lru_cache
from pathlib import Path
from typing import Any

import numpy as np
import torch
from PIL import Image, ImageOps

from src.config import image_wh, check_disk, read_json, worker_cpu_count, write_json
from src.data.coordinator import clear_zip_cache, read_raw_bytes
from src.data.shards import claim_work_unit, mark_unit_done, pack_embeddings, save_empty_embedding, save_shard
from src.model.dino import RealDINOv2, TinyDINOv2, laplacian_variance
from src.tiny import TinyCaptioner, TinyTextEncoder, TinyVAE
import re


_OLD_LABEL_KEYS = ("caption", "captions", "medium", "short", "long", "label", "labels", "text", "prompt", "description", "title", "embedded_caption")


def normalize_caption(text: str) -> str:
    text = re.sub(r"<(?:/?s|pad|unk|bos|eos|loc_\d+|poly|quad|od|ocr|/?image|/?ref|docvqa|/?cap|[^<>]*(?:CAPTION|GROUNDING|SEGMENTATION|DETECTION|REGION))>", "", text, flags=re.I)
    text = " ".join(text.split())
    text = re.sub(r"^a (?:photo|photograph|picture) of\s+", "", text, flags=re.I)
    text = re.sub(
        r"^(?:the|this)\s+(?:image|picture|photo|photograph)\s+(?:shows|depicts|features|captures)\s+",
        "",
        text,
        flags=re.I,
    ).strip()
    return text


_ABBREV_RE = re.compile(r"\b(?:Mr|Mrs|Ms|Dr|Prof|St|Jr|Sr|Inc|Fig|a\.m|p\.m|vs|etc|e\.g|i\.e|U\.S|U\.K)\.$", re.I)


def _split_sentences(text: str) -> list[str]:
    parts = [s.strip() for s in re.split(r"(?<=[.!?])\s+", text.strip()) if s.strip()]
    if len(parts) <= 1:
        return parts
    merged: list[str] = []
    for part in parts:
        if merged and _ABBREV_RE.search(merged[-1]):
            merged[-1] = f"{merged[-1]} {part}"
        else:
            merged.append(part)
    return merged


def medium_caption(raw_text: str) -> str:
    """Single medium subject + context caption per image (no short/long tiers)."""
    norm = normalize_caption(raw_text)
    sents = _split_sentences(norm)
    if not sents:
        return norm
    med = sents[0]
    if len(med.split()) < 8 and len(sents) > 1:
        med = f"{sents[0]} {sents[1]}"
    words = med.split()
    if len(words) > 36:
        # Prefer ending at a natural clause boundary before falling back to 36 words.
        prefix = " ".join(words[:36])
        cut = max(prefix.rfind(","), prefix.rfind(";"))
        prefix = (prefix[:cut] if cut >= len(prefix) // 2 else prefix).rstrip(",;:")
        if prefix.count("(") > prefix.count(")"):
            prefix = prefix.rsplit("(", 1)[0].rstrip() or prefix.replace("(", "")
        return re.sub(r"(?:\s+(?:with|in|on|of|at|by|for|from|to|a|an|the|and|or|near|under))+$",
                      "", prefix, flags=re.I).rstrip(",;:")
    return med


def external_caption_ok(text: str) -> bool:
    """Relaxed validator for pre-labeled captions/ImageFolder labels (accepts 1-2 word class tags)."""
    words = re.findall(r"\w+", text.lower())
    if not words or "\ufffd" in text:
        return False
    if re.search(r"\b(\w+)(?:\W+\1){2,}\b", text, re.I):
        return False
    if len(words) >= 6 and max(Counter(zip(words, words[1:], words[2:])).values(), default=0) >= 4:
        return False
    return True


def caption_ok(text: str) -> bool:
    words = re.findall(r"\w+", text.lower())
    if len(words) < 3 or len(set(words)) < 3 or "\ufffd" in text:
        return False
    if re.search(r"\b(\w+)(?:\W+\1){2,}\b", text, re.I):
        return False
    if max(Counter(zip(words, words[1:])).values(), default=0) >= 4:
        return False
    trigrams = Counter(zip(words, words[1:], words[2:]))
    if max(trigrams.values(), default=0) >= 4:
        return False
    return (len(set(words)) / len(words)) >= 0.24


def flippable(text: str) -> bool:
    return not re.search(
        r"""\b(left|right|letters?|words?|text|signs?|writing|written|logos?|labels?|reads?|says?|clock|printed|watermark|typography|font|headlines?|banners?|license plates?|jerseys?|numbers?|numbered|serial|east|west|books?|arrows?|facing|pointing)\b|[“”"]|(?<!\w)[‘\x27].+?[’\x27](?!\w)""",
        text,
        re.I,
    )


def dhash64(im: Image.Image) -> str:
    small = im.convert("L").resize((9, 8), Image.Resampling.LANCZOS).tobytes()
    bits = sum((small[i] > small[i + 1]) << (i - i // 9) for i in range(72) if i % 9 != 8)
    return f"{bits:016x}"


def color_thumb_hex(im: Image.Image) -> str:
    return im.convert("RGB").resize((4, 4), Image.Resampling.BOX).tobytes().hex()


def to_rgb_white(im: Image.Image) -> Image.Image:
    if im.mode == "RGB" and "transparency" not in im.info:
        return im
    if im.mode == "CMYK" and im.info.get("icc_profile"):
        try:
            from PIL import ImageCms
            profile = ImageCms.ImageCmsProfile(io.BytesIO(im.info["icc_profile"]))
            return ImageCms.profileToProfile(im, profile, ImageCms.createProfile("sRGB"), outputMode="RGB")
        except (ImportError, OSError, TypeError, ValueError, RuntimeError):
            pass
    if im.mode in ("I;16", "I;16B", "I;16L", "I;16N"):
        arr = np.asarray(im, dtype=np.float32)
        arr = np.clip(arr / 256.0, 0.0, 255.0).astype(np.uint8)
        return Image.fromarray(arr, mode="L").convert("RGB")
    if im.mode in ("RGBA", "LA", "PA") or (im.mode in ("P", "RGB", "L") and "transparency" in im.info):
        rgba = im.convert("RGBA")
        bg = Image.new("RGBA", rgba.size, (255, 255, 255, 255))
        return Image.alpha_composite(bg, rgba).convert("RGB")
    return im.convert("RGB")


def _encode_png(im: Image.Image) -> bytes:
    im.info.clear()
    buf = io.BytesIO()
    im.save(buf, format="PNG", compress_level=1, optimize=False)
    return buf.getvalue()


def decode_and_crop(item: dict, image_size: int, caption_size: int, max_file_mb: int, *, image_width: int | None = None, preserve_embedded_text: bool = False, need_caption_image: bool = True) -> dict:
    """Decode once and use the same center crop for the caption and training sizes.
    PNG encoding is deferred to the writer thread and performed ONLY for kept val/review images."""
    data, err = read_raw_bytes(item["path"], int(item.get("member", -1)), int(max_file_mb) * 2**20)
    if data is not None and item.get("sha256"):
        if hashlib.sha256(data).hexdigest() != item["sha256"]:
            raise ValueError("Source changed after inventory. Refresh and prepare again.")
    if err is not None or data is None:
        return {"ok": False, "reason": err or "unreadable", "item": item}
    try:
        dest = (image_width or image_size, image_size)
        with Image.open(io.BytesIO(data)) as im:
            if im.format == "JPEG" and not preserve_embedded_text:
                draft_side = max(dest[0], dest[1], caption_size if need_caption_image else 0)
                try:
                    im.draft("RGB", (draft_side, draft_side))
                except (OSError, ValueError, SyntaxError):
                    pass
            im.load()
            embedded_caption = None
            if preserve_embedded_text:
                from src.data.labels import extract_embedded_text
                embedded_caption = extract_embedded_text(im)
            try:
                ImageOps.exif_transpose(im, in_place=True)
            except (OSError, ValueError, SyntaxError, EOFError, TypeError, KeyError, AttributeError, IndexError, struct.error):
                pass
            rgb = to_rgb_white(im)
            w, h = rgb.size
            # The caption and VAE must describe the same region of the frame.
            scale = min(w / dest[0], h / dest[1])
            cw, ch = min(w, max(1, round(dest[0] * scale))), min(h, max(1, round(dest[1] * scale)))
            left, top = (w - cw) // 2, (h - ch) // 2
            crop = rgb.crop((left, top, left + cw, top + ch))
            vae_im = crop.resize(dest, Image.Resampling.LANCZOS) if crop.size != dest else crop
            cap_im = None
            if need_caption_image:
                cap_im = crop if crop is not vae_im else crop.copy()
                cap_im.thumbnail((caption_size, caption_size), Image.Resampling.LANCZOS)
                cap_im.info.clear()
            vae_im.info.clear()
            arr = np.asarray(vae_im, dtype=np.uint8).copy()
            out = {
                "ok": True,
                "item": item,
                "cap_im": cap_im,
                "vae_arr": arr,
                "sharpness": round(laplacian_variance(arr), 2),
                "dhash": dhash64(vae_im),
                "thumb": color_thumb_hex(vae_im),
            }
            if embedded_caption:
                out["embedded_caption"] = embedded_caption
            return out
    except Image.DecompressionBombError:
        return {"ok": False, "reason": "oversize", "item": item}
    except (OSError, ValueError, SyntaxError, EOFError, zlib.error, IndexError, struct.error, OverflowError, NotImplementedError):
        return {"ok": False, "reason": "corrupt", "item": item}


def _is_oom(exc: BaseException) -> bool:
    if isinstance(exc, torch.cuda.OutOfMemoryError):
        return True
    if isinstance(exc, RuntimeError):
        msg = str(exc).lower()
        return "out of memory" in msg or "cublas_status_alloc_failed" in msg
    return False


class RealCaptioner:
    def __init__(self, c: dict, device: torch.device):
        from transformers import AutoProcessor, Florence2ForConditionalGeneration
        name = c["caption"]["model"]
        revision = c["caption"].get("revision")
        self.device = device
        self.task = c["caption"]["task"]
        self.max_new_tokens = int(c["caption"]["max_new_tokens"])
        try:
            self.processor = AutoProcessor.from_pretrained(name, revision=revision, use_fast=True)
        except (TypeError, ValueError, NotImplementedError):
            self.processor = AutoProcessor.from_pretrained(name, revision=revision)
        tok = getattr(self.processor, "tokenizer", None)
        if tok is not None:
            # Batched seq2seq generation requires left padding so prompt context aligns across the batch.
            tok.padding_side = "left"
            if getattr(tok, "pad_token", None) is None and getattr(tok, "eos_token", None) is not None:
                tok.pad_token = tok.eos_token
        self._dtype = torch.float16 if device.type == "cuda" else torch.float32
        net = None
        for attn in ("sdpa", "eager"):
            for dtype_kw in ({"dtype": self._dtype}, {"torch_dtype": self._dtype}):
                try:
                    net = Florence2ForConditionalGeneration.from_pretrained(name, revision=revision, attn_implementation=attn, **dtype_kw)
                    break
                except (TypeError, ValueError, AttributeError, NotImplementedError):
                    continue
            if net is not None:
                break
        if net is None:
            net = Florence2ForConditionalGeneration.from_pretrained(name, revision=revision, torch_dtype=self._dtype, attn_implementation="eager")
        self.net = net.eval().requires_grad_(False).to(device)
        self.base_batch_size, self.batch_size = self._auto_batch(c)

    def _auto_batch(self, c: dict) -> tuple[int, int]:
        raw = c["caption"]["batch_size"]
        if str(raw).isdigit():
            bs = max(1, int(raw))
            return bs, bs
        if self.device.type != "cuda":
            base = 8
        else:
            total_gb = torch.cuda.get_device_properties(self.device).total_memory / 2**30
            base = 48 if total_gb >= 20 else (32 if total_gb >= 12 else 16)
        beams = max(1, int(c["caption"].get("num_beams", 1)))
        return base, max(1, base // beams)

    def preprocess(self, images: list[Image.Image], *, task: str | None = None) -> dict:
        active_task = task or self.task
        inputs = self.processor(text=[active_task] * len(images), images=images, padding=True, return_tensors="pt")
        # Safe on CUDA background decode threads; RuntimeError fallback handles unsupported builds.
        pin = self.device.type == "cuda"
        dtype = getattr(self, "_dtype", torch.float16 if self.device.type == "cuda" else torch.float32)
        out: dict[str, Any] = {
            "_task": active_task,
            "_image_sizes": [tuple(im.size) for im in images],
        }
        for k, v in inputs.items():
            if torch.is_tensor(v):
                t = v.to(dtype) if v.is_floating_point() else v
                if pin and t.device.type == "cpu":
                    try:
                        t = t.pin_memory()
                    except RuntimeError:
                        pass
                out[k] = t
            else:
                out[k] = v
        return out

    @torch.inference_mode()
    def caption_inputs(self, inputs: dict, *, num_beams: int = 1, no_repeat_ngram_size: int = 4) -> list[str]:
        active_task = str(inputs.get("_task") or self.task)
        img_sizes = inputs.get("_image_sizes") or []
        dtype = getattr(self, "_dtype", torch.float16 if self.device.type == "cuda" else torch.float32)
        moved = {
            k: (v.to(self.device, dtype=dtype if v.is_floating_point() else v.dtype, non_blocking=True)
                if torch.is_tensor(v) else v)
            for k, v in inputs.items()
            if not str(k).startswith("_")
        }
        out = self.net.generate(
            **moved,
            max_new_tokens=self.max_new_tokens,
            num_beams=num_beams,
            do_sample=False,
            no_repeat_ngram_size=no_repeat_ngram_size,
            use_cache=True,
        )
        out_cpu = out.cpu()
        post_fn = getattr(self.processor, "post_process_generation", None)
        if callable(post_fn):
            raw_texts = self.processor.batch_decode(out_cpu, skip_special_tokens=False)
            parsed_out: list[str] = []
            for idx, txt in enumerate(raw_texts):
                size = img_sizes[idx] if idx < len(img_sizes) else (1, 1)
                try:
                    parsed = post_fn(txt, task=active_task, image_size=size)
                    if isinstance(parsed, dict):
                        val = parsed.get(active_task)
                        if val is None:
                            val = next((v for v in parsed.values() if isinstance(v, str)), "")
                        parsed_out.append(val if isinstance(val, str) else str(val))
                    else:
                        parsed_out.append(parsed if isinstance(parsed, str) else str(parsed))
                except Exception:
                    parsed_out.append(txt)
            return parsed_out
        return self.processor.batch_decode(out_cpu, skip_special_tokens=True)

    @torch.inference_mode()
    def caption_batch(self, images: list[Image.Image], *, num_beams: int = 1, no_repeat_ngram_size: int = 4,
                      task: str | None = None) -> list[str]:
        return self.caption_inputs(self.preprocess(images, task=task), num_beams=num_beams,
                                   no_repeat_ngram_size=no_repeat_ngram_size)


class RealTextEncoder:
    """Runs T5-small in FP32 with length-sorted batching to avoid padding waste."""

    def __init__(self, c: dict, device: torch.device):
        from transformers import AutoTokenizer, T5EncoderModel
        name = c["text"]["model"]
        self.device = device
        self.max_tokens = int(c["text"]["max_tokens"])
        revision = c["text"].get("revision")
        self.tok = AutoTokenizer.from_pretrained(name, revision=revision)
        self.encoder = T5EncoderModel.from_pretrained(name, revision=revision, use_safetensors=True).eval().requires_grad_(False).to(device)

    def to_device(self, device: torch.device) -> None:
        self.device = device
        self.encoder.to(device)

    def to_cpu(self) -> None:
        self.encoder.cpu()
        self.device = torch.device("cpu")

    @torch.inference_mode()
    def encode(self, texts: list[str]) -> list[torch.Tensor]:
        if not texts:
            return []
        order = sorted(range(len(texts)), key=lambda i: len(texts[i]))
        sorted_texts = [texts[i] for i in order]
        batch = self.tok(sorted_texts, max_length=self.max_tokens, truncation=True, padding=True, return_tensors="pt")
        ids = batch["input_ids"].to(self.device, dtype=torch.long, non_blocking=True)
        mask = batch["attention_mask"].to(self.device, dtype=torch.long, non_blocking=True)
        hidden = self.encoder(input_ids=ids, attention_mask=mask).last_hidden_state.float().cpu()
        lengths = batch["attention_mask"].sum(dim=1).clamp_min(1).tolist()
        out: list[torch.Tensor | None] = [None] * len(texts)
        for pos, orig_idx in enumerate(order):
            out[orig_idx] = hidden[pos, : int(lengths[pos])].contiguous()
        return out  # type: ignore[return-value]

    @torch.inference_mode()
    def encode_padded(self, texts: list[str]) -> tuple[torch.Tensor, torch.Tensor]:
        if not texts:
            dim = int(getattr(self.encoder.config, "d_model", 0) or getattr(self.encoder.config, "hidden_size", 0))
            return (
                torch.empty((0, 0, dim), dtype=torch.float32, device=self.device),
                torch.empty((0, 0), dtype=torch.bool, device=self.device),
            )
        positions = {text: i for i, text in enumerate(dict.fromkeys(texts))}
        batch = self.tok(list(positions), max_length=self.max_tokens, truncation=True, padding=True, return_tensors="pt")
        ids = batch["input_ids"].to(self.device, dtype=torch.long, non_blocking=True)
        attention = batch["attention_mask"].to(self.device, dtype=torch.long, non_blocking=True)
        hidden = self.encoder(input_ids=ids, attention_mask=attention).last_hidden_state.float()
        mask = attention.bool()
        hidden = hidden.masked_fill(~mask.unsqueeze(-1), 0)
        if len(positions) != len(texts):
            order = torch.tensor([positions[text] for text in texts], device=self.device)
            return hidden.index_select(0, order), mask.index_select(0, order)
        return hidden, mask


class RealVAE:
    """SD-VAE wrapper with both FP16-autocast encode (FP32 retry) and FP32 decode."""

    def __init__(self, c: dict, device: torch.device):
        from diffusers import AutoencoderKL
        self.device = device
        self.vae = AutoencoderKL.from_pretrained(c["vae"]["model"], revision=c["vae"].get("revision"), use_safetensors=True).eval().requires_grad_(False).to(device)
        self.config = self.vae.config
        self.batch_size = self._auto_batch(c)

    def _auto_batch(self, c: dict) -> int:
        raw = c["vae"]["batch_size"]
        if str(raw).isdigit():
            return max(1, int(raw))
        if self.device.type != "cuda":
            return 8
        total_gb = torch.cuda.get_device_properties(self.device).total_memory / 2**30
        baseline = 32 if total_gb >= 20 else (24 if total_gb >= 12 else 12)
        return max(1, baseline * 256**2 // max(256**2, math.prod(image_wh(c))))

    def to_device(self, device: torch.device) -> None:
        self.device = device
        self.vae.to(device)

    def to_cpu(self) -> None:
        self.vae.cpu()
        self.device = torch.device("cpu")

    @torch.inference_mode()
    def encode(self, x: torch.Tensor, *, out_dtype: torch.dtype | None = None) -> tuple[torch.Tensor, torch.Tensor]:
        if x.ndim == 4 and x.shape[-1] == 3 and x.shape[1] != 3:
            x = x.to(self.device, non_blocking=True).permute(0, 3, 1, 2).contiguous()
        else:
            x = x.to(self.device, non_blocking=True)
        x = x.float() / 127.5 - 1.0
        if self.device.type == "cuda":
            with torch.autocast("cuda", dtype=torch.float16):
                dist = self.vae.encode(x).latent_dist
                mean, logvar = dist.mean.float(), dist.logvar.float()
            # Single device-to-host finiteness sync instead of two separate .all() checks.
            valid = torch.isfinite(mean).flatten(1).all(1) & torch.isfinite(logvar).flatten(1).all(1)
            failed = (~valid).nonzero(as_tuple=True)[0]
            for idx in failed.split(4) if failed.numel() else ():
                with torch.autocast("cuda", enabled=False):
                    retry = self.vae.encode(x.index_select(0, idx).float()).latent_dist
                mean.index_copy_(0, idx, retry.mean.float())
                logvar.index_copy_(0, idx, retry.logvar.float())
            if out_dtype is not None:
                mean, logvar = mean.to(out_dtype), logvar.to(out_dtype)
            return mean.cpu(), logvar.cpu()
        # Retry FP32 in small micro-batches so a single FP16 NaN never OOMs a large batch on T4.
        means_out, logvars_out = [], []
        for i in range(0, x.shape[0], 4):
            dist = self.vae.encode(x[i : i + 4]).latent_dist
            m_i, lv_i = dist.mean.float(), dist.logvar.float()
            if out_dtype is not None:
                m_i, lv_i = m_i.to(out_dtype), lv_i.to(out_dtype)
            means_out.append(m_i.cpu())
            logvars_out.append(lv_i.cpu())
        return torch.cat(means_out, dim=0), torch.cat(logvars_out, dim=0)

    @torch.inference_mode()
    def decode(self, z: torch.Tensor) -> torch.Tensor:
        """Decode latents (already divided by scaling_factor) strictly in FP32 to prevent T4 FP16 NaNs."""
        with torch.autocast("cuda", enabled=False):
            return self.vae.decode(z.to(self.device, dtype=torch.float32)).sample


class RealTAESD:
    """Optional fast preview decoder (madebyollin/taesd); never used for reference KID/eval."""

    is_taesd = True

    def __init__(self, c: dict, device: torch.device):
        from diffusers import AutoencoderTiny
        name = c.get("sample", {}).get("taesd_model", "madebyollin/taesd")
        revision = c.get("sample", {}).get("taesd_revision")
        self.device = device
        self.taesd = AutoencoderTiny.from_pretrained(name, revision=revision).eval().requires_grad_(False).to(device)
        self.config = type("Cfg", (), {"scaling_factor": 1.0})()

    def to_device(self, device: torch.device) -> None:
        self.device = device
        self.taesd.to(device)

    def to_cpu(self) -> None:
        self.taesd.cpu()
        self.device = torch.device("cpu")

    @torch.inference_mode()
    def decode(self, z: torch.Tensor) -> torch.Tensor:
        # TAESD expects scaled latents directly (per 04_chatgpt-research paired decoder audit).
        with torch.autocast("cuda", enabled=False):
            return self.taesd.decode(z.to(self.device, dtype=torch.float32)).sample


def _shrink_batch(size: int) -> int:
    return max(1, int(size * 0.75)) if size > 1 else 1


def _run_adaptive(items: list, batch_size: int, fn, label: str) -> tuple[list, int]:
    if batch_size < 1:
        raise ValueError(f"{label} requires a positive batch size")
    results = []
    pos = 0
    while pos < len(items):
        chunk = items[pos : pos + batch_size]
        try:
            out = fn(chunk)
            if len(out) != len(chunk):
                raise ValueError(f"{label} returned {len(out)} rows for {len(chunk)} inputs")
            results.extend(out)
            pos += len(chunk)
        except Exception as exc:
            if _is_oom(exc) and len(chunk) > 1:
                batch_size = _shrink_batch(len(chunk))
                if torch.cuda.is_available():
                    gc.collect()
                    torch.cuda.empty_cache()
                print(f"{label} reduced batch to {batch_size} after CUDA OOM", flush=True)
                continue
            raise
    return results, batch_size


def _write_heartbeat(run_dir: Path, worker_id: str, unit_id: str, done: int, total: int, stage: str, **counts) -> None:
    hb_dir = run_dir / "heartbeats"
    hb_dir.mkdir(parents=True, exist_ok=True)
    write_json(hb_dir / f"{worker_id}.json", {
        "attempt": os.getenv("LAB_WORKER_ATTEMPT"),
        "pid": os.getpid(),
        "worker_id": worker_id,
        "unit_id": unit_id,
        "done": done,
        "total": total,
        "stage": stage,
        "ts": time.time(),
        **counts,
    })


@lru_cache(maxsize=4)
def _coordinator_failed(path: Path, identity: tuple) -> bool:
    return bool(read_json(path, {}).get("failed"))


def _should_abort(run_dir: Path, stop_event: threading.Event | None) -> bool:
    if stop_event and stop_event.is_set():
        return True
    if (run_dir / "stop").exists():
        return True
    path = run_dir / "coordinator.json"
    try:
        stat = path.stat()
    except FileNotFoundError:
        return False
    return _coordinator_failed(path, (stat.st_ino, stat.st_mtime_ns, stat.st_size))


def process_unit(
    c: dict,
    run_dir: Path,
    unit: dict,
    captioner,
    vae,
    text_enc,
    decode_pool: ThreadPoolExecutor,
    writer_pool: ThreadPoolExecutor,
    *,
    worker_id: str,
    stop_event: threading.Event | None = None,
    backup_cb=None,
    encode_pool: ThreadPoolExecutor | None = None,
    pre_pool: ThreadPoolExecutor | None = None,
    captioner_factory=None,
    dino=None,
    selection_count: int = 0,
) -> dict:
    if not (run_dir / "scaling_factor.json").exists():
        write_json(run_dir / "scaling_factor.json", {"scaling_factor": float(vae.config.scaling_factor)})
    unit_id = unit["unit_id"]
    items = unit["items"]
    img_width, img_sz = image_wh(c)
    cap_sz = int(c["data"]["caption_image_size"])
    max_mb = int(c["data"]["max_file_mb"])
    flips = bool(c["data"]["flips"])
    beams = int(c["caption"]["num_beams"])
    cap_mode = str(c["caption"].get("mode", "florence")).lower()
    preserve_emb = False if cap_mode == "florence" else bool(c["data"].get("preserve_embedded_text", False))
    split_seed = int(c["data"].get("split_seed", 42))
    val_frac = float(c["data"].get("val_fraction", 0.02))
    # During streaming preparation the coordinator may not yet have finalized all rows.
    coord_doc = read_json(run_dir / "coordinator.json", {}) or {}
    total_est = selection_count or int(
        coord_doc.get("accepted") or coord_doc.get("expected") or coord_doc.get("found") or len(items)
    )
    # Cap excess raw PNG writes on huge runs while retaining safety margin for val + pair samples.
    png_prob = 1.0 if total_est <= 1000 else min(1.0, max(val_frac * 3.0, 500.0 / max(1, total_est)))
    cap_bs = max(1, getattr(captioner, "batch_size", 8)) if captioner is not None else 8
    vae_bs = max(1, getattr(vae, "batch_size", 8))
    min_chunk = 8 if c.get("tiny") else (64 if captioner is None and cap_mode == "external_only" else 32)
    base_chunk = max(cap_bs, vae_bs, min_chunk)
    # Align chunk size to lcm(cap_bs, vae_bs) (capped for VRAM) to eliminate tiny [2]-image tail batches.
    if not c.get("tiny"):
        align = math.lcm(cap_bs, vae_bs) if captioner is not None else vae_bs
        if align <= 128:
            chunk_sz = max(align, ((base_chunk + align - 1) // align) * align)
        else:
            chunk_sz = ((base_chunk + vae_bs - 1) // vae_bs) * vae_bs
        chunk_sz = min(chunk_sz, 128)
    else:
        chunk_sz = base_chunk
    per_batch = chunk_sz * ((3 * img_width * img_sz) if cap_mode == "external_only" else (4 * cap_sz**2 + 3 * img_width * img_sz))
    prefetch_batches = min(max(1, int(c["data"].get("prefetch_batches", 6))),
                           max(1, (512 << 20) // max(1, per_batch)))

    from src.data.labels import clean_external_caption

    def _valid_normalized_ext(raw_val) -> str | None:
        cleaned = clean_external_caption(raw_val)
        if not cleaned:
            return None
        med = medium_caption(cleaned)
        return cleaned if (med and external_caption_ok(med)) else None

    def _item_has_ext_cap(it: dict) -> bool:
        if cap_mode == "florence":
            return False
        return _valid_normalized_ext(it.get("caption")) is not None

    def _entry_ext_cap(entry: dict) -> str | None:
        if cap_mode == "florence":
            return None
        return _valid_normalized_ext(entry["item"].get("caption") or entry.get("embedded_caption"))

    def _ensure_captioner():
        nonlocal captioner, cap_bs, can_overlap_cap
        if captioner is None and captioner_factory is not None:
            captioner = captioner_factory()
            cap_bs = max(1, getattr(captioner, "batch_size", 8))
            can_overlap_cap = hasattr(captioner, "preprocess") and hasattr(captioner, "caption_inputs")
        return captioner

    def _submit_batch(slice_items: list[dict]) -> list:
        return [
            decode_pool.submit(
                decode_and_crop, it, img_sz, cap_sz, max_mb,
                image_width=img_width, preserve_embedded_text=preserve_emb,
                need_caption_image=(cap_mode != "external_only" and not (cap_mode == "auto" and _item_has_ext_cap(it))),
            )
            for it in slice_items
        ]

    def _partition_loaded(loaded_batch: list[dict]) -> list[dict]:
        nonlocal processed, rejected_count
        good_out = []
        for entry in loaded_batch:
            processed += 1
            if not entry["ok"]:
                rejected_count += 1
                meta_rows.append({
                    "id": entry["item"].get("id", ""),
                    "sha256": entry["item"].get("sha256", ""),
                    "source": entry["item"].get("source", ""),
                    "license": entry["item"].get("license", "unknown"),
                    "kept": False,
                    "reason": entry["reason"],
                })
            elif min_sharp > 0.0 and float(entry.get("sharpness", 0.0)) < min_sharp:
                rejected_count += 1
                meta_rows.append({
                    "id": entry["item"].get("id", ""),
                    "sha256": entry["item"].get("sha256", ""),
                    "source": entry["item"].get("source", ""),
                    "license": entry["item"].get("license", "unknown"),
                    "sharpness": entry.get("sharpness", 0.0),
                    "kept": False,
                    "reason": "blurry",
                })
            else:
                good_out.append(entry)
        return good_out

    can_overlap_cap = captioner is not None and hasattr(captioner, "preprocess") and hasattr(captioner, "caption_inputs")

    def _pre_chunks(imgs: list[Image.Image], bs: int) -> list[tuple[list[Image.Image], dict]]:
        return [
            (imgs[i : i + bs], captioner.preprocess(imgs[i : i + bs]))
            for i in range(0, len(imgs), max(1, bs))
        ]

    # Queue up to `prefetch_batches` (default 6) batches concurrently with per-image futures so every CPU core stays busy.
    pending_batches = [
        _submit_batch(items[i : i + chunk_sz])
        for i in range(0, min(len(items), chunk_sz * prefetch_batches), chunk_sz)
    ]
    next_offset = len(pending_batches) * chunk_sz

    kept_means, kept_logvars = [], []
    kept_fmeans, kept_flogvars = [], []
    kept_dino_patch, kept_dino_cls = [], []
    kept_flip_dino_patch, kept_flip_dino_cls = [], []
    kept_flip_ok = []
    med_seqs = []
    min_sharp = float(c["data"].get("min_sharpness", 0.0))
    kept_png_jobs: list[tuple[str, np.ndarray]] = []
    meta_rows = []
    preview_dir = run_dir / "candidates"
    preview_dir.mkdir(parents=True, exist_ok=True)
    processed = kept_count = rejected_count = 0
    item_timeout = c["server"]["heartbeat_timeout_seconds"]

    def _prepare_batch(futures, bs):
        deadline = time.monotonic() + item_timeout
        decoded = [f.result(timeout=max(0., deadline-time.monotonic())) for f in futures]
        if can_overlap_cap and cap_mode != "external_only":
            images = [
                r["cap_im"] for r in decoded
                if r["ok"]
                and (min_sharp <= 0 or float(r.get("sharpness", 0)) >= min_sharp)
                and (cap_mode == "hybrid" or _entry_ext_cap(r) is None)
            ]
            if images:
                return decoded, _pre_chunks(images, bs)
        return decoded, None

    def _queue_next(active_pre_pool):
        nonlocal next_offset
        if not pending_batches:
            return None
        batch = pending_batches.pop(0)
        if next_offset < len(items):
            pending_batches.append(_submit_batch(items[next_offset:next_offset+chunk_sz]))
            next_offset += chunk_sz
        return active_pre_pool.submit(_prepare_batch, batch, cap_bs)

    last_report = {}
    def report(stage, finished, **counts):
        now = time.monotonic()
        if finished < len(items) and stage in last_report and now - last_report[stage] < .5:
            return
        last_report[stage] = now
        _write_heartbeat(run_dir,worker_id,unit_id,finished,len(items),stage,
                         kept=kept_count,rejected=rejected_count,**counts)

    from contextlib import nullcontext
    pre_ctx = nullcontext(pre_pool) if pre_pool is not None else ThreadPoolExecutor(1)
    with pre_ctx as active_pre_pool:
        cur_pre_fut = _queue_next(active_pre_pool)
        try:
            while cur_pre_fut is not None:
                if _should_abort(run_dir,stop_event):
                    raise InterruptedError("Worker aborted cleanly.")
                try:
                    check_disk(c, run_dir)
                except OSError:
                    (run_dir / "disk_full").touch()
                    raise
                before = processed
                report("decoding",before)
                loaded, pre_pairs = cur_pre_fut.result(timeout=item_timeout)
                cur_pre_fut = _queue_next(active_pre_pool)
                good = _partition_loaded(loaded)
                if not good:
                    report("encoding",processed,captioned=processed)
                    continue
                if _should_abort(run_dir,stop_event):
                    raise InterruptedError("Worker aborted cleanly.")
                report("captioning",before,decoded=processed)
                ext_caps = [_entry_ext_cap(g) for g in good]
                need_florence_idxs = [
                    i for i, ec in enumerate(ext_caps)
                    if (cap_mode == "florence") or (cap_mode == "hybrid") or (cap_mode == "auto" and ec is None)
                ]
                florence_by_idx: dict[int, str] = {}
                if need_florence_idxs:
                    active_cap = _ensure_captioner()
                    if active_cap is None:
                        raise RuntimeError("Florence-2 captioner unavailable for unlabeled images.")
                    f_imgs = [good[i]["cap_im"] for i in need_florence_idxs]
                    raw_caps = []
                    if pre_pairs is not None and len(f_imgs) == sum(len(ci) for ci, _ in pre_pairs):
                        hit_oom = False
                        stale_batch = False
                        for chunk_imgs, chunk_inputs in pre_pairs:
                            if len(chunk_imgs) > cap_bs:
                                stale_batch = True
                                break
                            try:
                                raw_caps.extend(active_cap.caption_inputs(chunk_inputs, num_beams=beams))
                            except Exception as exc:
                                if _is_oom(exc) and len(chunk_imgs) > 1:
                                    hit_oom = True
                                    break
                                raise
                        if hit_oom or stale_batch:
                            if torch.cuda.is_available() and hit_oom:
                                gc.collect()
                                torch.cuda.empty_cache()
                            done_n = len(raw_caps)
                            if hit_oom:
                                cap_bs = _shrink_batch(max(1, min(cap_bs, len(chunk_imgs))))
                            tail_caps, cap_bs = _run_adaptive(
                                f_imgs[done_n:], cap_bs,
                                lambda imgs: active_cap.caption_batch(imgs, num_beams=beams),
                                "Captioner",
                            )
                            raw_caps.extend(tail_caps)
                            active_cap.batch_size = cap_bs
                    else:
                        raw_caps, cap_bs = _run_adaptive(
                            f_imgs, cap_bs,
                            lambda imgs: active_cap.caption_batch(imgs, num_beams=beams),
                            "Captioner",
                        )
                        active_cap.batch_size = cap_bs
                    for idx_local, orig_i in enumerate(need_florence_idxs):
                        florence_by_idx[orig_i] = raw_caps[idx_local]

                valid_entries = []
                for gi, (entry, ext_c) in enumerate(zip(good, ext_caps, strict=True)):
                    if cap_mode == "external_only" and ext_c is None:
                        rejected_count += 1
                        meta_rows.append({
                            "id": entry["item"]["id"], "sha256": entry["item"]["sha256"],
                            "source": entry["item"]["source"], "license": entry["item"]["license"],
                            "kept": False, "reason": "missing_external_caption",
                        })
                        continue
                    used_external = (cap_mode in ("auto", "external_only") and ext_c is not None)
                    raw = ext_c if used_external else florence_by_idx.get(gi, ext_c or "")
                    med_cap = medium_caption(raw)
                    is_valid = external_caption_ok(med_cap) if used_external else caption_ok(med_cap)
                    if not is_valid:
                        rejected_count += 1
                        meta_rows.append({
                            "id": entry["item"]["id"],
                            "sha256": entry["item"]["sha256"],
                            "source": entry["item"]["source"],
                            "license": entry["item"]["license"],
                            "kept": False,
                            "reason": "bad_caption",
                        })
                    else:
                        flip_ok = flippable(med_cap)
                        valid_entries.append((entry, med_cap, flip_ok))

                if valid_entries:
                    def _pick_batch(tensor: torch.Tensor, idxs: list[int]) -> torch.Tensor:
                        # Contiguous slice keeps pinned-memory DMA intact (avoid pageable fancy-index copy).
                        if idxs and len(idxs) == (idxs[-1] - idxs[0] + 1) and all(idxs[k] == idxs[0] + k for k in range(len(idxs))):
                            return tensor[idxs[0] : idxs[-1] + 1]
                        return tensor[idxs]

                    def _encode_vae(tensor: torch.Tensor, idxs: list[int]):
                        batch_t = _pick_batch(tensor, idxs)
                        if isinstance(vae, RealVAE):
                            return vae.encode(batch_t, out_dtype=torch.float16)
                        return vae.encode(batch_t)

                    report("image_encoding",before,decoded=processed,captioned=processed)
                    arr = np.stack([e["vae_arr"] for e, _, _ in valid_entries])
                    x = torch.from_numpy(arr).permute(0, 3, 1, 2).contiguous()
                    if torch.cuda.is_available() and not c.get("tiny"):
                        x = x.pin_memory()
                    vae_out, vae_bs = _run_adaptive(
                        list(range(len(valid_entries))),
                        vae_bs,
                        lambda idxs: list(zip(*_encode_vae(x, idxs))),
                        "VAE",
                    )
                    vae.batch_size = vae_bs
                    means = [m.to(torch.float16) for m, _ in vae_out]
                    logvars = [lv.to(torch.float16) for _, lv in vae_out]

                    # Encode flipped latents ONLY for flip_ok rows (aligned per index; pre-encoding RGB flip per K4!).
                    flip_map: dict[int, tuple[torch.Tensor, torch.Tensor]] = {}
                    flip_indices: list[int] = []
                    fx = None
                    if flips:
                        flip_indices = [i for i, (_, _, f_ok) in enumerate(valid_entries) if f_ok]
                        if flip_indices:
                            fx = x[flip_indices].flip(-1)
                            if torch.cuda.is_available() and not c.get("tiny"):
                                fx = fx.pin_memory()
                            f_out, vae_bs = _run_adaptive(
                                list(range(len(flip_indices))),
                                vae_bs,
                                lambda idxs: list(zip(*_encode_vae(fx, idxs))),
                                "VAE-flip",
                            )
                            vae.batch_size = vae_bs
                            for local_k, orig_k in enumerate(flip_indices):
                                fm, flv = f_out[local_k]
                                flip_map[orig_k] = (fm.to(torch.float16), flv.to(torch.float16))

                    # Adaptive length-sorted, deduplicated T5 encoding for the single medium label per image.
                    med_texts = [med for _, med, _ in valid_entries]
                    t5_bs = getattr(text_enc, "safe_batch", max(64, chunk_sz))
                    report("text_encoding",before,decoded=processed,captioned=processed,latents=processed)
                    unique = list(dict.fromkeys(med_texts))
                    if c["text"].get("length_buckets"):
                        unique.sort(key=len)
                    packed, text_enc.safe_batch = _run_adaptive(unique,t5_bs,text_enc.encode,"T5")
                    by_text = dict(zip(unique,packed,strict=True))
                    med_embs = [by_text[t] for t in med_texts]

                    dino_patches = dino_clss = None
                    flip_dino_map: dict[int, tuple[torch.Tensor, torch.Tensor]] = {}
                    if dino is not None:
                        report("dino",before,decoded=processed,captioned=processed,latents=processed,text_encoded=processed)
                        raw_dbs = c.get("dino", {}).get("batch_size", "auto")
                        default_dbs = int(raw_dbs) if str(raw_dbs).isdigit() else (32 if (torch.cuda.is_available() and not c.get("tiny")) else 16)
                        d_bs = getattr(dino, "safe_batch", default_dbs)
                        d_out, d_bs = _run_adaptive(
                            list(range(len(valid_entries))),
                            max(1, d_bs),
                            lambda idxs: list(zip(*dino.extract(_pick_batch(x, idxs)))),
                            "DINOv2",
                        )
                        dino.safe_batch = d_bs
                        dino_patches = [p.to(torch.float16).cpu() for p, _ in d_out]
                        dino_clss = [cls.to(torch.float16).cpu() for _, cls in d_out]
                        if flips and flip_indices and fx is not None:
                            fd_out, d_bs = _run_adaptive(
                                list(range(len(flip_indices))),
                                max(1, d_bs),
                                lambda idxs: list(zip(*dino.extract(_pick_batch(fx, idxs)))),
                                "DINOv2-flip",
                            )
                            dino.safe_batch = d_bs
                            for local_k, orig_k in enumerate(flip_indices):
                                fp, fcls = fd_out[local_k]
                                flip_dino_map[orig_k] = (fp.to(torch.float16).cpu(), fcls.to(torch.float16).cpu())

                    for idx, (entry, med, f_ok) in enumerate(valid_entries):
                        m, lv = means[idx], logvars[idx]
                        me = med_embs[idx]
                        if not (torch.isfinite(m).all() and torch.isfinite(lv).all()):
                            rejected_count += 1
                            meta_rows.append({
                                "id": entry["item"]["id"], "sha256": entry["item"]["sha256"],
                                "source": entry["item"]["source"], "license": entry["item"]["license"],
                                "kept": False, "reason": "non_finite_latent",
                            })
                            continue
                        me16 = me.to(torch.float16)
                        if not torch.isfinite(me16).all():
                            rejected_count += 1
                            meta_rows.append({
                                "id": entry["item"]["id"], "sha256": entry["item"]["sha256"],
                                "source": entry["item"]["source"], "license": entry["item"]["license"],
                                "kept": False, "reason": "non_finite_text",
                            })
                            continue
                        fm, flv = m, lv
                        if flips and idx in flip_map:
                            cand_fm, cand_flv = flip_map[idx]
                            if torch.isfinite(cand_fm).all() and torch.isfinite(cand_flv).all():
                                fm, flv = cand_fm, cand_flv
                            else:
                                f_ok = False
                        if dino is not None and dino_patches is not None and dino_clss is not None:
                            dp, dcls = dino_patches[idx], dino_clss[idx]
                            if not (torch.isfinite(dp).all() and torch.isfinite(dcls).all()):
                                rejected_count += 1
                                meta_rows.append({
                                    "id": entry["item"]["id"], "sha256": entry["item"]["sha256"],
                                    "source": entry["item"]["source"], "license": entry["item"]["license"],
                                    "kept": False, "reason": "non_finite_dino",
                                })
                                continue
                            fdp, fdcls = dp, dcls
                            if flips and f_ok and (idx not in flip_map or idx not in flip_dino_map):
                                f_ok = False
                                fm, flv = m, lv
                            if flips and f_ok:
                                cand_fdp, cand_fdcls = flip_dino_map[idx]
                                if torch.isfinite(cand_fdp).all() and torch.isfinite(cand_fdcls).all():
                                    fdp, fdcls = cand_fdp, cand_fdcls
                                else:
                                    f_ok = False
                                    fm, flv = m, lv
                        kept_means.append(m)
                        kept_logvars.append(lv)
                        if flips:
                            kept_fmeans.append(fm)
                            kept_flogvars.append(flv)
                        if dino is not None and dino_patches is not None and dino_clss is not None:
                            kept_dino_patch.append(dino_patches[idx])
                            kept_dino_cls.append(dino_clss[idx])
                            if flips:
                                kept_flip_dino_patch.append(fdp)
                                kept_flip_dino_cls.append(fdcls)
                        kept_flip_ok.append(f_ok)
                        med_seqs.append(me16)
                        img_id = entry["item"]["id"]
                        # Write candidate PNGs only for deterministic val split + bounded review sample
                        # (avoids writing 100% of raw PNGs on huge datasets).
                        if png_prob >= 1.0:
                            kept_png_jobs.append((img_id, entry["vae_arr"]))
                        else:
                            hv = int.from_bytes(hashlib.sha256(f"{split_seed}:{entry['item']['sha256']}".encode("utf8")).digest()[:4], "big") / (2**32)
                            if hv <= png_prob:
                                kept_png_jobs.append((img_id, entry["vae_arr"]))
                        meta_row = {
                            "id": img_id,
                            "sha256": entry["item"]["sha256"],
                            "source": entry["item"]["source"],
                            "license": entry["item"]["license"],
                            "dhash": entry["dhash"],
                            "thumb": entry["thumb"],
                            "sharpness": entry.get("sharpness", 0.0),
                            "caption": med,
                            "medium": med,
                            "label_source": "external" if used_external else "florence_fresh",
                            "flip_ok": f_ok,
                            "kept": True,
                            "row": kept_count,
                        }
                        if cap_mode == "florence" and any(entry["item"].get(k) for k in _OLD_LABEL_KEYS):
                            meta_row["replaced_old_label"] = True
                        meta_rows.append(meta_row)
                        kept_count += 1

                report("encoding",processed,decoded=processed,captioned=processed,latents=processed)
                del loaded, good, pre_pairs, valid_entries
        finally:
            if cur_pre_fut is not None:
                cur_pre_fut.cancel()
            for batch_futs in pending_batches:
                for fut in batch_futs:
                    fut.cancel()

    tensors: dict[str, torch.Tensor] = {}
    if kept_count > 0:
        med_emb, med_off = pack_embeddings(med_seqs)
        tensors = {
            "mean": torch.stack(kept_means, dim=0).contiguous(),
            "logvar": torch.stack(kept_logvars, dim=0).contiguous(),
            "flip_ok": torch.tensor(kept_flip_ok, dtype=torch.bool),
            "med_emb": med_emb,
            "med_off": med_off,
        }
        if flips and len(kept_fmeans) == len(kept_means):
            tensors["flip_mean"] = torch.stack(kept_fmeans, dim=0).contiguous()
            tensors["flip_logvar"] = torch.stack(kept_flogvars, dim=0).contiguous()
        if dino is not None and kept_dino_patch:
            tensors["dino_patch"] = torch.stack(kept_dino_patch, dim=0).contiguous()
            tensors["dino_cls"] = torch.stack(kept_dino_cls, dim=0).contiguous()
            if flips and len(kept_flip_dino_patch) == len(kept_dino_patch):
                tensors["flip_dino_patch"] = torch.stack(kept_flip_dino_patch, dim=0).contiguous()
                tensors["flip_dino_cls"] = torch.stack(kept_flip_dino_cls, dim=0).contiguous()

    def _write_one_png(job: tuple[str, np.ndarray]) -> None:
        img_id, arr_uint8 = job
        png_bytes = _encode_png(Image.fromarray(arr_uint8))
        dst = preview_dir / f"{img_id}.png"
        tmp = dst.with_name(f"{dst.name}.{os.getpid()}.{threading.get_ident()}.part")
        try:
            tmp.write_bytes(png_bytes)
            tmp.replace(dst)
        except BaseException:
            tmp.unlink(missing_ok=True)
            raise

    def _finish_write():
        # Defer PNG compression exclusively to kept images, parallelized across encode_pool when supplied.
        writer_id = "writer-"+unit_id
        _write_heartbeat(run_dir,writer_id,unit_id,0,len(kept_png_jobs),"writing",processed=len(items))
        if encode_pool is not None and len(kept_png_jobs) > 1:
            futs = [encode_pool.submit(_write_one_png, job) for job in kept_png_jobs]
            for index, fut in enumerate(futs, 1):
                fut.result(timeout=item_timeout)
                if index % 32 == 0 or index == len(futs):
                    _write_heartbeat(run_dir, writer_id, unit_id, index, len(kept_png_jobs), "writing",processed=len(items))
        else:
            for index, job in enumerate(kept_png_jobs, 1):
                _write_one_png(job)
                if index % 32 == 0 or index == len(kept_png_jobs):
                    _write_heartbeat(run_dir, writer_id, unit_id, index, len(kept_png_jobs), "writing",processed=len(items))
        shard_path, meta_path = save_shard(run_dir, unit_id, tensors, meta_rows)
        summary = {
            "unit_id": unit_id,
            "kept": kept_count,
            "rejected": rejected_count,
            "shard": shard_path.name if tensors else None,
            "meta": meta_path.name,
            "sha256s": [it.get("sha256", "") for it in items if it.get("sha256")],
            "completed_at": time.time(),
        }
        summary["worker_id"] = worker_id
        mark_unit_done(run_dir, unit_id, summary)
        hb_path = run_dir / "heartbeats" / f"{writer_id}.json"
        _write_heartbeat(run_dir, writer_id, unit_id, len(kept_png_jobs), len(kept_png_jobs), "finished")
        try:
            hb_path.unlink(missing_ok=True)
        except OSError:
            pass
        for item in items:
            if item.get("hf_temp"):
                raw = Path(item["path"]).resolve()
                if raw.is_relative_to((run_dir / "hf_raw").resolve()):
                    raw.unlink(missing_ok=True)
        if backup_cb:
            backup_cb(shard_path, meta_path)
        return summary

    future = writer_pool.submit(_finish_write)
    return {
        "future": future, "unit_id": unit_id, "kept": kept_count,
        "rejected": rejected_count, "captioner": captioner,
    }


class _WorkerPool(ThreadPoolExecutor):
    def __exit__(self, exc_type, exc, tb):
        self.shutdown(wait=True, cancel_futures=exc_type is not None)
        return False


def run_worker(
    c: dict,
    run_dir: Path,
    *,
    gpu_index: int | None = None,
    stop_event: threading.Event | None = None,
    backup_cb=None,
) -> dict:
    """Continuously drain shared work units with persistent decode & writer thread pools."""
    use_tiny = bool(c.get("tiny"))
    if gpu_index is not None and torch.cuda.is_available() and not use_tiny:
        torch.cuda.set_device(gpu_index)
        torch.backends.cudnn.benchmark = False
        device = torch.device("cuda", gpu_index)
        worker_id = f"gpu{gpu_index}"
    else:
        device = torch.device("cpu")
        worker_id = "cpu0"

    _write_heartbeat(run_dir, worker_id, "", 0, 0, "initializing")
    want_dino = bool(c.get("dino", {}).get("cache_features") or c["train"].get("repa_weight", 0) > 0)
    cap_mode = str(c["caption"].get("mode", "florence")).lower()
    dino = None
    captioner = None
    gpus = 1
    if use_tiny:
        captioner_factory = lambda: TinyCaptioner(c, device)
        if cap_mode in ("florence", "hybrid"):
            captioner = captioner_factory()
        vae = TinyVAE(c, device)
        text_enc = TinyTextEncoder(c, device)
        if want_dino:
            dino = TinyDINOv2(c, device)
        num_loaders = 2
        num_encoders = 2
    else:
        def captioner_factory():
            _write_heartbeat(run_dir, worker_id, "", 0, 3, "loading_captioner")
            return RealCaptioner(c, device)
        if cap_mode in ("florence", "hybrid"):
            captioner = captioner_factory()
        _write_heartbeat(run_dir,worker_id,"",1,3,"loading_vae")
        vae = RealVAE(c, device)
        _write_heartbeat(run_dir,worker_id,"",2,3,"loading_text_encoder")
        text_enc = RealTextEncoder(c, device)
        if want_dino:
            _write_heartbeat(run_dir,worker_id,"",3,4,"loading_dino")
            dino = RealDINOv2(c, device)
        gpus = max(1, torch.cuda.device_count()) if torch.cuda.is_available() else 1
        # Bound reader/encoder thread counts so 2x GPU workers do not oversubscribe 4-vCPU Kaggle VMs.
        cores = max(1, worker_cpu_count() // gpus)
        num_loaders = min(12, max(4, cores * 3))
        num_encoders = min(4, max(2, cores))
        if device.type == "cuda":
            torch.set_num_threads(max(1, cores))
    # Persist VAE scaling_factor once so DDP rank 1 never needs to load SD-VAE during normal training.
    sf_path = run_dir / "scaling_factor.json"
    if not sf_path.is_file():
        write_json(sf_path, {"scaling_factor": float(vae.config.scaling_factor)})

    empty_path = run_dir / "empty_text.safetensors"
    if not empty_path.is_file():
        save_empty_embedding(run_dir, text_enc.encode([""])[0])

    next_idle_heartbeat = 0.0
    pending_writes = []
    totals = {"worker_id": worker_id, "units": 0, "kept": 0, "rejected": 0}
    try:
        selection_count = int(
            (read_json(run_dir / "confirmed.json", {}) or {}).get("count")
            or (read_json(run_dir / "expected_count.json", {}) or {}).get("count")
            or 0
        )
        # Writers may wait for encoders. Unwind their pools in dependency order.
        with (_WorkerPool(num_loaders) as decode_pool,
              _WorkerPool(num_encoders) as encode_pool,
              _WorkerPool(2) as pre_pool,
              _WorkerPool(1) as writer_pool):
            while True:
                if _should_abort(run_dir, stop_event):
                    break
                try:
                    check_disk(c, run_dir)
                except OSError:
                    # Pause cleanly instead of triggering generic crash retries.
                    (run_dir / "disk_full").touch()
                    raise
                unit = claim_work_unit(run_dir, worker_id, preferred_gpu=gpu_index)
                if unit is None:
                    coord = read_json(run_dir / "coordinator.json", {})
                    if coord.get("failed"):
                        raise RuntimeError(f"Coordinator failed: {coord.get('error', 'unknown')}")
                    if coord.get("complete"):
                        # Re-check once after observing complete=True to close TOCTOU window on final unit.
                        unit = claim_work_unit(run_dir, worker_id, preferred_gpu=gpu_index)
                        if unit is None:
                            break
                    else:
                        if time.monotonic() >= next_idle_heartbeat:
                            _write_heartbeat(run_dir, worker_id, "", 0, 0, "waiting_for_unit")
                            next_idle_heartbeat = time.monotonic() + c["server"].get("heartbeat_seconds",8)
                        time.sleep(0.05)
                        continue
                next_idle_heartbeat = 0.0
                _write_heartbeat(run_dir, worker_id, unit["unit_id"], 0, len(unit["items"]), "processing")
                res = process_unit(
                    c, run_dir, unit, captioner, vae, text_enc, decode_pool, writer_pool,
                    worker_id=worker_id, stop_event=stop_event, backup_cb=backup_cb,
                    encode_pool=encode_pool, pre_pool=pre_pool, selection_count=selection_count,
                    captioner_factory=(None if cap_mode == "external_only" else captioner_factory),
                    dino=dino,
                )
                # Persist lazily-loaded Florence-2 across units so auto mode never reloads it on every unit!
                if res.get("captioner") is not None:
                    captioner = res["captioner"]
                pending_writes.append(res["future"])
                totals["units"] += 1
                totals["kept"] += res["kept"]
                totals["rejected"] += res["rejected"]
                # Surface completed writer errors eagerly without stalling on in-flight writes.
                still_pending = []
                for fut in pending_writes:
                    if fut.done():
                        fut.result(timeout=c["server"]["heartbeat_timeout_seconds"])
                    else:
                        still_pending.append(fut)
                pending_writes = still_pending
                while len(pending_writes) >= 2:
                    pending_writes.pop(0).result(timeout=c["server"]["heartbeat_timeout_seconds"])
            for fut in pending_writes:
                fut.result(timeout=c["server"]["heartbeat_timeout_seconds"])
        _write_heartbeat(run_dir,worker_id,"",0,0,"finished")
        return totals
    finally:
        for fut in pending_writes:
            fut.cancel()
        from src.data.coordinator import close_all_zip_caches
        close_all_zip_caches()
        del captioner, vae, text_enc, dino
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()


def compare_beams(c: dict, run_dir: Path, limit: int = 200, *, bench_ngram: bool = False) -> dict:
    """Chunked comparison of greedy vs beam search (and optional no_repeat_ngram_size 4 vs 0)."""
    import random
    seed = c["data"]["sample_seed"]
    settings = c["data"]
    # Reuse exactly the same distinct items across modes. Avoid retaining source pixels in backups.
    manifest = read_json(run_dir/"manifest.json",{})
    ids = {item["id"] for split in ("train_items","val_items") for item in manifest.get(split,[])}
    rng = random.Random(seed)
    ledgers = sorted((run_dir / "units/expected").glob("*.json"))
    rng.shuffle(ledgers)
    def selected_rows():
        for ledger in ledgers:
            items = read_json(ledger)["items"]
            rng.shuffle(items)
            for row in items:
                if row["id"] in ids and not row.get("hf_temp"):
                    yield row
    images = []
    img_width, img_height = image_wh(c)
    try:
        for item in selected_rows():
            if len(images) >= limit:
                break
            rec = decode_and_crop(item, img_height, settings["caption_image_size"], settings["max_file_mb"], image_width=img_width)
            if rec["ok"]:
                images.append(rec["cap_im"])
    finally:
        clear_zip_cache()
    source = "original_crops"
    if not images:
        source = "preview_fallback"
        pool = [p for folder in ("candidates","val_images","pairs") for p in (run_dir/folder).glob("*.png")]
        candidates = sorted({p.stem:p for p in pool}.values())
        random.Random(seed).shuffle(candidates)
        for p in candidates[:limit]:
            with Image.open(p) as im:
                images.append(im.convert("RGB").copy())
    if not images:
        raise ValueError("No images available for beam comparison.")
    device = torch.device("cuda", 0) if torch.cuda.is_available() and not c.get("tiny") else torch.device("cpu")
    cap = TinyCaptioner(c, device) if c.get("tiny") else RealCaptioner(c, device)
    base_bs = max(1, getattr(cap, "base_batch_size", getattr(cap, "batch_size", 8)))

    def _run_mode(beams: int, ngram: int) -> dict:
        t0 = time.monotonic()
        texts = []
        step_bs = max(1, base_bs // max(1, beams))
        def generate(chunk):
            try:
                return cap.caption_batch(chunk, num_beams=beams, no_repeat_ngram_size=ngram)
            except TypeError as exc:
                if "no_repeat_ngram_size" not in str(exc):
                    raise
                return cap.caption_batch(chunk, num_beams=beams)
        raw, _ = _run_adaptive(images, step_bs, generate, "caption benchmark")
        texts = [normalize_caption(text) for text in raw]
        elapsed = time.monotonic() - t0
        ok = sum(1 for s in texts if caption_ok(s))
        avg_words = sum(len(s.split()) for s in texts) / max(1, len(texts))
        return {
            "images": len(texts), "source": source, "seed":seed,
            "seconds": round(elapsed, 3),
            "images_per_sec": round(len(texts) / max(elapsed, 1e-6), 2),
            "valid_captions": ok,
            "avg_words": round(avg_words, 2),
            "samples": texts[:5],
        }

    try:
        report = {
            "beams_1_ngram_4": _run_mode(1, 4),
            "beams_3_ngram_4": _run_mode(3, 4),
        }
        if bench_ngram:
            report["beams_1_ngram_0"] = _run_mode(1, 0)
        return report
    finally:
        del cap
        images.clear()
        if device.type == "cuda":
            gc.collect()
            torch.cuda.empty_cache()
