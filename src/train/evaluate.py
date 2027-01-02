"""Rank-split validation MSE, sample generation, SigLIP scoring, and compact-feature KID metric."""
import math
import time
from pathlib import Path
from typing import Callable

import numpy as np
import torch
import torch.distributed as dist
from PIL import Image

from src.config import image_wh, latent_hw, read_json, write_json
from src.data.shards import ShardStore
from src.metrics import compute_cqi, compute_latent_cqi
from src.model.dino import RealDINOv2, TinyDINOv2, laplacian_variance
from src.model.flow import validation_velocity_mse, sd3_time_shift
from src.model.sample import decode_latents, generate_images, image_to_data_url, sample_latents


def _sample_batch(c, maximum):
    w, h = image_wh(c)
    return max(1, maximum * 256**2 // max(256**2, w * h))


def _polynomial_kid(x: torch.Tensor, y: torch.Tensor) -> float:
    x, y = x.double(), y.double()
    if len(x) < 2 or len(y) < 2:
        return float("nan")

    def k(a, b):
        return (a @ b.T / max(1, a.shape[1]) + 1.0).pow(3)

    def off(mat):
        return (mat.sum() - mat.trace()) / (len(mat) * (len(mat) - 1))

    return float((off(k(x, x)) + off(k(y, y)) - 2.0 * k(x, y).mean()).item())


def _maybe_empty_cache(device: torch.device, min_free_gb: float = 0.5) -> None:
    if device.type != "cuda" or not torch.cuda.is_available():
        return
    try:
        free, _total = torch.cuda.mem_get_info(device)
        if free < min_free_gb * (2**30):
            torch.cuda.empty_cache()
    except Exception:
        torch.cuda.empty_cache()


def _move_to(obj, device: torch.device) -> None:
    if obj is None:
        return
    if hasattr(obj, "to_device"):
        obj.to_device(device)


def _move_cpu(obj) -> None:
    if obj is None:
        return
    if hasattr(obj, "to_cpu"):
        obj.to_cpu()


class Evaluator:
    def __init__(
        self,
        c: dict,
        text_enc,
        vae,
        device: torch.device,
        *,
        rank: int = 0,
        world: int = 1,
        scaling_factor: float | None = None,
    ):
        self.c = c
        self.text_enc = text_enc
        self.vae = vae
        self.device = device
        self.rank = rank
        self.world = world
        if scaling_factor is not None:
            self.scaling_factor = float(scaling_factor)
        elif vae is not None:
            self.scaling_factor = float(vae.config.scaling_factor)
        else:
            self.scaling_factor = 0.5 if c.get("tiny") else 0.18215
        self.scorer = None
        self.processor = None
        self.taesd = None
        self.inception = None
        self.inc_transform = None
        self._real_cache = {}
        self.kid_count = 0
        self.kid_backend = "tiny_pixels" if c.get("tiny") else None

    def _sync_error(self, err: Exception | None) -> str | None:
        """Keep DDP collectives symmetric: if any rank fails, all ranks observe the failure."""
        if self.world <= 1 or not dist.is_initialized():
            if err is not None:
                raise err
            return None
        code = 2 if isinstance(err, InterruptedError) else (1 if err is not None else 0)
        flag = torch.tensor([code], device=self.device, dtype=torch.int32)
        dist.all_reduce(flag, op=dist.ReduceOp.MAX)
        max_code = int(flag.item())
        if max_code == 0:
            return None
        msg_list = [f"rank {self.rank}: {type(err).__name__}: {err}" if err is not None else ""]
        gathered: list[str] = [""] * self.world
        dist.all_gather_object(gathered, msg_list[0])
        joined = " | ".join(m for m in gathered if m) or "peer evaluation error"
        if max_code == 2:
            raise InterruptedError(joined)
        return joined

    @torch.no_grad()
    def validation_loss(self, net, store: ShardStore, manifest: dict, *, heartbeat_cb=None) -> float | None:
        val_items = manifest.get("val_items", [])[: int(self.c["score"]["val_images"])]
        if not val_items:
            return None
        my_items = val_items[self.rank :: self.world]
        seed = int(self.c["score"]["seed"])
        total = torch.zeros(2, device=self.device, dtype=torch.float64)
        err: Exception | None = None
        was_training = net.training
        net.eval()
        try:
            batch_size = max(1, int(self.c["score"].get("validation_batch", 1)))
            first = 0
            while first < len(my_items):
                if heartbeat_cb is not None:
                    heartbeat_cb()
                chunk = my_items[first : first + batch_size]
                rows, noises, times = [], [], []
                for index, item in enumerate(chunk, first):
                    rec = store.get_item(item["shard"], item["row"], flipped=False)
                    rng = torch.Generator(device=self.device).manual_seed(seed + self.rank + index * self.world)
                    noises.append(torch.randn((1, *rec["mean"].shape), device=self.device, generator=rng))
                    draw = torch.randn(1, device=self.device, generator=rng).sigmoid()
                    times.append(sd3_time_shift(draw, self.c["train"].get("time_shift", 0.0)))
                    rows.append(rec)
                z = torch.stack([r["mean"] for r in rows]).to(self.device, dtype=torch.float32) * self.scaling_factor
                emb = torch.nn.utils.rnn.pad_sequence([r["emb"] for r in rows], batch_first=True).to(self.device, dtype=torch.float32)
                lengths = torch.tensor([len(r["emb"]) for r in rows], device=self.device)
                mask = torch.arange(emb.shape[1], device=self.device)[None, :] < lengths[:, None]
                try:
                    with torch.autocast("cuda", enabled=self.device.type == "cuda", dtype=torch.float16):
                        loss = validation_velocity_mse(net, z, emb, mask, t=torch.cat(times), noise=torch.cat(noises))
                except RuntimeError as oom_exc:
                    if batch_size <= 1 or "out of memory" not in str(oom_exc).lower():
                        raise
                    batch_size = max(1, batch_size // 2)
                    _maybe_empty_cache(self.device)
                    continue
                total[0] += loss.double() * len(rows)
                total[1] += len(rows)
                first += len(chunk)
        except Exception as exc:
            err = exc
        finally:
            if was_training:
                net.train()
        sync_msg = self._sync_error(err)
        if sync_msg is not None:
            print(f"validation_loss skipped cleanly ({sync_msg})", flush=True)
            return None
        if self.world > 1 and dist.is_initialized():
            dist.all_reduce(total)
        val = (total[0] / total[1].clamp_min(1.0)).item()
        return val if math.isfinite(val) else None

    @torch.no_grad()
    def samples(
        self,
        net,
        prompts: list[str],
        seed: int,
        steps: int,
        guidance: float,
        *,
        sampler: str | None = None,
        guidance_interval: tuple[float, float] | None = None,
        rescale_cfg: float | None = None,
        guide_net=None,
        autoguidance_weight: float | None = None,
        best_of: int = 1,
        use_preview_decoder: bool = False,
    ) -> list[Image.Image]:
        was_training = net.training
        net.eval()
        taesd_active = False
        active_vae = self.vae
        try:
            _move_to(self.text_enc, self.device)
            if use_preview_decoder and not self.c.get("tiny"):
                try:
                    if self.taesd is None:
                        from src.data.worker import RealTAESD
                        self.taesd = RealTAESD(self.c, self.device)
                    else:
                        _move_to(self.taesd, self.device)
                    active_vae = self.taesd
                    taesd_active = True
                except Exception:
                    active_vae = self.vae
            _move_to(active_vae, self.device)
            rank_fn = None
            if int(best_of) > 1:
                rank_fn = lambda ps, imgs: self.siglip_logits(ps[:1], imgs)[:, 0].tolist()
            images = []
            batch = _sample_batch(self.c, 8)
            for start in range(0, len(prompts), batch):
                images.extend(generate_images(
                    self.c, net, self.text_enc, active_vae, prompts[start:start+batch],
                    seed=seed+start, steps=steps, guidance=guidance,
                    sampler=sampler, guidance_interval=guidance_interval, rescale_cfg=rescale_cfg,
                    guide_net=guide_net, autoguidance_weight=autoguidance_weight,
                    best_of=best_of, rank_fn=rank_fn, device=self.device,
                ))
            return images
        finally:
            _move_cpu(self.text_enc)
            if taesd_active:
                _move_cpu(self.taesd)
            else:
                _move_cpu(self.vae)
            if was_training:
                net.train()
            _maybe_empty_cache(self.device)

    @torch.no_grad()
    def _samples_from_embeddings(
        self,
        net,
        vae,
        h_empty: torch.Tensor,
        m_empty: torch.Tensor,
        h_text: torch.Tensor,
        m_text: torch.Tensor,
        seed: int,
        steps: int,
        guidance: float,
    ) -> list[Image.Image]:
        batch = h_text.shape[0]
        shape = latent_hw(self.c["model"])
        gen = torch.Generator(device=self.device).manual_seed(int(seed))
        noise = torch.randn((batch, 4, *shape), device=self.device, dtype=torch.float32, generator=gen)
        s_cfg = self.c.get("sample", {})
        with torch.autocast("cuda", enabled=(self.device.type == "cuda"), dtype=torch.float16):
            z = sample_latents(
                net,
                noise,
                h_empty.to(self.device, dtype=torch.float32),
                m_empty.to(self.device, dtype=torch.bool),
                h_text.to(self.device, dtype=torch.float32),
                m_text.to(self.device, dtype=torch.bool),
                steps=steps,
                guidance=guidance,
                sampler=s_cfg.get("sampler", "am2_pc"),
                time_shift=float(self.c["train"].get("time_shift", 0.0)),
                guidance_interval=tuple(s_cfg.get("guidance_interval", (0.0, 1.0))),
                rescale_cfg=float(s_cfg.get("rescale_cfg", 0.5)),
            )
        return decode_latents(vae, z)

    @torch.inference_mode()
    def siglip_logits(self, prompts: list[str], images: list[Image.Image]) -> torch.Tensor:
        """Return (len(images), len(prompts)) similarity logits for prompt-accuracy & best-of-N."""
        if not prompts or not images:
            return torch.empty((len(images), len(prompts)), dtype=torch.float32)
        if self.c.get("tiny"):
            n_im, n_p = len(images), len(prompts)
            im_vecs = []
            for im in images:
                arr = np.asarray(im.resize((8, 8)).convert("RGB"), dtype=np.float32) / 255.0
                r, g, b = arr.mean(axis=(0, 1))
                im_vecs.append([r - 0.5 * (g + b), g - 0.5 * (r + b), b - 0.5 * (r + g), float(arr.mean() - 0.5)])
            p_vecs = []
            for p in prompts:
                pl = p.lower()
                p_vecs.append([
                    1.0 if "red" in pl else 0.0,
                    1.0 if "green" in pl else 0.0,
                    1.0 if "blue" in pl else 0.0,
                    0.2 if "bright" in pl else (-0.2 if "dark" in pl else 0.0),
                ])
            iv = torch.nn.functional.normalize(torch.tensor(im_vecs, dtype=torch.float32), dim=-1, eps=1e-6)
            pv = torch.nn.functional.normalize(torch.tensor(p_vecs, dtype=torch.float32), dim=-1, eps=1e-6)
            return iv @ pv.T * 5.0
        if self.scorer is None:
            from transformers import AutoProcessor, SiglipModel
            name = self.c["score"]["model"]
            revision = self.c["score"].get("revision")
            self.processor = AutoProcessor.from_pretrained(name, revision=revision)
            self.scorer = SiglipModel.from_pretrained(name, revision=revision, use_safetensors=True).eval().requires_grad_(False)
        try:
            self.scorer.to(self.device)
            im_feats, txt_feats = [], []
            for i in range(0, len(images), 16):
                batch_in = self.processor(images=images[i : i + 16], return_tensors="pt").to(self.device)
                with torch.autocast("cuda", enabled=(self.device.type == "cuda"), dtype=torch.float16):
                    f = self.scorer.get_image_features(**batch_in)
                    if hasattr(f, "pooler_output"):
                        f = f.pooler_output
                im_feats.append(torch.nn.functional.normalize(f.float(), dim=-1, eps=1e-6).cpu())
            for i in range(0, len(prompts), 32):
                batch_t = self.processor(
                    text=prompts[i : i + 32], padding="max_length", max_length=64,
                    truncation=True, return_tensors="pt",
                ).to(self.device)
                with torch.autocast("cuda", enabled=(self.device.type == "cuda"), dtype=torch.float16):
                    f = self.scorer.get_text_features(**batch_t)
                    if hasattr(f, "pooler_output"):
                        f = f.pooler_output
                txt_feats.append(torch.nn.functional.normalize(f.float(), dim=-1, eps=1e-6).cpu())
            scale = float(self.scorer.logit_scale.detach().float().exp().cpu().item()) if hasattr(self.scorer, "logit_scale") else 10.0
            bias = float(self.scorer.logit_bias.detach().float().cpu().item()) if hasattr(self.scorer, "logit_bias") else 0.0
            return torch.cat(im_feats, dim=0) @ torch.cat(txt_feats, dim=0).T * scale + bias
        finally:
            if self.scorer is not None:
                self.scorer.cpu()
                _maybe_empty_cache(self.device)

    def _paired_logits(self, prompts, images):
        n = len(prompts)
        if not n or n != len(images):
            raise ValueError("Expected one image per prompt")
        logits = self.siglip_logits(prompts, images).float()
        if logits.shape != (n, n) or not torch.isfinite(logits).all():
            raise ValueError("Invalid SigLIP similarity matrix")
        return logits

    def siglip_metrics(self, prompts, images) -> tuple[float, float | None]:
        logits = self._paired_logits(prompts, images)
        paired = logits.diagonal().sigmoid().mean().item()
        if len(prompts) < 2:
            return paired, None
        matches = logits.argmax(dim=1) == torch.arange(len(prompts), device=logits.device)
        return paired, round(100.0 * matches.float().mean().item(), 2)

    def siglip_score(self, prompts: list[str], images: list[Image.Image]) -> float | None:
        return self.siglip_metrics(prompts, images)[0]

    def quality_results(
        self,
        net,
        store: ShardStore,
        data_run_dir: Path,
        manifest: dict,
        *,
        step: int,
        cycle: int,
        val_loss: float | None = None,
        kid_val: float | None = None,
        best_ema: str | None = None,
        kid_score_active: bool = False,
        best_score: float | None = None,
        progress: Callable[[int,int],None] | None = None,
    ) -> dict:
        """Compute QUALITY_PROMPT.md §5 Results panel metrics (best-of-4 strictly OFF)."""
        limit = int(self.c["score"].get("prompt_accuracy_images", 100))
        val_dir = data_run_dir / "val_images"
        items = [
            it for it in manifest.get("val_items", [])
            if (val_dir / f"{it['id']}.png").is_file() and str(it.get("caption", "")).strip()
        ][:limit]
        has_kid_val = kid_val is not None and math.isfinite(kid_val)
        has_val_loss = val_loss is not None and math.isfinite(val_loss)
        if has_kid_val:
            score_val, score_src = round(-kid_val, 6), "negative_kid"
        elif not kid_score_active and has_val_loss:
            score_val, score_src = round(-val_loss, 6), "negative_val_loss"
        else:
            score_val, score_src = None, ("negative_kid" if kid_score_active else None)
        out: dict = {
            "step": int(step),
            "cycle": int(cycle),
            "n_eval": len(items),
            "image_size": self.c["data"]["image_size"],
            "image_wh": list(image_wh(self.c)),
            "best_ema": best_ema,
            "val_loss": round(val_loss, 6) if has_val_loss else None,
            "kid": round(kid_val, 6) if has_kid_val else None,
            "score": score_val,
            "score_source": score_src,
            "best_score": round(best_score, 6) if (best_score is not None and math.isfinite(best_score)) else None,
            "prompt_top1_pct": None,
            "prompt_top5_pct": None,
            "real_top1_pct": None,
            "real_top5_pct": None,
            "chance_top1_pct": round(100.0 / len(items), 2) if items else None,
            "chance_top5_pct": round(min(100.0, 500.0 / len(items)), 2) if items else None,
            "sharpness_pct": None,
            "gen_sharpness": None,
            "vae_real_sharpness": None,
            "cqi": None,
            "l_cqi": None,
            "copy_check": None,
            "best_of_disabled": True,
        }
        if not items or self.text_enc is None or self.vae is None:
            return out

        prompts = [str(it["caption"]) for it in items]
        real_imgs: list[Image.Image] = []
        references = []
        work = 4 * len(items) + 3
        vae_real_sharp: list[float] = []
        gen_imgs: list[Image.Image] = []
        seed = int(self.c["score"]["seed"])
        steps = int(self.c["sample"]["steps"])
        guidance = float(self.c["sample"]["guidance"])
        was_training = net.training
        net.eval()
        try:
            _move_to(self.vae, self.device)
            _move_to(self.text_enc, self.device)
            sample_batch = _sample_batch(self.c, 8)
            cfg_db = int(self.c["score"].get("validation_batch", 1))
            if self.device.type == "cuda" and cfg_db <= 1:
                auto_db = 4 if int(self.c["data"]["image_size"]) <= 256 else 2
                decode_batch = min(sample_batch, auto_db)
            else:
                decode_batch = min(sample_batch, max(1, cfg_db))
            for idx in range(0,len(items),decode_batch):
                if progress:
                    progress(idx, work)
                means = []
                for it in items[idx:idx+decode_batch]:
                    with Image.open(val_dir / f"{it['id']}.png") as im:
                        real_imgs.append(im.convert("RGB").copy())
                    rec = store.get_item(it["shard"], it["row"], flipped=False)
                    means.append(rec["mean"])
                reference = torch.stack(means).cpu().float() * self.scaling_factor
                references.append(reference)
                z_real = reference.to(self.device)
                vae_real_sharp.extend(laplacian_variance(im) for im in decode_latents(self.vae,z_real))

            # Generate 1 image per held-out prompt (best_of=1 strictly forced!).
            rescale_val = float(self.c.get("sample", {}).get("rescale_cfg", 0.5))
            for start in range(0, len(prompts), sample_batch):
                if progress:
                    progress(len(items) + start, work)
                chunk_p = prompts[start : start + sample_batch]
                imgs = generate_images(
                    self.c, net, self.text_enc, self.vae, chunk_p,
                    seed=seed + start, steps=steps, guidance=guidance,
                    rescale_cfg=rescale_val,
                    best_of=1, device=self.device,
                )
                gen_imgs.extend(imgs)
            # Compute Latent CQI (L-CQI) by re-encoding generated images against validation latents.
            lcqi_vals: list[float] = []
            _move_cpu(self.text_enc)
            for batch_idx, ref_z in enumerate(references):
                idx = batch_idx * decode_batch
                if progress:
                    progress(2 * len(items) + idx, work)
                chunk_gen = gen_imgs[idx : idx + decode_batch]
                try:
                    arr = np.stack([np.asarray(im.convert("RGB"), dtype=np.uint8) for im in chunk_gen])
                    x_gen = torch.from_numpy(arr).permute(0, 3, 1, 2).contiguous()
                    gm, _ = self.vae.encode(x_gen)
                    gen_z = gm.cpu().float() * self.scaling_factor
                    if gen_z.shape != ref_z.shape or not torch.isfinite(gen_z).all():
                        raise ValueError("Invalid generated latents")
                    for gz, rz in zip(gen_z, ref_z):
                        lcqi_vals.append(compute_latent_cqi(gz, rz))
                except InterruptedError:
                    raise
                except Exception as exc:
                    lcqi_vals.clear()
                    out["l_cqi_error"] = type(exc).__name__
                    break
        finally:
            _move_cpu(self.text_enc)
            _move_cpu(self.vae)
            if was_training:
                net.train()
            _maybe_empty_cache(self.device)

        gen_sharp = sorted(laplacian_variance(im) for im in gen_imgs)
        vae_sharp_sorted = sorted(vae_real_sharp)
        med_gen = gen_sharp[len(gen_sharp) // 2]
        med_real = vae_sharp_sorted[len(vae_sharp_sorted) // 2]
        out["gen_sharpness"] = round(med_gen, 2)
        out["vae_real_sharpness"] = round(med_real, 2)
        out["sharpness_pct"] = round(100.0 * med_gen / max(med_real, 1e-6), 2)
        cqi_vals = []
        for idx, (g_im, r_im) in enumerate(zip(gen_imgs, real_imgs)):
            if progress and idx % decode_batch == 0:
                progress(3 * len(items) + idx, work)
            cqi_vals.append(compute_cqi(g_im, r_im))
        out["l_cqi_count"] = len(lcqi_vals)
        if cqi_vals:
            out["cqi"] = round(sum(cqi_vals) / len(cqi_vals), 2)
        if lcqi_vals:
            out["l_cqi"] = round(sum(lcqi_vals) / len(lcqi_vals), 2)

        def _topk_pct(mat: torch.Tensor) -> tuple[float, float]:
            n = mat.shape[0]
            k5 = min(5, n)
            expected = torch.arange(n,device=mat.device)
            top1 = (mat.argmax(dim=1)==expected).sum().item()
            top5 = (mat.topk(k5,dim=1).indices==expected[:,None]).any(dim=1).sum().item()
            return round(100.0 * top1 / n, 2), round(100.0 * top5 / n, 2)

        for i, (name, images) in enumerate((("prompt", gen_imgs), ("real", real_imgs))):
            if progress:
                progress(work - 3 + i, work)
            if len(items) < 2:
                continue
            try:
                logits = self._paired_logits(prompts, images)
                out[name + "_top1_pct"], out[name + "_top5_pct"] = _topk_pct(logits)
            except InterruptedError:
                raise
            except Exception as exc:
                out[name + "_error"] = type(exc).__name__

        # Copy check: nearest training image DINOv2 cosine similarity when cached.
        if manifest.get("has_dino") and any(store.has_dino(s) for s in manifest.get("shards", {})):
            dino = None
            try:
                dino = TinyDINOv2(self.c, self.device) if self.c.get("tiny") else RealDINOv2(self.c, self.device)
                _move_to(dino, self.device)
                gen_cls_parts = []
                for start in range(0, len(gen_imgs), 16):
                    pixels = np.stack([np.asarray(im.convert("RGB"), dtype=np.uint8) for im in gen_imgs[start:start + 16]])
                    _, cls = dino.extract(torch.from_numpy(pixels).permute(0, 3, 1, 2))
                    gen_cls_parts.append(cls.float().cpu())
                _move_cpu(dino)
                gen_cls = torch.cat(gen_cls_parts, dim=0)
                train_vecs = []
                cand_items = manifest.get("train_items", [])[:5000]
                if hasattr(store, "_open") and hasattr(store, "_keys"):
                    by_shard: dict[str, list[int]] = {}
                    for it in cand_items:
                        if store.has_dino(it["shard"]):
                            by_shard.setdefault(it["shard"], []).append(int(it["row"]))
                    for shard_idx, (sh_name, row_ids) in enumerate(by_shard.items()):
                        if progress and shard_idx % 2 == 0:
                            progress(work - 1, work)
                        if "dino_cls" in store._keys(sh_name):
                            cls_tensor = store._open(sh_name).get_tensor("dino_cls")
                            idx_t = torch.as_tensor(row_ids, dtype=torch.long)
                            train_vecs.append(cls_tensor[idx_t].float())
                    t_mat = torch.cat(train_vecs, dim=0) if train_vecs else None
                else:
                    for idx, it in enumerate(cand_items):
                        if progress and idx % 256 == 0:
                            progress(work - 1, work)
                        if store.has_dino(it["shard"]):
                            try:
                                train_vecs.append(store.dino_cls(it["shard"], it["row"]).float())
                            except (KeyError, RuntimeError):
                                continue
                    t_mat = torch.stack(train_vecs, dim=0) if train_vecs else None
                if t_mat is not None and t_mat.shape[0] > 0:
                    t_mat = torch.nn.functional.normalize(t_mat, dim=-1, eps=1e-6)
                    g_mat = torch.nn.functional.normalize(gen_cls, dim=-1, eps=1e-6)
                    max_sims = (g_mat @ t_mat.T).max(dim=1).values
                    thresh = float(self.c.get("dino", {}).get("copy_threshold", 0.92))
                    flagged = int((max_sims >= thresh).sum().item())
                    out["copy_check"] = {
                        "threshold": thresh,
                        "checked_train": int(t_mat.shape[0]),
                        "median_sim": round(float(max_sims.median().item()), 4),
                        "max_sim": round(float(max_sims.max().item()), 4),
                        "flagged_near_copies": flagged,
                    }
            except InterruptedError:
                raise
            except Exception as exc:
                out["copy_check_error"] = type(exc).__name__
            finally:
                _move_cpu(dino)
                del dino
                _maybe_empty_cache(self.device)
        if progress:
            progress(work, work)
        return out

    def _extract_features(self, imgs: list[Image.Image]) -> torch.Tensor:
        if not imgs:
            dim = 64 if self.c.get("tiny") else 2048
            return torch.empty((0, dim), dtype=torch.float32)
        if self.c.get("tiny"):
            return torch.stack([torch.from_numpy(np.array(im, dtype=np.float32, copy=True)).flatten()[:64] for im in imgs])

        # Prefer torch-fidelity / torchmetrics Inception features when installed, else torchvision Inception-v3.
        if self.inception is None:
            try:
                from torchmetrics.image.fid import NoTrainInceptionV3
                self.inception = NoTrainInceptionV3(name="inception-v3-compat", features_list=["2048"]).eval().requires_grad_(False)
                self.inc_transform = None
                self.kid_backend = "torch-fidelity"
            except Exception:
                from torchvision.models import Inception_V3_Weights, inception_v3
                weights = Inception_V3_Weights.DEFAULT
                self.inc_transform = weights.transforms()
                net = inception_v3(weights=weights).eval().requires_grad_(False)
                net.fc = torch.nn.Identity()
                self.inception = net
                self.kid_backend = "torchvision"

        try:
            self.inception.to(self.device)
            chunks = []
            for i in range(0, len(imgs), 8):
                sub = imgs[i : i + 8]
                if self.inc_transform is None:
                    x = torch.stack([torch.from_numpy(np.array(im, dtype=np.uint8, copy=True)).permute(2, 0, 1) for im in sub]).to(self.device)
                    with torch.autocast("cuda", enabled=False):
                        feat = self.inception(x)
                else:
                    x = torch.stack([self.inc_transform(im) for im in sub]).to(self.device)
                    with torch.autocast("cuda", enabled=False):
                        feat = self.inception(x.float())
                chunks.append(feat.float().cpu())
            return torch.cat(chunks, dim=0).contiguous()
        finally:
            if self.inception is not None:
                self.inception.cpu()
                _maybe_empty_cache(self.device)

    def _encode_prompts_padded(self, prompts: list[str]) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        batch = len(prompts)
        _move_to(self.text_enc, self.device)
        try:
            if hasattr(self.text_enc, "encode_padded"):
                h_all, m_all = self.text_enc.encode_padded([""] * batch + prompts)
            else:
                seqs = self.text_enc.encode([""] * batch + prompts)
                max_len = max(s.shape[0] for s in seqs)
                dim = seqs[0].shape[-1]
                h_all = torch.zeros((2 * batch, max_len, dim), dtype=torch.float32)
                m_all = torch.zeros((2 * batch, max_len), dtype=torch.bool)
                for i, seq in enumerate(seqs):
                    n = seq.shape[0]
                    h_all[i, :n] = seq.cpu()
                    m_all[i, :n] = True
            return (
                h_all[:batch].to(torch.float16).cpu().contiguous(),
                m_all[:batch].cpu().contiguous(),
                h_all[batch:].to(torch.float16).cpu().contiguous(),
                m_all[batch:].cpu().contiguous(),
            )
        finally:
            _move_cpu(self.text_enc)
            _maybe_empty_cache(self.device)

    def kid_score(
        self,
        net,
        data_run_dir: Path,
        manifest: dict,
        *,
        vae_loader: Callable[[], object] | None = None,
        heartbeat_cb: Callable[[], None] | None = None,
    ) -> float | None:
        """Compute KID across DDP ranks without rank 1 owning text_enc or gathering raw RGB arrays."""
        items = manifest.get("val_items", [])[: int(self.c["score"]["kid_images"])]
        self.kid_count = 0
        if len(items) < 2:
            return None
        val_dir = data_run_dir / "val_images"
        seed = int(self.c["score"]["seed"])
        steps = int(self.c["sample"]["steps"])
        cfg = float(self.c["sample"]["guidance"])
        multi = self.world > 1 and dist.is_initialized()
        was_training = net.training
        net.eval()

        temp_vae = None
        active_vae = self.vae
        real_feats = torch.empty((0, 64 if self.c.get("tiny") else 2048), dtype=torch.float32)
        fake_feats = torch.empty((0, 64 if self.c.get("tiny") else 2048), dtype=torch.float32)
        err: Exception | None = None

        try:
            # Rank 0 encodes all prompts once; broadcast compact FP16 embeddings so rank 1 needs NO text_enc.
            if multi:
                enc_err: Exception | None = None
                payload = [None]
                if self.rank == 0:
                    try:
                        prompts_all = [str(it.get("caption", "")) for it in items]
                        payload[0] = self._encode_prompts_padded(prompts_all)
                    except Exception as exc:
                        enc_err = exc
                if self._sync_error(enc_err) is not None:
                    return None
                dist.broadcast_object_list(payload, src=0)
                he_all, me_all, ht_all, mt_all = payload[0]  # type: ignore[misc]
            else:
                prompts_all = [str(it.get("caption", "")) for it in items]
                he_all, me_all, ht_all, mt_all = self._encode_prompts_padded(prompts_all)

            if active_vae is None and vae_loader is not None:
                temp_vae = vae_loader()
                active_vae = temp_vae
            if active_vae is None:
                raise RuntimeError("No VAE available for KID sampling.")
            _move_to(active_vae, self.device)

            my_indices = list(range(self.rank, len(items), self.world))
            real_imgs: list[Image.Image] = []
            fake_imgs: list[Image.Image] = []
            sample_batch = _sample_batch(self.c, 8)
            real_indices = []
            start = 0
            while start < len(my_indices):
                if heartbeat_cb:
                    heartbeat_cb()
                chunk_idxs = my_indices[start : start + sample_batch]
                valid_idxs = []
                chunk_reals: list[Image.Image] = []
                for gi in chunk_idxs:
                    p = val_dir / f"{items[gi]['id']}.png"
                    if p.is_file():
                        with Image.open(p) as im:
                            chunk_reals.append(im.convert("RGB").copy())
                        valid_idxs.append(gi)
                if not valid_idxs:
                    start += len(chunk_idxs)
                    continue
                try:
                    chunk_fakes = self._samples_from_embeddings(
                        net,
                        active_vae,
                        he_all[valid_idxs],
                        me_all[valid_idxs],
                        ht_all[valid_idxs],
                        mt_all[valid_idxs],
                        seed + self.rank * 1000 + start,
                        steps,
                        cfg,
                    )
                except RuntimeError as oom_exc:
                    if sample_batch <= 1 or "out of memory" not in str(oom_exc).lower():
                        raise
                    sample_batch = max(1, sample_batch // 2)
                    _maybe_empty_cache(self.device)
                    continue
                real_imgs.extend(chunk_reals)
                real_indices.extend(valid_idxs)
                fake_imgs.extend(chunk_fakes)
                start += len(chunk_idxs)

            if heartbeat_cb:
                heartbeat_cb()
            cache_key = (
                manifest.get("manifest_hash"),
                tuple(real_indices),
                bool(self.c.get("tiny")),
                self.kid_backend,
                self.c["score"].get("model"),
            )
            if self.c["score"].get("cache_features") and self.kid_backend is not None and cache_key in self._real_cache:
                real_feats = self._real_cache[cache_key]
            else:
                real_feats = self._extract_features(real_imgs)
                if self.c["score"].get("cache_features") and manifest.get("manifest_hash"):
                    resolved_key = (
                        manifest.get("manifest_hash"),
                        tuple(real_indices),
                        bool(self.c.get("tiny")),
                        self.kid_backend,
                        self.c["score"].get("model"),
                    )
                    self._real_cache = {resolved_key: real_feats}
            fake_feats = self._extract_features(fake_imgs)
        except InterruptedError as exc:
            err = exc
        except Exception as exc:
            err = exc
        finally:
            if temp_vae is not None:
                _move_cpu(temp_vae)
                del temp_vae
            elif active_vae is not None:
                _move_cpu(active_vae)
            if was_training:
                net.train()
            _maybe_empty_cache(self.device)

        if isinstance(err, InterruptedError) and not multi:
            raise err
        if not multi and err is not None:
            print(f"KID unavailable ({type(err).__name__})", flush=True)
            return None
        sync_msg = self._sync_error(err)
        if sync_msg is not None:
            print(f"kid_score skipped cleanly ({sync_msg})", flush=True)
            return None

        if multi:
            gathered_r: list = [None] * self.world
            gathered_f: list = [None] * self.world
            dist.all_gather_object(gathered_r, (self.kid_backend, real_feats))
            dist.all_gather_object(gathered_f, fake_feats)
            if self.rank != 0:
                return None
            backends = {backend for backend, features in gathered_r if len(features)}
            if len(backends) != 1:
                print("Skipping KID because the ranks have no common feature extractor", flush=True)
                return None
            self.kid_backend = backends.pop()
            non_empty_r = [t for _, t in gathered_r if len(t) > 0]
            non_empty_f = [t for t in gathered_f if t is not None and len(t) > 0]
            if not non_empty_r or not non_empty_f:
                return None
            real_feats = torch.cat(non_empty_r, dim=0)
            fake_feats = torch.cat(non_empty_f, dim=0)

        if len(real_feats) < 2 or len(fake_feats) != len(real_feats):
            return None
        val = _polynomial_kid(real_feats, fake_feats)
        if not math.isfinite(val):
            return None
        self.kid_count = len(real_feats)
        return val

    def serve_requests(self, net, train_dir: Path, *, manifest_hash: str | None = None, model_step: int | None = None) -> None:
        req_dir = train_dir / "requests"
        if not req_dir.is_dir():
            return
        now = time.time()
        stopped = (train_dir / "user_stop").exists()
        chosen = None
        for req_file in sorted(req_dir.glob("request-*.json")):
            body = read_json(req_file, {})
            if (body.get("expires", float("inf")) < now or
                    body.get("attempt") != self.c.get("attempt") or stopped):
                req_file.unlink(missing_ok=True)
                continue
            if chosen is None:
                chosen = (req_file, body)
        if chosen is None:
            return
        req_file, body = chosen
        reply_file = req_dir / req_file.name.replace("request-", "reply-")
        guide_net = None
        try:
            s_cfg = self.c.get("sample", {})
            raw_ag = body.get("autoguidance_weight")
            ag_w = float(s_cfg.get("autoguidance_weight", 0.0) if raw_ag is None else raw_ag)
            ag_pt = train_dir / "checkpoints" / "autoguidance.pt"
            if ag_w > 0.0:
                if not ag_pt.is_file() or not manifest_hash:
                    raise ValueError("Autoguidance requires an earlier checkpoint. Set its weight to zero to use CFG.")
                from src.model.dit import build_dit
                from src.train.checkpoint import load_checkpoint
                m = self.c["model"]
                repa_flag = bool(m.get("repa") or float(self.c["train"].get("repa_weight", 0.0)) > 0.0)
                guide_net = build_dit(m, repa=repa_flag).to(self.device)
                guide = load_checkpoint(
                    self.c, train_dir, guide_net, guide_net, None, None,
                    manifest_hash, path=ag_pt,
                )
                if not guide["step"] or (model_step is not None and guide["step"] >= model_step):
                    raise ValueError("Autoguidance requires a guide trained for fewer steps than the selected model.")
                guide_net.eval()
            # Cap best_of to 1 while training helpers share GPU 0 to avoid co-residing SigLIP + VAE + T5 + guide.
            req_best_of = 1 if self.device.type == "cuda" and self.c.get("supervised") else int(body.get("best_of", s_cfg.get("best_of", 1)))
            imgs = self.samples(
                net,
                [str(body.get("prompt", ""))],
                int(body.get("seed", 42)),
                int(body.get("steps", s_cfg["steps"])),
                float(body.get("cfg", s_cfg["guidance"])),
                sampler=body.get("sampler") or s_cfg.get("sampler", "am2_pc"),
                guidance_interval=tuple(body.get("guidance_interval") or s_cfg.get("guidance_interval", (0.0, 1.0))),
                rescale_cfg=body.get("rescale_cfg"),
                guide_net=guide_net,
                autoguidance_weight=ag_w,
                best_of=req_best_of,
                use_preview_decoder=((body.get("preview_decoder") or s_cfg.get("preview_decoder")) == "taesd"),
            )
            if req_file.exists():
                write_json(reply_file, {"image": image_to_data_url(imgs[0])})
        except Exception as exc:
            write_json(reply_file, {"error": str(exc)})
        finally:
            if guide_net is not None:
                guide_net.cpu()
            del guide_net
            req_file.unlink(missing_ok=True)
            _maybe_empty_cache(self.device)


def append_history(
    train_dir: Path,
    step: int,
    loss: float | None,
    clip: float | None,
    val: float | None,
    kid: float | None,
    *,
    lr: float | None = None,
    images_per_sec: float | None = None,
    grad_norm: float | None = None,
    data_wait_pct: float | None = None,
    cycle: int | None = None,
) -> dict:
    path = train_dir / "eval" / "history.json"
    keys = ("step", "loss", "clip", "val", "kid", "lr", "images_per_sec", "grad_norm", "data_wait_pct", "cycle")
    hist = read_json(path, {k: [] for k in keys})
    base_len = len(hist.get("step", []))
    for k in keys:
        arr = list(hist.get(k) or [])
        if len(arr) < base_len:
            arr.extend([None] * (base_len - len(arr)))
        hist[k] = arr

    def _clean(v):
        return v if (v is not None and math.isfinite(v)) else None

    hist["step"].append(int(step))
    hist["loss"].append(_clean(loss))
    hist["clip"].append(_clean(clip))
    hist["val"].append(_clean(val))
    hist["kid"].append(_clean(kid))
    hist["lr"].append(_clean(lr))
    hist["images_per_sec"].append(_clean(images_per_sec))
    hist["grad_norm"].append(_clean(grad_norm))
    hist["data_wait_pct"].append(_clean(data_wait_pct))
    hist["cycle"].append(int(cycle) if cycle is not None else None)
    if len(hist["step"]) > 2000:
        for k in hist:
            hist[k] = hist[k][-2000:]
    write_json(path, hist)
    return hist
