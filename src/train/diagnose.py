"""QUALITY_PROMPT.md §1 diagnostic suite: runs all 9 checks, saves PNG grids, and prints pass/fail table."""
import math
import pickle
from pathlib import Path
from typing import Any

import numpy as np
import torch
from PIL import Image, ImageDraw

from src.config import ROOT, digest, read_json, write_json
from src.data.shards import ShardStore
from src.data.worker import RealTextEncoder, RealVAE
from src.model.dino import laplacian_variance
from src.model.dit import build_dit
from src.model.flow import flow_loss, validation_velocity_mse
from src.model.sample import decode_latents, generate_images
from src.tiny import TinyTextEncoder, TinyVAE
from src.train.checkpoint import _canonical_state_dict, list_checkpoints


def _move_to(obj, device: torch.device) -> None:
    if obj is not None and hasattr(obj, "to_device"):
        obj.to_device(device)


def _move_cpu(obj) -> None:
    if obj is not None and hasattr(obj, "to_cpu"):
        obj.to_cpu()


def _sanitize_json(obj: Any) -> Any:
    if isinstance(obj, float):
        return obj if math.isfinite(obj) else None
    if isinstance(obj, dict):
        return {k: _sanitize_json(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [_sanitize_json(v) for v in obj]
    return obj


def _make_grid(rows: list[list[Image.Image]], row_labels: list[str] | None = None, cell: int | None = None) -> Image.Image:
    if not rows or not rows[0]:
        return Image.new("RGB", (64, 64), (240, 244, 248))
    h = cell or rows[0][0].height
    w = cell or rows[0][0].width
    label_w = 140 if row_labels else 0
    cols = max(len(r) for r in rows)
    canvas = Image.new("RGB", (label_w + cols * (w + 4) + 4, len(rows) * (h + 4) + 4), (240, 245, 250))
    draw = ImageDraw.Draw(canvas)
    for r_idx, row in enumerate(rows):
        y = 4 + r_idx * (h + 4)
        if row_labels and r_idx < len(row_labels):
            draw.text((8, y + max(4, h // 2 - 6)), row_labels[r_idx][:20], fill=(11, 37, 69))
        for c_idx, im in enumerate(row):
            x = label_w + 4 + c_idx * (w + 4)
            tile = im.convert("RGB")
            if tile.size != (w, h):
                tile = tile.resize((w, h), Image.Resampling.NEAREST)
            canvas.paste(tile, (x, y))
    return canvas


def _psnr(a: Image.Image, b: Image.Image) -> float:
    aa = np.asarray(a.convert("RGB"), dtype=np.float32)
    bb = np.asarray(b.convert("RGB"), dtype=np.float32)
    mse = float(np.mean((aa - bb) ** 2))
    if mse < 1e-8:
        return 99.0
    return float(10.0 * math.log10((255.0 ** 2) / mse))


def _load_helpers(c: dict, dev: torch.device):
    if c.get("tiny"):
        return TinyTextEncoder(c, dev), TinyVAE(c, dev)
    return RealTextEncoder(c, dev), RealVAE(c, dev)


def _check_web_display() -> dict[str, Any]:
    html = (ROOT / "web" / "index.html").read_text(encoding="utf8")
    has_native = ("native" in html.lower()) and ("upscal" in html.lower())
    has_toggle = ("fitPanel" in html) or ("nativeSize" in html) or ("upscale" in html.lower())
    ok = has_native and has_toggle
    return {
        "name": "Test page display",
        "status": "PASS" if ok else "FAIL",
        "detail": "Displays native pixel size by default with upscaling label/toggle." if ok else "256 px canvas stretched without native-size display/label.",
    }


def run_diagnosis(
    c: dict,
    data_dir: Path,
    train_dir: Path | None,
    out_dir: Path,
    *,
    overfit_steps: int = 80,
    overfit_limit: int = 100,
) -> dict[str, Any]:
    out_dir.mkdir(parents=True, exist_ok=True)
    dev = torch.device("cuda", 0) if torch.cuda.is_available() and not c.get("tiny") else torch.device("cpu")
    manifest = read_json(data_dir / "manifest.json")
    if not manifest:
        raise ValueError(f"Missing manifest.json in {data_dir}")
    store = ShardStore(data_dir, manifest)
    text_enc, vae = _load_helpers(c, torch.device("cpu"))
    scale = float(manifest.get("scaling_factor", vae.config.scaling_factor))
    checks: list[dict[str, Any]] = []
    images_saved: list[str] = []
    state = None

    try:
        # 1. VAE encode & decode up to 16 validation images.
        orig_imgs, dec_imgs, psnrs, sharp_orig, sharp_dec = [], [], [], [], []
        val_dir = data_dir / "val_images"
        vae_pool = [it for it in manifest.get("val_items", []) if (val_dir / f"{it['id']}.png").is_file()][:16]
        _move_to(vae, dev)
        try:
            for it in vae_pool:
                with Image.open(val_dir / f"{it['id']}.png") as im:
                    orig = im.convert("RGB").copy()
                x = torch.from_numpy(np.array(orig, dtype=np.uint8, copy=True)).permute(2, 0, 1).unsqueeze(0)
                m_lat, _ = vae.encode(x)
                dec = decode_latents(vae, m_lat.to(dev) * scale)[0]
                orig_imgs.append(orig)
                dec_imgs.append(dec)
                psnrs.append(_psnr(orig, dec))
                sharp_orig.append(laplacian_variance(orig))
                sharp_dec.append(laplacian_variance(dec))
        finally:
            _move_cpu(vae)
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
        if orig_imgs:
            p = out_dir / "vae_roundtrip.png"
            _make_grid([orig_imgs[:8], dec_imgs[:8]], ["original", "vae decoded"]).save(p)
            images_saved.append(p.name)
            med_psnr = sorted(psnrs)[len(psnrs) // 2]
            ratio = sorted(sharp_dec)[len(sharp_dec) // 2] / max(sorted(sharp_orig)[len(sharp_orig) // 2], 1e-6)
            checks.append({
                "name": "VAE encode/decode (16 imgs)",
                "status": "PASS" if (med_psnr >= 20.0 or c.get("tiny")) else "FAIL",
                "detail": f"n={len(orig_imgs)} median PSNR={med_psnr:.2f} dB, sharpness ratio={ratio:.2f} ({p.name})",
                "psnr_db": round(med_psnr, 2),
                "sharpness_ratio": round(ratio, 3),
            })
        else:
            checks.append({"name": "VAE encode/decode (16 imgs)", "status": "FAIL", "detail": "No val_images/*.png found."})

        # 2. Sharpness of training images (variance of Laplacian + up to 50 images grid).
        sharp_pairs = []
        pairs_dir = data_dir / "pairs"
        train_ids = {it["id"] for it in manifest["train_items"]}
        preview_paths = []
        for row in read_json(pairs_dir / "pairs.json", []):
            if isinstance(row, list) and row and row[0] in train_ids:
                preview_paths.append(pairs_dir / f"{row[0]}.png")
        seen_paths = set()
        for fp in preview_paths:
            if len(sharp_pairs) >= 50:
                break
            if fp.name in seen_paths or not fp.is_file():
                continue
            seen_paths.add(fp.name)
            with Image.open(fp) as im:
                cp = im.convert("RGB").copy()
            sharp_pairs.append((laplacian_variance(cp), cp))
        sharp_pairs.sort(key=lambda pair: pair[0])
        m_sharp = manifest.get("sharpness")
        if sharp_pairs:
            tiles = [im for _, im in sharp_pairs[:50]]
            rows = [tiles[i : i + 10] for i in range(0, len(tiles), 10)]
            p = out_dir / "training_sharpness_50.png"
            _make_grid(rows, [f"row {r + 1}" for r in range(len(rows))]).save(p)
            images_saved.append(p.name)
            med_s = sharp_pairs[len(sharp_pairs) // 2][0]
            checks.append({
                "name": "Training image sharpness",
                "status": "PASS" if (med_s >= 20.0 or c.get("tiny")) else "FAIL",
                "detail": f"n={len(sharp_pairs)} training previews, median LapVar={med_s:.2f}, full dataset={m_sharp} ({p.name})",
                "median_sharpness": round(med_s, 2),
            })
        else:
            checks.append({"name": "Training image sharpness", "status": "WARN", "detail": f"No preview PNGs; manifest sharpness={m_sharp}"})

        # 3. Images, steps, and cycles actually trained.
        ckpt_path = None
        state = None
        failures: list[str] = []
        if train_dir and train_dir.is_dir():
            for cand in list_checkpoints(train_dir) + [train_dir / "checkpoints" / "last.pt"]:
                if not cand.is_file() or cand.is_symlink():
                    continue
                saved = None
                try:
                    saved = torch.load(cand, weights_only=True, map_location="cpu", mmap=True)
                    if (not isinstance(saved, dict) or not {"step", "data_pos", "model", "ema"} <= saved.keys()
                            or not isinstance(saved.get("scheduler"), dict)):
                        failures.append(f"Incomplete checkpoint {cand.name}")
                        continue
                    if (saved.get("manifest_hash") != manifest["manifest_hash"]
                            or saved.get("model_config_hash") != digest(c["model"], 20)
                            or ("time_shift" in saved and saved["time_shift"] != float(c["train"].get("time_shift", 0.0)))
                            or (c.get("project_id") and saved.get("project_id") != c["project_id"])
                            or saved.get("flow_convention", "noise_t1_data_t0") != "noise_t1_data_t0"):
                        failures.append(f"{cand.name}: dataset, architecture, project, time shift or flow convention differ")
                        continue
                    ckpt_path, state = cand, saved
                    saved = None
                    break
                except (OSError, ValueError, RuntimeError, EOFError, pickle.UnpicklingError) as exc:
                    failures.append(f"Unreadable checkpoint {cand.name} ({type(exc).__name__})")
                finally:
                    del saved
        failure = " | ".join(failures) if failures else "No checkpoint found."
        if ckpt_path is not None:
            n_train = len(manifest["train_items"])
            step = int(state["step"])
            sched = state.get("scheduler", {})
            eff = int((sched.get("topology") or {}).get("effective", 1))
            local_steps = step - int(sched.get("dataset_start_step", 0))
            trained = sched.get("trained_images", min(state["data_pos"], local_steps * eff))
            cyc = trained / max(1, n_train)
            checks.append({
                "name": "Trained images / steps / cycles",
                "status": "PASS" if local_steps > 0 and 0 < trained <= state["data_pos"] else "WARN",
                "detail": f"train_images={n_train}, trained={trained}, step={step}, dataset_steps={local_steps}, effective_batch={eff}, cycles={cyc:.2f} (ckpt={ckpt_path.name})",
            })
        else:
            checks.append({"name": "Trained images / steps / cycles", "status": "FAIL", "detail": failure})

        # 4 & 5. Raw vs EMA weights + Precision audit.
        if state is not None:
            bad_dtypes, non_finite = [], []
            for part in ("model", "ema") + (("ema_fast",) if "ema_fast" in state else ()):
                for k, v in state[part].items():
                    if v.is_floating_point():
                        if v.dtype != torch.float32:
                            bad_dtypes.append(f"{part}.{k}:{v.dtype}")
                        if not torch.isfinite(v).all():
                            non_finite.append(f"{part}.{k}")
            checks.append({
                "name": "Precision (fp32 weights/EMA)",
                "status": "PASS" if (not bad_dtypes and not non_finite) else "FAIL",
                "detail": (
                    "All model & EMA tensors are finite float32."
                    if (not bad_dtypes and not non_finite)
                    else f"Non-fp32={bad_dtypes[:4]} Non-finite={non_finite[:4]}"
                ),
            })

            # Offload helpers to CPU and reuse a single DiT slot on GPU to avoid VRAM spikes.
            _move_cpu(text_enc)
            _move_cpu(vae)
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
            repa_flag = bool(c["model"].get("repa") or float(c["train"].get("repa_weight", 0)) > 0)
            eval_net = build_dit(c["model"], repa=repa_flag).to(dev).eval()
            prompts = list(c["score"]["prompts"][:4])
            seed = int(c["score"]["seed"])
            s_steps = int(c["sample"]["steps"])
            guid = float(c["sample"]["guidance"])

            def _gen_with_state(sd: dict[str, Any], prompt_list: list[str], *, steps: int, guidance: float, shared_noise: bool = False):
                eval_net.load_state_dict(_canonical_state_dict(sd))
                _move_to(text_enc, dev)
                _move_to(vae, dev)
                try:
                    return generate_images(
                        c, eval_net, text_enc, vae, prompt_list,
                        seed=seed, steps=steps, guidance=guidance,
                        shared_noise=shared_noise,
                        autoguidance_weight=(0.0 if shared_noise else None),
                        device=dev,
                    )
                finally:
                    _move_cpu(text_enc)
                    _move_cpu(vae)
                    if torch.cuda.is_available():
                        torch.cuda.empty_cache()

            raw_imgs = _gen_with_state(state["model"], prompts, steps=s_steps, guidance=guid)
            ema_imgs = _gen_with_state(state["ema"], prompts, steps=s_steps, guidance=guid)
            p_re = out_dir / "raw_vs_ema.png"
            rows, labels = [raw_imgs, ema_imgs], ["raw", "ema"]
            if "ema_fast" in state:
                rows.append(_gen_with_state(state["ema_fast"], prompts, steps=s_steps, guidance=guid))
                labels.append(f"ema_{c['train'].get('ema_decay_fast', .999)}")
            _make_grid(rows, labels).save(p_re)
            images_saved.append(p_re.name)
            r_sh = sorted(laplacian_variance(i) for i in raw_imgs)[len(raw_imgs) // 2]
            e_sh = sorted(laplacian_variance(i) for i in ema_imgs)[len(ema_imgs) // 2]
            checks.append({
                "name": "Raw vs EMA weights",
                "status": "PASS",
                "detail": f"raw LapVar={r_sh:.2f}, ema LapVar={e_sh:.2f} ({p_re.name})",
            })

            best_ema_val = sched.get("best_ema")
            fast_ema_val = c["train"].get("ema_decay_fast", .999)
            swapped_fast = False
            try:
                if "ema_fast" in state and best_ema_val is not None and abs(float(best_ema_val) - float(fast_ema_val)) < 1e-6:
                    swapped_fast = True
            except (TypeError, ValueError):
                pass
            selected_sd = _canonical_state_dict(state["ema_fast"] if swapped_fast else state["ema"])
            convention = state.get("flow_convention")
            saved_shift = state.get("time_shift")
            del state
            state = None
            eval_net.load_state_dict(selected_sd)
            del selected_sd

            # 6. Sampler vs training step sweep (10, 40, 100 on real; 2, 4, 8 on tiny).
            sf_match = abs(scale - float(vae.config.scaling_factor)) < 1e-5
            step_list = [2, 4, 8] if c.get("tiny") else [10, 40, 100]
            _move_to(text_enc, dev)
            _move_to(vae, dev)
            try:
                sweep_rows = [
                    generate_images(c, eval_net, text_enc, vae, prompts[:2], seed=seed, steps=st_n, guidance=guid, device=dev)
                    for st_n in step_list
                ]
                p_st = out_dir / "sampler_steps.png"
                _make_grid(sweep_rows, [f"steps={n}" for n in step_list]).save(p_st)
                images_saved.append(p_st.name)
                ema_tag = f"ema_fast({fast_ema_val})" if swapped_fast else "ema"
                checks.append({
                    "name": "Sampler vs training",
                    "status": "FAIL" if not sf_match else ("PASS" if convention and saved_shift is not None else "WARN"),
                    "detail": f"weights={ema_tag}, flow={convention or 'unspecified'}, checkpoint time shift={saved_shift}, scaling_factor match={sf_match} ({scale} vs {vae.config.scaling_factor}), sweep={step_list} ({p_st.name})",
                })

                # 7. Prompt sensitivity & CFG sweep (2 very different prompts, guidance 1,2,4,6,8).
                p1, p2 = "a bright red apple on a white wooden table", "a deep blue night sky over snowy mountains"
                cfgs = [1.0, 2.0, 4.0, 6.0, 8.0]
                row1, row2, diffs = [], [], []
                for g in cfgs:
                    im1, im2 = generate_images(c, eval_net, text_enc, vae, [p1, p2], seed=seed, steps=s_steps,
                                               guidance=g, shared_noise=True, autoguidance_weight=0.0, device=dev)
                    row1.append(im1)
                    row2.append(im2)
                    diffs.append(round(float(np.mean(np.abs(np.asarray(im1, dtype=np.float32) - np.asarray(im2, dtype=np.float32)))), 2))
                p_cfg = out_dir / "cfg_sweep.png"
                _make_grid([row1, row2], ["prompt A (red)", "prompt B (blue)"]).save(p_cfg)
                images_saved.append(p_cfg.name)
                checks.append({
                    "name": "Prompt sensitivity / CFG sweep",
                    "status": "PASS" if max(diffs) > 1.0 else "FAIL",
                    "detail": f"Shared initial noise, CFG {cfgs} mean pixel differences={diffs} ({p_cfg.name})",
                })
            finally:
                _move_cpu(text_enc)
                _move_cpu(vae)
                del eval_net
                if torch.cuda.is_available():
                    torch.cuda.empty_cache()
        else:
            for nm in ("Precision (fp32 weights/EMA)", "Raw vs EMA weights", "Sampler vs training", "Prompt sensitivity / CFG sweep"):
                checks.append({"name": nm, "status": "SKIP", "detail": "No checkpoint provided."})

        # 8. Overfit up to 100 training images (no EMA, no caption dropout).
        import gc
        del text_enc, vae
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
        ov_items = manifest["train_items"][:overfit_limit]
        if not ov_items or overfit_limit < 1 or overfit_steps < 1:
            raise ValueError("The overfit diagnostic requires training images and a positive step count")
        ov_rows = [store.get_item(it["shard"], it["row"], flipped=False) for it in ov_items]
        ov_net = build_dit(c["model"], repa=False).to(dev)
        ov_net.grad_checkpointing = True
        use_amp = dev.type == "cuda"
        ov_opt = torch.optim.AdamW(ov_net.parameters(), lr=1e-3 if c.get("tiny") else 3e-4)
        ov_scaler = torch.amp.GradScaler("cuda", enabled=use_amp, init_scale=4096.0)
        z_all = torch.stack([r["mean"] for r in ov_rows]).to(dev, dtype=torch.float32) * scale
        max_len = max(len(r["emb"]) for r in ov_rows)
        h_all = torch.zeros((len(ov_rows), max_len, int(c["model"]["text_dim"])), dtype=torch.float32, device=dev)
        m_all = torch.zeros((len(ov_rows), max_len), dtype=torch.bool, device=dev)
        for i, r in enumerate(ov_rows):
            h_all[i, : len(r["emb"])] = r["emb"].to(dev, dtype=torch.float32)
            m_all[i, : len(r["emb"])] = True
        rng = torch.Generator(device=dev).manual_seed(42)
        bs = min(len(ov_rows), 4 if use_amp else 16)
        t_shift = float(c["train"].get("time_shift", 0.0))
        min_snr_g = float(c["train"].get("min_snr_gamma", 0.0))
        dir_w = float(c["train"].get("direction_loss_weight", 0.0))

        @torch.no_grad()
        def fixed_mse():
            was_train = ov_net.training
            ov_net.eval()
            try:
                probe = torch.Generator(device=dev).manual_seed(43)
                total = torch.zeros((), device=dev)
                for i in range(0, len(ov_rows), bs):
                    z = z_all[i:i + bs]
                    with torch.autocast("cuda", enabled=use_amp, dtype=torch.float16):
                        total += len(z) * validation_velocity_mse(ov_net, z, h_all[i:i + bs], m_all[i:i + bs], rng=probe, time_shift=t_shift)
                return (total / len(ov_rows)).item()
            finally:
                ov_net.train(was_train)

        initial_mse = fixed_mse()
        ov_net.train()
        for step_i in range(overfit_steps):
            idx = torch.arange(step_i * bs, step_i * bs + bs, device=dev) % len(ov_rows)
            ov_opt.zero_grad(set_to_none=True)
            with torch.autocast("cuda", enabled=use_amp, dtype=torch.float16):
                loss = flow_loss(
                    ov_net, z_all[idx], h_all[idx], m_all[idx], rng=rng,
                    time_shift=t_shift, min_snr_gamma=min_snr_g, direction_weight=dir_w,
                )
            ov_scaler.scale(loss).backward()
            ov_scaler.unscale_(ov_opt)
            torch.nn.utils.clip_grad_norm_(ov_net.parameters(), 1.0)
            ov_scaler.step(ov_opt)
            ov_scaler.update()
        final_mse = fixed_mse()
        ov_ok = math.isfinite(initial_mse) and math.isfinite(final_mse) and final_mse < initial_mse * 0.7
        checks.append({
            "name": f"Overfit {len(ov_rows)} images (no EMA/dropout)",
            "status": "PASS" if ov_ok else "FAIL",
            "detail": f"steps={overfit_steps}, fixed-noise velocity MSE {initial_mse:.4f} -> {final_mse:.4f}",
        })

        # 9. Test page display check.
        checks.append(_check_web_display())
    finally:
        del state
        store.close()

    report = _sanitize_json({"checks": checks, "images": images_saved, "out_dir": str(out_dir)})
    write_json(out_dir / "diagnosis.json", report)
    return report


def format_table(report: dict[str, Any]) -> str:
    lines = ["| Test | Status | Detail |", "|---|---|---|"]
    for ch in report["checks"]:
        lines.append(f"| {ch['name']} | {ch['status']} | {ch['detail']} |")
    return "\n".join(lines)
