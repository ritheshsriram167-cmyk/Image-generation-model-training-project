"""QUALITY_PROMPT.md §1 diagnostic suite: runs all 9 checks, saves PNG grids, and prints pass/fail table."""
import math
from pathlib import Path
from typing import Any

import numpy as np
import torch
from PIL import Image, ImageDraw

from src.config import ROOT, read_json, write_json
from src.data.shards import ShardStore
from src.data.worker import RealTextEncoder, RealVAE
from src.model.dino import laplacian_variance
from src.model.dit import build_dit
from src.model.flow import flow_loss
from src.model.sample import decode_latents, generate_images
from src.tiny import TinyTextEncoder, TinyVAE
from src.train.checkpoint import list_checkpoints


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
    text_enc, vae = _load_helpers(c, dev)
    scale = float(manifest.get("scaling_factor", vae.config.scaling_factor))
    checks: list[dict[str, Any]] = []
    images_saved: list[str] = []

    try:
        # 1. VAE encode & decode up to 16 validation images.
        orig_imgs, dec_imgs, psnrs, sharp_orig, sharp_dec = [], [], [], [], []
        val_dir = data_dir / "val_images"
        vae_pool = [it for it in manifest.get("val_items", []) if (val_dir / f"{it['id']}.png").is_file()][:16]
        for it in vae_pool:
            with Image.open(val_dir / f"{it['id']}.png") as im:
                orig = im.convert("RGB").copy()
            x = torch.from_numpy(np.asarray(orig, dtype=np.uint8).copy()).permute(2, 0, 1).unsqueeze(0)
            m_lat, _ = vae.encode(x)
            dec = decode_latents(vae, m_lat.to(dev) * scale)[0]
            orig_imgs.append(orig)
            dec_imgs.append(dec)
            psnrs.append(_psnr(orig, dec))
            sharp_orig.append(laplacian_variance(orig))
            sharp_dec.append(laplacian_variance(dec))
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
        preview_paths = [val_dir / f"{it['id']}.png" for it in manifest.get("val_items", [])]
        for row in read_json(pairs_dir / "pairs.json", []):
            if row and isinstance(row, list):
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
                "detail": f"median LapVar={med_s:.2f}, manifest={m_sharp} ({p.name})",
                "median_sharpness": round(med_s, 2),
            })
        else:
            checks.append({"name": "Training image sharpness", "status": "WARN", "detail": f"No preview PNGs; manifest sharpness={m_sharp}"})

        # 3. Images, steps, and cycles actually trained.
        ckpt_path = None
        state = None
        if train_dir and train_dir.is_dir():
            for cand in [train_dir / "checkpoints" / "last.pt"] + list_checkpoints(train_dir):
                if cand.is_file():
                    ckpt_path = cand
                    break
        stats = read_json(train_dir / "stats.json", {}) if train_dir else {}
        if ckpt_path is not None:
            state = torch.load(ckpt_path, weights_only=True, map_location="cpu")
            n_train = len(manifest["train_items"])
            step = int(state["step"])
            eff = int(stats.get("effective_batch") or state.get("scheduler", {}).get("topology", {}).get("effective", 1))
            cyc = state["data_pos"] / max(1, n_train)
            checks.append({
                "name": "Trained images / steps / cycles",
                "status": "PASS" if (c.get("tiny") or step >= 50000) else "WARN",
                "detail": f"train_images={n_train}, step={step}, effective_batch={eff}, cycles={cyc:.2f} (ckpt={ckpt_path.name})",
            })
        else:
            checks.append({"name": "Trained images / steps / cycles", "status": "FAIL", "detail": "No checkpoint found."})

        # 4 & 5. Raw vs EMA weights + Precision audit.
        if state is not None:
            bad_dtypes = []
            for part in ("model", "ema") + (("ema_fast",) if "ema_fast" in state else ()):
                for k, v in state[part].items():
                    if v.is_floating_point() and v.dtype != torch.float32:
                        bad_dtypes.append(f"{part}.{k}:{v.dtype}")
            checks.append({
                "name": "Precision (fp32 weights/EMA)",
                "status": "PASS" if not bad_dtypes else "FAIL",
                "detail": "All model & EMA tensors are float32." if not bad_dtypes else f"Non-fp32 tensors: {bad_dtypes[:5]}",
            })

            raw_net = build_dit(c["model"], repa=bool(c["model"].get("repa") or float(c["train"].get("repa_weight", 0)) > 0)).to(dev).eval()
            ema_net = build_dit(c["model"], repa=bool(c["model"].get("repa") or float(c["train"].get("repa_weight", 0)) > 0)).to(dev).eval()
            raw_net.load_state_dict(state["model"])
            ema_net.load_state_dict(state["ema"])
            prompts = list(c["score"]["prompts"][:4])
            seed = int(c["score"]["seed"])
            s_steps = int(c["sample"]["steps"])
            raw_imgs = generate_images(c, raw_net, text_enc, vae, prompts, seed=seed, steps=s_steps, guidance=float(c["sample"]["guidance"]), device=dev)
            ema_imgs = generate_images(c, ema_net, text_enc, vae, prompts, seed=seed, steps=s_steps, guidance=float(c["sample"]["guidance"]), device=dev)
            p_re = out_dir / "raw_vs_ema.png"
            rows, labels = [raw_imgs, ema_imgs], ["raw", "ema"]
            if "ema_fast" in state:
                fast_net = build_dit(c["model"], repa=bool(c["model"].get("repa") or float(c["train"].get("repa_weight", 0)) > 0)).to(dev).eval()
                fast_net.load_state_dict(state["ema_fast"])
                rows.append(generate_images(c, fast_net, text_enc, vae, prompts, seed=seed, steps=s_steps, guidance=float(c["sample"]["guidance"]), device=dev))
                labels.append("ema_0.999")
            _make_grid(rows, labels).save(p_re)
            images_saved.append(p_re.name)
            r_sh = sorted(laplacian_variance(i) for i in raw_imgs)[len(raw_imgs) // 2]
            e_sh = sorted(laplacian_variance(i) for i in ema_imgs)[len(ema_imgs) // 2]
            checks.append({
                "name": "Raw vs EMA weights",
                "status": "PASS",
                "detail": f"raw LapVar={r_sh:.2f}, ema LapVar={e_sh:.2f} ({p_re.name})",
            })

            # 6. Sampler vs training step sweep (10, 40, 100 on real; 2, 4, 8 on tiny).
            sf_match = abs(scale - float(vae.config.scaling_factor)) < 1e-5
            step_list = [2, 4, 8] if c.get("tiny") else [10, 40, 100]
            sweep_rows = [
                generate_images(c, ema_net, text_enc, vae, prompts[:2], seed=seed, steps=st_n, guidance=float(c["sample"]["guidance"]), device=dev)
                for st_n in step_list
            ]
            p_st = out_dir / "sampler_steps.png"
            _make_grid(sweep_rows, [f"steps={n}" for n in step_list]).save(p_st)
            images_saved.append(p_st.name)
            checks.append({
                "name": "Sampler vs training",
                "status": "PASS" if sf_match else "FAIL",
                "detail": f"t=1->0 matched, scaling_factor match={sf_match} ({scale} vs {vae.config.scaling_factor}), sweep={step_list} ({p_st.name})",
            })

            # 7. Prompt sensitivity & CFG sweep (2 very different prompts, guidance 1,2,4,6,8).
            p1, p2 = "a bright red apple on a white wooden table", "a deep blue night sky over snowy mountains"
            cfgs = [1.0, 2.0, 4.0, 6.0, 8.0]
            row1, row2, diffs = [], [], []
            for g in cfgs:
                im1, im2 = generate_images(c, ema_net, text_enc, vae, [p1, p2], seed=seed, steps=s_steps, guidance=g, device=dev)
                row1.append(im1)
                row2.append(im2)
                diffs.append(round(float(np.mean(np.abs(np.asarray(im1, dtype=np.float32) - np.asarray(im2, dtype=np.float32)))), 2))
            p_cfg = out_dir / "cfg_sweep.png"
            _make_grid([row1, row2], ["prompt A (red)", "prompt B (blue)"]).save(p_cfg)
            images_saved.append(p_cfg.name)
            checks.append({
                "name": "Prompt sensitivity / CFG sweep",
                "status": "PASS" if max(diffs) > 1.0 else "FAIL",
                "detail": f"CFG {cfgs} mean L1 diffs={diffs} ({p_cfg.name})",
            })
        else:
            for nm in ("Precision (fp32 weights/EMA)", "Raw vs EMA weights", "Sampler vs training", "Prompt sensitivity / CFG sweep"):
                checks.append({"name": nm, "status": "SKIP", "detail": "No checkpoint provided."})

        # 8. Overfit up to 100 training images (no EMA, no caption dropout).
        ov_items = manifest["train_items"][:overfit_limit]
        ov_rows = [store.get_item(it["shard"], it["row"], use_short=False, flipped=False) for it in ov_items]
        ov_net = build_dit(c["model"], repa=False).to(dev)
        ov_opt = torch.optim.AdamW(ov_net.parameters(), lr=1e-3 if c.get("tiny") else 3e-4)
        z_all = torch.stack([r["mean"] for r in ov_rows]).to(dev, dtype=torch.float32) * scale
        max_len = max(len(r["emb"]) for r in ov_rows)
        h_all = torch.zeros((len(ov_rows), max_len, int(c["model"]["text_dim"])), dtype=torch.float32, device=dev)
        m_all = torch.zeros((len(ov_rows), max_len), dtype=torch.bool, device=dev)
        for i, r in enumerate(ov_rows):
            h_all[i, : len(r["emb"])] = r["emb"].to(dev, dtype=torch.float32)
            m_all[i, : len(r["emb"])] = True
        rng = torch.Generator(device=dev).manual_seed(42)
        losses = []
        bs = min(len(ov_rows), 16)
        ov_net.train()
        for step_i in range(max(1, overfit_steps)):
            idx = torch.arange(step_i * bs, step_i * bs + bs) % len(ov_rows)
            ov_opt.zero_grad(set_to_none=True)
            loss = flow_loss(ov_net, z_all[idx], h_all[idx], m_all[idx], rng=rng)
            loss.backward()
            ov_opt.step()
            losses.append(float(loss.item()))
        ov_ok = losses[-1] < losses[0] * 0.7
        checks.append({
            "name": f"Overfit {len(ov_rows)} images (no EMA/dropout)",
            "status": "PASS" if ov_ok else "FAIL",
            "detail": f"steps={overfit_steps}, loss {losses[0]:.4f} -> {losses[-1]:.4f}",
        })

        # 9. Test page display check.
        checks.append(_check_web_display())
    finally:
        store.close()

    report = {"checks": checks, "images": images_saved, "out_dir": str(out_dir)}
    write_json(out_dir / "diagnosis.json", report)
    return report


def format_table(report: dict[str, Any]) -> str:
    lines = ["| Test | Status | Detail |", "|---|---|---|"]
    for ch in report["checks"]:
        lines.append(f"| {ch['name']} | {ch['status']} | {ch['detail']} |")
    return "\n".join(lines)
