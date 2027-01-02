"""Dependency-free PNG chart and post-training scorecard generator (Pillow only)."""
from __future__ import annotations

import math
from pathlib import Path
from typing import Any

from PIL import Image, ImageDraw, ImageFont

from src.config import image_wh

BG = (247, 251, 255)
PANEL = (255, 255, 255)
BORDER = (185, 214, 243)
GRID = (220, 235, 249)
TEXT = (11, 37, 69)
DIM = (68, 99, 140)
BLUE = (11, 114, 231)
DEEP_BLUE = (7, 83, 196)
GREEN = (15, 108, 79)
AMBER = (180, 110, 0)
RED = (147, 41, 53)


def _font(size: int = 14) -> ImageFont.ImageFont:
    for cand in (
        "DejaVuSans.ttf",
        "arial.ttf",
        "segoeui.ttf",
        "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf",
    ):
        try:
            return ImageFont.truetype(cand, size=size)
        except Exception:
            continue
    return ImageFont.load_default()


def _clean_pairs(steps: list[Any], values: list[Any]) -> list[tuple[float, float]]:
    pts: list[tuple[float, float]] = []
    n = min(len(steps), len(values))
    for i in range(n):
        sv, vv = steps[i], values[i]
        if isinstance(sv, (int, float)) and isinstance(vv, (int, float)):
            if math.isfinite(sv) and math.isfinite(vv):
                pts.append((float(sv), float(vv)))
    return pts


def _fmt_num(v: float | None, digits: int = 4) -> str:
    if v is None or not math.isfinite(v):
        return "n/a"
    if abs(v) >= 1000:
        return f"{v:,.1f}"
    if 0 < abs(v) < 1e-3:
        return f"{v:.2e}"
    return f"{v:.{digits}f}"


def _size_label(res: dict[str, Any], st: dict[str, Any], c: dict[str, Any] | None = None) -> str:
    if c is not None:
        w, h = image_wh(c)
        return f"{w}×{h} px"
    wh = res.get("image_wh") or st.get("image_wh")
    if isinstance(wh, (list, tuple)) and len(wh) == 2 and all(isinstance(v, (int, float)) for v in wh):
        return f"{int(wh[0])}×{int(wh[1])} px"
    sz = res.get("image_size") if res.get("image_size") is not None else st.get("image_size")
    arch = res.get("architecture") or st.get("architecture")
    if sz == 360 and (res.get("landscape_360") or st.get("landscape_360") or arch == "nn4_umem"):
        w, h = image_wh({"model": {"latent": 45, "landscape_360": True}})
        return f"{w}×{h} px"
    if isinstance(sz, (int, float)):
        return f"{int(sz)} px"
    return "– px"


def _draw_series_panel(
    draw: ImageDraw.ImageDraw,
    box: tuple[int, int, int, int],
    title: str,
    series: list[tuple[str, list[tuple[float, float]], tuple[int, int, int]]],
    *,
    digits: int = 4,
) -> None:
    x0, y0, x1, y1 = box
    f_title = _font(16)
    f_sm = _font(12)
    draw.rounded_rectangle(box, radius=10, fill=PANEL, outline=BORDER, width=2)
    draw.text((x0 + 16, y0 + 12), title, fill=TEXT, font=f_title)

    # Legend: stay right-aligned on title row if space permits; otherwise wrap cleanly below title.
    legend_items = []
    for label, pts, color in series:
        last_txt = f"{label}: {_fmt_num(pts[-1][1], digits)}" if pts else f"{label}: –"
        item_w = int(draw.textlength(last_txt, font=f_sm)) + 22
        legend_items.append((last_txt, color, item_w))
    title_w = draw.textlength(title, font=f_title)
    total_leg_w = sum(w for _, _, w in legend_items) + 12 * max(0, len(legend_items) - 1)
    avail_title_row = (x1 - 16) - (x0 + 16 + int(title_w) + 20)
    if total_leg_w <= avail_title_row:
        lx = x1 - 16
        for last_txt, color, item_w in reversed(legend_items):
            lx -= item_w
            draw.rectangle((lx, y0 + 17, lx + 10, y0 + 27), fill=color)
            draw.text((lx + 14, y0 + 14), last_txt, fill=DIM, font=f_sm)
            lx -= 12
        plot_top = y0 + 46
    else:
        lx, ly = x0 + 16, y0 + 36
        for last_txt, color, item_w in legend_items:
            if lx + item_w > x1 - 16 and lx > x0 + 16:
                lx = x0 + 16
                ly += 18
            draw.rectangle((lx, ly + 3, lx + 10, ly + 13), fill=color)
            draw.text((lx + 14, ly), last_txt, fill=DIM, font=f_sm)
            lx += item_w + 12
        plot_top = ly + 24

    all_pts = [p for _lbl, pts, _c in series for p in pts]
    if all_pts:
        ys_raw = [p[1] for p in all_pts]
        ymin_r, ymax_r = min(ys_raw), max(ys_raw)
        yspan_r = ymax_r - ymin_r
        if yspan_r < 1e-12:
            pad_r = max(abs(ymin_r) * 0.1, 0.05)
            ymin_r -= pad_r
            ymax_r += pad_r
            yspan_r = ymax_r - ymin_r
        tick_labels = [_fmt_num(ymax_r - (i / 4.0) * yspan_r, digits) for i in range(5)]
        max_lbl_w = max(int(math.ceil(draw.textlength(lbl, font=f_sm))) for lbl in tick_labels)
        left_margin = max(76, max_lbl_w + 20)
    else:
        tick_labels = []
        left_margin = 76

    px0, py0, px1, py1 = x0 + left_margin, plot_top, x1 - 22, y1 - 34
    pw, ph = max(1, px1 - px0), max(1, py1 - py0)
    if not all_pts:
        draw.rectangle((px0, py0, px1, py1), outline=GRID, width=1)
        draw.text((px0 + 18, py0 + ph // 2 - 8), "No recorded points yet", fill=DIM, font=f_sm)
        return

    xs = [p[0] for p in all_pts]
    ys = [p[1] for p in all_pts]
    xmin, xmax = min(xs), max(xs)
    ymin, ymax = min(ys), max(ys)
    xspan = max(xmax - xmin, 1.0)
    yspan = ymax - ymin
    if yspan < 1e-12:
        pad = max(abs(ymin) * 0.1, 0.05)
        ymin -= pad
        ymax += pad
        yspan = ymax - ymin

    # Horizontal grid + full right-aligned Y ticks (never truncated)
    for i, lbl in enumerate(tick_labels):
        frac = i / 4.0
        yy = py0 + int(frac * ph)
        draw.line((px0, yy, px1, yy), fill=GRID, width=1)
        tw = draw.textlength(lbl, font=f_sm)
        draw.text((int(px0 - 8 - tw), yy - 7), lbl, fill=DIM, font=f_sm)

    # Unique X ticks positioned at their exact step coordinates
    tick_steps = sorted({int(round(xmin + (i / 4.0) * (xmax - xmin))) for i in range(5)})
    for step_v in tick_steps:
        xx = px0 + (0.5 * pw if xmax == xmin else (step_v - xmin) / xspan * pw)
        draw.line((xx, py1, xx, py1 + 4), fill=BORDER, width=1)
        txt = f"{step_v:,}"
        tw = draw.textlength(txt, font=f_sm)
        draw.text((int(xx - tw / 2), py1 + 8), txt, fill=DIM, font=f_sm)

    draw.rectangle((px0, py0, px1, py1), outline=BORDER, width=1)

    for _label, pts, color in series:
        if not pts:
            continue
        coords = [
            (px0 + (0.5 * pw if xmax == xmin else (sx - xmin) / xspan * pw), py1 - (sy - ymin) / yspan * ph)
            for sx, sy in pts
        ]
        if len(coords) >= 2:
            draw.line(coords, fill=color, width=3, joint="curve")
        lx_pt, ly_pt = coords[-1]
        draw.ellipse((lx_pt - 4, ly_pt - 4, lx_pt + 4, ly_pt + 4), fill=color)


def generate_training_graphs(
    out_dir: Path,
    *,
    history: dict[str, Any] | None = None,
    stats: dict[str, Any] | None = None,
    results: dict[str, Any] | None = None,
    project_name: str = "Image Training Lab",
    post_checks: list[dict[str, Any]] | None = None,
    c: dict[str, Any] | None = None,
) -> list[Path]:
    """Render training curves and post-training test scorecard PNGs into `out_dir`."""
    out_dir.mkdir(parents=True, exist_ok=True)
    hist = history or {}
    st = stats or {}
    res = results or {}
    steps = list(hist.get("step") or [])
    generated: list[Path] = []
    f_hdr = _font(22)
    f_sub = _font(13)
    f_lbl = _font(13)
    f_val = _font(22)

    # 1. Loss & validation velocity MSE
    p1 = out_dir / "loss_and_val.png"
    img1 = Image.new("RGB", (1200, 460), BG)
    d1 = ImageDraw.Draw(img1)
    d1.text((28, 16), f"{project_name} — Training Loss & Validation Velocity MSE", fill=TEXT, font=f_hdr)
    d1.text((28, 46), f"Algorithm: {st.get('loss_type', 'sc_hfr_latent')} · Step: {int(st.get('step') or 0):,} · Cycle: {int(st.get('cycle') or 0)}", fill=DIM, font=f_sub)
    _draw_series_panel(
        d1,
        (24, 78, 1176, 434),
        "Loss & Velocity MSE vs Step",
        [
            ("Train Loss", _clean_pairs(steps, list(hist.get("loss") or [])), BLUE),
            ("Val Velocity MSE", _clean_pairs(steps, list(hist.get("val") or [])), GREEN),
        ],
    )
    img1.save(p1, format="PNG")
    generated.append(p1)

    # 2. SigLIP & KID
    p2 = out_dir / "siglip_and_kid.png"
    img2 = Image.new("RGB", (1200, 460), BG)
    d2 = ImageDraw.Draw(img2)
    d2.text((28, 16), f"{project_name} — SigLIP Alignment & KID Quality", fill=TEXT, font=f_hdr)
    _draw_series_panel(
        d2,
        (24, 62, 588, 434),
        "SigLIP Paired Score (higher better)",
        [("SigLIP", _clean_pairs(steps, list(hist.get("clip") or [])), DEEP_BLUE)],
    )
    _draw_series_panel(
        d2,
        (612, 62, 1176, 434),
        "KID (lower better)",
        [("KID", _clean_pairs(steps, list(hist.get("kid") or [])), AMBER)],
    )
    img2.save(p2, format="PNG")
    generated.append(p2)

    # 3. Speed, LR, Grad Norm & Data Wait %
    p3 = out_dir / "speed_lr_grad.png"
    img3 = Image.new("RGB", (1200, 620), BG)
    d3 = ImageDraw.Draw(img3)
    d3.text((28, 16), f"{project_name} — Learning Speed, Throughput & Gradient Diagnostics", fill=TEXT, font=f_hdr)
    _draw_series_panel(
        d3,
        (24, 62, 588, 326),
        "Learning Rate (lr)",
        [("LR", _clean_pairs(steps, list(hist.get("lr") or [])), DEEP_BLUE)],
        digits=6,
    )
    _draw_series_panel(
        d3,
        (612, 62, 1176, 326),
        "Training Speed (images / sec)",
        [("imgs/s", _clean_pairs(steps, list(hist.get("images_per_sec") or [])), GREEN)],
        digits=2,
    )
    _draw_series_panel(
        d3,
        (24, 344, 588, 596),
        "Gradient Norm",
        [("grad_norm", _clean_pairs(steps, list(hist.get("grad_norm") or [])), RED)],
        digits=3,
    )
    _draw_series_panel(
        d3,
        (612, 344, 1176, 596),
        "Data Wait (%)",
        [("wait%", _clean_pairs(steps, list(hist.get("data_wait_pct") or [])), AMBER)],
        digits=1,
    )
    img3.save(p3, format="PNG")
    generated.append(p3)

    # 4. Post-training test summary scorecard (wrap all checks dynamically so none are clipped)
    checks = post_checks or []
    check_lines: list[str] = []
    if checks:
        cur_line = ""
        max_line_w = 1104
        for ch in checks:
            part = f"{ch.get('name')}: {ch.get('status')}"
            cand = f"{cur_line}   |   {part}" if cur_line else part
            # Measure with a temporary 1x1 draw context
            if cur_line and ImageDraw.Draw(Image.new("RGB", (1, 1))).textlength(cand, font=f_sub) > max_line_w:
                check_lines.append(cur_line)
                cur_line = part
            else:
                cur_line = cand
        if cur_line:
            check_lines.append(cur_line)
    else:
        check_lines.append("Run post-training tests to record FP32, velocity, retrieval, sharpness & copy-check status.")
    checks_box_h = max(88, 52 + len(check_lines) * 20)
    img4_h = 408 + checks_box_h + 24

    p4 = out_dir / "post_test_summary.png"
    img4 = Image.new("RGB", (1200, img4_h), BG)
    d4 = ImageDraw.Draw(img4)
    d4.text((28, 18), f"{project_name} — Post-Training Test Scorecard", fill=TEXT, font=f_hdr)
    d4_step = int(res["step"] if res.get("step") is not None else (st.get("step") or 0))
    d4_cycle = int(res["cycle"] if res.get("cycle") is not None else (st.get("cycle") or 0))
    d4.text(
        (28, 48),
        f"Step: {d4_step:,} · Cycle: {d4_cycle} · "
        f"Size: {_size_label(res, st, c)} · "
        f"Loss Method: {st.get('loss_type', 'sc_hfr_latent')} · Eval Pairs: {res.get('n_eval', 0)}",
        fill=DIM,
        font=f_sub,
    )

    pt1, pt5 = res.get("prompt_top1_pct"), res.get("prompt_top5_pct")
    r1, r5 = res.get("real_top1_pct"), res.get("real_top5_pct")
    p_top_txt = f"{pt1:.1f}% / {f'{pt5:.1f}%' if isinstance(pt5, (int, float)) else '–'}" if isinstance(pt1, (int, float)) else "–"
    r_top_txt = f"{r1:.1f}% / {f'{r5:.1f}%' if isinstance(r5, (int, float)) else '–'}" if isinstance(r1, (int, float)) else "–"
    tiles = [
        ("Training Loss", _fmt_num(st.get("loss"), 4), BLUE),
        ("Velocity MSE (Val)", _fmt_num(res.get("val_loss") if res.get("val_loss") is not None else st.get("val"), 4), GREEN),
        ("CQI (Pixel %)", f"{res['cqi']:.1f}%" if isinstance(res.get("cqi"), (int, float)) else "–", DEEP_BLUE),
        ("L-CQI (Latent %)", f"{res['l_cqi']:.1f}%" if isinstance(res.get("l_cqi"), (int, float)) else "–", DEEP_BLUE),
        ("SigLIP Score", _fmt_num(st.get("clip"), 4), BLUE),
        ("KID", _fmt_num(res.get("kid") if res.get("kid") is not None else st.get("kid"), 5), AMBER),
        ("Prompt Top-1 / Top-5", p_top_txt, GREEN),
        ("Real Top-1 / Top-5", r_top_txt, GREEN),
        ("Sharpness Ratio", f"{res['sharpness_pct']:.1f}%" if isinstance(res.get("sharpness_pct"), (int, float)) else "–", AMBER),
        ("Training Speed", f"{st['images_per_sec']:.2f} img/s" if isinstance(st.get("images_per_sec"), (int, float)) else "–", DEEP_BLUE),
        ("Learning Rate", _fmt_num(st.get("lr"), 6), BLUE),
        ("Grad Norm", _fmt_num(st.get("grad_norm"), 3), RED),
    ]
    tw, th = 274, 88
    gap = 18
    for idx, (lbl, val, col) in enumerate(tiles):
        r, c_col = divmod(idx, 4)
        bx0 = 24 + c_col * (tw + gap)
        by0 = 86 + r * (th + 16)
        d4.rounded_rectangle((bx0, by0, bx0 + tw, by0 + th), radius=10, fill=PANEL, outline=BORDER, width=2)
        d4.rectangle((bx0, by0, bx0 + 6, by0 + th), fill=col)
        d4.text((bx0 + 16, by0 + 14), lbl, fill=DIM, font=f_lbl)
        d4.text((bx0 + 16, by0 + 40), val, fill=TEXT, font=f_val)

    by = 408
    d4.rounded_rectangle((24, by, 1176, by + checks_box_h), radius=10, fill=PANEL, outline=BORDER, width=2)
    d4.text((40, by + 12), "Post-Training Verification Checks", fill=TEXT, font=_font(15))
    for i, line in enumerate(check_lines):
        d4.text((40, by + 40 + i * 20), line, fill=DIM, font=f_sub)
    img4.save(p4, format="PNG")
    generated.append(p4)

    return generated
