"""Print the research changelog and a Markdown forecast without launching the trainer."""
import argparse
import math
from pathlib import Path

from src.config import ROOT, load_config, objective_tags, read_json, with_image_size
from src.train.schedule import Event, lr_at_step, periodic_events


def positive(value):
    n = int(value)
    if n <= 0:
        raise argparse.ArgumentTypeError("Expected a positive integer")
    return n


def forecast(c, rows, batch, world):
    t = c["train"]
    effective = batch * world * t["grad_accum"]
    cycles = t.get("cycles")
    unlimited = cycles == "max"
    budget = rows * cycles if isinstance(cycles, int) else None
    total = math.ceil(budget / effective) if budget else t["total_steps"]
    if unlimited:
        total = max(total, t.get("eval_every_cycles", 25) * math.ceil(rows / effective))
    lr_cfg = t
    if c.get("model", {}).get("architecture") == "nn4_umem" and not unlimited:
        # Match train.py: short selections should not spend half the run warming up.
        warm = min(t["warmup_steps"], max(1, math.ceil(0.05 * total)))
        lr_cfg = dict(t, warmup_steps=warm)
    warmup = min(lr_cfg["warmup_steps"], max(1, total // 2))
    every = t.get("eval_every_cycles", 25)
    report = t.get("results_every_cycles", 0)
    first_eval = math.ceil(rows * every / effective) if cycles is not None else t["eval_every"]
    points = {1, warmup, first_eval, total, t["checkpoint_every"], t.get("first_save", 0)}
    for part in (0.25, 0.5, 0.7, 0.8, 0.9, 0.99):
        points.add(math.ceil(part * (budget / effective if budget else total)))
    print("\n## Configured schedule forecast\n")
    print(f"Training rows {rows:,} · {c['data']['image_size']} px · {world} replicas × {batch} images "
          f"× {t['grad_accum']} accumulation steps = {effective} images per update.\n")
    print(f"Loss `{t.get('loss_type', 'sc_hfr_latent')}` · schedule `{t.get('lr_schedule', 'hold_cosine')}` · "
          f"recipe flags `{objective_tags(t)}`.\n")
    if unlimited:
        print("Open-ended training. The last row is a planning horizon. Patience can change the rate or end the run.\n")
    else:
        print(f"Planned updates {total:,}. The final full batch includes "
              f"{total * effective - budget if budget else 0} images beyond the requested cycle count.\n")
    print("Selected updates assume no retries, batch changes, wall-clock saves or early stop.\n")
    print("| Update | Images | Full cycles | Learning rate | Scheduled events |")
    print("|---:|---:|---:|---:|---|")
    for step in sorted(x for x in points if 0 < x <= total):
        images = step * effective
        progress = min(1.0, images / budget) if budget else None
        lr = lr_at_step(lr_cfg, step, total_override=total, no_decay=unlimited, progress=progress)
        prev, cycle = (images - effective) // rows, images // rows
        final = not unlimited and step == total
        flags = periodic_events(t, step, final=final,
                                cycle_due=cycles is not None and cycle // every > prev // every,
                                report_due=bool(report and cycle // report > prev // report))
        if final and t.get("show_results_after_training", True):
            flags |= Event.REPORT
        names = ", ".join(event.name.lower() for event in Event if flags & event) or "–"
        print(f"| {step:,} | {images:,} | {cycle:,} | {lr:.6g} | {names} |")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path)
    source = parser.add_mutually_exclusive_group()
    source.add_argument("--data-dir", type=Path, help="Prepared folder containing manifest.json")
    source.add_argument("--rows", type=positive, help="Training rows after the validation split")
    parser.add_argument("--batch", type=positive, help="Batch per replica for the forecast")
    parser.add_argument("--world", type=positive, default=1, help="Number of training replicas")
    args = parser.parse_args()
    rows = args.rows
    if rows is not None or args.data_dir:
        c = load_config(args.config)
        if args.data_dir:
            manifest = read_json(args.data_dir / "manifest.json", {})
            rows = len(manifest.get("train_items", []))
            if not rows or not manifest.get("manifest_hash"):
                parser.error("Expected a prepared manifest with training rows")
            c = with_image_size(c, manifest.get("image_size", c["data"]["image_size"]))
        batch = args.batch or c["train"]["batch_per_gpu"]
        if batch == "auto":
            parser.error("Supply --batch to forecast an automatic batch size without probing the GPU")
    print((ROOT / "docs" / "RESEARCH_CHANGES.md").read_text(encoding="utf8"))
    if rows is not None:
        forecast(c, rows, int(batch), args.world)


if __name__ == "__main__":
    main()
