"""Paired analysis. Only export aggregate measures, anonymous row scores and generated samples."""
import base64
import html
import io
import statistics
import zipfile

import numpy as np
from PIL import Image

from common import GROUP, progress, read, write

ARMS = ("baseline", "candidate")


def paired(rows):
    # Preserve shared prompts across seeds and shared distractors within a group.
    hits = np.asarray([[arm["hits"] for arm in pair] for pair in rows], dtype=np.float64)
    blocks = hits.reshape(len(rows), 2, -1, GROUP).mean(-1)
    seeds, _, groups = blocks.shape
    rng = np.random.default_rng(314159)
    samples = []
    for _ in range(4096):
        s = rng.integers(0, seeds, seeds)
        g = rng.integers(0, groups, groups)
        samples.append(blocks[s][:, :, g].mean(axis=(0, 2)))
    a, b = np.asarray(samples).T
    base, new = blocks.mean(axis=(0, 2))
    def interval(x):
        return np.percentile(x, [2.5, 97.5]).tolist()
    return dict(base=float(base), candidate=float(new), difference=float(new-base),
                relative=float(new/base-1) if base > 0 else None, difference_ci=interval(b-a),
                candidate_ci=interval(b), target_margin_ci=interval(b-1.5*a))


def summarize(rows, training, c):
    score = paired(rows)
    def means(data, key):
        return [statistics.mean(pair[i][key] for pair in data) for i in range(2)]
    for key in ("mean_cosine", "mean_margin", "velocity_mse", "diversity", "sample_ms", "real_accuracy"):
        score[key] = means(rows, key)
    for key in ("train_s", "peak_allocated_gib", "images_s"):
        score[key] = means(training, key)
    # These predeclared safeguards distinguish improvement from noise, mismatched labels,
    # collapsed images, or extra training cost. No result updates the production app.
    score["checks"] = dict(
        enough_seeds=len(rows) >= 3,
        enough_prompts=c["holdout"] >= 256,
        real_photos_retrievable=min(score["real_accuracy"]) >= .5,
        baseline_above_chance=score["base"] > 1/GROUP,
        candidate_above_chance=score["candidate_ci"][0] > 1/GROUP,
        relative_gain_at_least_50=score["relative"] is not None and score["relative"] >= .5-1e-10,
        supported_by_interval=score["target_margin_ci"][0] >= 0,
        absolute_gain_at_least_5_points=score["difference"] >= .05,
        no_seed_regression=all(b["accuracy"] >= a["accuracy"] for a, b in rows),
        cosine_maintained=score["mean_cosine"][1] >= score["mean_cosine"][0],
        margin_maintained=score["mean_margin"][1] >= score["mean_margin"][0],
        mse_within_2pct=score["velocity_mse"][1] <= 1.02*score["velocity_mse"][0],
        diversity_maintained=score["diversity"][1] >= .95*score["diversity"][0],
        training_overhead_within_15pct=score["train_s"][1] <= 1.15*score["train_s"][0])
    return score


def verdict(c, scales, complete):
    if not complete:
        return "Partial run. Awaiting matched pairs."
    if len(c["sizes"]) < 2 or len(c["seeds"]) < 3 or c["holdout"] < 256:
        return "Pilot only. Insufficient evidence for a scaling claim."
    if all(all(r["checks"].values()) for r in scales):
        return "Met the predeclared research criteria. Confirm on new data and review the images."
    return "The 50% target with all safeguards was not established."


def preview(path):
    with Image.open(path) as img:
        img.thumbnail((360, 202))
        buf = io.BytesIO()
        img.save(buf, format="JPEG", quality=88)
    return "data:image/jpeg;base64," + base64.b64encode(buf.getvalue()).decode()


def report(root):
    c, ready = read(root/"config.json"), read(root/"ready.json")
    public = {k: v for k, v in c.items() if k != "data"}
    result = dict(config=public, preparation=ready, runs=[], scales=[])
    galleries = []
    files = []
    labels = read(root/"manifest.json")[c["holdout"]:2*c["holdout"]] if c["share_prompts"] else None
    for n in c["sizes"]:
        runs, rows = [], []
        for seed in c["seeds"]:
            paths = [root/f"n{n}-s{seed}-{arm}" for arm in ARMS]
            if not all((p/"complete.json").exists() for p in paths):
                continue
            info = [read(p/"complete.json") for p in paths]
            step = c["updates"]
            scores = [read(p/f"{step}-test.json") for p in paths]
            if info[0]["initial_hash"] != info[1]["initial_hash"]:
                raise ValueError("Initial weights differ. Pair rejected.")
            if (scores[0]["scorer_revision"] != scores[1]["scorer_revision"]
                    or scores[0]["real_accuracy"] != scores[1]["real_accuracy"]):
                raise ValueError("Inconsistent reference scores. Pair rejected.")
            result["runs"].append(dict(size=n, seed=seed, train=info, held_out=scores))
            runs.append(info)
            rows.append(scores)
            for p in paths:
                files.extend(p.glob("*-validation.json"))
                files.extend(p.glob("*-*/*.png"))
            if len(runs) == 1:
                gallery = [f"<h3>{n:,} photos · seed {seed} · held-out generations</h3>",
                           "<p>Fixed SC-HFR on the left · early alignment on the right. Same noise per pair.</p>"]
                for j in range(c["previews"]):
                    imgs = [preview(p/f"{step}-test"/f"{j:04d}.png") for p in paths]
                    text = html.escape(labels[j]["caption"]) if labels else f"Prompt {j+1}"
                    gallery.append(f'<article><b>{text}</b><br><img src="{imgs[0]}"><img src="{imgs[1]}">'
                                   f'<br>Matched target · {scores[0]["hits"][j]} / {scores[1]["hits"][j]}</article>')
                galleries.append("".join(gallery))
        if rows:
            item = summarize(rows, runs, c)
            result["scales"].append(dict(size=n, pairs=len(rows), passes=c["updates"]*c["batch"]/n, **item))

    complete = len(result["runs"]) == len(c["seeds"])*len(c["sizes"])
    decision = verdict(c, result["scales"], complete)
    result.update(complete=complete, decision=decision)
    markup = ["""<!doctype html><html lang="en"><meta charset="utf-8"><meta name="viewport" content="width=device-width">
    <title>Fixed SC-HFR research</title><style>
    body{font:16px/1.55 system-ui;color:#132c3e;background:#f5f9fc;max-width:1050px;margin:3% auto;padding:0 4%}
    article,table{background:white;margin:12px 0;padding:14px;border-radius:12px}
    img{width:48%;margin:1%} th,td{padding:9px;text-align:left} h1{line-height:1.15}
    section{overflow-x:auto} strong{color:#00665f}</style><body>
    <h1>Fixed SC-HFR and early alignment</h1>""", f"<strong>{decision}</strong>",
    f"<p>{c['updates']:,} updates × {c['batch']} images per arm · {c['display_width']} × {c['height']} · "
    f"{c['sample_steps']} sampling steps · {c['holdout']} unseen test prompts per seed. "
    "Each generated image competes against seven distractor captions. Chance is 12.5%. "
    "This measures prompt retrieval. Inspect visual quality separately.</p>",
    f"<p>Shared preparation {ready['preparation_seconds']:.1f}s including {ready['teacher_seconds']:.1f}s for "
    f"the candidate teacher. {ready['automatic']:,} automatically captioned images. "
    "Training times exclude preparation, scoring and checkpoint writes.</p>",
    "<section><table><tr><th>Photos</th><th>Seeds</th><th>Baseline</th><th>Candidate</th>"
    "<th>Relative gain</th><th>Difference · 95% interval in points</th><th>Images/s · A / B</th></tr>"]
    details = []
    for r in result["scales"]:
        gain = f"{r['relative']:+.1%}" if r["relative"] is not None else "undefined"
        lo, hi = r["difference_ci"]
        markup.append(f"<tr><td>{r['size']:,}</td><td>{r['pairs']}</td><td>{r['base']:.1%}</td>"
                      f"<td>{r['candidate']:.1%}</td><td>{gain}</td>"
                      f"<td>{100*r['difference']:+.1f} [{100*lo:+.1f}, {100*hi:+.1f}]</td>"
                      f"<td>{r['images_s'][0]:.2f} / {r['images_s'][1]:.2f}</td></tr>")
        details.append(f"<h3>{r['size']:,} training photos</h3><table><tr><th>Measure</th><th>Baseline</th><th>Candidate</th></tr>")
        for key in ("real_accuracy", "mean_cosine", "mean_margin", "velocity_mse", "diversity",
                    "train_s", "sample_ms", "peak_allocated_gib"):
            a, b = r[key]
            details.append(f"<tr><td>{key.replace('_',' ')}</td><td>{a:.4f}</td><td>{b:.4f}</td></tr>")
        missing = ", ".join(k.replace("_"," ") for k, v in r["checks"].items() if not v)
        details.append(f"</table><p>Unmet checks · {missing or 'none'}</p>")
        progress("report", f"{r['size']} photos · {r['base']:.2%} → {r['candidate']:.2%} · relative {gain}")
    markup.extend(["</table></section>", *details, "<h2>Learning progress</h2><section><table>"
                   "<tr><th>Photos</th><th>Seed</th><th>Arm</th><th>Update</th><th>Training s</th>"
                   "<th>Validation top-1</th><th>Cosine</th><th>Velocity MSE</th></tr>"])
    for pair in result["runs"]:
        for info in pair["train"]:
            for point in info["history"]:
                if point["split"] == "validation":
                    markup.append(f"<tr><td>{pair['size']}</td><td>{pair['seed']}</td><td>{info['arm']}</td>"
                                  f"<td>{point['step']}</td><td>{point['train_s']:.1f}</td>"
                                  f"<td>{point['accuracy']:.1%}</td><td>{point['cosine']:.4f}</td>"
                                  f"<td>{point['mse']:.5f}</td></tr>")
    markup.extend(["</table></section>", *galleries, "</body></html>"])
    write(root/"results.json", result)
    (root/"report.html").write_text("".join(markup), encoding="utf-8")
    tmp = root/"report.zip.part"
    with zipfile.ZipFile(tmp, "w", compression=zipfile.ZIP_DEFLATED, compresslevel=3) as z:
        for f in [root/"results.json", root/"report.html", *sorted(files)]:
            z.write(f, f.relative_to(root).as_posix())
    tmp.replace(root/"report.zip")
    progress("report", f"{decision} {root/'report.zip'}")
