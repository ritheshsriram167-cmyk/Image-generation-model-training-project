"""Phase 2 tests: 200-image pipeline, crash recovery, dedup, alpha->white, subset selector, packed shards."""
import io
import zipfile
from pathlib import Path

import numpy as np
import pytest
from PIL import Image

from src.config import load_config, read_json
from src.data.catalog import make_plan, sampled_rows, scan_source
from src.data.coordinator import coordinate
from src.data.shards import ShardStore, claim_work_unit, release_incomplete_claims
from src.data.verify import verify_run
from src.data.worker import caption_ok, compare_beams, decode_and_crop, flippable, medium_caption, normalize_caption, run_worker


def _make_dataset(folder: Path, count: int = 200) -> Path:
    folder.mkdir(parents=True, exist_ok=True)
    for i in range(count):
        # Distinct gradients/colors so near-dup filter keeps most images.
        arr = np.zeros((48, 56, 3), dtype=np.uint8)
        arr[:, :, 0] = (i * 37) % 256
        arr[:, :, 1] = (i * 71) % 256
        arr[:24, :, 2] = (i * 113) % 256
        arr[24:, :28, 2] = (i * 17 + 80) % 256
        Image.fromarray(arr).save(folder / f"img_{i:04d}.png")
    # Add corrupt, tiny, extreme aspect, exact duplicate, and transparent RGBA images.
    (folder / "bad.jpg").write_bytes(b"not an image")
    Image.new("RGB", (12, 12), "red").save(folder / "tiny.png")
    Image.new("RGB", (200, 40), "blue").save(folder / "wide.png")
    (folder / "dup_exact.png").write_bytes((folder / "img_0000.png").read_bytes())
    rgba = Image.new("RGBA", (40, 40), (0, 0, 0, 0))
    for y in range(20):
        for x in range(20):
            rgba.putpixel((x, y), (255, 0, 0, 255))
    rgba.save(folder / "alpha.png")
    return folder


def test_caption_helpers_and_alpha_compositing(tmp_path):
    raw = " The image shows a red bicycle by a wall. It has shiny spokes."
    norm = normalize_caption(raw)
    assert norm == "a red bicycle by a wall. It has shiny spokes."
    assert medium_caption(norm) == "a red bicycle by a wall. It has shiny spokes."
    assert caption_ok(norm)
    assert not caption_ok("dog dog dog dog")
    assert not flippable("a street sign on the left")
    assert flippable("sunny mountain lake")

    rgba_path = tmp_path / "trans.png"
    im = Image.new("RGBA", (64, 64), (0, 0, 0, 0))
    im.save(rgba_path)
    out = decode_and_crop({"id": "t1", "path": str(rgba_path), "member": -1}, 32, 64, 16)
    assert out["ok"] is True
    # Fully transparent image must composite onto pure white (255, 255, 255).
    assert tuple(out["vae_arr"][0, 0].tolist()) == (255, 255, 255)


def test_200_image_pipeline_and_crash_recovery(tmp_path):
    src = _make_dataset(tmp_path / "inputs" / "ds", 200)
    c = load_config(tiny=True, overrides={
        "storage": {"scratch_dir": str(tmp_path / "scratch")},
        "data": {"input_root": str(tmp_path / "inputs")},
    })
    run_dir = tmp_path / "scratch" / "run"
    coord = coordinate(c, [str(src)], run_dir)
    assert coord["found"] == 205
    assert coord["reasons"]["unreadable"] == 1
    assert coord["reasons"]["too_small"] == 1
    assert coord["reasons"]["aspect_ratio"] == 1
    assert coord["reasons"]["exact_duplicate"] == 1

    # Simulate a worker crashing mid-claim (unit moved to claimed/ with no .done marker).
    claimed = claim_work_unit(run_dir, "crash_worker")
    assert claimed is not None
    assert release_incomplete_claims(run_dir) == 1

    # Run full worker + verify.
    w_res = run_worker(c, run_dir)
    assert w_res["units"] == coord["units"]
    manifest = verify_run(c, run_dir)
    assert manifest["counts"]["kept"] == manifest["counts"]["train"] + manifest["counts"]["validation"]
    assert manifest["counts"]["kept"] >= 10
    assert (run_dir / "empty_text.safetensors").is_file()
    assert len(read_json(run_dir / "pairs" / "pairs.json")) == min(50, manifest["counts"]["kept"])

    # Verify memory-mapped packed ShardStore access.
    store = ShardStore(run_dir, manifest)
    try:
        item = manifest["train_items"][0]
        rec = store.get_item(item["shard"], item["row"])
        assert rec["mean"].shape == (4, 4, 4) and rec["logvar"].shape == (4, 4, 4)
        assert rec["emb"].shape[-1] == c["model"]["text_dim"]
    finally:
        store.close()


def test_seeded_subset_selector_across_folder_and_zip(tmp_path):
    in_root = tmp_path / "inputs"
    f1 = in_root / "a"
    f1.mkdir(parents=True)
    for i in range(9):
        Image.new("RGB", (32, 32), (i * 20, 0, 0)).save(f1 / f"{i}.png")
    zp = in_root / "b.zip"
    with zipfile.ZipFile(zp, "w") as zf:
        for i in range(91):
            buf = io.BytesIO()
            Image.new("RGB", (32, 32), (0, i * 2, 0)).save(buf, format="PNG")
            zf.writestr(f"sub/{i}.png", buf.getvalue())
    c = load_config(tiny=True, overrides={
        "storage": {"scratch_dir": str(tmp_path / "scratch")},
        "data": {"input_root": str(in_root)},
    })
    rows = [scan_source(c, str(f1)), scan_source(c, str(zp))]
    assert rows[0]["images"] == 9 and rows[1]["images"] == 91
    small = make_plan(c, rows, "percent", 10)
    assert small["count"] == 10
    assert [r["selected"] for r in small["sources"]] == [1, 9]
    for pct in (10, 20, 50, 90, 100):
        plan = make_plan(c, rows, "percent", pct, seed=123)
        selected = list(sampled_rows(c, plan))
        assert len(selected) == pct
        assert selected == list(sampled_rows(c, make_plan(c, rows[::-1], "percent", pct, seed=123)))
        for source in plan["sources"]:
            assert sum(row[0] == source["id"] for row in selected) == source["selected"]

    assert make_plan(c, rows, "percent", 20)["count"] == 20
    assert make_plan(c, rows, "percent", 50)["count"] == 50
    assert make_plan(c, rows, "count", 10)["count"] == 10
    assert make_plan(c, rows, "all", 100)["count"] == 100
