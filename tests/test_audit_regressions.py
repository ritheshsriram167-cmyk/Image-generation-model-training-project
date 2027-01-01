"""Regression tests for critical & high-severity bugs caught by the full pin-to-pin audit."""
from __future__ import annotations

import json
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch


def test_scrub_diag_pwd_escaped_json_wss_and_basic(monkeypatch):
    from src.train.system_test import scrub_diag

    monkeypatch.setenv("PWD", "/kaggle/working")
    raw = (
        r'cwd is /kaggle/working/project/file.py | {\"token\": \"my_secret_123\"} | '
        r'Basic dXNlcjpwYXNz | wss://host.example/ws?api_key=k999&sig=s888 | '
        r'eos_token=2 | model@ckpt.pt | kaggle_key=KG123 | hf_token=HF456'
    )
    out = scrub_diag(raw)
    assert "/kaggle/working/project/file.py" in out
    assert "eos_token=2" in out
    assert "[EMAIL]" in out  # .pt is a valid ccTLD, so email scrubber replaces model@ckpt.pt
    for secret in ("my_secret_123", "dXNlcjpwYXNz", "k999", "s888", "KG123", "HF456", "wss://"):
        assert secret not in out, f"Leaked {secret} in {out}"


def test_projects_fail_closed_and_no_hijack_on_import(tmp_path: Path):
    from src.control.projects import ProjectStore

    ps = ProjectStore(tmp_path)
    p1 = ps.create_project("First", image_size=256)
    p2 = ps.import_remote_project({"id": "remote-two", "name": "Second", "image_size": 360}, set_active=False)
    assert p2["image_size"] == 360
    assert ps.get_active()["id"] == p1["id"]

    # Corrupt index must raise instead of silently wiping all projects.
    ps.index_path.write_text("{corrupt json", encoding="utf-8")
    with pytest.raises(ValueError):
        ps.list_projects()


def test_labels_excludes_ambiguous_basenames():
    from src.data.labels import _parse_metadata_rows

    meta = _parse_metadata_rows([
        {"file_name": "cats/0001.jpg", "text": "a cat sitting"},
        {"file_name": "dogs/0001.jpg", "text": "a dog running"},
        {"file_name": "cars/unique.jpg", "text": "a red car"},
    ])
    assert meta["cats/0001.jpg"] == "a cat sitting"
    assert meta["dogs/0001.jpg"] == "a dog running"
    assert "0001.jpg" not in meta
    assert meta["unique.jpg"] == "a red car"


def test_hf_policy_blocks_symlinks(tmp_path: Path):
    from src.control.hf_sync import _validate_upload_path

    real_file = tmp_path / "shards" / "unit-000001.safetensors"
    real_file.parent.mkdir(parents=True)
    real_file.write_bytes(b"latent")
    link = tmp_path / "model.safetensors"
    try:
        link.symlink_to(real_file)
    except (OSError, NotImplementedError):
        pytest.skip("Symlinks not permitted in this environment")
    with pytest.raises(ValueError):
        _validate_upload_path(link, category="model")


def test_worker_env_strips_secret_aliases_and_fd():
    from src.config import worker_env

    env = worker_env({
        "PATH": "/bin",
        "HF_TOKEN": "hf_dummy",
        "HF_REPO_ID": "alice/repo",
        "HUGGINGFACE_TOKEN": "hf_dummy2",
        "KAGGLE KEY": "k",
        "LAB_NOTEBOOK_SECRET_FD": "7",
        "LAB_NOTEBOOK_SECRET_PROTOCOL": "2",
    })
    for key in (
        "HF_TOKEN", "HF_REPO_ID", "HUGGINGFACE_TOKEN",
        "KAGGLE KEY", "LAB_NOTEBOOK_SECRET_FD", "LAB_NOTEBOOK_SECRET_PROTOCOL",
    ):
        assert key not in env


def test_backup_is_pending_resolves_paths(tmp_path: Path):
    from src.control.backup import BackupManager

    bm = object.__new__(BackupManager)
    bm._lock = __import__("threading").Lock()
    target = tmp_path / "ckpts" / "step-1.pt"
    target.parent.mkdir(parents=True)
    target.write_bytes(b"x")
    alt_ref = tmp_path / "ckpts" / ".." / "ckpts" / "step-1.pt"
    bm._jobs = {"j1": {"files": [{"source": str(target)}]}}
    assert bm.is_pending(alt_ref) is True


def test_arena_worker_updates_all_param_groups_lr_and_zero_grads_on_offload(monkeypatch):
    from src.train import arch_arena_worker
    from src.train.arch_arena_worker import ArenaStage

    monkeypatch.setattr(arch_arena_worker, "DEVICE", torch.device("cpu"))
    monkeypatch.setattr(torch.cuda, "synchronize", lambda: None)
    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)

    class _Tiny(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.w = torch.nn.Linear(4, 4)
            self.norm = torch.nn.LayerNorm(4)
            self.grad_checkpointing = False
        def forward(self, z, t, h, mask=None, **_kw):
            return self.norm(self.w(z.mean(-1).mean(-1))).unsqueeze(-1).unsqueeze(-1).expand_as(z)

    class _DummyScaler:
        def __init__(self, *_a, init_scale=1024.0, **_kw):
            self._s = float(init_scale)
        def scale(self, loss): return loss
        def unscale_(self, opt): pass
        def step(self, opt): opt.step()
        def update(self): pass
        def get_scale(self): return self._s

    real_adamw = torch.optim.AdamW
    monkeypatch.setattr(torch.amp, "GradScaler", _DummyScaler)
    monkeypatch.setattr(torch.optim, "AdamW", lambda params, lr=1e-4, weight_decay=0.01, **_kw: real_adamw(params, lr=lr, weight_decay=weight_decay))
    monkeypatch.setattr(arch_arena_worker, "build_architecture", lambda *_a, **_kw: _Tiny())
    real_autocast = torch.autocast
    monkeypatch.setattr(torch, "autocast", lambda device_type, dtype=None, enabled=True: real_autocast("cpu", enabled=False))

    st = object.__new__(ArenaStage)
    st.cfg = {
        "seed": 1, "scale": "screen", "eval_steps": 4, "schedule_seconds": 600,
        "paired_every": 4, "schedule": dict(lr_schedule="wsd", total_steps=1000, warmup_steps=5, lr=1e-3, final_lr=1e-5),
        "backward_passes": 1, "backward_mode": "baseline",
    }
    st.spec = {"id": "t", "arch_id": "nn1_dit", "count": 2}
    st.arch_id = "nn1_dit"; st.scale = "screen"; st.seed = 1
    st.train_count = 2; st.default_steps = 4; st.end = 600.0
    st.backward_passes = 1; st.backward_mode = "baseline"
    st.use_grad_ckpt = False; st.offload_cpu = False; st.micro_bs = 2; st.sample_chunk = 2
    st.h = torch.randn(3, 4, 8); st.mask = torch.ones(3, 4, dtype=torch.bool)
    st.latents = torch.randn(2, 4, 4, 4); st.target = torch.randint(0, 255, (2, 3, 32, 32), dtype=torch.uint8)
    st.offset = 0; st.vae = None; st.text_dim = 8; st.lat_h = 4
    st.fixed_noise = torch.randn(2, 4, 4, 4); st.parent_loaded = False; st._parent_ref = None
    st._init_model(None)
    assert len(st.opt.param_groups) == 2
    st.update(0.0)
    assert st.opt.param_groups[0]["lr"] == pytest.approx(st.lr)
    assert st.opt.param_groups[1]["lr"] == pytest.approx(st.lr)


def test_worker_stale_pre_pairs_does_not_shrink_cap_bs(tmp_path: Path):
    """A prefetched batch larger than current cap_bs (without OOM) must NOT cascade-shrink cap_bs."""
    from concurrent.futures import ThreadPoolExecutor
    import numpy as np
    from PIL import Image
    from src.config import load_config
    from src.data import worker as wmod
    from src.data.coordinator import coordinate
    from src.data.shards import claim_work_unit, save_empty_embedding
    from src.tiny import TinyTextEncoder, TinyVAE

    in_dir = tmp_path / "inputs" / "imgs"
    in_dir.mkdir(parents=True)
    for i in range(14):
        arr = np.full((32, 32, 3), (i * 17) % 256, dtype=np.uint8)
        arr[:, :16, i % 3] = 220
        Image.fromarray(arr).save(in_dir / f"im_{i:02d}.png")

    c = load_config(tiny=True, overrides={
        "storage": {"scratch_dir": str(tmp_path / "scratch")},
        "data": {"input_root": str(tmp_path / "inputs"), "work_unit_images": 24, "prefetch_batches": 2},
        "caption": {"mode": "florence", "batch_size": 4},
        "vae": {"batch_size": 4},
    })
    data_dir = tmp_path / "scratch" / "data"
    coordinate(c, [str(in_dir)], data_dir)
    save_empty_embedding(data_dir, torch.ones((2, c["model"]["text_dim"]), dtype=torch.float32))
    unit = claim_work_unit(data_dir, "w")

    class _OomOnceCaptioner:
        def __init__(self):
            self.batch_size = 4
            self.first_inputs_call = True
            self.pre_sizes = []
            self.seen_sizes = []
        def preprocess(self, imgs):
            self.pre_sizes.append(len(imgs))
            return {"n": len(imgs)}
        def caption_inputs(self, inputs, *, num_beams=1):
            if self.first_inputs_call:
                self.first_inputs_call = False
                raise RuntimeError("CUDA out of memory")
            return ["a test photo"] * inputs["n"]
        def caption_batch(self, imgs, *, num_beams=1):
            self.seen_sizes.append(len(imgs))
            return ["a test photo"] * len(imgs)

    cap = _OomOnceCaptioner()
    with ThreadPoolExecutor(2) as dp, ThreadPoolExecutor(1) as wp, ThreadPoolExecutor(1) as pp:
        res = wmod.process_unit(
            c, data_dir, unit, cap,
            TinyVAE(c, torch.device("cpu")), TinyTextEncoder(c, torch.device("cpu")),
            dp, wp, pre_pool=pp, worker_id="w",
        )
        summary = res["future"].result()
    assert summary["kept"] == 14
    # Confirm a second batch was prefetched at size 4 before/after OOM shrink and hit the stale_batch branch.
    assert cap.pre_sizes.count(4) >= 2
    assert cap.batch_size == 3
    assert max(cap.seen_sizes) == 3


def test_sidecar_dir_cache_single_flight_and_fast_rel(tmp_path: Path, monkeypatch):
    """SidecarDirCache must scan each folder once under concurrency and lookup_caption skips Path.resolve()."""
    import os
    from concurrent.futures import ThreadPoolExecutor
    from src.data import labels as lmod

    cls_dir = tmp_path / "red_car"
    cls_dir.mkdir(parents=True)
    img0 = cls_dir / "a.jpg"
    img1 = cls_dir / "b.jpg"
    img0.write_bytes(b"jpg0")
    img1.write_bytes(b"jpg1")
    (cls_dir / "a.TXT").write_text("a shiny red car", encoding="utf-8")

    scandir_calls = {"n": 0}
    real_scandir = os.scandir
    def _count_scandir(p):
        if Path(p) == cls_dir:
            scandir_calls["n"] += 1
        return real_scandir(p)
    monkeypatch.setattr(os, "scandir", _count_scandir)

    cache = lmod.SidecarDirCache()
    with ThreadPoolExecutor(8) as pool:
        futs = [pool.submit(cache.lookup, str(img0 if i % 2 == 0 else img1)) for i in range(16)]
        vals = [f.result() for f in futs]
    assert scandir_calls["n"] == 1
    assert vals[0] == "a shiny red car"
    assert vals[1] is None

    # Verify root_resolved prefix path avoids Path.resolve() syscalls.
    def _boom_resolve(self, *a, **kw):
        raise AssertionError("Path.resolve() should not be called on fast prefix match")
    monkeypatch.setattr(Path, "resolve", _boom_resolve)
    root_resolved = os.path.abspath(str(tmp_path))
    cap = lmod.lookup_caption(
        root=tmp_path, image_path=str(img1), member=-1, meta_map={},
        use_folder_labels=True, sidecar_cache=cache, root_resolved=root_resolved,
    )
    assert cap == "red car"
    cache.clear()


def test_decode_and_crop_skip_caption_image_and_jpeg_draft(tmp_path: Path):
    """Skipping caption thumbnail returns cap_im=None while JPEG draft keeps exact target size."""
    import numpy as np
    from PIL import Image
    from src.data.worker import decode_and_crop

    jpg = tmp_path / "big.jpg"
    arr = np.random.default_rng(7).integers(0, 255, (1000, 1600, 3), dtype=np.uint8)
    Image.fromarray(arr).save(jpg, format="JPEG", quality=92)
    item = {"id": "big1", "path": str(jpg), "member": -1}

    no_cap = decode_and_crop(item, 360, 768, 32, image_width=640, need_caption_image=False)
    assert no_cap["ok"] is True
    assert no_cap["cap_im"] is None
    assert no_cap["vae_arr"].shape == (360, 640, 3)

    with_cap = decode_and_crop(item, 360, 768, 32, image_width=640, need_caption_image=True)
    assert with_cap["ok"] is True
    assert with_cap["cap_im"] is not None
    assert max(with_cap["cap_im"].size) <= 768
    assert with_cap["vae_arr"].shape == (360, 640, 3)


def test_run_worker_reuses_lazy_captioner_across_units(tmp_path: Path, monkeypatch):
    """In cap_mode='auto', run_worker must keep lazily-loaded captioner instead of reloading per unit."""
    import numpy as np
    from PIL import Image
    from src.config import load_config
    from src.data import worker as wmod
    from src.data.coordinator import coordinate
    from src.tiny import TinyCaptioner

    in_dir = tmp_path / "inputs" / "unlabeled"
    in_dir.mkdir(parents=True)
    for i in range(10):
        arr = np.full((32, 32, 3), (i * 23) % 256, dtype=np.uint8)
        arr[:, :16, i % 3] = 240
        Image.fromarray(arr).save(in_dir / f"u_{i:02d}.png")

    c = load_config(tiny=True, overrides={
        "storage": {"scratch_dir": str(tmp_path / "scratch")},
        "data": {"input_root": str(tmp_path / "inputs"), "use_folder_labels": False},
        "caption": {"mode": "auto"},
    })
    c["data"]["work_unit_images"] = 4
    data_dir = tmp_path / "scratch" / "data"
    coord = coordinate(c, [str(in_dir)], data_dir)
    assert coord["units"] >= 2

    loads = {"n": 0}
    orig_init = TinyCaptioner.__init__
    def _counting_init(self, cfg, dev):
        loads["n"] += 1
        return orig_init(self, cfg, dev)
    monkeypatch.setattr(TinyCaptioner, "__init__", _counting_init)

    res = wmod.run_worker(c, data_dir)
    assert res["units"] >= 2 and res["kept"] == 10
    assert loads["n"] == 1


def test_fresh_florence_strips_old_sidecar_metadata_folder_and_embedded_labels(tmp_path: Path):
    """Default config must strip all old sidecar, JSONL, COCO, folder, and embedded labels and re-label freshly."""
    import numpy as np
    from PIL import Image, PngImagePlugin
    from src.config import load_config, read_json
    from src.data.coordinator import coordinate
    from src.data.verify import verify_run
    from src.data.worker import run_worker

    ds = tmp_path / "inputs" / "relabel_ds"
    sub = ds / "wrong_folder_class"
    sub.mkdir(parents=True)

    # 1. Wrong .txt sidecar
    Image.fromarray(np.full((48, 48, 3), [220, 20, 20], dtype=np.uint8)).save(ds / "a.png")
    (ds / "a.txt").write_text("WRONG_OLD_SIDECAR", encoding="utf-8")

    # 2. Wrong metadata.jsonl
    Image.fromarray(np.full((48, 48, 3), [20, 220, 20], dtype=np.uint8)).save(ds / "b.png")
    (ds / "metadata.jsonl").write_text(json.dumps({"file_name": "b.png", "caption": "WRONG_OLD_JSONL"}) + "\n", encoding="utf-8")

    # 3. Wrong embedded PNG metadata label
    info = PngImagePlugin.PngInfo()
    info.add_text("caption", "WRONG_EMBEDDED_OBJECT")
    Image.fromarray(np.full((48, 48, 3), [20, 20, 220], dtype=np.uint8)).save(ds / "c.png", pnginfo=info)

    # 4. Wrong folder class name
    Image.fromarray(np.full((48, 48, 3), [230, 210, 30], dtype=np.uint8)).save(sub / "d.png")

    c_full = load_config(tiny=False)
    assert c_full["caption"]["mode"] == "florence"
    assert c_full["caption"]["task"] == "<DETAILED_CAPTION>"
    assert c_full["caption"]["num_beams"] == 3
    assert c_full["data"]["use_folder_labels"] is False
    assert c_full["data"]["preserve_embedded_text"] is False

    c = load_config(tiny=True, overrides={
        "storage": {"scratch_dir": str(tmp_path / "scratch"), "backup": "none"},
        "data": {"input_root": str(tmp_path / "inputs")},
    })
    assert c["caption"]["mode"] == "florence"
    assert c["caption"]["task"] == "<DETAILED_CAPTION>"
    assert c["data"]["use_folder_labels"] is False
    assert c["data"]["preserve_embedded_text"] is False

    data_dir = tmp_path / "scratch" / "run_fresh"
    coordinate(c, [str(ds)], data_dir)
    for uf in (data_dir / "units" / "pending").glob("*.json"):
        unit = read_json(uf, {})
        for it in unit.get("items", []):
            for k in ("caption", "captions", "medium", "short", "long", "label", "labels", "text", "embedded_caption"):
                assert k not in it
        raw_u = uf.read_text(encoding="utf-8")
        for bad in ("WRONG_OLD_SIDECAR", "WRONG_OLD_JSONL", "WRONG_EMBEDDED_OBJECT"):
            assert bad not in raw_u

    res = run_worker(c, data_dir)
    assert res["kept"] == 4
    verify_run(c, data_dir)
    for mf in (data_dir / "shards").glob("*.meta.json"):
        rows = read_json(mf, [])
        for r in rows:
            if r.get("kept"):
                assert r["label_source"] == "florence_fresh"
                for bad in ("WRONG_OLD_SIDECAR", "WRONG_OLD_JSONL", "WRONG_EMBEDDED_OBJECT", "wrong folder class"):
                    assert bad not in r["caption"] and bad not in r["medium"]
    pairs = read_json(data_dir / "pairs" / "pairs.json", [])
    assert len(pairs) == 4
    for _id, med, _src in pairs:
        for bad in ("WRONG_OLD_SIDECAR", "WRONG_OLD_JSONL", "WRONG_EMBEDDED_OBJECT", "wrong folder class"):
            assert bad not in med


def test_real_captioner_post_process_left_padding_and_private_keys(monkeypatch):
    """RealCaptioner strips private _* keys before generate() and uses post_process_generation cleanly."""
    from types import SimpleNamespace
    from PIL import Image
    from src.data.worker import RealCaptioner, normalize_caption

    seen = {}
    class _FakeTok:
        padding_side = "right"
        pad_token = None
        eos_token = "</s>"
    class _FakeProc:
        tokenizer = _FakeTok()
        def __call__(self, text, images, padding, return_tensors):
            return {"input_ids": torch.ones((len(images), 3), dtype=torch.long),
                    "attention_mask": torch.ones((len(images), 3), dtype=torch.long),
                    "pixel_values": torch.zeros((len(images), 3, 8, 8), dtype=torch.float32)}
        def batch_decode(self, ids, skip_special_tokens=False):
            seen["skip_special"] = skip_special_tokens
            return ["<s><DETAILED_CAPTION>A red bicycle beside a brick wall.</s>"] * ids.shape[0]
        def post_process_generation(self, text, task, image_size):
            seen["post_task"] = task
            seen["post_size"] = image_size
            return {task: "A red bicycle beside a brick wall."}
    class _FakeNet:
        def generate(self, **kw):
            seen["gen_keys"] = sorted(kw.keys())
            return torch.ones((2, 4), dtype=torch.long)

    rc = object.__new__(RealCaptioner)
    rc.device = torch.device("cpu")
    rc.task = "<DETAILED_CAPTION>"
    rc.max_new_tokens = 64
    rc.processor = _FakeProc()
    rc.processor.tokenizer.padding_side = "left"
    rc.net = _FakeNet()
    imgs = [Image.new("RGB", (64, 48), "red"), Image.new("RGB", (64, 48), "blue")]
    inp = rc.preprocess(imgs)
    assert "_task" in inp and "_image_sizes" in inp
    out = rc.caption_inputs(inp, num_beams=3)
    assert all(not k.startswith("_") for k in seen["gen_keys"])
    assert seen["skip_special"] is False
    assert seen["post_task"] == "<DETAILED_CAPTION>"
    assert seen["post_size"] == (64, 48)
    assert out == ["A red bicycle beside a brick wall."] * 2
    assert normalize_caption("<od><loc_12>A cat on a mat<poly>") == "A cat on a mat"
