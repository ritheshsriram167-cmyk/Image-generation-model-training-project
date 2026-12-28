"""Live Kaggle T4 x2 smoke test: models, VAE encode+decode, SigLIP, KID, and 2-GPU NCCL DDP."""
import os
import subprocess
import sys
import tempfile
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import torch
from PIL import Image

from src.config import ROOT, load_config, setup_runtime
from src.data.worker import RealCaptioner, RealTextEncoder, RealVAE, build_caption_tiers
from src.model.dit import build_dit, count_parameters
from src.model.flow import flow_losses
from src.train.evaluate import Evaluator


def _ddp_smoke(world: int) -> None:
    code = (
        "import os, torch, torch.distributed as dist\n"
        "r = int(os.environ['LOCAL_RANK'])\n"
        "torch.cuda.set_device(r)\n"
        "dist.init_process_group('nccl')\n"
        "t = torch.tensor([r + 1.0], device=f'cuda:{r}')\n"
        "dist.all_reduce(t)\n"
        "assert t.item() == sum(range(1, int(os.environ['WORLD_SIZE']) + 1))\n"
        "dist.destroy_process_group()\n"
        "print(f'DDP rank {r}: PASS', flush=True)\n"
    )
    with tempfile.NamedTemporaryFile("w", suffix=".py", delete=False, encoding="utf8") as tf:
        tf.write(code)
        script_path = Path(tf.name)
    try:
        subprocess.check_call([
            sys.executable, "-u", "-m", "torch.distributed.run",
            "--standalone", "--nproc-per-node", str(world), str(script_path),
        ], cwd=ROOT, timeout=180)
    finally:
        script_path.unlink(missing_ok=True)


def _batches(c, dev, m):
    net = build_dit(m, repa=bool(m.get("repa") or float(c["train"].get("repa_weight", 0.0)) > 0.0)).to(dev)
    print(f"T4-DiT-v2 parameters: {count_parameters(net):,}")
    opt = torch.optim.AdamW(net.parameters(), lr=1e-4, fused=True)
    seq_len = int(c["text"]["max_tokens"])
    loss_type = str(c["train"].get("loss_type", "l3_dual_space"))
    feasible = []
    for bs in (32, 64, 96, 128, 192):
        try:
            torch.cuda.empty_cache()
            torch.cuda.reset_peak_memory_stats(dev)
            z = torch.randn((bs, 4, m["latent"], m["latent"]), device=dev)
            h = torch.randn((bs, seq_len, m["text_dim"]), device=dev, dtype=torch.float16)
            mask = torch.ones((bs, seq_len), device=dev, dtype=torch.bool)
            opt.zero_grad(set_to_none=True)
            with torch.autocast("cuda", dtype=torch.float16):
                loss, _ = flow_losses(net, z, h, mask, loss_type=loss_type)
            loss.backward()
            norm = torch.nn.utils.clip_grad_norm_(net.parameters(), 1.0, error_if_nonfinite=True)
            opt.step()
            torch.cuda.synchronize(dev)
            peak = torch.cuda.max_memory_allocated(dev) / 2**30
            total = torch.cuda.get_device_properties(dev).total_memory / 2**30
            passed = peak <= total * 0.90 and torch.isfinite(loss).item()
            if passed:
                feasible.append(bs)
            print(f"  DiT batch={bs} (seq={seq_len}, loss={loss_type}): {'PASS' if passed else 'REJECT'} (peak {peak:.2f} / {total:.1f} GiB, free {(1 - peak/total)*100:.1f}%)")
        except torch.cuda.OutOfMemoryError:
            print(f"  DiT batch={bs}: OOM")
            torch.cuda.empty_cache()
            break
    if not feasible:
        raise SystemExit("FAIL: no finite batch with at least 10% headroom")
    del net, opt, z, h, mask, loss
    torch.cuda.empty_cache()

    return feasible


def main() -> None:
    c = load_config()
    print(f"Python: {sys.version.split()[0]}")
    print(f"PyTorch: {torch.__version__}, CUDA: {torch.version.cuda}, NCCL: {torch.distributed.is_nccl_available()}")
    if not torch.cuda.is_available():
        raise SystemExit("FAIL: CUDA is not available. Select GPU T4 x2 on Kaggle.")
    count = torch.cuda.device_count()
    requested = int(os.environ.get("LAB_V2_GPU_COUNT", "2"))
    if requested < 1 or count < requested:
        raise SystemExit(f"FAIL: requested {requested} GPUs, found {count}. Select the requested accelerator.")
    setup_runtime(c)
    for i in range(count):
        props = torch.cuda.get_device_properties(i)
        print(f"GPU {i}: {props.name} ({props.total_memory / 2**30:.1f} GiB)")

    torch.set_float32_matmul_precision("high")
    torch.backends.cudnn.benchmark = True
    torch.backends.cuda.enable_flash_sdp(False)
    dev = torch.device("cuda", 0)
    m = c["model"]
    common = None
    for i in range(requested):
        print(f"Testing batch capacity on GPU {i}...")
        feasible = _batches(c, torch.device("cuda", i), m)
        common = set(feasible) if common is None else common.intersection(feasible)
    if not common:
        raise SystemExit("FAIL: no common usable batch across requested GPUs")

    print("Smoke-testing RealCaptioner (Florence-2)...")
    sample_im = Image.new("RGB", (256, 256), (90, 140, 210))
    cap = RealCaptioner(c, dev)
    caps = cap.caption_batch([sample_im], num_beams=1)
    short_l, med_l, long_l = build_caption_tiers(caps[0])
    print(f"  Captioner 3-tier PASS: short={short_l!r} | med={med_l[:50]!r} | long={long_l[:50]!r}")
    del cap
    torch.cuda.empty_cache()

    print("Smoke-testing RealTextEncoder (T5-small)...")
    te = RealTextEncoder(c, dev)
    embs = te.encode(["a blue square", "a mountain lake at sunset"])
    assert len(embs) == 2 and all(torch.isfinite(e).all() for e in embs)
    print(f"  TextEncoder PASS: shapes {[tuple(e.shape) for e in embs]}")

    print("Smoke-testing RealVAE (SD-VAE encode + FP32 decode)...")
    vae = RealVAE(c, dev)
    x = torch.randint(0, 255, (2, 3, 256, 256), dtype=torch.uint8)
    mean, logvar = vae.encode(x)
    assert torch.isfinite(mean).all() and torch.isfinite(logvar).all()
    rec = vae.decode(mean)
    assert torch.isfinite(rec).all() and rec.shape == (2, 3, 256, 256)
    print(f"  VAE encode+decode PASS: latent={tuple(mean.shape)}, recon={tuple(rec.shape)}")

    print("Smoke-testing SigLIP + KID feature extraction...")
    ev = Evaluator(c, te, vae, dev)
    sig = ev.siglip_score(["a blue sky", "a red house"], [sample_im, sample_im])
    print(f"  SigLIP PASS: score={sig}")
    feats = ev._extract_features([sample_im, Image.new("RGB", (256, 256), (200, 50, 50))])
    assert feats.shape[0] == 2 and torch.isfinite(feats).all()
    print(f"  KID Inception features PASS: shape={tuple(feats.shape)}")
    del ev, te, vae
    torch.cuda.empty_cache()

    if requested >= 2:
        print("Smoke-testing requested NCCL group...")
        _ddp_smoke(requested)
    else:
        print("Single GPU requested. NCCL unverified.")

    print(f"Smoke checks passed for {requested} requested GPU(s). Common feasible batches: {sorted(common)}.")


if __name__ == "__main__":
    main()
