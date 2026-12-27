import json
import os
import shutil
from pathlib import Path

import torch
from safetensors import safe_open
from safetensors.torch import save_file

from src.core import check_space
from src.model.dit import DiT


def checkpoints(run: Path) -> list[Path]:
    return sorted(run.glob("step-*.pt"), reverse=True)


def remote(c: dict, run: Path, upload: Path | None = None) -> None:
    repo = c["train"]["private_repo"]
    if not repo:
        return
    from huggingface_hub import HfApi, hf_hub_download
    api = HfApi()
    api.create_repo(repo, private=True, exist_ok=True)
    if not api.repo_info(repo).private:
        raise RuntimeError("Checkpoint sync requires a private Hugging Face repository.")
    name = f"{run.name}/latest.pt"
    if upload:
        api.upload_file(path_or_fileobj=str(upload), path_in_repo=name, repo_id=repo)
    elif api.file_exists(repo, name):
        file = hf_hub_download(repo, filename=name)
        partial = run / "remote.part"
        shutil.copyfile(file, partial)
        partial.replace(run / "step-000000000.pt")


def restore(run: Path, net, ema, optimizer, scaler, fingerprint: str) -> tuple[int, int]:
    files = checkpoints(run)
    for file in files:
        try:
            state = torch.load(file, weights_only=True, map_location="cpu")
        except Exception as error:
            print("Cannot read", file.name, error, flush=True)
            continue
        if state["fingerprint"] != fingerprint:
            raise ValueError("Dataset content changed. Change train.experiment for a fresh run.")
        net.load_state_dict(state["model"])
        if ema is not None:
            ema.load_state_dict(state["ema"])
        optimizer.load_state_dict(state["optimizer"])
        scaler.load_state_dict(state["scaler"])
        print("Resumed at", state["step"], flush=True)
        return state["step"], state["attempt"]
    if files:
        raise ValueError("No readable checkpoint. Use a new experiment or restore a backup.")
    return 0, 0


def export(c: dict, ema, step: int) -> Path:
    output = Path(c["paths"]["output"])
    output.mkdir(exist_ok=True, parents=True)
    dest = output / "image-lab.safetensors"
    meta = dict(network=c["network"], models=c["models"], tokens=c["data"]["tokens"],
                step=step, profile=c["profile"], flow="noise_to_data")
    partial = dest.with_suffix(".part")
    try:
        save_file({k: v.detach().cpu().contiguous() for k, v in ema.state_dict().items()},
                  partial, metadata={"lab": json.dumps(meta)})
        partial.replace(dest)
    except BaseException:
        partial.unlink(missing_ok=True)
        raise
    return dest


def load_export(c: dict, file: Path) -> DiT:
    with safe_open(file, framework="pt") as f:
        meta = json.loads(f.metadata()["lab"])
        c.update(network=meta["network"], models=meta["models"])
        c["data"]["tokens"] = meta["tokens"]
        net = DiT(**c["network"])
        net.load_state_dict({k: f.get_tensor(k) for k in f.keys()})
    return net.eval().requires_grad_(False)


def snapshot(source: Path, dest: Path):
    partial = dest.with_suffix(".part")
    partial.unlink(missing_ok=True)
    try:
        os.link(source, partial)
    except OSError:
        shutil.copyfile(source, partial)
    partial.replace(dest)


def _cpu_copy(obj):
    if torch.is_tensor(obj):
        return obj.detach().to("cpu", copy=True)
    if isinstance(obj, dict):
        return {k: _cpu_copy(v) for k, v in obj.items()}
    if isinstance(obj, list):
        return [_cpu_copy(v) for v in obj]
    if isinstance(obj, tuple):
        return tuple(_cpu_copy(v) for v in obj)
    return obj


def snapshot_state(net, ema, optimizer, scaler, step: int, attempt: int, run_name: str, fingerprint: str) -> dict:
    """Capture an immutable CPU copy of training state so serialization runs off the GPU critical path."""
    return dict(
        model=_cpu_copy(net.state_dict()),
        ema=_cpu_copy(ema.state_dict()),
        optimizer=_cpu_copy(optimizer.state_dict()),
        scaler=_cpu_copy(scaler.state_dict()),
        step=step,
        attempt=attempt,
        run=run_name,
        fingerprint=fingerprint,
    )


def save_snapshot(c: dict, run: Path, state: dict, *, publish=True) -> Path:
    step = state["step"]
    check_space(c, sum(t.numel() * t.element_size() for t in state["model"].values()) * 5)
    dest = run / f"step-{step:09}.pt"
    partial = dest.with_suffix(".part")
    try:
        torch.save(state, partial)
        partial.replace(dest)
    except BaseException:
        partial.unlink(missing_ok=True)
        raise
    if publish:
        output = Path(c["paths"]["output"])
        output.mkdir(exist_ok=True, parents=True)
        export_dest = output / "image-lab.safetensors"
        meta = dict(network=c["network"], models=c["models"], tokens=c["data"]["tokens"],
                    step=step, profile=c["profile"], flow="noise_to_data")
        export_part = export_dest.with_suffix(".part")
        try:
            save_file({k: v.detach().cpu().contiguous() for k, v in state["ema"].items()},
                      export_part, metadata={"lab": json.dumps(meta)})
            export_part.replace(export_dest)
        except BaseException:
            export_part.unlink(missing_ok=True)
            raise
        if c["backup"].get("active") and step == c["train"]["steps"]:
            snapshot(export_dest, run / "final.safetensors")
    for file in checkpoints(run)[c["train"]["keep"]:]:
        file.unlink(missing_ok=True)
    print(f"Saved {dest.name}", flush=True)
    if publish:
        remote(c, run, dest)
    return dest


def save(c: dict, run: Path, net, ema, optimizer, scaler, step: int, attempt: int, fingerprint: str,
         *, publish=True) -> Path:
    check_space(c, sum(p.numel() for p in net.parameters()) * 17)
    dest = run / f"step-{step:09}.pt"
    partial = dest.with_suffix(".part")
    try:
        torch.save(dict(model=net.state_dict(), ema=ema.state_dict(), optimizer=optimizer.state_dict(),
                        scaler=scaler.state_dict(), step=step, attempt=attempt, run=run.name,
                        fingerprint=fingerprint), partial)
        partial.replace(dest)
    except BaseException:
        partial.unlink(missing_ok=True)
        raise
    if publish:
        model = export(c, ema, step)
        # Preserve the matching weights if another selection later takes over /kaggle/working.
        if c["backup"].get("active") and step == c["train"]["steps"]:
            snapshot(model, run / "final.safetensors")
    for file in checkpoints(run)[c["train"]["keep"]:]:
        file.unlink()
    print(f"Saved {dest.name}", flush=True)
    if publish:
        remote(c, run, dest)
    return dest
