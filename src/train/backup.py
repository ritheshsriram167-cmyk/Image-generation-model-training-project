"""Run-scoped private backup orchestration. Only training rank zero may start it."""
import os
import shutil
import subprocess
import sys
from pathlib import Path
from tempfile import TemporaryDirectory

import torch

from src.core import ROOT, read, write
from src.train.storage import checkpoints, snapshot


def invoke(folder, request):
    write(folder / "request.json", request)
    try:
        subprocess.run([sys.executable, "-m", "src.train.kaggle_sync", str(folder)], cwd=ROOT,
                       timeout=600, check=True, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
        return read(folder / "result.json", {"error": "Kaggle returned no confirmation."})
    except (OSError, subprocess.SubprocessError):
        return {"error": "Kaggle sync timed out or stopped. Check connectivity and retry."}


def recover(c, run, fingerprint):
    if not c["backup"].get("active"):
        return
    status = run / "backup.json"
    files = checkpoints(run)
    step = int(files[0].stem[5:]) if files else 0
    write(status, dict(state="checking", step=step))
    request = dict(action="restore", kind="resume", run=run.name, step=step,
                   local=str(files[0]) if files else "", fingerprint=fingerprint)
    with TemporaryDirectory(dir=run) as tmp:
        folder = Path(tmp)
        result = invoke(folder, request)
        if "error" in result:
            write(status, dict(state="error", step=step, **result))
            if files:
                print("Kaggle unavailable. Continuing from local checkpoint.", flush=True)
                return
            raise RuntimeError(result["error"] + " Refusing to restart at zero without checking the backup.")
        if result.get("downloaded"):
            path = folder / "read" / "resume.pt"
            state = torch.load(path, weights_only=True, map_location="cpu", mmap=True)
            if (state.get("run") != run.name or state.get("fingerprint") != fingerprint
                    or state.get("step") != result["step"] or state["attempt"] < state["step"]
                    or not all(k in state for k in ("model", "ema", "optimizer", "scaler"))):
                raise RuntimeError("Downloaded training state does not match this run.")
            del state
            path.replace(run / f"step-{result['step']:09}.pt")
        write(status, dict(state="restored" if result["step"] else "checked", **result))


def push_one(run, job, kind, source):
    with TemporaryDirectory(dir=run) as tmp:
        folder = Path(tmp)
        stage = folder / "upload"
        stage.mkdir()
        target = stage / ("resume.pt" if kind == "resume" else "image-lab.safetensors")
        try:
            os.link(source, target)
        except OSError:
            shutil.copyfile(source, target)
        return invoke(folder, dict(action="push", run=run.name, kind=kind,
                                   step=job["step"], fingerprint=job["fingerprint"]))


def retry(run):
    pending = run / "pending-backup.json"
    job = read(pending)
    if not job:
        return
    step = job["step"]
    status = run / "backup.json"
    write(status, dict(state="uploading", step=step))
    reports, errors = {}, []
    recovery = run / f"recovery-{step:09}.pt"
    targets = [("resume", recovery)]
    if job["completed"]:
        targets.insert(0, ("model", run / "final.safetensors"))
    for kind, path in targets:
        try:
            result = push_one(run, job, kind, path)
        except Exception:
            result = dict(error="Cannot stage the saved file. Check scratch storage and checkpoint availability.")
        if "error" in result:
            errors.append(kind + " — " + result["error"])
        else:
            reports[kind] = result["ref"]
    write(status, dict(state="error" if errors else "verified", step=step, error=" ".join(errors), **reports))
    if not errors:
        pending.unlink(missing_ok=True)
        recovery.unlink(missing_ok=True)
    print(f"Kaggle backup at step {step} " + ("needs retry" if errors else "verified"), flush=True)


class Backups:
    """At most one upload. Final and graceful-stop saves drain any earlier upload."""
    def __init__(self, run, fingerprint, pool):
        self.run, self.fingerprint, self.pool = run, fingerprint, pool
        self.pending = None

    def schedule(self, step, completed, stopping):
        if self.pending is not None:
            if not stopping and not self.pending.done():
                return
            self.pending.result()
        target = self.run / f"recovery-{step:09}.pt"
        snapshot(self.run / f"step-{step:09}.pt", target)
        write(self.run / "pending-backup.json", dict(step=step, completed=completed,
                                                    fingerprint=self.fingerprint))
        for old in self.run.glob("recovery-*.pt"):
            if old != target:
                old.unlink(missing_ok=True)
        self.pending = self.pool.submit(retry, self.run)
