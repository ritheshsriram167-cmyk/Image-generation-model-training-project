import os
import subprocess
import sys
from pathlib import Path

from src.core import ROOT, run_dir, temp, workspace, write


def start_job(c: dict, ids: list[str], action: str, background: bool = True) -> subprocess.Popen:
    job = temp(c) / "selection.json"
    write(job, ids)
    # Both torchrun workers must see exactly the confirmed input snapshot.
    write(temp(c) / "worker-selection.json", dict(ids=ids, subset=c["data"].get("subset")))
    run = run_dir(c, ids)
    run.mkdir(parents=True, exist_ok=True)
    folder = workspace(c, ids) if action == "prepare" else run
    folder.mkdir(parents=True, exist_ok=True)
    (folder / "stop").unlink(missing_ok=True)
    command = [sys.executable, "-u"]
    if action == "train":
        command.extend(["-m", "torch.distributed.run", "--standalone",
                        "--nproc-per-node", str(c["train"]["gpus"])])
    command.extend([str(ROOT / "run.py"), "_worker", "--action", action, "--profile", c["profile"]])
    output = (temp(c) / "lab.log").open("ab") if background else None
    try:
        return subprocess.Popen(command, cwd=temp(c), stdout=output, stderr=subprocess.STDOUT,
                                start_new_session=os.name == "posix")
    finally:
        if output:
            output.close()


def foreground(c: dict, ids: list[str], action: str) -> None:
    p = start_job(c, ids, action, background=False)
    try:
        code = p.wait()
    except KeyboardInterrupt:
        path = workspace(c, ids) if action == "prepare" else run_dir(c, ids)
        (path / "stop").touch()
        print("Stop requested. Waiting for a safe boundary.", flush=True)
        code = p.wait()
        raise SystemExit(code)
    if code:
        raise SystemExit(code)
