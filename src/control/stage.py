"""Supervised preparation phases. The parent always reaps before releasing claims."""
import sys
import time
from pathlib import Path
from filelock import FileLock
from src.config import pin_worker_thread, read_json, write_json, resolve_scratch


def main(path):
    pin_worker_thread()
    job = read_json(path)
    c = job["config"]
    root = resolve_scratch(c)
    stage = job["stage"]
    data = path.parent
    with FileLock(str(root/f"child-{stage}.lock"), timeout=0):
        if read_json(root/"owner.json",{}).get("attempt") != c["attempt"]:
            raise RuntimeError("Stale preparation attempt")
        def progress(info):
            if (data/"stop").exists():
                raise InterruptedError("Cancelled")
            write_json(data/"heartbeats"/f"{stage}.json",{
                "attempt":c["attempt"],"ts":time.time(),"stage":stage,"progress":info})
        if stage == "verify":
            from src.data.verify import verify_run
            verify_run(c,data,progress=progress)
        else:
            from src.data.coordinator import coordinate
            coordinate(c,job["inputs"],data,subset=job["subset"],gpu_count=job["gpus"],progress_cb=progress,
                       verified_inventory=job.get("verified_inventory"))
        write_json(data/"heartbeats"/f"{stage}.json",{"stage":"finished","attempt":c["attempt"],"ts":time.time()})


if __name__=="__main__":
    main(Path(sys.argv[1]))
