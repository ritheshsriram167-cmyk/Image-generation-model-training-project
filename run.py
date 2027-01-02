"""Single entry point for Image Training Lab v2 (--tiny, --headless, --tunnel, --compare-beams, --bench-ngram)."""
import argparse
import os
import sys

if os.name == "posix" and os.path.isdir("/kaggle/working"):
    sys.pycache_prefix = "/kaggle/temp/image-lab-v2/pycache"
    os.environ["PYTHONPYCACHEPREFIX"] = sys.pycache_prefix

from filelock import FileLock
from src.config import read_json
import threading
from pathlib import Path

from src.config import core_plan, is_kaggle, load_config, pin_control_thread, pin_worker_thread, resolve_scratch, setup_runtime, temporary_path


def _controller(config):
    from src.control.controller import Controller
    return Controller(config)


Controller = _controller


def main() -> None:
    p = argparse.ArgumentParser(description="Image Training Lab v2")
    p.add_argument("command", nargs="?", default="serve", choices=["serve", "_train_worker", "_prep_worker"])
    p.add_argument("--config", type=Path, default=None, help="Path to YAML config file")
    p.add_argument("--tiny", action="store_true", help="Run with tiny CPU stand-in models")
    p.add_argument("--headless", action="store_true", help="Prepare and train without starting web UI")
    p.add_argument("--tunnel", action="store_true", help="Open an authenticated Cloudflare Quick Tunnel")
    p.add_argument("--dataset", action="append", default=[], help="Dataset folder, ZIP, or HF ID (repeatable)")
    p.add_argument("--port", type=int, default=None, help="Server port (default from config)")
    p.add_argument("--force", action="store_true", help="Allow only a dataset manifest mismatch on explicit resume")
    p.add_argument("--compare-beams", action="store_true", help="Compare greedy vs beam captioning on 200 images")
    p.add_argument("--bench-ngram", action="store_true", help="Also compare no_repeat_ngram_size=4 vs 0")
    p.add_argument("--diagnose", action="store_true", help="Run QUALITY_PROMPT.md §1 diagnostics and save image grids")
    p.add_argument("--cycles", default=None, help="Training cycles (positive int or 'max')")
    p.add_argument("--out-dir", type=Path, default=None, help="Output folder for --diagnose images/report")
    p.add_argument("--data-dir", type=Path, default=None, help=argparse.SUPPRESS)
    p.add_argument("--train-dir", type=Path, default=None, help=argparse.SUPPRESS)
    p.add_argument("--gpu", type=int, default=None, help=argparse.SUPPRESS)
    args = p.parse_args()

    overrides = {}
    if args.dataset:
        overrides.setdefault("data", {})["sources"] = args.dataset
    if args.port is not None:
        overrides.setdefault("server", {})["port"] = args.port
    if args.cycles is not None:
        overrides.setdefault("train", {})["cycles"] = "max" if args.cycles == "max" else int(args.cycles)
    c = load_config(args.config, tiny=args.tiny, overrides=overrides or None)
    if args.cycles is not None:
        c["requested_cycles"] = overrides["train"]["cycles"]
        c["train"]["cycles"] = c["requested_cycles"]
    setup_runtime(c)

    if args.command in ("_prep_worker","_train_worker"):
        pin_worker_thread()
        scratch = resolve_scratch(c)
        if is_kaggle():
            for folder in (args.data_dir, args.train_dir):
                if folder and not folder.resolve().is_relative_to(scratch):
                    raise SystemExit("Kaggle worker directories must be inside temporary scratch storage.")
        ident = f"{args.command}-{args.gpu}-{os.environ.get('LOCAL_RANK',0)}"
        with FileLock(str(scratch/f"child-{ident}.lock"),timeout=0):
            if c.get("supervised") and read_json(scratch/"owner.json",{}).get("attempt") != c["attempt"]:
                raise SystemExit("Worker belongs to a stale attempt")
            if c.get("supervised"):
                os.environ["LAB_WORKER_ATTEMPT"] = c["attempt"]
            if args.command == "_prep_worker":
                from src.data.worker import run_worker
                run_worker(c,args.data_dir,gpu_index=args.gpu)
            else:
                from src.train.train import launch_ddp
                launch_ddp(c,args.data_dir,args.train_dir,force=args.force)
        return

    if args.diagnose:
        from src.train.diagnose import format_table, run_diagnosis
        ctrl = Controller(c)
        try:
            ctrl._claim()
            st = ctrl.state.get()
            data_dir = args.data_dir or ctrl._data_dir(st)
            train_dir = args.train_dir or ctrl._train_dir(st)
            if not data_dir:
                raise SystemExit("No prepared dataset found to diagnose.")
            manifest = read_json(data_dir / "manifest.json", {})
            if manifest.get("image_size"):
                cfg = ctrl._size_config(manifest["image_size"])
                c.update(data=cfg["data"], model=cfg["model"])
            if args.train_dir is None and st.get("project_id"):
                c["project_id"] = st["project_id"]
            out_dir = temporary_path(args.out_dir, resolve_scratch(c) / "diagnosis")
            rep = run_diagnosis(c, data_dir, train_dir, out_dir, overfit_steps=20 if c.get("tiny") else 80)
            print(format_table(rep), flush=True)
            print(f"Saved diagnostic images & JSON to: {out_dir}", flush=True)
            return
        finally:
            ctrl.shutdown()

    if args.compare_beams or args.bench_ngram:
        from src.data.worker import compare_beams
        ctrl = Controller(c)
        data_dir = args.data_dir or ctrl._data_dir()
        if not data_dir:
            raise SystemExit("No prepared dataset found to compare beams.")
        print(compare_beams(c, data_dir, limit=200, bench_ngram=bool(args.bench_ngram)), flush=True)
        return

    if args.headless:
        c["requested_force"] = args.force
        c["requested_sources"] = sorted(set(args.dataset or c["data"]["sources"]))
        ctrl = Controller(c)
        try:
            ctrl.start_background_services()
            st = ctrl.state.get()
            datasets = c["requested_sources"] or st.get("datasets")
            if not datasets:
                raise SystemExit("Provide at least one --dataset in --headless mode.")
            stage = st.get("stage", "not_started")
            # Respect auto-resumed jobs and skip straight to training when data manifest is already ready.
            data_dir = ctrl._data_dir(st)
            has_manifest = bool(data_dir and (data_dir / "manifest.json").is_file())
            if not ctrl.is_busy() and not getattr(ctrl,"resumed_on_startup",False):
                same = sorted(set(st.get("datasets",[]))) == sorted(set(datasets))
                if not same:
                    # Explicit --headless dataset override supersedes any stale confirmed UI plan.
                    if ctrl.plan is not None:
                        ctrl.plan = None
                    ctrl.start_prepare(datasets, train_when_ready=True, selection=None, force=args.force)
                elif stage == "finished" and not c.get("requested_cycles"):
                    print("Headless run already finished for the requested dataset.", flush=True)
                    raise SystemExit(0)
                elif stage in ("ready","finished") or (stage in ("stopped","failed") and has_manifest):
                    ctrl.start_train(datasets, force=args.force, cycles=c.get("requested_cycles"))
                elif stage in ("not_started", "stopped", "failed"):
                    ctrl.start_prepare(datasets, train_when_ready=True, selection=st.get("subset_id"), force=args.force)
            while True:
                st = ctrl.state.get()
                if st["stage"] in ("finished", "failed", "stopped") and not ctrl.is_busy():
                    if st["stage"] == "finished" and sorted(set(st.get("datasets",[]))) != sorted(set(datasets)):
                        raise RuntimeError("Completed run differs from requested dataset")
                    print(f"Headless run ended with stage={st['stage']} error={st.get('error')}", flush=True)
                    if st.get("export_error"):
                        raise SystemExit(st["export_error"])
                    raise SystemExit(0 if st["stage"] == "finished" else 1)
                if st["stage"] == "ready" and not ctrl.is_busy() and ctrl.state.get()["stage"] == "ready":
                    raise RuntimeError("Preparation ended without starting training. Check the stop request and session budget.")
                threading.Event().wait(.25)
        finally:
            ctrl.shutdown()

    import uvicorn
    from src.server.api import create_app
    from src.server.auth import make_access_token, start_tunnel
    cp = core_plan()
    pinned = pin_control_thread()
    print(f"[CORES] {cp['label']} | control_pin={'on' if pinned else 'os-managed'}", flush=True)
    token = make_access_token()
    port = int(c["server"]["port"])
    url = f"http://127.0.0.1:{port}"
    app = create_app(c, token, secure=args.tunnel)
    import json as _json, time as _time
    bridge_files = [resolve_scratch(c) / "lab_bridge.json"]
    if os.name == "posix" and os.path.isdir("/kaggle/temp"):
        bridge_files.append(Path("/kaggle/temp/lab_bridge.json"))
    bridge_payload = _json.dumps({
        "port": port, "token": token, "pid": os.getpid(),
        "ts": _time.time(), "mode": "tunnel" if args.tunnel else "local_bridge",
    })
    wrote_bridge_files: list[Path] = []
    def _write_bridge_files_once() -> None:
        import secrets as _secrets
        raw_bytes = bridge_payload.encode("utf-8")
        for bf in bridge_files:
            tmp_bf = None
            try:
                if bf.is_symlink():
                    continue
                bf.parent.mkdir(parents=True, exist_ok=True)
                tmp_bf = bf.with_name(f".{bf.name}.{os.getpid()}.{_secrets.token_hex(6)}.tmp")
                if tmp_bf.is_symlink():
                    continue
                flags = os.O_WRONLY | os.O_CREAT | os.O_EXCL
                if hasattr(os, "O_NOFOLLOW"):
                    flags |= os.O_NOFOLLOW
                fd = os.open(str(tmp_bf), flags, 0o600)
                try:
                    view = memoryview(raw_bytes)
                    written = 0
                    while written < len(view):
                        n = os.write(fd, view[written:])
                        if n <= 0:
                            raise OSError("Short write saving bridge file")
                        written += n
                    try:
                        os.fsync(fd)
                    except OSError:
                        pass
                finally:
                    os.close(fd)
                if os.name == "posix":
                    os.chmod(tmp_bf, 0o600)
                tmp_bf.replace(bf)
                wrote_bridge_files.append(bf)
            except OSError:
                if tmp_bf is not None:
                    tmp_bf.unlink(missing_ok=True)
    stop_event = threading.Event()
    tunnel_thread = None
    def _wait_and_publish() -> None:
        import socket
        deadline = threading.Event()
        for _ in range(240):
            if stop_event.is_set():
                return
            try:
                with socket.create_connection(("127.0.0.1", port), timeout=0.5):
                    break
            except OSError:
                deadline.wait(0.25)
        if stop_event.is_set():
            return
        _write_bridge_files_once()
        if args.tunnel:
            start_tunnel(resolve_scratch(c), url, token, stop_event)

    tunnel_thread = threading.Thread(target=_wait_and_publish, daemon=True)
    tunnel_thread.start()
    if not args.tunnel:
        print(f"Local bridge ready on 127.0.0.1:{port} (zero Cloudflare tunnel).", flush=True)
    try:
        print("[SERVER] v2-stable | non-blocking startup | secret-cache | /api/ping ready | keep-alive=65s", flush=True)
        uvicorn.run(
            app, host="127.0.0.1", port=port, access_log=False,
            timeout_keep_alive=65, limit_concurrency=128,
        )
    finally:
        stop_event.set()
        for bf in wrote_bridge_files:
            try:
                raw_bf = _json.loads(bf.read_text(encoding="utf-8"))
                if raw_bf.get("pid") == os.getpid() and raw_bf.get("token") == token:
                    bf.unlink(missing_ok=True)
            except (OSError, ValueError):
                pass
        if tunnel_thread is not None:
            tunnel_thread.join(timeout=8)


if __name__ == "__main__":
    main()
