"""Single controller owning job serialization, isolated worker procs, backup restore, watchdog & generate queue."""
import gc
import shutil
import tempfile
from filelock import FileLock, Timeout
from src.config import is_kaggle, session_budget
from src.data.catalog import inventory_versions
import os
import secrets
import signal
import subprocess
import sys
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any

import yaml

from src.config import ROOT, TRAINING_SIZES, read_json, resolve_scratch, run_id, train_run_id, validate_config, with_image_size, write_json
from src.control.backup import BackupManager, scrub
from src.control.gdrive import GoogleDriveSync
from src.control.models import export_final, list_exported_models, model_info, model_path
from src.control.monitor import HardwareMonitor
from src.control.projects import ALLOWED_IMAGE_SIZES, ProjectStore
from src.control.state import StateStore
from src.data.catalog import Catalog, allowed_roots, make_plan, resolve_scan_workers, validate_source
from src.data.coordinator import coordinate
from src.data.shards import release_incomplete_claims
from src.data.verify import verify_run
from src.model.dit import build_dit
from src.model.sample import generate_images, image_to_data_url
from src.train.evaluate import Evaluator
from src.tiny import TinyTextEncoder, TinyVAE
from src.train.checkpoint import list_checkpoints, load_checkpoint


def _terminate_proc(proc: subprocess.Popen | None, grace_s: float = 10.0) -> None:
    if proc is None or proc.poll() is not None:
        return
    use_pg = os.name == "posix"
    try:
        if use_pg:
            os.killpg(os.getpgid(proc.pid), signal.SIGTERM)
        else:
            proc.terminate()
    except OSError:
        try:
            proc.terminate()
        except OSError:
            return
    try:
        proc.wait(timeout=grace_s)
    except subprocess.TimeoutExpired:
        try:
            if use_pg:
                os.killpg(os.getpgid(proc.pid), signal.SIGKILL)
            else:
                proc.kill()
        except OSError:
            try:
                proc.kill()
            except OSError:
                pass
        try:
            proc.wait(timeout=5.0)
        except (subprocess.TimeoutExpired, OSError) as exc:
            if proc.poll() is None:
                raise RuntimeError("Child is still alive. Cannot release its claims.") from exc


class Controller:
    """Only one heavy GPU job runs at a time; state.json persists every transition."""

    def __init__(self, c: dict):
        self.c = c
        self._kaggle = is_kaggle()
        if self._kaggle:
            c["storage"].update(backup="none", restore_run_id="")
        self._default_size = c["data"]["image_size"]
        self._option_defaults = {key: c["train"].get(key) for key in
                                 ("loss_type", "lr_schedule", "ema_update_every", "cycles")
                                 if key in c["train"]}
        self._min_side = c["data"]["min_short_side"]
        self._sizes = sorted({self._default_size, *TRAINING_SIZES})
        self.scratch = resolve_scratch(c)
        self.scratch.mkdir(parents=True, exist_ok=True)
        self.log_file = self.scratch / "lab.log"
        self.state = StateStore(self.scratch / "state.json")
        self.catalog = Catalog(c)
        self.monitor = HardwareMonitor(
            self.scratch,
            max_hours=float(c["session"]["max_hours"]),
            stop_margin_minutes=float(c["session"]["stop_margin_minutes"]),
        )
        self.confirmation_file = self.scratch / "confirmed.json"
        self.plan: dict | None = read_json(self.confirmation_file)
        self.budget = session_budget(c)
        self.monitor.started_at = self.budget["start"]
        if self.budget["stop"] is not None:
            self.monitor.max_seconds = max(.001,self.budget["stop"]-self.monitor.started_at)
            self.monitor.margin_seconds = 0
        self._lock = threading.RLock()
        self._lease = FileLock(str(self.scratch/"controller.lock"),thread_local=False)
        self._owner = secrets.token_hex(12)
        self._closing = False
        self._confirming = False
        self._attempt = None
        self._job_started = time.time()
        self._status_cache = {}
        self._backup_managers = {}
        self._prompt_lock = threading.Lock()
        self._pending_requests = {}
        self._prep_progress = {}
        self._verified_units = 0
        self._inventory_status = None
        self._input_count = 0
        self._last_progress_scan = 0.
        self._progress_lock = threading.Lock()
        self._stage_proc = None
        self._coord_thread = None
        self._stop_event = threading.Event()
        self._active_thread: threading.Thread | None = None
        self._active_proc: subprocess.Popen | None = None
        self._prep_procs: list[subprocess.Popen] = []
        self._active_kind: str | None = None
        self._generating = False
        self._data_backup: BackupManager | None = None
        self._train_backup: BackupManager | None = None
        self.projects = ProjectStore(self.scratch)
        self.gdrive = GoogleDriveSync(self.scratch)
        self._drive_pool = ThreadPoolExecutor(1, thread_name_prefix="gdrive-sync")
        self._drive_sync_lock = threading.Lock()
        self._presets: list[str] = list(c["data"].get("sources", []))
        self._added_file = self.scratch / "added.json"
        self._added: list[str] = read_json(self._added_file, [])
        self._log_sessions: dict[str, tuple[int,int]] = {}
        self._sample_sessions: dict[str, str] = {}
        self._watchdog_stop = threading.Event()
        self._watchdog_thread: threading.Thread | None = None
        self._last_stall_hb: float | None = None
        self._watchdog_restart_train = False
        self.resumed_on_startup = False
        self._prep_started_at: float | None = None
        self._prep_rate_hist: dict[str, tuple[float, int]] = {}

    def _size_config(self, size):
        if size is None:
            size = self.c["data"]["image_size"]
        return with_image_size(self.c, size, default_size=self._default_size, min_side=self._min_side)

    def _training_options(self, source):
        return {key: source[key] for key in ("loss_type", "lr_schedule", "ema_update_every", "cycles")
                if key in source and (source[key] is not None or key == "cycles")}

    def _restore_size(self, saved):
        rec = self.projects.get_project(saved["project_id"]) if saved.get("project_id") else None
        if rec:
            self.c["project_id"] = rec["id"]
            self.c["train"].update(self._training_options(rec))
        if rec or saved.get("stage") in ("listing", "processing", "verifying", "training") or saved.get("train_when_ready"):
            self.c["train"].update(self._training_options(saved.get("training_options") or {}))
        if self.c.get("requested_cycles") is not None:
            self.c["train"]["cycles"] = self.c["requested_cycles"]
        if saved.get("image_size") is not None:
            cfg = self._size_config(saved["image_size"])
            self.c.update(data=cfg["data"], model=cfg["model"])

    def _claim(self):
        if self._closing:
            raise RuntimeError("Controller is shutting down")
        if self._lease.is_locked:
            return
        try:
            self._lease.acquire(timeout=0)
            write_json(self.scratch/"owner.json",{"owner":self._owner,"attempt":None})
            for f in self.scratch.glob("child-*.lock"):
                with FileLock(str(f),timeout=0):
                    pass
        except BaseException as exc:
            if self._lease.is_locked:
                self._lease.release()
            if not isinstance(exc,Timeout):
                raise
            raise RuntimeError("Another controller or worker owns this scratch directory") from exc
        self.state = StateStore(self.scratch/"state.json")
        self._restore_size(self.state.get())
        self.plan = read_json(self.confirmation_file)

    def _new_attempt(self):
        if self.expired() or self._closing or self._stop_event.is_set():
            raise InterruptedError("Cancelled or session budget exhausted")
        self._job_started = time.time()
        self._attempt = secrets.token_hex(12)
        self.c["attempt"] = self._attempt
        self.c["supervised"] = True
        self._last_stall_hb = None
        write_json(self.scratch/"owner.json",{"owner":self._owner,"attempt":self._attempt})
        self.state.update(attempt=self._attempt, last_heartbeat=self._job_started)

    def expired(self):
        return self.budget["stop"] is not None and time.monotonic() >= self.budget["stop"]

    def start_background_services(self) -> None:
        self._claim()
        if self._watchdog_thread is not None:
            return
        explicit = self.c.get("requested_sources")
        initial = self.state.get()
        if explicit and initial.get("datasets") and sorted(set(explicit)) != sorted(set(initial["datasets"])):
            if initial["stage"] in ("listing","processing","verifying","training") or self.plan:
                raise RuntimeError("Explicit dataset conflicts with interrupted or confirmed selection")
        elif not self.expired():
            try:
                self._try_startup_restore()
            finally:
                self._inventory_status = None
        # Auto-recover highest valid model version from Google Drive when active project has no local checkpoints.
        active_proj = self.projects.get_active()
        if active_proj and not self.expired() and self.gdrive.is_connected():
            proj_ckpts = self.projects.model_dir(active_proj["id"]) / "checkpoints"
            if not list_checkpoints(self.projects.model_dir(active_proj["id"])) and not (proj_ckpts / "last.pt").is_file():
                try:
                    restored = self.restore_project_drive(active_proj["id"])
                    if restored:
                        self.log(f"Auto-recovered project {active_proj['name']} from Google Drive {restored.get('name')} (step {restored.get('step')}).")
                except Exception as exc:
                    self.log(f"Google Drive auto-recovery skipped: {scrub(str(exc))}")
        for field,kind in (("data_run_id","data"),("train_run_id","model")):
            key = self.state.get().get(field)
            if not self._kaggle and key and any((self.scratch/".backup_spool"/key).glob("job-*.json")):
                self._ensure_backup(key,kind=kind)
        if self._watchdog_thread is None:
            self._watchdog_thread = threading.Thread(target=self._watchdog, daemon=True)
            self._watchdog_thread.start()
        st = self.state.get()
        explicit = self.c.get("requested_sources")
        if explicit and st.get("datasets") and sorted(set(explicit)) != sorted(set(st["datasets"])):
            if st.get("stage") in ("listing","processing","verifying","training") or self.plan:
                raise RuntimeError("Explicit dataset conflicts with interrupted or confirmed selection")
            return
        if st.get("stop_requested") or self.expired():
            if st["stage"] in ("training","processing","verifying","listing"):
                self.state.update(stage="stopped")
            return
        force = bool(self.c.get("requested_force") or st.get("force"))
        if st["stage"] == "ready" and st.get("train_when_ready") and st["datasets"]:
            self.start_train(st["datasets"],force=force)
            self.resumed_on_startup = True
        elif st.get("stage") in ("listing", "processing", "verifying") and st.get("datasets"):
            self.log("Resuming interrupted preparation from state.json…")
            try:
                self.start_prepare(st["datasets"], train_when_ready=bool(st.get("train_when_ready") or
                                   "requested_sources" in self.c), selection=st.get("subset_id"),
                                   force=force, _recover=True)
                self.resumed_on_startup = True
            except Exception as exc:
                self.state.update(stage="stopped", error=str(exc))
                self.state.update_prep(stage="stopped", error=str(exc))
                self.log(f"Auto-resume paused: {exc}")
                if "requested_sources" in self.c:
                    raise
        elif st.get("stage") == "training" and st.get("datasets"):
            self.log("Resuming interrupted training from state.json…")
            try:
                self.start_train(st["datasets"], force=force, _recover=True)
                self.resumed_on_startup = True
            except Exception as exc:
                self.state.update(stage="stopped", error=str(exc))
                self.log(f"Auto-resume paused: {exc}")
                if "requested_sources" in self.c:
                    raise

    def _try_startup_restore(self) -> None:
        """Restore persisted data/checkpoints from remote backup when local scratch lacks them."""
        if self.c["storage"].get("backup","auto")=="none" or (self.c.get("tiny") and self.c["storage"]["backup"]!="working"):
            return
        st = self.state.get()
        dr = st.get("data_run_id")
        tr = st.get("train_run_id")
        # In a fresh session with empty state.json, derive data_run_id from configured preset sources if any.
        if not dr and self.c["storage"].get("restore_run_id"):
            dr = self.c["storage"]["restore_run_id"]
            tr = train_run_id(self.c,dr)
        # In headless mode with empty state.json, derive data_run_id from explicit --dataset sources.
        # In interactive UI mode, NEVER hash huge preset folders (e.g. 82k images) before port 8000 binds.
        if not dr and self._presets and "requested_sources" in self.c:
            cand_dr = run_id(dict(self.c,inventory=inventory_versions(self.c,self._presets)),self._presets)
            dr = cand_dr
            tr = train_run_id(self.c, cand_dr)
        if dr:
            data_dir = self.scratch / "runs" / dr
            if not dr.isalnum():
                raise ValueError("Invalid restore ID")
            need_restore = not (data_dir / "manifest.json").is_file()
            def verify_saved(folder):
                def progress(done):
                    self._inventory_status = dict(phase="Verifying saved shards", source=dr, done=done)
                progress(0)
                return verify_run(self.c, folder, progress=progress)

            if not need_restore:
                try:
                    verify_saved(data_dir)
                except ValueError:
                    need_restore = True
            if need_restore:
                try:
                    self._inventory_status = dict(phase="Restoring dataset", source=dr, done=0)
                    bk = self._ensure_backup(dr, kind="data")
                    with tempfile.TemporaryDirectory(dir=self.scratch) as tmp:
                        restored = Path(tmp)/"restore"
                        n = bk.restore(restored,kind="data",prefix=f"{dr}/")
                        if n:
                            if read_json(restored/"manifest.json",{}).get("schema")==2:
                                snapshot = read_json(restored/"state.json",{})
                                if not st.get("data_run_id"):
                                    self._restore_size(snapshot)
                                    tr = train_run_id(self.c, dr)
                                manifest = verify_saved(restored)
                                selected = read_json(restored/"confirmed.json",{})
                                if (snapshot.get("data_run_id") != dr or snapshot.get("subset_id") != selected.get("id")
                                    or sorted(snapshot.get("datasets",[])) != sorted(manifest["datasets"])
                                    or (self.plan and self.plan.get("id") != selected.get("id"))
                                    or (self.c.get("requested_sources") and sorted(snapshot["datasets"]) != self.c["requested_sources"])
                                    or read_json(restored/"binding.json")["id"] != dr):
                                    raise ValueError("Wrong backup selection")
                            elif not st.get("data_run_id"):
                                raise ValueError("Legacy data must be prepared again")
                            data_dir.parent.mkdir(exist_ok=True)
                            if data_dir.exists():
                                data_dir.rename(data_dir.with_name(dr+".previous-"+secrets.token_hex(5)))
                            restored.rename(data_dir)
                    if n:
                        self.log(f"Restored {n} dataset backup files for run {dr}.")
                        restored_state = data_dir / "state.json"
                        if restored_state.is_file() and not (self.scratch / "state.json").is_file():
                            self.scratch.mkdir(parents=True, exist_ok=True)
                            self.scratch.joinpath("state.json").write_bytes(restored_state.read_bytes())
                            self.state = StateStore(self.scratch / "state.json")
                            st = self.state.get()
                            tr = st.get("train_run_id") or tr
                        restored_plan = data_dir / "confirmed.json"
                        if restored_plan.is_file() and not self.confirmation_file.is_file():
                            self.confirmation_file.write_bytes(restored_plan.read_bytes())
                            self.plan = read_json(self.confirmation_file)
                except Exception as exc:
                    raise RuntimeError(f"Dataset restore failed: {exc}") from exc
        if tr:
            pid = st.get("project_id")
            project_run = pid and tr == f"project-{pid}" and self.projects.get_project(pid)
            if project_run and not dr:
                return
            if not dr or (not project_run and not tr.isalnum()):
                raise ValueError("Invalid training restore ID")
            train_dir = self.projects.model_dir(pid) if project_run else self.scratch / "runs" / tr
            if not list_checkpoints(train_dir) and not (train_dir / "checkpoints" / "last.pt").is_file():
                try:
                    self._inventory_status = dict(phase="Restoring checkpoint", source=tr, done=0)
                    bk = self._ensure_backup(tr, kind="model")
                    with tempfile.TemporaryDirectory(dir=self.scratch) as tmp:
                        restored = Path(tmp)/"model"
                        n = bk.restore(restored, kind="model", prefix=f"{tr}/")
                        if n:
                            manifest = read_json(self.scratch/"runs"/dr/"manifest.json",{})
                            m = self.c["model"]
                            net = build_dit(m, repa=bool(m.get("repa") or float(self.c["train"].get("repa_weight", 0.0)) > 0.0))
                            model = load_checkpoint(self.c,restored,net,None,None,None,manifest["manifest_hash"])
                            if not model["path"]:
                                raise RuntimeError("No model in restored generation")
                            if train_dir.exists():
                                train_dir.rename(train_dir.with_name(tr+".previous-"+secrets.token_hex(5)))
                            restored.rename(train_dir)
                    if n:
                        self.log(f"Restored {n} checkpoint/training files for run {tr}.")
                except Exception as exc:
                    raise RuntimeError(f"Training restore failed: {exc}") from exc

    def shutdown(self) -> None:
        with self._lock:
            self._closing = True
            self._watchdog_stop.set()
            if self._active_kind:
                self.stop()
            th = self._active_thread
        grace = self.c["server"].get("shutdown_grace",90)
        if self.budget["end"] is not None:
            grace = min(grace,max(0.,self.budget["end"]-time.monotonic()))
        if th:
            th.join(timeout=grace)
            if th.is_alive():
                for proc in (self._active_proc,self._stage_proc,*self._prep_procs):
                    _terminate_proc(proc,grace_s=3)
                th.join(timeout=10)
                if th.is_alive():
                    raise RuntimeError("Shutdown incomplete. Worker still owns the run.")
        if (self._active_kind or self._generating or self._confirming
                or (self._coord_thread is not None and self._coord_thread.is_alive())
                or any(p is not None and p.poll() is None for p in
                       (self._active_proc,self._stage_proc,*self._prep_procs))):
            raise RuntimeError("Shutdown incomplete. The active operation still owns the scratch directory.")
        if self._watchdog_thread:
            self._watchdog_thread.join(timeout=5)
        for bk in self._backup_managers.values():
            bk.close(wait=True)
            if bk._future is not None and not bk._future.done():
                raise RuntimeError("Backup worker is still active. Retaining controller lease.")
        try:
            self._drive_pool.shutdown(wait=True, cancel_futures=False)
        except TypeError:
            self._drive_pool.shutdown(wait=True)
        if self._lease.is_locked:
            self._lease.release()

    def _get_active_kind(self) -> str | None:
        with self._lock:
            return self._active_kind

    def _watchdog(self) -> None:
        timeout_s = float(self.c["server"]["heartbeat_timeout_seconds"])
        max_restarts = int(self.c["server"]["max_worker_restarts"])
        while not self._watchdog_stop.wait(self.c["server"].get("poll_seconds",15)):
            with self._lock:
                kind = self._active_kind
                proc = self._active_proc
                preps = list(self._prep_procs)
            if kind is None or kind == "export":
                self._last_stall_hb = None
                continue
            st = self.state.get()
            if self.expired():
                self.stop()
                continue
            active_dir = self._train_dir(st) if kind == "train" else self._data_dir(st)
            heartbeat = st.get("last_heartbeat") or st["updated_at"]
            stamps = []
            active_ids = set()
            if active_dir:
                for hf in (active_dir/"heartbeats").glob("*.json"):
                    rec = read_json(hf,{})
                    if rec.get("attempt") and rec["attempt"] != self._attempt:
                        continue
                    if kind == "prepare" and rec.get("pid") and rec["pid"] not in {p.pid for p in preps}:
                        continue
                    if rec.get("stage") == "waiting_for_unit" or rec.get("stage") == "finished":
                        continue
                    if kind == "prepare" and st["stage"] == "verifying" and hf.stem != "verify":
                        continue
                    if kind == "train" and hf.stem != "train-rank0":
                        continue
                    if rec.get("ts") and (not self._attempt or rec["ts"] >= self._job_started):
                        stamp = rec.get("progress_ts",rec["ts"])
                        if rec.get("stage") == "initializing" or rec.get("stage","").startswith("loading_"):
                            stamp += self.c["server"].get("startup_timeout",900) - timeout_s
                        stamps.append(stamp)
                        active_ids.add(hf.stem)
                if kind == "prepare" and not (active_dir/"coordinator.json").exists():
                    stamps.append(heartbeat)
                if kind == "prepare":
                    for claim in (active_dir/"units/claimed").glob("*.json"):
                        row = read_json(claim,{})
                        if row.get("worker_id") not in active_ids and f"writer-{claim.stem}" not in active_ids:
                            stamps.append(row.get("claimed_at",heartbeat))
            hb_ts = min(stamps,default=heartbeat)
            grace = timeout_s if stamps or not self._attempt else self.c["server"].get("startup_timeout",900)
            if time.time()-hb_ts <= grace:
                self._last_stall_hb = None
                continue
            with self._lock:
                if self._active_kind != kind or st.get("attempt") != self._attempt or self._stop_event.is_set():
                    continue
            # Do not count the exact same stalled heartbeat multiple times every 30s.
            if self._last_stall_hb is not None and abs(self._last_stall_hb - hb_ts) < 1e-3:
                continue
            self._last_stall_hb = hb_ts
            restarts = int(st.get("restarts", 0)) + 1
            self.log(f"Worker heartbeat stale for >{int(timeout_s)}s (restart {restarts}/{max_restarts}).")
            with self._lock:
                if self._attempt != st.get("attempt") or self._active_kind != kind or self._stop_event.is_set():
                    continue
                self.state.update(restarts=restarts)
                if restarts > max_restarts:
                    self.state.update(stage="failed", error="Worker retry budget exhausted")
                    self._stop_event.set()
                if kind == "train":
                    self._watchdog_restart_train = restarts <= max_restarts
                    if active_dir:
                        (active_dir/"cancel").touch()
                elif active_dir:
                    (active_dir/"worker_abort").touch()
            if kind == "train" and proc is not None and not self._watchdog_stop.wait(15):
                if self._active_proc is proc and self._attempt == st.get("attempt"):
                    _terminate_proc(proc,grace_s=5)
            # The stage supervisor enforces its own independent progress deadline.

    def log(self, msg: str) -> None:
        line = f"{time.strftime('%H:%M:%S')}  {msg}\n"
        with self._lock:
            self.log_file.parent.mkdir(parents=True, exist_ok=True)
            with self.log_file.open("a", encoding="utf8") as f:
                f.write(line)
        print(line, end="", flush=True)

    def read_logs(self, session_id: str) -> list[str]:
        if not self.log_file.is_file():
            return []
        with self._lock, self.log_file.open("rb") as fh:
            stat = os.fstat(fh.fileno())
            seen = self._log_sessions.get(session_id)
            initial = not seen or seen[0] != stat.st_ino or seen[1] > stat.st_size
            if initial:
                fh.seek(max(0,stat.st_size-65536))
                lines = fh.read(65536).decode("utf8",errors="replace").splitlines()[-100:]
            else:
                fh.seek(seen[1])
                lines = []
                while len(lines)<200 and fh.tell()-seen[1]<65536:
                    line = fh.readline(8192)
                    if not line:
                        break
                    lines.append(line.decode("utf8",errors="replace").rstrip())
            self._log_sessions[session_id] = (stat.st_ino,fh.tell())
            if len(self._log_sessions)>128:
                key = next(iter(self._log_sessions))
                self._log_sessions.pop(key)
                self._sample_sessions.pop(key,None)
            return lines

    def dataset_names(self, *, discover_fn=None) -> list[str]:
        found = list(self._presets)
        if discover_fn is not None:
            found.extend(discover_fn())
        found.extend(self._added)
        found.extend(self.state.get().get("datasets", []))
        return list(dict.fromkeys(x for x in found if x))

    def add_dataset(self, name: str) -> dict:
        cleaned = name.strip()
        if cleaned != "/":
            cleaned = cleaned.rstrip("/")
        validate_source(cleaned, allowed_roots(self.c))
        if cleaned not in self._added:
            self._added.append(cleaned)
            write_json(self._added_file, sorted(set(self._added)))
        return self.catalog.schedule([cleaned])[0]

    def _inspect_inputs(self, ids, plan, phase):
        expected = plan["total"] if plan else 0
        started = time.monotonic()
        def report(name, count):
            if self._closing or self.expired() or (self._active_kind and self._stop_event.is_set()):
                raise InterruptedError("Input check cancelled or out of time")
            self._inventory_status = dict(phase=phase, source=name, done=count, total=expected,
                                          elapsed=round(time.monotonic()-started,1))
        report("",0)
        try:
            versions = inventory_versions(self.c, ids, plan, progress=report)
            self._input_count = self._inventory_status["done"]
            return versions
        finally:
            self._inventory_status = None

    def confirm_selection(self, dataset_ids: list[str], mode: str, value: int, versions: dict[str, str]) -> dict:
        with self._lock:
            self._claim()
            if self.is_busy() or self._confirming:
                raise RuntimeError("A job or confirmation is active.")
            self._confirming = True
        try:
            ids = sorted(set(dataset_ids))
            rows = self.catalog.selected(ids)
            if versions != {r["id"]:r["version"] for r in rows}:
                raise RuntimeError("Scan changed. Confirm again.")
            plan = make_plan(self.c,rows,mode,value)
            self._inspect_inputs(ids, plan, "Confirming selection")
            with self._lock:
                if self._closing or self._active_kind or self.catalog.selected(ids) != rows:
                    raise RuntimeError("Selection changed during confirmation")
                if self.plan and self.plan["id"] == plan["id"]:
                    return self.plan
                write_json(self.confirmation_file,plan)
                self.plan = plan
                self.state.invalidate_selection(ids,plan["id"])
        finally:
            with self._lock:
                self._confirming = False
        self.log(f"Confirmed selection: {plan['count']:,} of {plan['total']:,} images ({plan['mode']}={plan['value']})")
        return plan

    def _data_dir(self, st: dict | None = None) -> Path | None:
        st = st or self.state.get()
        dr = st.get("data_run_id")
        return (self.scratch / "runs" / dr) if dr else None

    def _train_dir(self, st: dict | None = None) -> Path | None:
        st = st or self.state.get()
        pid = st.get("project_id")
        if pid and self.projects.get_project(pid):
            return self.projects.model_dir(pid)
        active = self.projects.get_active()
        if active and not st.get("train_run_id"):
            return self.projects.model_dir(active["id"])
        tr = st.get("train_run_id")
        return (self.scratch / "runs" / tr) if tr else None

    def _activate_project(self, rec, cfg):
        st = self.state.get()
        size = int(rec["image_size"])
        self.c.update(data=cfg["data"], model=cfg["model"], project_id=rec["id"])
        self.c["train"].update(self._option_defaults)
        self.c["train"].update(self._training_options(rec))
        if st.get("project_id") == rec["id"]:
            return
        reusable = (st.get("image_size") == size and st.get("data_run_id")
                    and st.get("prep", {}).get("stage") == "ready")
        changes = {} if reusable else dict(data_run_id=None, datasets=[], subset_id=None,
            prep=dict(stage="not_started", datasets=[], total=0, counts={}, reasons={}, error=None))
        self.state.update(project_id=rec["id"], image_size=size, train_run_id=f"project-{rec['id']}",
                          stage="ready" if reusable else "not_started", training_options=self._training_options(self.c["train"]),
                          final_model_id=None, completed_step=None, export_error=None, error=None,
                          train_when_ready=False, force=False, stop_requested=False, restarts=0, **changes)

    def create_project(self, name: str, *, image_size: int = 256, arch_preset: str = "t4_dit_v2", loss_type: str = "l3_dual_space") -> dict:
        with self._lock:
            self._claim()
            if self.is_busy():
                raise RuntimeError("Stop the active job before creating a new project.")
            size = int(image_size)
            if not self.c.get("tiny") and size not in ALLOWED_IMAGE_SIZES:
                raise ValueError(f"Choose a fixed image size from {ALLOWED_IMAGE_SIZES}.")
            if self.c.get("tiny"):
                size = int(self.c["data"]["image_size"])
            cfg = self._size_config(size)
            if loss_type not in ("mse", "l3_dual_space", "l6_norm_adaptive"):
                raise ValueError("Unsupported loss_type.")
            rec = self.projects.create_project(
                name,
                image_size=size,
                arch_preset=arch_preset,
                loss_type=loss_type,
                model_config=dict(self.c["model"], latent=size // 8),
                set_active=True,
            )
            self._activate_project(rec, cfg)
            self.log(f"Created project '{rec['name']}' (fixed size {size}x{size}, persistent single model).")
            return rec

    def select_project(self, project_id: str) -> dict:
        with self._lock:
            self._claim()
            if self.is_busy():
                raise RuntimeError("Stop the active job before switching projects.")
            rec = self.projects.get_project(project_id)
            if not rec:
                raise ValueError("Unknown project")
            size = int(rec["image_size"])
            cfg = self._size_config(size)
            rec = self.projects.select_project(project_id)
            self._activate_project(rec, cfg)
            self.log(f"Switched to project '{rec['name']}' (fixed size {size}x{size}).")
            return rec

    def _sync_checkpoint_version(self, project_id: str | None, train_dir: Path, ckpt_path: Path, step: int, stats: dict | None = None) -> dict | None:
        with self._drive_sync_lock:
            if not project_id or not ckpt_path.is_file():
                return None
            if not stats or stats.get("step") != step:
                stats = read_json(train_dir / "stats.json", {})
            entry = self.projects.register_version(project_id, ckpt_path, step=int(step),
                                                   metrics=stats if stats.get("step") == step else {})
            if not entry.get("drive_file_id") and self.gdrive.is_connected() and self.gdrive.load_config().get("auto_sync", True):
                proj = self.projects.get_project(project_id)
                try:
                    uploaded = self.gdrive.upload_model_version(
                        project_id,
                        ckpt_path,
                        version=int(entry["version"]),
                        step=int(step),
                        sha256=entry.get("sha256") or None,
                        folder_id=(proj or {}).get("gdrive_folder_id"),
                        manifest_entry={"metrics": entry.get("metrics", {})},
                    )
                    if uploaded.get("drive_file_id"):
                        self.projects.mark_version_synced(project_id, int(entry["version"]), str(uploaded["drive_file_id"]))
                        entry["drive_file_id"] = uploaded["drive_file_id"]
                        self.log(f"Google Drive synced {entry['label']} (step {step:,}, append-only).")
                except Exception as exc:
                    self.log(f"Google Drive upload warning for {entry['label']}: {scrub(str(exc))}")
            return entry

    def sync_project_drive(self, project_id: str | None = None) -> dict:
        with self._drive_sync_lock:
            return self._sync_project_drive(project_id)

    def _sync_project_drive(self, project_id: str | None) -> dict:
        proj = self.projects.get_project(project_id) if project_id else self.projects.get_active()
        if not proj:
            raise ValueError("Create or select a project first.")
        if not self.gdrive.is_connected():
            raise RuntimeError("Connect Google Drive first (Client ID sign-in).")
        mdir = self.projects.model_dir(proj["id"])
        ckpts = list_checkpoints(mdir)
        ckpt = ckpts[0] if ckpts else (mdir / "checkpoints" / "last.pt")
        if not ckpt.is_file():
            raise FileNotFoundError("No local checkpoint exists yet for this project.")
        stats = read_json(mdir / "stats.json", {}) or {}
        step = int(stats.get("step", 0))
        if ckpt.stem.startswith("step-"):
            try:
                step = int(ckpt.stem.split("-", 1)[1])
            except ValueError:
                step = 0
        entry = self.projects.register_version(proj["id"], ckpt, step=step,
                                               metrics=stats if stats.get("step") == step else {})
        if entry.get("drive_file_id"):
            return entry
        uploaded = self.gdrive.upload_model_version(
            proj["id"],
            ckpt,
            version=int(entry["version"]),
            step=step,
            sha256=entry.get("sha256") or None,
            folder_id=proj.get("gdrive_folder_id"),
            manifest_entry={"metrics": entry.get("metrics", {})},
        )
        if uploaded.get("drive_file_id"):
            self.projects.mark_version_synced(proj["id"], int(entry["version"]), str(uploaded["drive_file_id"]))
            entry["drive_file_id"] = uploaded["drive_file_id"]
        self.log(f"Synced project '{proj['name']}' {entry['label']} to Google Drive (append-only).")
        return entry

    def restore_project_drive(self, project_id: str | None = None) -> dict | None:
        with self._lock:
            if self.is_busy() or self._closing:
                raise RuntimeError("Wait for the active job to finish before restoring a checkpoint.")
            self._confirming = True
        try:
            with self._drive_sync_lock:
                return self._restore_project_drive(project_id)
        finally:
            with self._lock:
                self._confirming = False

    def _restore_project_drive(self, project_id: str | None) -> dict | None:
        proj = self.projects.get_project(project_id) if project_id else self.projects.get_active()
        if not proj:
            raise ValueError("Create or select a project first.")
        if not self.gdrive.is_connected():
            raise RuntimeError("Connect Google Drive first.")
        dest = self.projects.model_dir(proj["id"]) / "checkpoints"
        restored = self.gdrive.restore_latest_version(proj["id"], dest, folder_id=proj.get("gdrive_folder_id"))
        if not restored:
            return None
        local_pt = Path(restored["local_path"])
        self.projects.register_version(
            proj["id"],
            local_pt,
            step=int(restored["step"]),
            drive_file_id=restored.get("drive_file_id"),
            version_override=int(restored["version"]),
        )
        self.log(f"Restored newest valid Drive version {restored['name']} (step {restored['step']:,}) for '{proj['name']}'.")
        return restored

    def checkpoint_download(self, project_id: str, filename: str) -> Path:
        if not filename or "\x00" in filename or "/" in filename or "\\" in filename or ".." in filename or not filename.endswith(".pt"):
            raise ValueError("Invalid checkpoint filename.")
        if not self.projects.get_project(project_id):
            raise FileNotFoundError("Unknown project")
        ckpt_root = self.projects.model_dir(project_id) / "checkpoints"
        path = ckpt_root / filename
        if (path.is_symlink() or not path.is_file() or path.resolve().parent != ckpt_root.resolve()
                or not ckpt_root.resolve().is_relative_to(self.projects.root.resolve())):
            raise FileNotFoundError("Checkpoint file not found.")
        return path

    def _ensure_backup(self, key: str, *, kind: str = "data") -> BackupManager:
        attr = "_train_backup" if kind == "model" else "_data_backup"
        status_file = "backup_train_status.json" if kind == "model" else "backup_data_status.json"
        with self._lock:
            cur: BackupManager | None = getattr(self, attr)
            if cur is None or cur.run_key != key:
                cur = self._backup_managers.get((kind,key))
                if cur is None:
                    cur = BackupManager(self.c, key, self.scratch / status_file,kind=kind)
                    self._backup_managers[kind,key] = cur
                setattr(self, attr, cur)
            return cur

    @property
    def _backup(self) -> BackupManager | None:
        return self._train_backup or self._data_backup

    def is_busy(self) -> bool:
        with self._lock:
            return self._active_kind is not None or self._generating or self._confirming

    def _backup_data_tree(self, backup: BackupManager, data_dir: Path) -> None:
        items: list[tuple[Path, str]] = []
        for single in (
            self.scratch / "state.json",
            self.confirmation_file,
            data_dir / "coordinator.json",
            data_dir / "binding.json",
            data_dir / "summary.json",
            data_dir / "manifest.json",
            data_dir / "scaling_factor.json",
            data_dir / "empty_text.safetensors",
        ):
            if single.is_file():
                rel = single.name if single.parent == self.scratch else single.relative_to(data_dir).as_posix()
                items.append((single, rel))
        for sub in ("units/done", "units/expected", "shards", "val_images", "pairs"):
            sub_dir = data_dir / sub
            if sub_dir.is_dir():
                for fp in sorted(sub_dir.iterdir()):
                    if fp.is_file():
                        items.append((fp, fp.relative_to(data_dir).as_posix()))
        if items:
            backup.queue_files_batch(items,kind="data",publish=True)

    def start_prepare(self, dataset_ids: list[str], *, train_when_ready: bool = False, selection: str | None = None, force: bool = False, _recover=False, image_size=None, loss_type=None, lr_schedule=None, ema_update_every=None) -> dict:
        with self._lock:
            self._claim()
            if self.is_busy():
                raise RuntimeError("Another GPU job is already active.")
            ids = sorted(set(dataset_ids))
            cfg = self._size_config(image_size)
            project = self.projects.get_active()
            if project and cfg["data"]["image_size"] != project["image_size"]:
                raise ValueError(f"Prepare at the active project's fixed size of {project['image_size']} px.")
            if train_when_ready:
                options = self._training_options(dict(loss_type=loss_type, lr_schedule=lr_schedule, ema_update_every=ema_update_every))
                cfg["train"] = dict(cfg["train"], **options)
                validate_config(cfg)
            subset = None
            if selection:
                if not self.plan or self.plan.get("id") != selection:
                    raise RuntimeError("Confirm this exact dataset selection first.")
                if sorted(r["id"] for r in self.plan["sources"]) != ids:
                    raise RuntimeError("Selected datasets do not match the confirmed plan.")
                subset = self.plan
            elif self.plan is not None:
                # Never silently fall back to a stale plan when caller omitted selection.
                raise RuntimeError("Confirm the current dataset selection before preparing.")
            previous = self.state.get()
            retries = int(previous.get("restarts",0))+1 if _recover else 0
            if retries > self.c["server"]["max_worker_restarts"]:
                raise RuntimeError("Preparation recovery budget exhausted")
            self._confirming = True
        try:
            fresh_inventory = self._inspect_inputs(ids, subset, "Checking preparation inputs")
        except BaseException:
            with self._lock:
                self._confirming = False
            raise
        with self._lock:
            self._confirming = False
            if self._closing or self._active_kind is not None:
                raise RuntimeError("Controller state changed during inventory scan.")
            cfg["inventory"] = fresh_inventory
            dr = run_id(cfg, ids, subset)
            if _recover and previous.get("data_run_id") != dr:
                raise RuntimeError("Preparation inputs or configuration changed. Confirm the new selection.")
            data_dir = self.scratch / "runs" / dr
            if _recover and (previous.get("stop_requested") or (data_dir/"user_stop").exists()):
                raise RuntimeError("Previous owner requested stop")
            data_dir.mkdir(parents=True, exist_ok=True)
            if subset:
                write_json(data_dir / "confirmed.json", subset)
            for marker in ("stop", "user_stop", "worker_abort", "cancel", "disk_full"):
                (data_dir / marker).unlink(missing_ok=True)
            self._stop_event.clear()
            self._new_attempt()
            self.c.update(data=cfg["data"], model=cfg["model"], train=cfg["train"], inventory=fresh_inventory)
            self._prep_started_at = time.monotonic()
            self._prep_rate_hist.clear()
            with self._progress_lock:
                self._prep_progress.clear()
                self._verified_units = 0
                self._last_progress_scan = 0.
            self.state.update(
                stage="listing", force=force, stop_requested=False,
                export_error=None, completed_step=None, final_model_id=None,
                image_size=self.c["data"]["image_size"],
                prep=dict(stage="listing",datasets=ids,total=0,counts={},reasons={},error=None),
                datasets=ids,
                subset_id=subset["id"] if subset else None,
                data_run_id=dr,
                project_id=project["id"] if project else None,
                train_run_id=f"project-{project['id']}" if project else train_run_id(self.c, dr),
                training_options=self._training_options(self.c["train"]),
                train_when_ready=bool(train_when_ready),
                error=None,
                restarts=retries,
            )
            self.state.touch_heartbeat()
            self._active_kind = "prepare"
            self._active_thread = threading.Thread(
                target=self._run_prepare_job, args=(ids, subset, data_dir, train_when_ready), daemon=True
            )
            try:
                self._active_thread.start()
            except BaseException:
                self._active_kind = self._active_thread = None
                self.state.update(stage="failed",error="Cannot start preparation thread")
                raise
            return {"ok": True, "data_run_id": dr, "image_size": self.c["data"]["image_size"]}

    def _spawn_prep_workers(self, data_dir: Path, gpu_count: int) -> list[subprocess.Popen]:
        cfg_file = data_dir / f"worker-{self._attempt}.yaml"
        cfg_file.write_text(yaml.safe_dump(self.c, sort_keys=False), encoding="utf8")
        targets = list(range(gpu_count)) if gpu_count >= 1 else [None]
        procs: list[subprocess.Popen] = []
        pg_kw = {"start_new_session": True} if os.name == "posix" else {}
        with self.log_file.open("ab") as lf:
            for gi in targets:
                cmd = [
                    sys.executable, "-u", str(ROOT / "run.py"), "_prep_worker",
                    "--config", str(cfg_file),
                    "--data-dir", str(data_dir),
                ]
                if gi is not None:
                    cmd.extend(["--gpu", str(gi)])
                try:
                    proc = subprocess.Popen(cmd, cwd=ROOT, stdout=lf, stderr=subprocess.STDOUT, **pg_kw)
                    procs.append(proc)
                    with self._lock:
                        self._prep_procs = list(procs)
                except BaseException:
                    for sibling in procs:
                        _terminate_proc(sibling)
                    raise
        with self._lock:
            self._prep_procs = procs
        return procs

    def _wait_prep_workers(
        self,
        procs: list[subprocess.Popen],
        data_dir: Path,
        coord_err: list[BaseException],
        *,
        backup: BackupManager | None = None,
        backed_units: set[str] | None = None,
    ) -> None:
        done_dir = data_dir / "units" / "done"
        expected_dir = data_dir / "units" / "expected"
        shards_dir = data_dir / "shards"
        seen = backed_units if backed_units is not None else set()
        next_backup_scan = 0.
        while True:
            if backup is not None and backup.backend is not None and time.monotonic() >= next_backup_scan and done_dir.is_dir():
                next_backup_scan = time.monotonic()+3.
                new_batch: list[tuple[Path, str]] = []
                for df in sorted(done_dir.glob("*.done")):
                    if df.stem in seen:
                        continue
                    new_batch.append((df, df.relative_to(data_dir).as_posix()))
                    exp_file = expected_dir / f"{df.stem}.json"
                    if exp_file.is_file():
                        new_batch.append((exp_file, exp_file.relative_to(data_dir).as_posix()))
                    meta = read_json(df, {})
                    if meta.get("shard") and (shards_dir / meta["shard"]).is_file():
                        new_batch.append((shards_dir / meta["shard"], f"shards/{meta['shard']}"))
                    if meta.get("meta") and (shards_dir / meta["meta"]).is_file():
                        new_batch.append((shards_dir / meta["meta"], f"shards/{meta['meta']}"))
                if new_batch:
                    try:
                        backup.queue_files_batch(new_batch, kind="data")
                        seen.update(p.stem for p,_ in new_batch if p.suffix==".done")
                    except Exception as exc:
                        next_backup_scan = time.monotonic()+30.
                        self.log(f"Incremental unit backup warning: {exc}")
            if self.expired():
                self.stop()
            if (data_dir / "disk_full").exists():
                for p in procs:
                    _terminate_proc(p, grace_s=5.0)
                raise InterruptedError("Low scratch disk (<2 GiB free); preparation paused safely.")
            if (data_dir / "worker_abort").exists():
                for p in procs:
                    _terminate_proc(p, grace_s=5.0)
                raise RuntimeError("Prep worker stalled; restarting from incomplete claims.")
            if coord_err or self._stop_event.is_set() or (data_dir / "stop").exists():
                for p in procs:
                    _terminate_proc(p, grace_s=5.0)
                return
            statuses = [p.poll() for p in procs]
            failed = [(i, rc) for i, rc in enumerate(statuses) if rc is not None and rc != 0]
            if failed:
                idx, rc = failed[0]
                # Terminate siblings directly WITHOUT touching data_dir/stop so coordinate() keeps listing.
                for p in procs:
                    if p.poll() is None:
                        _terminate_proc(p, grace_s=5.0)
                raise RuntimeError(f"Prep worker {idx} exited with code {rc}.")
            if all(rc == 0 for rc in statuses):
                return
            time.sleep(0.25)

    def _stage(self,stage,data,ids,subset,gpus,callback,verified_inventory=None):
        path = data/f"{stage}-{self._attempt}.json"
        write_json(path,dict(config=self.c,stage=stage,inputs=ids,subset=subset,gpus=max(1,gpus),
                             verified_inventory=verified_inventory))
        with self.log_file.open("ab") as lf:
            proc = subprocess.Popen([sys.executable,"-u","-m","src.control.stage",str(path)],
                                    cwd=ROOT,stdout=lf,stderr=subprocess.STDOUT,start_new_session=os.name=="posix")
            self._stage_proc = proc
            last = None
            deadline = time.monotonic()+self.c["server"].get("startup_timeout",900)
            try:
                while proc.poll() is None:
                    if self._stop_event.is_set() or self.expired():
                        raise InterruptedError("Preparation cancelled")
                    rec = read_json(data/"heartbeats"/f"{stage}.json",{})
                    if rec.get("attempt")==self._attempt and rec.get("progress") is not None and rec["ts"]!=last:
                        last=rec["ts"]
                        callback(rec["progress"])
                        deadline=time.monotonic()+self.c["server"]["heartbeat_timeout_seconds"]
                    if time.monotonic()>deadline:
                        raise TimeoutError(f"{stage} progress timed out")
                    self._stop_event.wait(.2)
                if proc.returncode:
                    raise RuntimeError(f"{stage} exited with code {proc.returncode}. See logs.")
                return read_json(data/("manifest.json" if stage=="verify" else "coordinator.json"))
            finally:
                _terminate_proc(proc,grace_s=3)
                self._stage_proc=None

    def _run_prepare_job(self, ids: list[str], subset: dict | None, data_dir: Path, train_when_ready: bool) -> None:
        max_restarts = int(self.c["server"]["max_worker_restarts"])
        coord_thread = None
        try:
            backup = self._ensure_backup(data_dir.name,kind="data")
            if backup.info()["state"]=="error" and backup.backend is None:
                raise RuntimeError(backup.info()["error"])
            import torch
            gpu_count = 0 if self.c.get("tiny") else (torch.cuda.device_count() if torch.cuda.is_available() else 0)
            side = self.c["data"]["image_size"]
            self.log(f"Preparing {side} × {side} images from {', '.join(ids)}")

            def _coord_cb(info):
                self.state.update_prep(
                    stage="listing" if not info.get("complete") else "processing",
                    listing_complete=bool(info.get("complete")),
                    datasets=ids,
                    total=info.get("accepted", 0),
                    counts={
                        "found": info.get("found", 0),
                        "rejected": info.get("rejected", 0),
                        "cleaned": info.get("accepted", 0),
                        "captioned": 0,
                        "encoded": 0,
                    },
                    reasons=info.get("reasons", {}),
                )

            coord_err: list[BaseException] = []
            def listing():
                if not self.c.get("tiny"):
                    doc=self._stage("coordinate",data_dir,ids,subset,gpu_count,_coord_cb,
                                    verified_inventory=self.c.get("inventory"))
                    _coord_cb(doc)
                else:
                    coordinate(self.c,ids,data_dir,subset=subset,stop_event=self._stop_event,
                               progress_cb=_coord_cb,gpu_count=max(1,gpu_count),
                               verified_inventory=self.c.get("inventory"))
            coord_thread = threading.Thread(target=self._capture_error,args=(coord_err,listing),daemon=True)
            self._coord_thread = coord_thread
            recovering = (data_dir/"coordinator.json").exists() or (data_dir/"binding.json").exists()
            coord_thread.start()
            # An old completion marker must not end a worker before repair requeues its unit.
            if recovering:
                while coord_thread.is_alive():
                    coord_thread.join(timeout=.25)
                    if self.expired():
                        self.stop()
                    if self._stop_event.is_set():
                        break
            self.state.update(stage="processing")

            backed_units: set[str] = set()
            while True:
                if coord_err:
                    (data_dir / "stop").touch()
                    release_incomplete_claims(data_dir)
                    raise coord_err[0]
                if self._stop_event.is_set() or (data_dir / "user_stop").exists() or self.state.get().get("stage") == "failed":
                    coord_thread.join(timeout=10)
                    if coord_err:
                        raise coord_err[0]
                    if self.state.get().get("stage") != "failed":
                        self.state.update(stage="stopped")
                        self.state.update_prep(stage="stopped", error=None)
                        self.log("Preparation stopped cleanly.")
                    return
                try:
                    release_incomplete_claims(data_dir)
                    if (recovering and not coord_thread.is_alive() and not coord_err
                            and (data_dir / "manifest.json").is_file()
                            and (data_dir / "empty_text.safetensors").is_file()
                            and (data_dir / "scaling_factor.json").is_file()
                            and not any((data_dir / "units/pending").glob("*.json"))
                            and not any((data_dir / "units/claimed").glob("*.json"))):
                        self.log("Reusing prepared shards at this resolution. Verifying saved data.")
                        break
                    procs = self._spawn_prep_workers(data_dir, gpu_count)
                    try:
                        self._wait_prep_workers(procs, data_dir, coord_err, backup=backup, backed_units=backed_units)
                    finally:
                        for proc in procs:
                            _terminate_proc(proc)
                    if coord_err:
                        release_incomplete_claims(data_dir)
                        raise coord_err[0]
                    break
                except InterruptedError:
                    release_incomplete_claims(data_dir)
                    raise
                except Exception as exc:
                    if any(p.poll() is None for p in self._prep_procs):
                        self._closing = True
                        raise RuntimeError("Cannot retry while previous workers are alive") from exc
                    if coord_err:
                        release_incomplete_claims(data_dir)
                        raise coord_err[0]
                    if self._stop_event.is_set() or (data_dir / "user_stop").exists() or self.state.get().get("stage") == "failed":
                        break
                    release_incomplete_claims(data_dir)
                    was_watchdog = (data_dir / "worker_abort").exists()
                    with self._lock:
                        cur_restarts = int(self.state.get().get("restarts", 0))
                        attempt = cur_restarts + (0 if was_watchdog else 1)
                        self.state.update(restarts=attempt)
                    if attempt > max_restarts:
                        raise RuntimeError(f"Worker failed after {max_restarts} restarts: {exc}") from exc
                    self.log(f"Worker error ({attempt}/{max_restarts}), retrying: {exc}")
                    (data_dir / "worker_abort").unlink(missing_ok=True)
                    (data_dir / "stop").unlink(missing_ok=True)
                    self._stop_event.wait(2 * attempt)
                finally:
                    with self._lock:
                        self._prep_procs = [p for p in self._prep_procs if p.poll() is None]

            coord_thread.join(timeout=15)
            if coord_err:
                raise coord_err[0]
            if self._stop_event.is_set() or (data_dir / "user_stop").exists():
                if self.state.get().get("stage") != "failed":
                    self.state.update(stage="stopped")
                    self.state.update_prep(stage="stopped", error=None)
                return

            if coord_thread.is_alive():
                raise RuntimeError("Coordinator has not stopped")
            self.state.update(stage="verifying")
            self.state.update_prep(stage="verifying")
            self.log("Verifying shards, near-duplicates, counts, and validation split…")
            def verified(done):
                self._verified_units = done
                self.state.touch_heartbeat()
            if self.c.get("tiny"):
                manifest = verify_run(self.c,data_dir,progress=verified)
            else:
                manifest = self._stage("verify",data_dir,ids,subset,gpu_count,verified)
            self._verified_units = self._cached(data_dir/"coordinator.json").get("units", self._verified_units)
            if self._stop_event.is_set() or self.expired():
                raise InterruptedError("Stopped during verification")
            if self._inspect_inputs(ids,subset,"Checking prepared inputs") != self.c["inventory"]:
                raise RuntimeError("Inputs changed during preparation. Refresh the selection.")
            if self._stop_event.is_set() or self.expired():
                raise InterruptedError("Stopped during final inventory check")
            # Commit ready state BEFORE backing up state.json so remote backup never persists stale 'verifying'.
            self.state.update(stage="ready", error=None)
            self.state.update_prep(
                stage="ready",
                datasets=manifest["datasets"],
                total=manifest["counts"]["kept"],
                eta=None,
                error=None,
                counts=manifest["counts"],
                reasons=manifest["reasons"],
            )
            if backup.backend is not None:
                self._backup_data_tree(backup, data_dir)
            self.log(f"Dataset ready: {manifest['counts']['kept']:,} kept ({manifest['counts']['train']:,} train / {manifest['counts']['validation']:,} val).")
        except InterruptedError as exc:
            if self.state.get().get("stage") != "failed":
                self.state.update(stage="stopped", error=None)
                self.state.update_prep(stage="stopped", error=str(exc))
            self.log(str(exc))
        except Exception as exc:
            self.state.update(stage="failed", error=str(exc))
            self.state.update_prep(stage="failed", error=str(exc))
            self.log(f"Preparation failed: {exc}")
        finally:
            if coord_thread and coord_thread.is_alive():
                self._stop_event.set()
                coord_thread.join(timeout=15)
                if coord_thread.is_alive():
                    self.state.update(stage="failed",error="Coordinator still running, controller fenced.")
                    self._closing = True
                    self._active_kind = self._active_thread = None
                    return
            try:
                for p in self._prep_procs:
                    _terminate_proc(p)
                if self._stage_proc is not None and self._stage_proc.poll() is None:
                    raise RuntimeError("Preparation stage is still running")
                release_incomplete_claims(data_dir)
            except Exception as exc:
                self._closing = True
                self.state.update(stage="failed",error=f"Preparation cleanup incomplete: {exc}")
                self._active_kind = self._active_thread = None
                return
            with self._lock:
                self._prep_procs = []
                self._active_kind = None
                self._active_thread = None
                st = self.state.get()
                if (train_when_ready and st["stage"]=="ready" and not self._closing
                        and not self._stop_event.is_set() and not self.expired()):
                    try:
                        self.start_train(ids,force=bool(st.get("force")),_verified_inventory=self.c.get("inventory"))
                    except Exception as exc:
                        self.state.update(stage="failed",error=str(exc))
                        self.log(f"Auto-start training failed: {exc}")

    @staticmethod
    def _capture_error(bucket: list[BaseException], fn) -> None:
        try:
            fn()
        except BaseException as exc:
            bucket.append(exc)

    def start_train(self,dataset_ids,*,force=False,_recover=False,selection=None,_verified_inventory=None,cycles=None,add_cycles=None,image_size=None,loss_type=None,lr_schedule=None,ema_update_every=None):
        with self._lock:
            self._claim()
            if self.is_busy():
                raise RuntimeError("Another GPU job is already active.")
            st = self.state.get()
            active_proj = self.projects.get_active()
            if image_size is not None and self._size_config(image_size)["data"]["image_size"] != self.c["data"]["image_size"]:
                raise ValueError("Prepare the dataset at the selected resolution before training.")
            if active_proj and int(active_proj["image_size"]) != int(self.c["data"]["image_size"]):
                raise ValueError(
                    f"Project '{active_proj['name']}' is locked to {active_proj['image_size']}x{active_proj['image_size']}. "
                    f"Prepare the dataset at {active_proj['image_size']}x{active_proj['image_size']} or switch projects."
                )
            allowed = ("training",) if _recover else ("ready","stopped","finished","failed")
            if st["stage"] not in allowed:
                raise RuntimeError("Prepare the selected dataset before starting training.")
            ids = sorted(set(dataset_ids))
            if ids != sorted(set(st["datasets"])):
                raise RuntimeError("Dataset selection changed.")
            if (selection and selection != st.get("subset_id")) or (st.get("subset_id") != (self.plan or {}).get("id")):
                raise RuntimeError("Confirmed subset changed.")
            data = self._data_dir(st)
            if not data or not (data/"manifest.json").is_file():
                raise RuntimeError("Dataset manifest missing.")
            need_scan = _verified_inventory is None
            if need_scan:
                self._confirming = True
        if need_scan:
            try:
                inv = self._inspect_inputs(ids, self.plan, "Checking training inputs")
            except BaseException:
                with self._lock:
                    self._confirming = False
                raise
        else:
            inv = _verified_inventory
        with self._lock:
            self._confirming = False
            if self._closing or self._active_kind is not None or self._generating:
                raise RuntimeError("Controller state changed during inventory check.")
            self.c["inventory"] = inv
            binding = read_json(data/"binding.json",{})
            if run_id(self.c,ids,self.plan) != binding.get("id"):
                raise RuntimeError("Dataset fingerprint changed. Prepare the new selection.")
            if loss_type is not None:
                if loss_type not in ("mse", "l3_dual_space", "l6_norm_adaptive"):
                    raise ValueError("Unsupported loss_type.")
                self.c["train"]["loss_type"] = loss_type
            if lr_schedule is not None:
                if lr_schedule not in ("wsd", "hold_cosine", "cosine"):
                    raise ValueError("Unsupported lr_schedule.")
                self.c["train"]["lr_schedule"] = lr_schedule
            if ema_update_every is not None:
                self.c["train"]["ema_update_every"] = max(1, int(ema_update_every))
            if active_proj:
                tr = f"project-{active_proj['id']}"
                train = self.projects.model_dir(active_proj["id"])
                self.c["project_id"] = active_proj["id"]
                # Enforce single-model persistent memory: continue same checkpoint even if dataset manifest changed.
                manifest_hash = read_json(data / "manifest.json", {}).get("manifest_hash", "")
                checkpoints = list_checkpoints(train)
                existing_last = checkpoints[0] if checkpoints else train / "checkpoints" / "last.pt"
                if existing_last.is_file() and not force:
                    try:
                        import torch
                        meta = torch.load(existing_last, weights_only=True, map_location="cpu", mmap=True)
                        if meta.get("manifest_hash") and meta["manifest_hash"] != manifest_hash:
                            force = True
                            self.log(f"Continuing project '{active_proj['name']}' model weights on newly prepared dataset.")
                        del meta
                    except Exception:
                        pass
            else:
                tr = train_run_id(self.c,data.name)
                if _recover and st.get("train_run_id") and tr != st["train_run_id"]:
                    raise RuntimeError("Recovery configuration changed")
                train = self.scratch/"runs"/tr
            train.mkdir(parents=True,exist_ok=True)
            if add_cycles is not None:
                cur_cyc = 0
                checkpoints = list_checkpoints(train)
                latest = checkpoints[0] if checkpoints else train / "checkpoints" / "last.pt"
                if latest.is_file():
                    import torch
                    meta = torch.load(latest, weights_only=True, map_location="cpu", mmap=True)
                    if meta.get("manifest_hash") == read_json(data / "manifest.json", {}).get("manifest_hash"):
                        cur_cyc = int(meta.get("scheduler", {}).get("cycle", 0))
                    del meta
                self.c["train"]["cycles"] = max(1, cur_cyc + int(add_cycles))
            elif cycles is not None:
                if cycles != "max" and (type(cycles) is not int or cycles < 1):
                    raise ValueError("cycles must be a positive integer or 'max'")
                self.c["train"]["cycles"] = cycles
            if _recover and (st.get("stop_requested") or (train/"user_stop").exists()):
                raise RuntimeError("Previous owner requested stop")
            self._stop_event.clear()
            for marker in ("stop","user_stop","sigterm","cancel"):
                (train/marker).unlink(missing_ok=True)
            count = st.get("restarts",0)+1 if _recover else 0
            if count > self.c["server"]["max_worker_restarts"]:
                raise RuntimeError("Recovery budget exhausted")
            self._new_attempt()
            options = self._training_options(self.c["train"])
            if active_proj:
                self.projects.update_project(active_proj["id"], last_dataset_ids=ids,
                                             last_subset_id=st.get("subset_id"), **options)
            self.state.update(stage="training",train_run_id=tr,project_id=active_proj["id"] if active_proj else None,
                              training_options=options,
                              error=None,stop_requested=False,
                              force=force,restarts=count,train_when_ready=False,export_error=None,
                              completed_step=None,final_model_id=None)
            self._active_kind = "train"
            self._active_thread = threading.Thread(target=self._run_train_job,args=(data,train,force),daemon=True)
            try:
                self._active_thread.start()
            except BaseException:
                self._active_kind = self._active_thread = None
                self.state.update(stage="failed",error="Cannot start training thread")
                raise
            return {"ok":True,"train_run_id":tr,"project_id":active_proj["id"] if active_proj else None}

    def _queue_model(self,backup,train,ckpt,final=False):
        if not backup.backend:
            return
        info = backup.info()
        interval = self.c["storage"].get("backup_minutes",0)*60
        if not final and interval and (info.get("pending") or
                                      info.get("verified_at") and time.time()-info["verified_at"] < interval):
            return
        paths = [
            ckpt,
            train / "checkpoints" / "best.pt",
            train / "checkpoints" / "autoguidance.pt",
            train / "stats.json",
            train / "eval/history.json",
            train / "eval/results.json",
            train / "events.json",
            train / "batch.json",
            train / "oom_batch.json",
        ]
        backup.queue_files_batch([(p,p.relative_to(train).as_posix()) for p in paths if p.is_file()],
                                 kind="model",publish=True)

    def _run_attempt(self,data,train,force,backup):
        import torch
        project_id = self.state.get().get("project_id")
        if self.c.get("tiny"):
            from src.train.train import train_loop
            cyc_mode = self.c["train"].get("cycles")
            def _on_ckpt(ckpt_p, step_val):
                self._queue_model(
                    backup, train, ckpt_p,
                    (cyc_mode is None and step_val == self.c["train"]["total_steps"])
                    or self._stop_event.is_set() or self.expired(),
                )
                if project_id:
                    stats_now = read_json(train / "stats.json", {}) or {}
                    self._drive_pool.submit(self._sync_checkpoint_version, project_id, train, ckpt_p, int(step_val), stats_now)
            res = train_loop(self.c,data,train,force=force,session_deadline=self.budget["stop"],
                             backup_cb=_on_ckpt,
                             is_pending_upload=backup.is_pending)
            return res
        world = torch.cuda.device_count()
        cfg = train/f"train-{self._attempt}.yaml"
        cfg.write_text(yaml.safe_dump(self.c),encoding="utf8")
        cmd = [sys.executable,"-u"]
        if world > 1:
            cmd += ["-m","torch.distributed.run","--standalone","--nproc-per-node",str(world)]
        cmd += [str(ROOT/"run.py"),"_train_worker","--config",str(cfg),"--data-dir",str(data),"--train-dir",str(train)]
        if force:
            cmd.append("--force")
        before = list_checkpoints(train)
        last = before[0] if before else None
        with self.log_file.open("ab") as out:
            proc = subprocess.Popen(cmd,cwd=ROOT,stdout=out,stderr=subprocess.STDOUT,start_new_session=os.name=="posix")
            with self._lock:
                self._active_proc = proc
            try:
                while proc.poll() is None:
                    try:
                        proc.wait(timeout=.5)
                    except subprocess.TimeoutExpired:
                        if self.expired():
                            self.stop()
                        if self._stop_event.is_set() and time.monotonic()-getattr(self,"_stop_at",0) > self.c["server"].get("shutdown_grace",90):
                            raise TimeoutError("Stop grace expired. Last save may be incomplete.")
                        if self.budget["end"] and time.monotonic()>=self.budget["end"]:
                            raise TimeoutError("Session deadline exceeded")
                        files = list_checkpoints(train)
                        if files and files[0] != last and not self._stop_event.is_set():
                            last = files[0]
                            if files[0].stem != f"step-{self.c['train']['total_steps']:09d}":
                                self._queue_model(backup, train, last)
                            if project_id:
                                step_num = 0
                                try:
                                    step_num = int(last.stem.split("-", 1)[1])
                                except (ValueError, IndexError):
                                    pass
                                stats_now = read_json(train / "stats.json", {}) or {}
                                self._drive_pool.submit(self._sync_checkpoint_version, project_id, train, last, step_num or int(stats_now.get("step", 0)), stats_now)
                result = read_json(train/"exit_status.json",{})
                cyc_mode = self.c["train"].get("cycles")
                expected = int(result.get("dataset_start_step", 0)) + self.c["train"]["total_steps"]
                bad_total = (result.get("total") != expected) if cyc_mode is None else (result.get("total", 0) < 1)
                bad_done = (result.get("status") == "finished" and cyc_mode != "max" and result.get("step") != result.get("total"))
                if (proc.returncode or result.get("status") not in ("finished","stopped") or bad_total or bad_done):
                    raise RuntimeError(f"Training exit {proc.returncode} without a clean result. See logs.")
                ckpt = train/"checkpoints"/f"step-{result['step']:09d}.pt"
                if not ckpt.is_file():
                    ckpt = train/"checkpoints"/"last.pt"
                if not ckpt.is_file():
                    raise RuntimeError("No final recovery point")
                self._queue_model(backup,train,ckpt,True)
                if project_id:
                    stats_now = read_json(train / "stats.json", {}) or {}
                    self._drive_pool.submit(self._sync_checkpoint_version, project_id, train, ckpt, int(result["step"]), stats_now)
                return result
            finally:
                _terminate_proc(proc)
                with self._lock:
                    self._active_proc = None

    def _publish_model(self, data_dir, train_dir, step):
        try:
            self.log("Saving final model weights…")
            info = export_final(self.c, data_dir, train_dir, step)
            saved = dict(self.state.get().get("model_exports", {}))
            saved[info["id"]] = info
            self.state.update(stage="finished", completed_step=step, model_exports=saved,
                              final_model_id=info["id"], export_error=None)
            self.log(f"Final model ready: {info['name']} ({info['size_bytes']:,} bytes)")
        except Exception as exc:
            message = scrub(f"Could not export the final model: {exc}")
            self.state.update(stage="finished", completed_step=step, final_model_id=None, export_error=message)
            self.log(message)

    def retry_export(self):
        with self._lock:
            self._claim()
            st = self.state.get()
            if self.is_busy() or st["stage"] != "finished":
                raise RuntimeError("Wait for training to finish before exporting.")
            data, train = self._data_dir(st), self._train_dir(st)
            if not train or not data:
                raise RuntimeError("The completed run is unavailable.")
            result = read_json(train / "exit_status.json", {})
            if result.get("status") != "finished" or not result.get("step"):
                raise RuntimeError("No completed checkpoint is available for export.")
            def publish():
                try:
                    self._publish_model(data, train, result["step"])
                finally:
                    with self._lock:
                        self._active_kind = self._active_thread = None

            self._active_kind = "export"
            self._active_thread = threading.Thread(target=publish, daemon=True)
            try:
                self._active_thread.start()
            except BaseException:
                self._active_kind = self._active_thread = None
                raise

    def model_download(self, model_id):
        info = model_info(self.c, model_id)
        if not info:
            raise FileNotFoundError("Model unavailable")
        return model_path(self.c, model_id)

    def _run_train_job(self,data_dir,train_dir,force):
        try:
            backup = self._ensure_backup(self.state.get().get("train_run_id") or train_dir.name,kind="model")
            if backup.backend is None and backup.info()["error"]:
                raise RuntimeError(backup.info()["error"])
            while True:
                self._watchdog_restart_train = False
                (train_dir/"exit_status.json").unlink(missing_ok=True)
                if self._stop_event.is_set() or self.expired():
                    self.state.update(stage="stopped")
                    return
                result = None
                failure = None
                try:
                    result = self._run_attempt(data_dir,train_dir,force,backup)
                except Exception as exc:
                    failure = exc
                with self._lock:
                    oom = read_json(train_dir/"oom_batch.json",{})
                    if self._active_proc is not None and self._active_proc.poll() is None:
                        self._closing = True
                        raise RuntimeError("Prior trainer is still running. Recovery blocked.") from failure
                    restart = self._watchdog_restart_train or (failure and oom.get("pending_restart"))
                    if (not failure and result["status"] == "finished" and
                            self.state.get()["stage"] != "failed" and not self.c.get("benchmark")):
                        self._active_kind = "export"
                        break
                    if failure and self._stop_event.is_set() and self.state.get()["stage"] != "failed":
                        hb = read_json(train_dir / "heartbeats/train-rank0.json", {})
                        if (hb.get("attempt") == self._attempt and
                                (hb.get("phase") == "checking_data" or str(hb.get("phase", "")).startswith("Checking shards"))):
                            self.state.update(stage="stopped", error=None)
                            self.log("Stopped before training during dataset verification.")
                            return
                    if not restart or self._stop_event.is_set() or self._closing or self.expired():
                        if failure:
                            raise failure
                        if self.state.get()["stage"]!="failed":
                            self.state.update(stage=result["status"])
                        self.log(f"Training {result['status']} at step {result['step']}/{result['total']}.")
                        return
                    attempts = self.state.get()["restarts"] + int(not self._watchdog_restart_train)
                    if attempts > self.c["server"]["max_worker_restarts"]:
                        raise RuntimeError("Training retry limit exceeded") from failure
                    if oom.get("pending_restart"):
                        write_json(train_dir/"oom_batch.json",dict(oom,pending_restart=False))
                    (train_dir/"cancel").unlink(missing_ok=True)
                    self._new_attempt()
                    self.state.update(restarts=attempts)
                    self.log(f"Training retry {attempts} from committed checkpoint")
            self._publish_model(data_dir, train_dir, result["step"])
        except Exception as exc:
            self.state.update(stage="failed",error=str(exc))
            self.log(f"Training failed: {exc}")
        finally:
            with self._lock:
                self._active_kind = self._active_thread = None
                self._watchdog_restart_train = False

    def stop(self,kind=None,attempt=None):
        with self._lock:
            if self._active_kind in (None,"export") or (kind and kind!=self._active_kind) or (attempt and attempt!=self._attempt):
                return
            if self._stop_event.is_set():
                return
            self._stop_event.set()
            self._stop_at = time.monotonic()
            st = self.state.update(stop_requested=True,train_when_ready=False)
            folder = self._data_dir(st) if self._active_kind=="prepare" else self._train_dir(st)
            if folder and folder.is_dir():
                for name in ("user_stop","stop"):
                    (folder/name).touch()
            self.log("Stop requested. Waiting for a safe boundary.")

    def cancel_generation(self, token):
        with self._prompt_lock:
            if token in self._pending_requests:
                self._pending_requests[token][1].set()
                return True
            return False

    def generate(self, prompt: str, steps: int, cfg: float, seed: int, request_id=None, *, sampler=None, guidance_interval=None, rescale_cfg=None, autoguidance_weight=None, best_of=1, preview_decoder=None) -> str:
        if self._closing or self.expired() or (self._active_kind and self._stop_event.is_set()):
            raise RuntimeError("Not accepting generation during shutdown")
        st = self.state.get()
        if st.get("stage") in ("listing", "processing", "verifying"):
            raise RuntimeError("GPUs are busy preparing data. Try again when ready.")
        train_dir = self._train_dir(st)
        if not train_dir or not (list_checkpoints(train_dir) or (train_dir / "checkpoints" / "last.pt").is_file() or (train_dir / "checkpoints" / "best.pt").is_file()):
            raise RuntimeError("No checkpoint exists yet. Start training and wait for the first save.")

        if self._get_active_kind() == "train":
            req_dir = train_dir / "requests"
            req_dir.mkdir(parents=True, exist_ok=True)
            token = request_id or secrets.token_hex(12)
            stamp = time.time_ns()
            with self._prompt_lock:
                if token in self._pending_requests or len(self._pending_requests) >= self.c["server"]["queue_limit"]:
                    raise RuntimeError("Generation queue is full or request ID is already in use")
                cancel = threading.Event()
                self._pending_requests[token] = (stamp,cancel)
            attempt = self._attempt
            req_file = req_dir/f"request-{stamp:020d}-{token}.json"
            reply_file = req_dir/f"reply-{stamp:020d}-{token}.json"
            timeout = float(self.c["server"]["request_timeout"])
            try:
                write_json(req_file,dict(prompt=prompt,steps=steps,cfg=cfg,seed=seed,attempt=attempt,
                                         sampler=sampler,guidance_interval=guidance_interval,
                                         rescale_cfg=rescale_cfg,
                                         preview_decoder=preview_decoder,
                                         autoguidance_weight=autoguidance_weight,
                                         best_of=int(best_of),expires=time.time()+timeout))
                deadline = time.monotonic()+timeout
                while time.monotonic()<deadline:
                    if cancel.is_set() or self._stop_event.is_set() or self._attempt!=attempt or self.expired():
                        raise RuntimeError("Generation cancelled")
                    if reply_file.is_file():
                        rep = read_json(reply_file,{})
                        if "error" in rep:
                            raise RuntimeError(rep["error"])
                        return rep["image"]
                    if self._get_active_kind()!="train":
                        raise RuntimeError("Training session ended")
                    cancel.wait(.1)
                raise RuntimeError("Generation request timed out.")
            finally:
                req_file.unlink(missing_ok=True)
                reply_file.unlink(missing_ok=True)
                with self._prompt_lock:
                    self._pending_requests.pop(token,None)

        with self._lock:
            if self._generating or self._active_kind is not None or self._confirming or self._closing:
                raise RuntimeError("GPUs are busy. Wait a moment and retry.")
            self._generating = True
        net = guide_net = text_enc = vae = ev = None
        try:
            import torch
            from src.data.worker import RealTAESD, RealTextEncoder, RealVAE
            dev = torch.device("cuda", 0) if torch.cuda.is_available() and not self.c.get("tiny") else torch.device("cpu")
            m = self.c["model"]
            repa_flag = bool(m.get("repa") or float(self.c["train"].get("repa_weight", 0.0)) > 0.0)
            net = build_dit(m, repa=repa_flag).to(dev)
            data_dir = self._data_dir(st)
            manifest = read_json(data_dir / "manifest.json", {}) if data_dir else {}
            if st.get("project_id"):
                checkpoints = list_checkpoints(train_dir)
                latest = checkpoints[0] if checkpoints else train_dir / "checkpoints" / "last.pt"
                if not latest.is_file():
                    latest = train_dir / "checkpoints" / "best.pt"
                if latest.is_file() and not latest.is_symlink():
                    try:
                        saved = torch.load(latest, map_location="cpu", weights_only=True, mmap=True)
                        if saved.get("project_id") == st["project_id"] and saved.get("manifest_hash"):
                            manifest = {"manifest_hash": saved["manifest_hash"]}
                        del saved
                    except (OSError, ValueError, RuntimeError, EOFError):
                        pass
            if not manifest.get("manifest_hash"):
                raise RuntimeError("Prepared manifest missing")
            best_pt = train_dir / "checkpoints" / "best.pt"
            loaded = None
            if best_pt.is_file():
                try:
                    loaded = load_checkpoint(self.c,train_dir,net,net,None,None,manifest["manifest_hash"],path=best_pt)
                except ValueError:
                    loaded = None
            if not loaded or not loaded["path"]:
                loaded = load_checkpoint(self.c,train_dir,net,net,None,None,manifest["manifest_hash"])
            if not loaded["path"]:
                raise RuntimeError("No valid checkpoint")
            net.eval()
            ag_w = float(self.c["sample"].get("autoguidance_weight", 0.0) if autoguidance_weight is None else autoguidance_weight)
            ag_pt = train_dir / "checkpoints" / "autoguidance.pt"
            if ag_w > 0.0:
                if not ag_pt.is_file():
                    raise RuntimeError("Autoguidance requires an earlier checkpoint. Set its weight to zero to use CFG.")
                guide_net = build_dit(m, repa=repa_flag).to(dev)
                guide = load_checkpoint(self.c, train_dir, guide_net, guide_net, None, None, manifest["manifest_hash"], path=ag_pt)
                if not 0 < guide["step"] < loaded["step"]:
                    raise RuntimeError("Autoguidance requires a guide trained for fewer steps than the selected model.")
                guide_net.eval()
            text_enc = TinyTextEncoder(self.c, dev) if self.c.get("tiny") else RealTextEncoder(self.c, dev)
            if self.c.get("tiny"):
                vae = TinyVAE(self.c, dev)
            elif (preview_decoder or self.c["sample"].get("preview_decoder")) == "taesd":
                try:
                    vae = RealTAESD(self.c, dev)
                except Exception:
                    vae = RealVAE(self.c, dev)
            else:
                vae = RealVAE(self.c, dev)
            r_cfg = float(self.c["sample"].get("rescale_cfg", 0.0) if rescale_cfg is None else rescale_cfg)
            if int(best_of) > 1:
                # Generate candidates first, then free gen models before loading SigLIP so T4 VRAM stays safe.
                cands = []
                for k in range(int(best_of)):
                    cands.append(generate_images(
                        self.c, net, text_enc, vae, [prompt],
                        seed=seed + k * 9973, steps=steps, guidance=cfg,
                        sampler=sampler, guidance_interval=tuple(guidance_interval) if guidance_interval else None,
                        rescale_cfg=r_cfg,
                        guide_net=guide_net, autoguidance_weight=ag_w, best_of=1, device=dev,
                    )[0])
                del net, guide_net, text_enc, vae
                net = guide_net = text_enc = vae = None
                gc.collect()
                if torch.cuda.is_available():
                    torch.cuda.empty_cache()
                ev = Evaluator(self.c, None, None, dev)
                scores = ev.siglip_logits([prompt], cands)[:, 0].tolist()
                winner = cands[max(range(len(cands)), key=lambda idx: float(scores[idx]))]
                return image_to_data_url(winner)
            imgs = generate_images(
                self.c, net, text_enc, vae, [prompt],
                seed=seed, steps=steps, guidance=cfg,
                sampler=sampler, guidance_interval=tuple(guidance_interval) if guidance_interval else None,
                rescale_cfg=r_cfg,
                guide_net=guide_net, autoguidance_weight=ag_w, best_of=1, device=dev,
            )
            return image_to_data_url(imgs[0])
        finally:
            del net, guide_net, text_enc, vae, ev
            gc.collect()
            try:
                import torch
                if torch.cuda.is_available():
                    torch.cuda.empty_cache()
            except Exception:
                pass
            with self._lock:
                self._generating = False

    def _compute_prep_eta(self, done: int, total: int) -> str | None:
        if total <= 0 or done <= 0 or done >= total:
            return None
        now = time.monotonic()
        with self._lock:
            prev = self._prep_rate_hist.get("base")
            if prev is None or done < prev[1]:
                self._prep_rate_hist["base"] = (now, done)
                base_t = self._prep_started_at if self._prep_started_at is not None else now
                base_done = 0
            else:
                base_t, base_done = prev
        elapsed = max(now - base_t, 1.0)
        progressed = done - base_done
        if progressed <= 0:
            return None
        eta_s = round(elapsed * (total - done) / progressed)
        if eta_s >= 3600:
            return f"{eta_s // 3600} h {(eta_s % 3600) // 60} min"
        return f"{eta_s // 60} min {eta_s % 60} s"

    def _cached(self,path):
        try:
            stat = path.stat()
            stamp = (stat.st_mtime_ns,stat.st_size,stat.st_ino)
        except FileNotFoundError:
            return {}
        cached = self._status_cache.get(path)
        if cached and cached[0] == stamp:
            return cached[1]
        doc = read_json(path)
        if not isinstance(doc,dict):
            return {}
        if len(self._status_cache)>512:
            self._status_cache.clear()
        self._status_cache[path] = (stamp,doc)
        return doc

    def _read_logs_cursor(self, cursor: int) -> tuple[list[str], int]:
        if not self.log_file.is_file():
            return [], 0
        with self.log_file.open("rb") as fh:
            fh.seek(0, 2)
            size = fh.tell()
            start = cursor if 0 < cursor <= size else max(0, size - 32000)
            fh.seek(start)
            raw = fh.read(64000)
            if raw and not raw.endswith(b"\n") and self._get_active_kind() and len(raw) < 64000:
                cut = raw.rfind(b"\n")
                if cut >= 0:
                    raw = raw[: cut + 1]
            return raw.decode("utf8", errors="replace").splitlines(), start + len(raw)

    def status(self, session_id: str, *, cursor: int | None = None, seen: str | None = None, charts: str | None = None) -> dict[str, Any]:
        from src.config import cpu_count
        st = self.state.get()
        hw = self.monitor.snapshot()
        train_dir = self._train_dir(st)
        data_dir = self._data_dir(st)
        active_kind = self._get_active_kind()
        stats = self._cached(train_dir/"stats.json") if train_dir else {}
        train_progress = {}
        if train_dir and active_kind == "train":
            live = self._cached(train_dir/"heartbeats/train-rank0.json")
            if live.get("ts",0) >= self._job_started and live.get("attempt") in (None,self._attempt):
                train_progress = live
        samples_doc = self._cached(train_dir / "eval" / "samples.json") if train_dir else {}
        samples_tag = f"{st.get('train_run_id')}:{samples_doc.get('step', 0)}" if (train_dir and samples_doc.get("samples")) else ""
        if seen is not None:
            new_samples = samples_doc.get("samples") if (samples_tag and seen != samples_tag) else None
        else:
            with self._lock:
                new_samples = None
                if samples_tag and self._sample_sessions.get(session_id) != samples_tag:
                    self._sample_sessions[session_id] = samples_tag
                    new_samples = samples_doc.get("samples")
        ckpt_dir = (train_dir / "checkpoints") if train_dir else None
        latest_ckpt = max(ckpt_dir.glob("step-*.pt"), default=None) if ckpt_dir else None
        results_doc = self._cached(train_dir / "eval" / "results.json") if train_dir else {}
        prep = dict(st.get("prep", {}))
        has_dino = bool(self.c.get("dino", {}).get("cache_features") or self.c["train"].get("repa_weight", 0) > 0)
        prep.setdefault("counts", {"found": 0, "rejected": 0, "cleaned": 0, "captioned": 0, "encoded": 0})
        prep["cpus"] = cpu_count()
        gpu_workers = max(1, len(hw["gpu"])) if hw.get("gpu") else 1
        if data_dir and (data_dir / "manifest.json").is_file() and prep.get("stage") == "ready":
            m = self._cached(data_dir / "summary.json")
            counts = dict(m.get("counts", prep.get("counts")))
            counts["reasons"] = m.get("reasons", prep.get("reasons", {}))
            prep["counts"] = counts
            prep["reasons"] = m.get("reasons", prep.get("reasons", {}))
            found = int(counts.get("found", 0))
            cleaned = int(counts.get("cleaned", 0))
            kept = int(counts.get("kept", 0))
            prep["done"] = kept
            prep["total"] = found or cleaned or kept
            prep["stages"] = {
                "loading": {"done": found, "total": found, "workers": 1},
                "cleaning": {"done": found, "total": found, "workers": resolve_scan_workers(self.c)},
                **{k: {"done": cleaned, "total": cleaned} for k in
                   ("decoding","captioning","image_encoding","encoding","writing")},
                **({"dino": {"done": cleaned, "total": cleaned}} if has_dino else {}),
                "verifying": {"done": m.get("units",1), "total": m.get("units",1)},
            }
        elif data_dir and st.get("stage") in ("listing", "processing", "verifying"):
            with self._progress_lock:
                now = time.monotonic()
                if now - self._last_progress_scan >= .8:
                    live = set()
                    for df in (data_dir/"units/done").glob("*.done"):
                        live.add(df.stem)
                        if df.stem not in self._prep_progress:
                            row = read_json(df)
                            if row:
                                self._prep_progress[df.stem] = (row["kept"],row["rejected"])
                    for uid in self._prep_progress.keys() - live:
                        self._prep_progress.pop(uid)
                    self._last_progress_scan = now
                committed = dict(self._prep_progress)
            kept = sum(v[0] for v in committed.values())
            rejected = sum(v[1] for v in committed.values())
            with self._lock:
                active_pids = {p.pid for p in self._prep_procs if p.poll() is None}
                cur_attempt = self._attempt
            batches = {}
            phases = []
            verified = self._verified_units
            for hf in (data_dir/"heartbeats").glob("*.json"):
                rec = self._cached(hf)
                if rec.get("attempt") and rec["attempt"] != cur_attempt:
                    continue
                if rec.get("pid") and rec["pid"] not in active_pids and not (
                        self.c.get("tiny") and rec["pid"] == os.getpid() and active_kind == "prepare"):
                    continue
                phase = rec.get("stage")
                if phase == "verify":
                    verified = max(verified, int(rec.get("progress",0)))
                if not rec.get("worker_id") or phase in ("finished","waiting_for_unit"):
                    continue
                phases.append(phase)
                uid = rec.get("unit_id")
                if uid and uid not in committed:
                    done = int(rec.get("processed",rec.get("done",0)))
                    values = [max(done,int(rec.get(k,0))) for k in ("decoded","captioned","latents","text_encoded","done")]
                    batches[uid] = [max(a,b) for a,b in zip(batches.get(uid,[0]*len(values)),values)]
            coord = self._cached(data_dir/"coordinator.json")
            counts = dict(prep.get("counts",{}))
            found = int(coord.get("found",counts.get("found",0)))
            accepted = int(coord.get("accepted",counts.get("cleaned",0)))
            listed = bool(coord.get("complete") and not coord.get("failed"))
            expected = (self.plan or {}).get("count") or self._input_count
            if listed:
                expected = found
            flushed = kept+rejected
            decoded,captioned,latents,text_encoded,encoded = [
                flushed+sum(batch[i] for batch in batches.values()) for i in range(5)]
            counts.update(found=found,cleaned=accepted,captioned=captioned,encoded=encoded,
                          rejected=int(coord.get("rejected",counts.get("rejected",0)))+rejected,
                          train=0,validation=0,reasons=coord.get("reasons",prep.get("reasons",{})))
            prep.update(stage=st["stage"],counts=counts,done=encoded,total=accepted,
                        phases=sorted(set(phases)),listing_complete=listed,
                        eta=self._compute_prep_eta(encoded,accepted) if listed else None)
            def portion(done,workers):
                return dict(done=done,total=accepted if listed else 0,workers=workers)
            prep["stages"] = {
                "loading": dict(done=found,total=expected,workers=1),
                "cleaning": dict(done=found,total=expected,workers=resolve_scan_workers(self.c)),
                "decoding": portion(decoded,len(active_pids)),
                "captioning": portion(captioned,len(active_pids)),
                "image_encoding": portion(latents,len(active_pids)),
                "encoding": portion(text_encoded,len(active_pids)),
                **({"dino": portion(encoded,len(active_pids))} if has_dino else {}),
                "writing": portion(flushed,len(active_pids)),
                "verifying": dict(done=verified,total=coord.get("units",0)),
            }
        else:
            counts = dict(prep.get("counts", {}))
            for k in ("found", "rejected", "cleaned", "captioned", "encoded", "kept", "train", "validation"):
                counts.setdefault(k, 0)
            counts.setdefault("reasons", {})
            prep["counts"] = counts
            prep["done"] = int(counts.get("kept", 0))
            prep["total"] = int(prep.get("total", 0))
            prep.setdefault("stages", {})

        data_wait = float(stats.get("data_wait_pct", 0.0))
        bn = self.monitor.bottleneck(hw["gpu"], data_wait, hw["cpu_pct"], hw["free_gb"], st.get("stage", ""))
        disk_train = None if self._kaggle else read_json(self.scratch / "backup_train_status.json", None)
        disk_data = None if self._kaggle else read_json(self.scratch / "backup_data_status.json", None)
        if active_kind == "train" and self._train_backup is not None:
            backup_info = self._train_backup.info()
        elif active_kind == "prepare" and self._data_backup is not None:
            backup_info = self._data_backup.info()
        elif self._train_backup is not None:
            backup_info = self._train_backup.info()
        elif self._data_backup is not None:
            backup_info = self._data_backup.info()
        else:
            backup_info = disk_train or disk_data or {"backend": self.c["storage"]["backup"], "state": "ready", "pending": 0}
        # Normalize backup state labels for v1 web/index.html while preserving v2 fields.
        bk_compat = dict(backup_info)
        bk_backend = bk_compat.get("backend") or self.c["storage"]["backup"]
        if bk_backend == "none":
            bk_compat["state"] = "off"
        elif bk_backend == "working":
            bk_compat["state"] = "working"
        elif bk_compat.get("state") in ("ready", "idle", None):
            bk_compat["state"] = "verified" if bk_compat.get("verified_at") else "configured"
        if bk_compat.get("kind") == "model" or (active_kind == "train" and bk_backend != "none"):
            bk_compat.setdefault("step", int(stats.get("step", 0)))
        if bk_backend == "kaggle" and not bk_compat.get("model"):
            dest = str(bk_compat.get("destination", ""))
            if "/" in dest and not dest.startswith("http"):
                bk_compat["model"] = dest
        if cursor is not None:
            logs_out, next_cursor = self._read_logs_cursor(cursor)
        else:
            logs_out, next_cursor = self.read_logs(session_id), 0
        # Optional incremental chart history payload for v1 web/index.html.
        hist_path = (train_dir / "eval" / "history.json") if train_dir else None
        hist_stamp = ""
        history_rows = None
        if hist_path and hist_path.is_file():
            try:
                hist_stamp = f"{st.get('train_run_id')}:{hist_path.stat().st_mtime_ns}"
            except OSError:
                hist_stamp = ""
            if charts is not None and charts != hist_stamp:
                raw_h = self._cached(hist_path)
                steps_h = raw_h.get("step", [])
                losses_h = raw_h.get("loss", [])
                clips_h = raw_h.get("clip", [])
                history_rows = [
                    {
                        "step": steps_h[i],
                        "loss": losses_h[i] if i < len(losses_h) else None,
                        "clip": clips_h[i] if i < len(clips_h) else None,
                        "score_step": steps_h[i] if (i < len(clips_h) and clips_h[i] is not None) else None,
                    }
                    for i in range(max(0,len(steps_h)-500),len(steps_h))
                ]
        with self._prompt_lock:
            pending = list(self._pending_requests.values())
        ips_val = stats.get("images_per_sec", 0.0)
        models = list_exported_models(self.c)
        proj_listing = self.projects.list_projects()
        active_proj = self.projects.get_active()
        proj_versions = self.projects.list_versions(active_proj["id"]) if active_proj else []
        if proj_versions:
            folder = self.projects.model_dir(active_proj["id"]) / "checkpoints"
            local = {}
            for p in folder.glob("*.pt"):
                try:
                    if p.is_file() and not p.is_symlink():
                        local[p.name] = p.stat().st_size
                except FileNotFoundError:
                    continue
            for version in proj_versions:
                version["available"] = local.get(version.get("filename"), -1) == version.get("size_bytes")
        drive_pub = self.gdrive.public_status()
        drive_pub["version_count"] = len(proj_versions)
        drive_pub["latest_version"] = proj_versions[0]["label"] if proj_versions else None
        drive_pub["latest_step"] = proj_versions[0]["step"] if proj_versions else 0
        return {
            "run_id": st.get("train_run_id"), "data_run_id": st.get("data_run_id"),
            "project": active_proj, "projects": proj_listing, "versions": proj_versions,
            "gdrive": drive_pub,
            "kaggle": self._kaggle, "models": models, "export_error": st.get("export_error"),
            "completed_step": st.get("completed_step"), "final_model_id": st.get("final_model_id"),
            "attempt": self._attempt, "stop_requested": st.get("stop_requested",False),
            "backups": {"data":self._data_backup.info() if self._data_backup else disk_data,
                        "model":self._train_backup.info() if self._train_backup else disk_train},
            "queue": {"pending":len(pending),
                      "oldest_seconds":max([0]+[(time.time_ns()-ts)/1e9 for ts,_ in pending])},
            "running": active_kind == "train",
            "job": active_kind or ("generate" if self._generating else None),
            "input_check": self._inventory_status,
            "busy": self.is_busy(),
            "resuming": False,
            "stage": st.get("stage", "not_started"),
            "training_phase": train_progress.get("phase","starting" if active_kind=="train" else None),
            "step": int(train_progress.get("step") if train_progress.get("total") else stats.get("step",0)),
            "total": int(train_progress.get("total") or stats.get("total") or self.c["train"]["total_steps"]),
            "cycle": int(stats.get("cycle", 0)),
            "dataset_start_step": int(stats.get("dataset_start_step", 0)),
            "open_ended": stats.get("open_ended", self.c["train"].get("cycles") == "max"),
            "active_loss": stats.get("loss_type"),
            "total_cycles": stats.get("total_cycles") if "total_cycles" in stats else (None if self.c["train"].get("cycles") == "max" else self.c["train"].get("cycles")),
            "steps_per_cycle": stats.get("steps_per_cycle"),
            "best_ema": stats.get("best_ema"),
            "lr_scale": stats.get("lr_scale", 1.0),
            "stale_checks": stats.get("stale_checks", 0),
            "results": results_doc or stats.get("results"),
            "checkpoints": {
                "last": bool(ckpt_dir and (ckpt_dir / "last.pt").is_file()),
                "best": bool(ckpt_dir and (ckpt_dir / "best.pt").is_file()),
                "autoguidance": bool(ckpt_dir and (ckpt_dir / "autoguidance.pt").is_file()),
            },
            "image_size": int(self.c["data"]["image_size"]),
            "training_sizes": self._sizes,
            "default_image_size": self._default_size,
            "minimum_source_side": self._min_side,
            "default_cycles": self.c["train"].get("cycles"),
            "default_steps": int(self.c["sample"]["steps"]),
            "default_guidance": float(self.c["sample"]["guidance"]),
            "default_sampler": self.c["sample"].get("sampler", "ab2"),
            "default_rescale_cfg": float(self.c["sample"].get("rescale_cfg", 0.0)),
            "default_preview_decoder": str(self.c["sample"].get("preview_decoder", "sd")),
            "default_autoguidance_weight": float(self.c["sample"].get("autoguidance_weight", 0.0)),
            "default_best_of": int(self.c["sample"].get("best_of", 1)),
            "default_loss_type": str(self.c["train"].get("loss_type", "l3_dual_space")),
            "default_lr_schedule": str(self.c["train"].get("lr_schedule", "wsd")),
            "default_ema_update_every": int(self.c["train"].get("ema_update_every", 1)),
            "checkpoint_minutes": float(self.c["train"].get("checkpoint_minutes", 10)),
            "three_tier_captions": bool(self.c["caption"].get("three_tier", True)),
            "loss": stats.get("loss"),
            "clip": stats.get("clip"),
            "clip_top1_pct": stats.get("clip_top1_pct"),
            "clip_step": stats.get("clip_step"),
            "clip_count": stats.get("clip_count"),
            "clip_error": stats.get("clip_error"),
            "val": stats.get("val"),
            "kid": stats.get("kid"),
            "kid_step": stats.get("kid_step"),
            "kid_backend": stats.get("kid_backend"),
            "kid_count": stats.get("kid_count"),
            "kid_skip": stats.get("kid_skip"),
            "eta": stats.get("eta"),
            "gpu": hw["gpu"],
            "memory": hw["gpu_mem"],
            "throughput": ips_val,
            "free": hw["free_gb"],
            "profile": "tiny" if self.c.get("tiny") else "full",
            "overfit": 0,
            "validation_fraction": float(self.c["data"]["val_fraction"]),
            "limit": 10000,
            "cursor": next_cursor,
            "seen": samples_tag,
            "charts": hist_stamp,
            "history": history_rows,
            "logs": logs_out,
            "checkpoint": latest_ckpt.stem if latest_ckpt else None,
            "samples": new_samples,
            "prompts": samples_doc.get("prompts") if samples_doc else None,
            "prep": prep,
            "perf": {
                "images_per_sec": ips_val,
                "batch_per_gpu": stats.get("batch_per_gpu"),
                "effective_batch": stats.get("effective_batch"),
                "data_wait_pct": data_wait,
                "gpu_mem": hw["gpu_mem"],
                "cpu_pct": hw["cpu_pct"],
                "bottleneck": bn,
                "free_gb": hw["free_gb"],
            },
            "error": st.get("error"),
            "backup": bk_compat,
            "plan": self.plan,
            "presets": self._presets,
            "seed": self.c["data"]["sample_seed"],
            "tiny": bool(self.c.get("tiny")),
            "session": {
                "elapsed_s": hw["session_elapsed_s"],
                "remaining_s": hw["session_remaining_s"],
                "ending": hw["session_ending"],
            },
        }
