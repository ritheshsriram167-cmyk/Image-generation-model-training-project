"""Single controller owning job serialization, isolated worker procs, backup restore, watchdog & generate queue."""
import copy
import gc
import re
import shutil
import tempfile
from filelock import FileLock, Timeout
from src.config import is_kaggle, matches_data_binding, session_budget
from src.data.catalog import inventory_versions
import os
import secrets
import signal
import subprocess
import sys
import threading
import time
from concurrent.futures import ThreadPoolExecutor, wait as futures_wait
from pathlib import Path
from typing import Any

import yaml

from src.config import image_wh, legacy_model, DEFAULT_CONFIG, ROOT, TRAINING_SIZES, core_plan, load_config, read_json, resolve_scratch, run_id, train_run_id, validate_config, with_image_size, worker_cpu_count, worker_env, write_json
from src.control.backup import BackupManager
from src.control.secrets_scanner import scrub_secrets as scrub
from src.control.kaggle_guard import KaggleGuard
from src.control.hf_sync import HfSync, checkpoint_progress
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
from src.train.graphs import generate_training_graphs
from src.tiny import TinyTextEncoder, TinyVAE
from src.train.checkpoint import list_checkpoints, load_checkpoint

ADJUSTABLE_TRAIN_KEYS = (
    "loss_type", "lr_schedule", "ema_update_every", "ema_decay", "dual_ema",
    "lr", "final_lr", "warmup_steps", "weight_decay", "grad_clip",
    "optimizer", "batch_per_gpu", "grad_accum", "cycles", "eval_every_cycles",
    "patience", "time_shift", "min_snr_gamma", "direction_loss_weight",
    "repa_weight", "caption_dropout",
    "checkpoint_minutes", "show_results_after_training", "results_every_cycles",
)
ADJUSTABLE_SAMPLE_KEYS = ("steps", "guidance", "sampler", "rescale_cfg", "preview_decoder", "autoguidance_weight", "best_of")
ADJUSTABLE_SCORE_KEYS = ("val_images", "kid_images", "prompt_accuracy_images")
ALLOWED_GRAPH_FILES = ("loss_and_val.png", "siglip_and_kid.png", "speed_lr_grad.png", "post_test_summary.png")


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


def _read_checkpoint_step(path: Path) -> int:
    if path.is_symlink() or not path.is_file():
        return 0
    try:
        import torch
        meta = torch.load(path, weights_only=True, map_location="cpu", mmap=True)
        step = int(meta.get("step") or 0) if isinstance(meta, dict) else 0
        del meta
        return max(0, step)
    except Exception:
        return 0


class _TransientWorkerExit(RuntimeError):
    """An interrupted worker that can retry after all ranks have exited."""


class Controller:
    """Only one heavy GPU job runs at a time; state.json persists every transition."""

    def __init__(self, c: dict):
        self.c = c
        self._kaggle = is_kaggle()
        if self._kaggle:
            c["storage"].update(backup="none", restore_run_id="")
        self._default_size = c["data"]["image_size"]
        self._default_model = dict(c["model"])
        self._delta_weight = float(c["train"].get("caption_delta_weight", 0))
        self._option_defaults = {key: c["train"].get(key) for key in ADJUSTABLE_TRAIN_KEYS if key in c["train"]}
        self._base_large_defaults = load_config(tiny=False)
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
        self._log_lock = threading.RLock()
        self._cache_lock = threading.Lock()
        self._bootstrap_thread: threading.Thread | None = None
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
        self._cancel_confirm = threading.Event()
        self._active_thread: threading.Thread | None = None
        self._active_proc: subprocess.Popen | None = None
        self._prep_procs: list[subprocess.Popen] = []
        self._active_kind: str | None = None
        self._generating = False
        self._data_backup: BackupManager | None = None
        self._train_backup: BackupManager | None = None
        self.projects = ProjectStore(self.scratch)
        self.hf = HfSync(
            self.scratch,
            use_kaggle_secrets=False,
            keep_versions=int(c["storage"].get("hf_keep_versions", 3)),
        )
        self.kaggle_guard = KaggleGuard(self.scratch, use_kaggle_secrets=False)
        self._hf_pool = ThreadPoolExecutor(1, thread_name_prefix="hf-sync")
        self._hf_sync_lock = threading.Lock()
        self._hf_pending_lock = threading.Lock()
        self._hf_pending_counts: dict[Path, dict[str, int]] = {}
        self._hf_futures: list[Any] = []
        self._hf_queued = 0
        self._aux_threads: list[threading.Thread] = []
        self._startup_restore_lock = threading.Lock()
        self._handoff_done = False
        self._last_beacon_at = 0.0
        self._presets: list[str] = list(c["data"].get("sources", []))
        self._added_file = self.scratch / "added.json"
        self._added: list[str] = read_json(self._added_file, [])
        self._log_sessions: dict[str, tuple[int,int]] = {}
        self._sample_sessions: dict[str, str] = {}
        self._watchdog_stop = threading.Event()
        self._secret_thread = None
        self._secret_wake = threading.Event()
        self._secret_jobs = {}
        self._watchdog_thread: threading.Thread | None = None
        self._last_stall_hb: float | None = None
        self._watchdog_restart_train = False
        self.resumed_on_startup = False
        self._prep_started_at: float | None = None
        self._prep_rate_hist: dict[str, tuple[float, int]] = {}
        self._diag_dir = self.scratch / "diagnostics"
        self._diag_history_cache = {}
        self._best_step_cache: dict[str, tuple[tuple[int, int, int], int]] = {}
        self._startup_retention_scan_done = False
        self._hf_scan_repo = None
        self._hf_project_scan = {"state": "waiting", "count": 0}
        self._last_local_retention_scan: dict[str, Any] | None = None
        self._diag_stop = threading.Event()
        self._diag_waiting = False
        self._diag_runner_ref: list[Any] = []
        self._diag_thread: threading.Thread | None = None
        self._diag_state: dict[str, Any] = self._load_latest_diag_state()

    def _size_config(self, size):
        if size is None:
            size = self.c["data"]["image_size"]
        return with_image_size(self.c, size, default_size=self._default_size, min_side=self._min_side)

    def _project_config(self, rec):
        # Never inherit another project's architecture when switching, restoring or importing.
        m = rec.get("model_config")
        if not m:
            m = self._default_model
            if rec.get("arch_preset") != "nn4_umem":
                m = legacy_model(m)
        cfg = with_image_size(dict(self.c, model=dict(m)), int(rec["image_size"]),
                              default_size=self._default_size, min_side=self._min_side)
        return cfg

    def _training_options(self, source):
        # Historical project/version records retain their original training metadata.
        return {key: ("sc_hfr_latent" if key == "loss_type" else source[key]) for key in ADJUSTABLE_TRAIN_KEYS
                if key in source and (source[key] is not None or key in ("cycles", "grad_clip"))}

    def get_settings(self) -> dict:
        d_cfg = self._base_large_defaults
        return {
            "train": {k: self.c["train"].get(k) for k in ADJUSTABLE_TRAIN_KEYS if k in self.c["train"]},
            "sample": {k: self.c["sample"].get(k) for k in ADJUSTABLE_SAMPLE_KEYS if k in self.c["sample"]},
            "score": {k: self.c["score"].get(k) for k in ADJUSTABLE_SCORE_KEYS if k in self.c["score"]},
            "storage": {
                "hf_keep_versions": int(self.c["storage"].get("hf_keep_versions", 3)),
                "hf_archive_logs": bool(self.c["storage"].get("hf_archive_logs", True)),
                "hf_archive_graphs": bool(self.c["storage"].get("hf_archive_graphs", True)),
            },
            "large_dataset_defaults": {
                "train": {k: d_cfg["train"].get(k) for k in ADJUSTABLE_TRAIN_KEYS if k in d_cfg["train"]},
                "sample": {k: d_cfg["sample"].get(k) for k in ADJUSTABLE_SAMPLE_KEYS if k in d_cfg["sample"]},
                "score": {k: d_cfg["score"].get(k) for k in ADJUSTABLE_SCORE_KEYS if k in d_cfg["score"]},
                "storage": {
                    "hf_keep_versions": int(d_cfg["storage"].get("hf_keep_versions", 3)),
                    "hf_archive_logs": bool(d_cfg["storage"].get("hf_archive_logs", True)),
                    "hf_archive_graphs": bool(d_cfg["storage"].get("hf_archive_graphs", True)),
                },
            },
        }

    def update_settings(
        self,
        *,
        train: dict | None = None,
        sample: dict | None = None,
        score: dict | None = None,
        storage: dict | None = None,
        reset_defaults: bool = False,
    ) -> dict:
        with self._lock:
            self._claim()
            if self.is_busy():
                raise RuntimeError("Stop the active job before changing training hyperparameters.")
            cand = copy.deepcopy(self.c)
            if reset_defaults:
                d_cfg = self._base_large_defaults
                for k in ADJUSTABLE_TRAIN_KEYS:
                    if k in d_cfg["train"]:
                        cand["train"][k] = copy.deepcopy(d_cfg["train"][k])
                for k in ADJUSTABLE_SAMPLE_KEYS:
                    if k in d_cfg["sample"]:
                        cand["sample"][k] = copy.deepcopy(d_cfg["sample"][k])
                for k in ADJUSTABLE_SCORE_KEYS:
                    if k in d_cfg["score"]:
                        cand["score"][k] = copy.deepcopy(d_cfg["score"][k])
                cand["storage"]["hf_keep_versions"] = int(d_cfg["storage"].get("hf_keep_versions", 3))
                cand["storage"]["hf_archive_logs"] = bool(d_cfg["storage"].get("hf_archive_logs", True))
                cand["storage"]["hf_archive_graphs"] = bool(d_cfg["storage"].get("hf_archive_graphs", True))
            if train:
                for k, v in train.items():
                    if k in ADJUSTABLE_TRAIN_KEYS and (v is not None or k in ("cycles", "grad_clip")):
                        cand["train"][k] = v
            if sample:
                for k, v in sample.items():
                    if k in ADJUSTABLE_SAMPLE_KEYS and v is not None:
                        cand["sample"][k] = v
            if score:
                for k, v in score.items():
                    if k in ADJUSTABLE_SCORE_KEYS and v is not None:
                        cand["score"][k] = v
            if storage:
                if storage.get("hf_keep_versions") is not None:
                    cand["storage"]["hf_keep_versions"] = int(storage["hf_keep_versions"])
                for bk in ("hf_archive_logs", "hf_archive_graphs"):
                    if storage.get(bk) is not None:
                        cand["storage"][bk] = bool(storage[bk])
            validate_config(cand)
            self.c["train"] = cand["train"]
            self.c["sample"] = cand["sample"]
            self.c["score"] = cand["score"]
            self.c["storage"] = cand["storage"]
            new_keep = int(cand["storage"].get("hf_keep_versions", 3))
            old_keep = self.hf.get_keep_versions()
            self.hf.set_keep_versions(new_keep)
            opts = self._training_options(self.c["train"])
            keep_explicit = bool(
                (storage and storage.get("hf_keep_versions") is not None)
                or (not reset_defaults and (self.state.get().get("storage_options") or {}).get("hf_keep_explicit"))
            )
            self.state.update(
                training_options=opts,
                sample_options={k: self.c["sample"].get(k) for k in ADJUSTABLE_SAMPLE_KEYS if k in self.c["sample"]},
                score_options={k: self.c["score"].get(k) for k in ADJUSTABLE_SCORE_KEYS if k in self.c["score"]},
                storage_options={
                    "hf_keep_versions": new_keep,
                    "hf_keep_explicit": keep_explicit,
                    "hf_archive_logs": bool(self.c["storage"].get("hf_archive_logs", True)),
                    "hf_archive_graphs": bool(self.c["storage"].get("hf_archive_graphs", True)),
                },
            )
            active = self.projects.get_active()
            if active:
                self.projects.update_project(active["id"], **opts)
                if new_keep < old_keep and self.hf.is_connected():
                    try:
                        self.hf.scan_and_enforce_retention(keep_versions=new_keep)
                    except Exception as exc:
                        self.log(f"HF Hub retention prune note: {scrub(str(exc))}")
            if new_keep < old_keep:
                self.projects.enforce_all_projects_retention(
                    keep_versions=new_keep,
                    protected_fn=self._protected_ckpt_paths,
                )
            self.log(
                f"Settings updated (lr={self.c['train']['lr']}, schedule={self.c['train']['lr_schedule']}, "
                f"loss={self.c['train']['loss_type']}, hf_keep={self.c['storage']['hf_keep_versions']})."
            )
            return self.get_settings()

    def _restore_size(self, saved):
        rec = self.projects.get_project(saved["project_id"]) if saved.get("project_id") else None
        if rec:
            self.c["project_id"] = rec["id"]
            self.c["train"].update(self._training_options(rec))
        interrupted = saved.get("train_run_id") and saved.get("stage") in ("stopped", "failed")
        if (rec or interrupted or saved.get("train_when_ready") or
                saved.get("stage") in ("listing", "processing", "verifying", "training")):
            self.c["train"].update(self._training_options(saved.get("training_options") or {}))
        if isinstance(saved.get("sample_options"), dict):
            self.c["sample"].update({k: v for k, v in saved["sample_options"].items() if k in ADJUSTABLE_SAMPLE_KEYS and v is not None})
        if isinstance(saved.get("score_options"), dict):
            self.c["score"].update({k: v for k, v in saved["score_options"].items() if k in ADJUSTABLE_SCORE_KEYS and v is not None})
        if isinstance(saved.get("storage_options"), dict):
            so = saved["storage_options"]
            if so.get("hf_keep_versions") is not None:
                kv = int(so["hf_keep_versions"])
                # Migrate legacy default (10) from older state.json cleanly to the new rolling-3 default.
                if kv == 10 and not so.get("hf_keep_explicit"):
                    kv = 3
                self.c["storage"]["hf_keep_versions"] = kv
                self.hf.set_keep_versions(kv)
            for bk in ("hf_archive_logs", "hf_archive_graphs"):
                if so.get(bk) is not None:
                    self.c["storage"][bk] = bool(so[bk])
        if self.c.get("requested_cycles") is not None:
            self.c["train"]["cycles"] = self.c["requested_cycles"]
        if rec or saved.get("image_size") is not None:
            cfg = self._project_config(rec) if rec else self._size_config(saved["image_size"])
            self.c.update(data=cfg["data"], model=cfg["model"])
            self.c["train"]["caption_delta_weight"] = self._delta_weight if cfg["model"].get("architecture") == "nn4_umem" else 0.0
            if cfg["model"].get("architecture") == "nn4_umem" and float(self.c["train"].get("repa_weight") or 0.0) > 0.0:
                self.c["train"]["repa_weight"] = 0.0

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

    def start_network_bootstrap(self) -> None:
        """Non-blocking background connect for Hugging Face Hub, remote project scan, Kaggle API verify & auto-recovery."""
        with self._lock:
            self._claim()
            if self._watchdog_thread is None:
                self._watchdog_thread = threading.Thread(target=self._watchdog, daemon=True)
                self._watchdog_thread.start()
            if self._bootstrap_thread is not None and self._bootstrap_thread.is_alive():
                return
            self._bootstrap_thread = threading.Thread(target=self._network_bootstrap_worker, daemon=True, name="net-bootstrap")
            self._bootstrap_thread.start()

    def request_secret_refresh(self) -> None:
        """Coalesce manual refreshes with the notebook's background scanner."""
        from src.control.secrets_scanner import secret_diagnostics
        cooldown = secret_diagnostics()["retry_in"]
        if cooldown:
            raise RuntimeError(f"Kaggle rate limit. Retrying automatically in {cooldown} seconds.")
        if self._closing or not self._secret_thread or not self._secret_thread.is_alive():
            raise RuntimeError("Secret scanner is still starting. Please retry in a moment.")
        self._secret_wake.set()

    def _refresh_account(self, provider):
        # Network authentication and project discovery never hold up the scanner.
        if self._closing:
            return
        try:
            if provider == "hf":
                result = self.hf.auto_connect(from_env=True)
                if result.get("connected"):
                    self.log("Hugging Face Hub connected.")
                    if not self._closing and not self.is_busy():
                        self.scan_and_import_hf_projects()
                else:
                    step = result.get("failed_step")
                    detail = scrub(str(result.get("error") or "Check HF Hub status in Projects."))
                    prefix = f"Hugging Face Hub disconnected (step={step}): " if step else "Hugging Face Hub disconnected: "
                    self.log(prefix + detail)
            else:
                result = self.kaggle_guard.scan_and_verify_api(from_env=True)
                self.log("Kaggle API verified." if result.get("api_verified")
                         else "Kaggle API verification pending. Check the session panel.")
        except (Exception, SystemExit):
            self.log("Account refresh could not finish. Check the connection status in Projects.")

    def _watch_secrets(self) -> None:
        from src.control.secrets_scanner import refresh_live_secrets
        # Strict one-time rule: HF_TOKEN / HF_REPO_ID are scanned AT MOST ONCE on startup.
        # This thread stays asleep unless the user explicitly wakes it via manual refresh/action.
        while not self._watchdog_stop.is_set():
            woke = self._secret_wake.wait(None)
            self._secret_wake.clear()
            if not woke or self._closing:
                return
            try:
                changed = refresh_live_secrets(full=False, force=True, stop=self._watchdog_stop, include_hf=False)
                if self._closing:
                    return
                if changed.intersection({"KAGGLE_USERNAME", "KAGGLE_KEY", "KAGGLE_API_TOKEN"}):
                    with self._lock:
                        job = self._secret_jobs.get("api")
                        if not (job and job.is_alive()) and not self._closing:
                            job = threading.Thread(target=self._refresh_account, args=("api",), name="api-auth", daemon=True)
                            self._secret_jobs["api"] = job
                            job.start()
            except Exception:
                self.log("Secret refresh interrupted.")

    def _network_bootstrap_worker(self) -> None:
        if self._closing or self.c.get("offline_benchmark"):
            return
        from src.control.secrets_scanner import STARTUP_ONLY, refresh_live_secrets
        if self._kaggle and not STARTUP_ONLY:
            try:
                refresh_live_secrets(full=True, force=True, stop=self._watchdog_stop, include_hf=True)
            except Exception:
                self.log("One-time startup secret scan interrupted; automatic scanning is disabled.")
            with self._lock:
                if self._closing:
                    return
                if self._secret_thread is None:
                    self._secret_thread = threading.Thread(target=self._watch_secrets, daemon=True, name="secret-refresh")
                    self._secret_thread.start()
        try:
            hf_st = self.hf.auto_connect()
            if hf_st.get("connected"):
                st_info = hf_st.get("storage") or {}
                self.log(
                    f"Hugging Face Hub connected ({hf_st.get('repo_id') or 'private repo'}) · "
                    f"Repository usage {st_info.get('used_label', '–')}."
                )
                try:
                    found = self.scan_and_import_hf_projects()
                    if found:
                        self.log(f"HF Hub scanned {len(found)} saved project(s) from {hf_st.get('repo_id')}.")
                except Exception as exc:
                    self.log(f"HF Hub project scan skipped: {scrub(str(exc))}")
            elif hf_st.get("error"):
                step = hf_st.get("failed_step")
                prefix = f"HF Hub one-time connect skipped (step={step}): " if step else "HF Hub one-time connect skipped: "
                self.log(prefix + scrub(str(hf_st["error"])))
        except Exception as exc:
            self.log(f"HF Hub auto-connect skipped: {scrub(str(exc))}")
        if self._closing:
            return
        try:
            kg_st = self.kaggle_guard.scan_and_verify_api()
            if kg_st.get("api_verified"):
                self.log(f"Kaggle API verified for user '{kg_st.get('username') or 'authenticated'}'.")
        except Exception as exc:
            self.log(f"Kaggle secret check skipped: {scrub(str(exc))}")
        if self._closing:
            return
        active_proj = self.projects.get_active()
        if active_proj and not self.expired() and not self.is_busy() and self.hf.is_connected():
            proj_ckpts = self.projects.model_dir(active_proj["id"]) / "checkpoints"
            local_ckpts = list_checkpoints(self.projects.model_dir(active_proj["id"]))
            local_step = 0
            if local_ckpts:
                try:
                    local_step = int(local_ckpts[0].stem.split("-", 1)[1])
                except (ValueError, IndexError):
                    local_step = 0
            last_pt = proj_ckpts / "last.pt"
            if last_pt.is_file() and local_step <= 0:
                local_step = _read_checkpoint_step(last_pt)
            has_local = bool(local_ckpts or last_pt.is_file())
            should_restore = not has_local
            if has_local:
                try:
                    rem_vers = self.hf.list_versions(active_proj["id"])
                    if rem_vers and int(rem_vers[0]["step"]) > local_step:
                        should_restore = True
                        self.log(
                            f"Newer HF Hub checkpoint found for '{active_proj['name']}' "
                            f"(remote step {rem_vers[0]['step']:,} > local step {local_step:,})."
                        )
                except Exception:
                    pass
            if should_restore and not self._closing and not self.is_busy():
                try:
                    restored = self.restore_project_hf(active_proj["id"])
                    if restored:
                        self.log(
                            f"Auto-recovered project '{active_proj['name']}' from HF Hub "
                            f"{restored.get('name')} (step {restored.get('step')}, "
                            f"calibration={'yes' if restored.get('calibration_restored') else 'no'})."
                        )
                except Exception as exc:
                    self.log(f"HF Hub auto-recovery skipped: {scrub(str(exc))}")
        if not self._closing and (self._kaggle or self.hf.is_connected()):
            try:
                self._emit_kaggle_beacon("startup", notify_remote=False)
            except Exception:
                pass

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
        # One-time startup Kaggle secret scan, connect HF Hub, verify Kaggle API, discover remote projects & resume latest model.
        self._network_bootstrap_worker()
        for field,kind in (("data_run_id","data"),("train_run_id","model")):
            key = self.state.get().get(field)
            if not self._kaggle and key and any((self.scratch/".backup_spool"/key).glob("job-*.json")):
                self._ensure_backup(key,kind=kind)
        with self._lock:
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
        elif st.get("datasets") and (st.get("stage") == "training" or
                                     (st.get("stage") == "stopped" and st.get("resume_pending"))):
            self.log("Checking saved training state for automatic recovery…")
            try:
                self.start_train(st["datasets"], force=force and not st.get("resume_pending"),
                                 _recover=True, selection=st.get("subset_id"))
                self.resumed_on_startup = True
            except Exception as exc:
                self.state.update(stage="stopped", error=str(exc))
                self.log(f"Auto-resume paused: {exc}")
                if "requested_sources" in self.c:
                    raise

    def _try_startup_restore(self) -> None:
        """Restore persisted data/checkpoints from remote backup when local scratch lacks them."""
        with self._startup_restore_lock:
            self._try_startup_restore_locked()

    def _try_startup_restore_locked(self) -> None:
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
            self.c["inventory"] = inventory_versions(self.c, self._presets)
            cand_dr = run_id(self.c, self._presets)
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

    def _track_aux_thread(self, th: threading.Thread) -> threading.Thread:
        with self._lock:
            self._aux_threads = [t for t in self._aux_threads if t.is_alive()]
            self._aux_threads.append(th)
        th.start()
        return th

    def _wait_hf_pool(self, timeout: float = 120.0) -> None:
        deadline = time.monotonic() + max(0.1, float(timeout))
        while True:
            with self._lock:
                futs = [f for f in self._hf_futures if not f.done()]
                self._hf_futures = futs
            if not futs:
                return
            rem = deadline - time.monotonic()
            if rem <= 0:
                return
            futures_wait(futs, timeout=rem)

    def shutdown(self) -> None:
        self.catalog.close()
        with self._lock:
            self._closing = True
            self._watchdog_stop.set()
            self._secret_wake.set()
            self._cancel_confirm.set()
            self._diag_stop.set()
            for r in list(self._diag_runner_ref):
                procs_to_kill = list(getattr(r, "active_procs", None) or [])
                single_p = getattr(r, "active_proc", None)
                if single_p is not None and single_p not in procs_to_kill:
                    procs_to_kill.append(single_p)
                for proc in procs_to_kill:
                    try:
                        _terminate_proc(proc, grace_s=2)
                    except Exception:
                        pass
            if self._active_kind:
                self.stop(reason="shutdown")
            th = self._active_thread
            diag_th = self._diag_thread
        grace = self.c["server"].get("shutdown_grace",90)
        if self.budget["end"] is not None:
            grace = min(grace,max(0.,self.budget["end"]-time.monotonic()))
        if th:
            th.join(timeout=grace)
            if th.is_alive():
                with self._lock:
                    procs = (self._active_proc, self._stage_proc, *list(self._prep_procs))
                for proc in procs:
                    _terminate_proc(proc, grace_s=3)
                th.join(timeout=10)
                if th.is_alive():
                    raise RuntimeError("Shutdown incomplete. Worker still owns the run.")
        if diag_th and diag_th is not th and diag_th.is_alive():
            diag_th.join(timeout=30)
            if diag_th.is_alive():
                raise RuntimeError("Shutdown incomplete. Diagnostics still owns the scratch directory.")
        with self._lock:
            still_busy = (
                self._active_kind or self._generating or self._confirming
                or (self._coord_thread is not None and self._coord_thread.is_alive())
                or any(p is not None and p.poll() is None for p in
                       (self._active_proc, self._stage_proc, *list(self._prep_procs)))
            )
        if still_busy:
            raise RuntimeError("Shutdown incomplete. The active operation still owns the scratch directory.")
        if self._watchdog_thread:
            self._watchdog_thread.join(timeout=5)
        if self._secret_thread:
            self._secret_thread.join(timeout=2)
        with self._lock:
            secret_jobs = list(self._secret_jobs.values())
            aux_threads = list(self._aux_threads)
        for job in secret_jobs:
            job.join(timeout=2)
        if self._bootstrap_thread and self._bootstrap_thread.is_alive():
            self._bootstrap_thread.join(timeout=10)
        for bk in self._backup_managers.values():
            bk.close(wait=True)
            if bk._future is not None and not bk._future.done():
                raise RuntimeError("Backup worker is still active. Retaining controller lease.")
        self._wait_hf_pool(timeout=min(120.0, max(5.0, float(grace))))
        with self._lock:
            hf_still_pending = any(not f.done() for f in self._hf_futures)
        if hf_still_pending:
            self.log("HF Hub upload still pending at shutdown timeout; releasing pool without blocking.")
            try:
                self._hf_pool.shutdown(wait=False, cancel_futures=True)
            except TypeError:
                self._hf_pool.shutdown(wait=False)
        else:
            try:
                self._hf_pool.shutdown(wait=True, cancel_futures=False)
            except TypeError:
                self._hf_pool.shutdown(wait=True)
        handoff_on_sigint = os.getenv("LAB_HANDOFF_ON_SIGINT", "0").strip().lower() in ("1", "true", "yes")
        if self._kaggle and not self._handoff_done and not self.c.get("offline_benchmark") and (self.expired() or handoff_on_sigint):
            try:
                self._perform_session_handoff(reason="configured lab timer reached" if self.expired() else "controller shutdown")
            except Exception:
                pass
        for aux_t in aux_threads:
            if aux_t.is_alive() and aux_t is not threading.current_thread():
                aux_t.join(timeout=10)
        # Preserve .private/hf_credentials.json across graceful shutdowns, SIGINT/SIGTERM, and auto-update restarts.
        self.hf.clear_manual_credentials(delete_vault=False)
        from src.control.secrets_scanner import clear_manual_secrets
        clear_manual_secrets()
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
            if self.expired():
                self.stop(reason="lab_timer")
                if not self._handoff_done and not self.c.get("offline_benchmark"):
                    t = threading.Thread(
                        target=self._perform_session_handoff,
                        kwargs={"reason": "configured lab timer reached", "wait_for_job": True},
                        name="session-handoff",
                        daemon=True,
                    )
                    self._track_aux_thread(t)
                continue
            if kind in (None, "export", "eval", "diagnostics"):
                self._last_stall_hb = None
                continue
            st = self.state.get()
            if not self.c.get("offline_benchmark") and time.monotonic() - self._last_beacon_at >= 600.0:
                self._last_beacon_at = time.monotonic()
                def _bg_beacon():
                    try:
                        # Portable HF Hub mode: zero continuous background pings/commits to Hugging Face.
                        if self._kaggle:
                            self._emit_kaggle_beacon("heartbeat", notify_remote=False, upload_hf=False)
                    except Exception:
                        pass
                t = threading.Thread(target=_bg_beacon, name="watchdog-beacon", daemon=True)
                self._track_aux_thread(t)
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
                        hb_stage = str(rec.get("stage") or rec.get("phase") or "")
                        if hb_stage in ("initializing", "checking_data", "batch_probe", "restoring", "helpers") or hb_stage.startswith("loading_") or hb_stage.startswith("Checking shards"):
                            stamp += self.c["server"].get("startup_timeout", 900) - timeout_s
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
            exhausted = restarts > max_restarts
            with self._lock:
                if self._attempt != st.get("attempt") or self._active_kind != kind or self._stop_event.is_set():
                    continue
                self.state.update(restarts=restarts)
                if exhausted:
                    self.state.update(stage="failed", error="Worker retry budget exhausted")
                    self._stop_event.set()
                if kind == "train":
                    self._watchdog_restart_train = not exhausted
                    if active_dir:
                        (active_dir/"cancel").touch()
                elif active_dir:
                    (active_dir/"worker_abort").touch()
            if ((kind == "train" and proc is not None) or (kind == "prepare" and preps)) and not self._watchdog_stop.wait(15):
                if self._attempt == st.get("attempt") and (exhausted or not self._stop_event.is_set()):
                    if kind == "train" and proc is not None and self._active_proc is proc:
                        _terminate_proc(proc, grace_s=5)
                    elif kind == "prepare" and preps:
                        for p in preps:
                            if p is not None and p.poll() is None:
                                try:
                                    _terminate_proc(p, grace_s=5)
                                except Exception:
                                    pass
            # The stage supervisor enforces its own independent progress deadline.

    def log(self, msg: str) -> None:
        line = f"{time.strftime('%H:%M:%S')}  {msg}\n"
        with self._log_lock:
            self.log_file.parent.mkdir(parents=True, exist_ok=True)
            with self.log_file.open("a", encoding="utf8") as f:
                f.write(line)
        print(line, end="", flush=True)

    def read_logs(self, session_id: str) -> list[str]:
        if not self.log_file.is_file():
            return []
        evicted_key = None
        with self._log_lock, self.log_file.open("rb") as fh:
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
                evicted_key = next(iter(self._log_sessions))
                self._log_sessions.pop(evicted_key)
        if evicted_key is not None:
            with self._lock:
                self._sample_sessions.pop(evicted_key, None)
        return lines

    def dataset_names(self, *, discover_fn=None) -> list[str]:
        explicit = list(dict.fromkeys(
            x for x in (*self._presets, *self._added, *self.state.get().get("datasets", [])) if x
        ))
        found = list(explicit)
        if discover_fn is not None:
            explicit_abs = [Path(x).resolve() for x in explicit if Path(x).is_absolute()]
            for item in discover_fn():
                if not item or item in found:
                    continue
                if Path(item).is_absolute():
                    cand = Path(item).resolve()
                    # Never auto-scan a parent mount when a child dataset subfolder is already configured.
                    if any(ep != cand and ep.is_relative_to(cand) for ep in explicit_abs):
                        continue
                found.append(item)
        return list(dict.fromkeys(x for x in found if x))

    def add_dataset(self, name: str) -> dict:
        cleaned = name.strip()
        if len(cleaned) >= 2 and cleaned[0] == cleaned[-1] and cleaned[0] in ("'", '"'):
            cleaned = cleaned[1:-1].strip()
        if cleaned and not Path(cleaned).anchor:
            cleaned = cleaned.rstrip("/")
        path = validate_source(cleaned, allowed_roots(self.c))
        if path is not None:
            cleaned = str(path)
        if cleaned not in self._added:
            self._added.append(cleaned)
            write_json(self._added_file, sorted(set(self._added)))
        return self.catalog.schedule([cleaned])[0]

    def _inspect_inputs(self, ids, plan, phase):
        expected = plan["total"] if plan else 0
        started = time.monotonic()
        def report(name, count):
            if self._closing or self.expired() or (self._active_kind and self._stop_event.is_set()) or (self._confirming and self._cancel_confirm.is_set()):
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

    def confirm_selection(self, dataset_ids: list[str], mode: str, value: int, versions: dict[str, str], *, random_seed: bool | None = None) -> dict:
        with self._lock:
            self._claim()
            if self.is_busy() or self._confirming:
                raise RuntimeError("A job or confirmation is active.")
            self._cancel_confirm.clear()
            self._confirming = True
        try:
            ids = sorted(set(dataset_ids))
            rows = self.catalog.selected(ids)
            if versions != {r["id"]:r["version"] for r in rows}:
                raise RuntimeError("Scan changed. Confirm again.")
            use_random = bool(self.c["data"].get("random_each_time", True) if random_seed is None else random_seed)
            plan_cfg = self.c
            if use_random and mode != "all":
                plan_cfg = {**self.c, "data": {**self.c["data"], "sample_seed": secrets.randbelow(2**31 - 1) + 1}}
            plan = make_plan(plan_cfg, rows, mode, value)
            self._inspect_inputs(ids, plan, "Confirming selection")
            with self._lock:
                if self._closing or self._active_kind or self.catalog.selected(ids) != rows:
                    raise RuntimeError("Selection changed during confirmation")
                if not use_random and self.plan and self.plan["id"] == plan["id"]:
                    return self.plan
                write_json(self.confirmation_file,plan)
                self.plan = plan
                self.state.invalidate_selection(ids,plan["id"])
        finally:
            with self._lock:
                self._confirming = False
        sp = plan.get("spread") or {}
        spread_txt = f" [random spread {sp.get('min_index', 0):,}..{sp.get('max_index', 0):,}, seed={plan['seed']}]" if sp.get("random") else ""
        self.log(f"Confirmed selection: {plan['count']:,} of {plan['total']:,} images ({plan['mode']}={plan['value']}){spread_txt}")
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
        old_shape = image_wh(self.c)
        self.c.update(data=cfg["data"], model=cfg["model"], project_id=rec["id"])
        self.c["train"]["caption_delta_weight"] = self._delta_weight if cfg["model"].get("architecture") == "nn4_umem" else 0.0
        self.c["train"].update(self._option_defaults)
        self.c["train"].update(self._training_options(rec))
        if cfg["model"].get("architecture") == "nn4_umem" and float(self.c["train"].get("repa_weight") or 0.0) > 0.0:
            self.c["train"]["repa_weight"] = 0.0
            self.log("NN4 U-MemDiT does not support a REPA projection head; reset repa_weight to 0.0.")
        if st.get("project_id") == rec["id"]:
            return
        reusable = (old_shape == image_wh(cfg) and st.get("image_size") == size and st.get("data_run_id")
                    and st.get("prep", {}).get("stage") == "ready")
        if not reusable:
            self.plan = None
            self.confirmation_file.unlink(missing_ok=True)
        changes = {} if reusable else dict(data_run_id=None, datasets=[], subset_id=None,
            prep=dict(stage="not_started", datasets=[], total=0, counts={}, reasons={}, error=None))
        self.state.update(project_id=rec["id"], image_size=size, train_run_id=f"project-{rec['id']}",
                          stage="ready" if reusable else "not_started", training_options=self._training_options(self.c["train"]),
                          final_model_id=None, completed_step=None, export_error=None, error=None,
                          train_when_ready=False, force=False, stop_requested=False, stop_reason=None, resume_pending=False, restarts=0, **changes)

    def create_project(self, name: str, *, image_size: int = 360, arch_preset: str = "nn4_umem", loss_type: str = "sc_hfr_latent") -> dict:
        with self._lock:
            self._claim()
            if self.is_busy():
                raise RuntimeError("Stop the active job before creating a new project.")
            size = int(image_size)
            if not self.c.get("tiny") and size not in ALLOWED_IMAGE_SIZES:
                raise ValueError(f"Choose a fixed image size from {ALLOWED_IMAGE_SIZES}.")
            if self.c.get("tiny"):
                size = int(self.c["data"]["image_size"])
            if arch_preset not in ("t4_dit_v2", "nn4_umem"):
                raise ValueError("Unsupported project architecture")
            cfg = self._project_config({"image_size": size, "arch_preset": arch_preset})
            arch_preset = cfg["model"].get("architecture", "t4_dit_v2")
            if loss_type != "sc_hfr_latent":
                raise ValueError("Only Fixed SC-HFR is supported for training.")
            rec = self.projects.create_project(
                name,
                image_size=size,
                arch_preset=arch_preset,
                loss_type=loss_type,
                model_config=dict(cfg["model"]),
                set_active=True,
            )
            self._activate_project(rec, cfg)
            self.log(f"Created project '{rec['name']}' (fixed size {image_wh(cfg)[0]}x{size}, persistent single model).")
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
            cfg = self._project_config(rec)
            rec = self.projects.select_project(project_id)
            self._activate_project(rec, cfg)
            self.log(f"Switched to project '{rec['name']}' (fixed size {image_wh(cfg)[0]}x{size}).")
            return rec

    def _build_model_specs(self, project: dict | None, train_dir: Path, step: int, stats: dict | None = None) -> dict:
        stats = stats or read_json(train_dir / "stats.json", {}) or {}
        res = read_json(train_dir / "eval" / "results.json", {}) or {}
        plan = self.plan or {}
        specs = {
            "model_name": (project or {}).get("name") or train_dir.name,
            "project_id": (project or {}).get("id") or "",
            "image_size": int(stats.get("image_size") or (project or {}).get("image_size") or self.c["data"]["image_size"]),
            "arch_preset": (project or {}).get("arch_preset") or self.c["model"].get("architecture", "t4_dit_v2"),
            "image_width": image_wh(self.c)[0],
            "caption_delta_weight": self.c["train"].get("caption_delta_weight", 0),
            "loss_type": stats.get("loss_type") or (project or {}).get("loss_type") or self.c["train"].get("loss_type"),
            "lr_schedule": stats.get("lr_schedule") or self.c["train"].get("lr_schedule"),
            "optimizer": stats.get("optimizer") or self.c["train"].get("optimizer"),
            "lr": stats.get("lr", self.c["train"].get("lr")),
            "weight_decay": stats.get("weight_decay", self.c["train"].get("weight_decay")),
            "time_shift": stats.get("time_shift", self.c["train"].get("time_shift")),
            "min_snr_gamma": stats.get("min_snr_gamma", self.c["train"].get("min_snr_gamma")),
            "grad_norm": stats.get("grad_norm"),
            "images_per_sec": stats.get("images_per_sec"),
            "data_wait_pct": stats.get("data_wait_pct"),
            "step": int(step),
            "cycle": int(stats.get("cycle", 0)),
            "effective_batch": stats.get("effective_batch"),
            "loss": stats.get("loss"),
            "val": stats.get("val"),
            "clip": stats.get("clip"),
            "clip_top1_pct": stats.get("clip_top1_pct"),
            "kid": stats.get("kid"),
            "cqi": res.get("cqi"),
            "l_cqi": res.get("l_cqi"),
            "prompt_top1_pct": res.get("prompt_top1_pct"),
            "prompt_top5_pct": res.get("prompt_top5_pct"),
            "real_top1_pct": res.get("real_top1_pct"),
            "real_top5_pct": res.get("real_top5_pct"),
            "sharpness_pct": res.get("sharpness_pct"),
            "hf_keep_versions": int(self.c["storage"].get("hf_keep_versions", 3)),
            "subset_id": plan.get("id"),
            "subset_seed": plan.get("seed"),
            "subset_count": plan.get("count"),
            "subset_total": plan.get("total"),
            "saved_at": time.time(),
        }
        return {k: v for k, v in specs.items() if v is not None}

    def _read_calibration_doc(self, train_dir: Path) -> dict | None:
        doc = read_json(train_dir / "calibration_state.json", None)
        return doc if isinstance(doc, dict) else None

    def _build_progress_state(self, proj: dict | None, train_dir: Path, step: int, stats: dict) -> dict:
        st = self.state.get()
        res = read_json(train_dir / "eval" / "results.json", {}) or {}
        return {
            "step": int(step),
            "total_steps": int(stats.get("total") or self.c["train"].get("total_steps") or 0),
            "cycle": int(stats.get("cycle", 0)),
            "total_cycles": stats.get("total_cycles"),
            "steps_per_cycle": stats.get("steps_per_cycle"),
            "dataset_start_step": int(stats.get("dataset_start_step", 0)),
            "data_pos": stats.get("data_pos"),
            "trained_images": stats.get("trained_images"),
            "manifest_hash": stats.get("manifest_hash"),
            "stage": st.get("stage"),
            "stop_reason": st.get("stop_reason"),
            "loss": stats.get("loss"),
            "val": stats.get("val"),
            "kid": stats.get("kid"),
            "cqi": res.get("cqi"),
            "l_cqi": res.get("l_cqi"),
            "lr": stats.get("lr"),
            "lr_scale": stats.get("lr_scale"),
            "stale_checks": stats.get("stale_checks"),
            "best_score": stats.get("best_score"),
            "best_ema": stats.get("best_ema"),
            "image_size": (proj or {}).get("image_size", self.c["data"]["image_size"]),
        }

    def _protected_ckpt_paths(self, project_id: str) -> set[str]:
        with self.hf._lock:
            return set(self.hf._pending_paths)

    def _log_retention_diff(self, mode: str, remote_res: dict | None, local_res: dict | None) -> None:
        if isinstance(remote_res, dict):
            keep = int(remote_res.get("keep_versions") or 3)
            st_lbl = "VERIFIED CLEAN" if remote_res.get("verified_clean") else "CLEANUP INCOMPLETE"
            self.log(
                f"HF retention scan ({mode}) [{st_lbl}] keep={keep} scanned={remote_res.get('projects_scanned', 0)} "
                f"deleted={remote_res.get('total_pruned', 0)} still_present={remote_res.get('total_still_present', 0)}."
            )
            for pid, info in (remote_res.get("per_project") or {}).items():
                d_req = info.get("expected_delete") or []
                d_ok = info.get("deleted_ok") or []
                left = info.get("still_present") or []
                after = info.get("actual_after") or []
                if d_req or left or mode == "manual":
                    self.log(
                        f"  HF {pid}: before={info.get('before', 0)} to_delete={d_req or 'none'} "
                        f"deleted={d_ok or 'none'} still_on_hf={left or 'none'} after={after or 'none'}"
                    )
                for err in info.get("prune_errors") or []:
                    self.log(f"  HF CANNOT DELETE {pid}: {scrub(err)}")
            cleanup = remote_res.get("permanent_cleanup") or {}
            self.log(f"HF permanent cleanup removed {cleanup.get('deleted', 0)} checkpoint objects "
                     f"({cleanup.get('deleted_label', '0 B')}). "
                     f"{cleanup.get('protected', 0)} still in use, {cleanup.get('remaining', 0)} pending.")
            if cleanup.get("warning"):
                self.log(f"HF storage warning: {scrub(cleanup['warning'])}")
        if isinstance(local_res, dict):
            for pid, info in (local_res.get("per_project") or {}).items():
                if info.get("deleted_files") or info.get("still_present") or mode == "manual":
                    self.log(
                        f"  LOCAL {pid}: before={len(info.get('before_files') or [])} "
                        f"deleted={info.get('deleted_files') or 'none'} "
                        f"protected={info.get('protected_kept') or 'none'} "
                        f"cannot_delete={info.get('still_present') or 'none'} "
                        f"after={info.get('after_files') or 'none'}"
                    )
                for err in info.get("errors") or []:
                    self.log(f"  LOCAL CANNOT DELETE {pid}: {scrub(err)}")

    def enforce_retention(self, *, mode: str = "manual") -> dict:
        """Check Hub retention, with optional cleanup of local checkpoint folders."""
        keep_v = int(self.c["storage"].get("hf_keep_versions", 3))
        remote_res: dict | None = None
        remote_live: dict[str, set[str]] = {}
        with self._hf_sync_lock:
            if self.hf.has_credentials() and self.hf.ensure_connected():
                remote_res = self.hf.scan_and_enforce_retention(keep_versions=keep_v, mode=mode)
                for pid, info in (remote_res.get("per_project") or {}).items():
                    if not info.get("verify_error") and not info.get("missing_kept"):
                        remote_live[pid] = set(info.get("live_models") or ())
            if mode == "remote":
                if remote_res is None:
                    raise RuntimeError("Connect to a private Hugging Face repository with write access first.")
                self._log_retention_diff(mode, remote_res, None)
                return {"keep_versions": keep_v, "mode": mode, "hf": remote_res, "local": None}
            local_res = self.projects.enforce_all_projects_retention(
                keep_versions=keep_v,
                protected_fn=self._protected_ckpt_paths,
                remote_live_by_project=remote_live if remote_res is not None else None,
            )
            with self._lock:
                self._last_local_retention_scan = local_res
            self._log_retention_diff(mode, remote_res, local_res)
        return {"keep_versions": keep_v, "mode": mode, "hf": remote_res, "local": local_res}

    def scan_and_import_hf_projects(self) -> list[dict]:
        """Serialize discovery with recovery and publish progress independently of login."""
        with self._startup_restore_lock:
            repo = self.hf.public_status().get("repo_id")
            with self._lock:
                self._hf_project_scan = {"state": "scanning", "count": 0, "repo": repo}
            try:
                projects = self._import_hf_projects(repo)
            except Exception as exc:
                with self._lock:
                    self._hf_project_scan = {"state": "failed", "repo": repo, "error": scrub(str(exc))}
                raise
            with self._lock:
                self._hf_project_scan = {"state": "complete", "count": len(projects), "repo": repo,
                                         "checked_at": time.time()}
            return projects

    def _import_hf_projects(self, repo) -> list[dict]:
        keep_v = int(self.c["storage"].get("hf_keep_versions", 3))
        remote_live: dict[str, set[str]] = {}
        with self._lock:
            do_once_scan = not self._startup_retention_scan_done or self._hf_scan_repo != repo
        if do_once_scan:
            try:
                ret = self.hf.scan_and_enforce_retention(keep_versions=keep_v, mode="startup")
                for pid, info in (ret.get("per_project") or {}).items():
                    if not info.get("verify_error") and not info.get("missing_kept"):
                        remote_live[pid] = set(info.get("live_models") or ())
                with self._lock:
                    self._startup_retention_scan_done = True
                    self._hf_scan_repo = repo
                self._log_retention_diff("startup", ret, None)
            except Exception as exc:
                self.log(f"HF one-time retention scan skipped: {scrub(str(exc))}")
        remote_projects = self.hf.scan_remote_projects(expected_repo=repo)
        imported = []
        active = self.projects.get_active()
        for rp in remote_projects:
            try:
                rec = self.projects.import_remote_project(rp, set_active=False)
            except ValueError as exc:
                self.log(f"Skipping unsupported remote HF project '{rp.get('id')}': {scrub(str(exc))}")
                continue
            if active is None:
                with self._lock:
                    st_now = self.state.get()
                    if (not self._closing and not self.is_busy() and self.projects.get_active() is None
                            and self.plan is None and not st_now.get("data_run_id")):
                        try:
                            cfg = self._project_config(rec)
                        except (KeyError, ValueError, TypeError):
                            self.log(f"Cannot auto-open project {rec['id']}. Its saved setup is incomplete.")
                            imported.append(rec)
                            continue
                        rec = self.projects.select_project(rec["id"])
                        self._activate_project(rec, cfg)
                        active = rec
            imported.append(rec)
        if do_once_scan:
            local_res = self.projects.enforce_all_projects_retention(
                keep_versions=keep_v,
                protected_fn=self._protected_ckpt_paths,
                remote_live_by_project=remote_live or None,
            )
            with self._lock:
                self._last_local_retention_scan = local_res
            self._log_retention_diff("startup", None, local_res)
        return imported

    def inspect_project(self, project_id: str) -> dict:
        """Read the selected project's history without downloading model weights or pruning."""
        project = self.projects.get_project(project_id)
        if not project:
            raise ValueError("Unknown project")
        folder = self.projects.model_dir(project_id)
        raw_stats = read_json(folder / "stats.json", {}) or {}
        stats = checkpoint_progress(raw_stats)
        if isinstance(raw_stats, dict) and type(raw_stats.get("total")) is int:
            stats["total_steps"] = raw_stats["total"]
        exit_doc = read_json(folder / "exit_status.json", {}) or {}
        if isinstance(exit_doc, dict) and type(exit_doc.get("step")) is int:
            if exit_doc["step"] >= (stats.get("step") or 0):
                if exit_doc["step"] != stats.get("step"):
                    stats = {}
                stats.update(checkpoint_progress(dict(exit_doc, stage=exit_doc.get("status"),
                                                       total_steps=exit_doc.get("total"))))
        result = {"id": project_id, "source": "cached", "local": stats,
                  "progress": project.get("hf_progress") or {}, "checked_at": project.get("hf_checked_at"),
                  "log": [], "finals": [], "storage_check": None}
        if self.hf.is_connected() and not self._hf_sync_lock.locked():
            try:
                projects = self.hf.scan_remote_projects(project_id=project_id, include_log=True,
                                                        expected_repo=project.get("hf_repo_id"))
                if projects:
                    remote = projects[0]
                    self.projects.import_remote_project(remote)
                    result.update(source="live", progress=remote["hf_progress"], checked_at=time.time(),
                                  log=remote["log"], log_path=remote["log_path"], finals=remote["finals"],
                                  storage_check=remote["storage_check"])
                else:
                    result.update(source="absent", progress={}, checked_at=time.time(),
                                  warning="No matching project folder was found in the connected repository.")
            except Exception as exc:
                result["warning"] = "Could not refresh this project. " + scrub(str(exc))
        else:
            result["warning"] = ("A sync is in progress. Refresh after it finishes." if self.hf.is_connected()
                                 else "HF Hub is disconnected. Showing saved information only.")
        versions = []
        for version in self.projects.list_versions(project_id):
            name = version.get("filename") or ""
            file = folder / "checkpoints" / name
            try:
                local = bool(name and Path(name).name == name and not file.is_symlink() and file.is_file()
                             and file.stat().st_size == version.get("size_bytes"))
                if local and name == "best.pt":
                    local = _read_checkpoint_step(file) == version.get("step")
            except OSError:
                local = False
            remote = bool(version.get("hf_file_id")) and result["source"] != "absent"
            if remote or local:
                versions.append({"label": version["label"], "step": version["step"],
                                 "name": version.get("hf_filename") if remote else name,
                                 "local": local, "remote": remote, "size_bytes": version.get("size_bytes")})
        result["models"] = versions
        if not stats:
            saved = checkpoint_progress(read_json(folder / "hf_resume_state.json", {}))
            if any(row["local"] and row["step"] == saved.get("step") for row in versions):
                result["local"] = saved
        # A local-only project or an older upload may have no archived session log.
        if not result["log"]:
            history = read_json(folder / "eval/history.json", {})
            steps = history.get("step") if isinstance(history, dict) else None
            if isinstance(steps, list):
                for i in range(max(0, len(steps) - 30), len(steps)):
                    if type(steps[i]) is not int:
                        continue
                    parts = [f"Step {steps[i]:,}"]
                    for key in ("cycle", "loss", "val", "kid", "lr", "images_per_sec"):
                        values = history.get(key)
                        if isinstance(values, list) and i < len(values) and type(values[i]) in (int, float):
                            parts.append(f"{key}={values[i]:.6g}")
                    result["log"].append(" · ".join(parts))
                result["log_path"] = "Local project history"
        return result

    def _generate_and_archive_metrics(
        self,
        project_id: str | None,
        train_dir: Path,
        step: int,
        *,
        tag: str | None = None,
        specs: dict | None = None,
        post_checks: list[dict] | None = None,
        upload_hf: bool = True,
    ) -> list[Path]:
        proj = self.projects.get_project(project_id) if project_id else None
        hist = read_json(train_dir / "eval" / "history.json", {}) or {}
        stats = read_json(train_dir / "stats.json", {}) or {}
        res = read_json(train_dir / "eval" / "results.json", {}) or {}
        graph_dir = train_dir / "eval" / "graphs"
        graphs = generate_training_graphs(
            graph_dir,
            history=hist,
            stats=stats,
            results=res,
            project_name=(proj or {}).get("name") or train_dir.name,
            post_checks=post_checks,
        )
        if upload_hf and project_id and self.hf.has_credentials():
            if not self.hf.ensure_connected():
                self.log("HF Hub reconnect skipped for metrics archive; training continues locally.")
                return graphs
            want_logs = bool(self.c["storage"].get("hf_archive_logs", True))
            want_graphs = bool(self.c["storage"].get("hf_archive_graphs", True))
            if want_logs or want_graphs:
                try:
                    self.hf.upload_metrics_bundle(
                        project_id,
                        tag=tag or f"step-{int(step):09d}",
                        train_dir=train_dir,
                        log_path=self.log_file if want_logs else None,
                        graph_paths=graphs if want_graphs else [],
                        specs=specs or self._build_model_specs(proj, train_dir, int(step), stats),
                    )
                except Exception as exc:
                    self.log(f"HF Hub metrics/graph archive warning: {scrub(str(exc))}")
        return graphs

    def list_graphs(self) -> list[dict]:
        tdir = self._train_dir(self.state.get())
        if not tdir:
            return []
        gdir = tdir / "eval" / "graphs"
        if not gdir.is_dir():
            return []
        out = []
        for name in ALLOWED_GRAPH_FILES:
            fp = gdir / name
            if fp.is_file():
                st = fp.stat()
                out.append({
                    "name": name,
                    "size_bytes": st.st_size,
                    "updated_at": st.st_mtime,
                    "url": f"/api/graphs/{name}",
                })
        return out

    def graph_path(self, filename: str) -> Path:
        if filename not in ALLOWED_GRAPH_FILES:
            raise ValueError("Unsupported graph file.")
        tdir = self._train_dir(self.state.get())
        if not tdir:
            raise FileNotFoundError("No active training directory.")
        gdir = (tdir / "eval" / "graphs").resolve()
        fp = (gdir / filename).resolve()
        if not fp.is_relative_to(gdir) or not fp.is_file():
            raise FileNotFoundError("Graph image not generated yet.")
        return fp

    def _sync_checkpoint_version(
        self,
        project_id: str | None,
        train_dir: Path,
        ckpt_path: Path,
        step: int,
        stats: dict | None = None,
        *,
        filename_override: str | None = None,
    ) -> tuple[dict | None, bool]:
        with self._hf_sync_lock:
            if not project_id or not ckpt_path.is_file():
                return None, False
            if not stats or stats.get("step") != step:
                stats = read_json(train_dir / "stats.json", {}) or {}
            proj = self.projects.get_project(project_id)
            specs = self._build_model_specs(proj, train_dir, int(step), stats if stats.get("step") == step else {})
            entry = self.projects.register_version(
                project_id, ckpt_path, step=int(step), metrics=specs, filename_override=filename_override,
            )
            if entry.get("hf_file_id"):
                return entry, True
            if not self.hf.has_credentials():
                return entry, True
            if not self.hf.ensure_connected():
                self.log(f"HF Hub disconnected; saved token could not reconnect for {entry['label']} (continuing training).")
                return entry, False
            cal_doc = self._read_calibration_doc(train_dir)
            prog_state = self._build_progress_state(proj, train_dir, int(step), stats if stats.get("step") == step else {})
            keep_v = int(self.c["storage"].get("hf_keep_versions", 3))
            try:
                uploaded = self.hf.upload_model_version(
                    project_id,
                    ckpt_path,
                    version=int(entry["version"]),
                    step=int(step),
                    sha256=entry.get("sha256") or None,
                    specs=specs,
                    calibration=cal_doc,
                    project_meta={
                        "name": (proj or {}).get("name", project_id),
                        "image_size": (proj or {}).get("image_size", self.c["data"]["image_size"]),
                        "arch_preset": (proj or {}).get("arch_preset", "t4_dit_v2"),
                        "loss_type": specs.get("loss_type") or (proj or {}).get("loss_type", "sc_hfr_latent"),
                        "model_config": (proj or {}).get("model_config") or dict(self.c["model"]),
                    },
                    progress_state=prog_state,
                    keep_versions=keep_v,
                )
                if uploaded.get("hf_file_id"):
                    self.projects.mark_version_synced(
                        project_id,
                        int(entry["version"]),
                        str(uploaded["hf_file_id"]),
                        hf_repo_id=uploaded.get("hf_repo_id"),
                    )
                    entry["hf_file_id"] = uploaded["hf_file_id"]
                    pruned_n = len(uploaded.get("pruned_versions") or [])
                    cleanup = uploaded.get("permanent_cleanup") or {}
                    prune_note = (f", pruned {pruned_n} older model(s), "
                                  f"permanently removed {cleanup.get('deleted_label', '0 B')} of checkpoint objects")
                    self.log(f"HF Hub synced {entry['label']} (step {step:,}, keep last {keep_v}{prune_note}, permanent progress/logs/specs/graphs).")
                if uploaded.get("prune_errors") or uploaded.get("still_present"):
                    self.log(
                        f"HF Hub CANNOT DELETE warning after {entry['label']}: "
                        f"still_on_hf={uploaded.get('still_present') or 'none'} "
                        f"errors={scrub('; '.join(uploaded.get('prune_errors') or []))}"
                    )
                ret_chk = uploaded.get("retention_check") or {}
                if ret_chk.get("expected_delete") or ret_chk.get("still_present"):
                    self.log(
                        f"HF post-upload verify {project_id}: "
                        f"to_delete={ret_chk.get('expected_delete') or 'none'} "
                        f"deleted={ret_chk.get('deleted_ok') or 'none'} "
                        f"still_on_hf={ret_chk.get('still_present') or 'none'} "
                        f"after={ret_chk.get('actual_after') or 'none'} "
                        f"clean={bool(ret_chk.get('verified_clean'))}"
                    )
                live_set = set(uploaded["live_models"]) if isinstance(uploaded.get("live_models"), list) else None
                local_ret = self.projects.enforce_model_retention(
                    project_id,
                    keep_versions=keep_v,
                    protected_paths=self._protected_ckpt_paths(project_id),
                    live_remote_names=live_set,
                )
                with self._lock:
                    self._last_local_retention_scan = {"keep_versions": keep_v, "per_project": {project_id: local_ret}}
                if local_ret.get("still_present") or local_ret.get("deleted_files"):
                    self._log_retention_diff("post_upload", None, {"per_project": {project_id: local_ret}})
                self._generate_and_archive_metrics(
                    project_id, train_dir, int(step),
                    tag=f"{entry['label']}_step-{int(step):09d}",
                    specs=specs,
                    upload_hf=True,
                )
                return entry, bool(uploaded.get("hf_file_id"))
            except Exception as exc:
                self.log(f"HF Hub upload warning for {entry['label']}: {scrub(str(exc))}")
                return entry, False

    def sync_project_hf(self, project_id: str | None = None) -> dict:
        with self._hf_sync_lock:
            return self._sync_project_hf(project_id)

    def _sync_project_hf(self, project_id: str | None) -> dict:
        proj = self.projects.get_project(project_id) if project_id else self.projects.get_active()
        if not proj:
            raise ValueError("Create or select a project first.")
        if not self.hf.ensure_connected(force_reconnect=True):
            raise RuntimeError(self.hf.public_status().get("error") or "Hugging Face Hub is not connected. Add HF_TOKEN in Projects & HF Hub.")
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
        else:
            ckpt_step = _read_checkpoint_step(ckpt)
            if ckpt_step > 0:
                step = ckpt_step
        specs = self._build_model_specs(proj, mdir, step, stats if stats.get("step") == step else {})
        entry = self.projects.register_version(proj["id"], ckpt, step=step, metrics=specs)
        keep_v = int(self.c["storage"].get("hf_keep_versions", 3))
        if not entry.get("hf_file_id"):
            cal_doc = self._read_calibration_doc(mdir)
            prog_state = self._build_progress_state(proj, mdir, step, stats if stats.get("step") == step else {})
            uploaded = self.hf.upload_model_version(
                proj["id"],
                ckpt,
                version=int(entry["version"]),
                step=step,
                sha256=entry.get("sha256") or None,
                specs=specs,
                calibration=cal_doc,
                project_meta={
                    "name": proj["name"],
                    "image_size": proj["image_size"],
                    "arch_preset": proj.get("arch_preset", "t4_dit_v2"),
                    "loss_type": specs.get("loss_type") or proj.get("loss_type", "sc_hfr_latent"),
                    "model_config": proj.get("model_config") or dict(self.c["model"]),
                },
                progress_state=prog_state,
                keep_versions=keep_v,
            )
            if uploaded.get("hf_file_id"):
                self.projects.mark_version_synced(
                    proj["id"],
                    int(entry["version"]),
                    str(uploaded["hf_file_id"]),
                    hf_repo_id=uploaded.get("hf_repo_id"),
                )
                entry["hf_file_id"] = uploaded["hf_file_id"]
            if uploaded.get("prune_errors"):
                self.log(f"HF Hub prune warning for {entry['label']}: {scrub('; '.join(uploaded['prune_errors']))}")
        else:
            # Enforce rolling retention even if latest checkpoint is already uploaded (cleans old >3 models).
            prune_res = self.hf.prune_project_models(proj["id"], keep_versions=keep_v)
            if prune_res.get("pruned_versions"):
                self.log(f"HF Hub pruned {len(prune_res['pruned_versions'])} older model(s) (keep last {keep_v}).")
            if prune_res.get("prune_errors"):
                self.log(f"HF Hub prune warning: {scrub('; '.join(prune_res['prune_errors']))}")
        self._generate_and_archive_metrics(
            proj["id"], mdir, step,
            tag=f"{entry['label']}_step-{step:09d}",
            specs=specs,
            upload_hf=True,
        )
        self.log(f"Synced project '{proj['name']}' {entry['label']} + permanent progress/logs/specs/graphs to HF Hub (rolling last {keep_v} models).")
        return entry

    def restore_project_hf(self, project_id: str | None = None) -> dict | None:
        with self._lock:
            if self.is_busy() or self._closing:
                raise RuntimeError("Wait for the active job to finish before restoring a checkpoint.")
            self._confirming = True
        try:
            with self._hf_sync_lock:
                return self._restore_project_hf(project_id)
        finally:
            with self._lock:
                self._confirming = False

    def _restore_project_hf(self, project_id: str | None) -> dict | None:
        proj = self.projects.get_project(project_id) if project_id else self.projects.get_active()
        if not proj:
            raise ValueError("Create or select a project first.")
        if not self.hf.ensure_connected(force_reconnect=True):
            raise RuntimeError(self.hf.public_status().get("error") or "Hugging Face Hub is not connected.")
        if proj.get("hf_repo_id") and proj["hf_repo_id"] != self.hf.public_status().get("repo_id"):
            raise RuntimeError("Connect to this project's original Hugging Face repository before restoring.")
        mdir = self.projects.model_dir(proj["id"])
        dest = mdir / "checkpoints"
        cal_dest = mdir / "calibration_state.json"
        prog_dest = mdir / "hf_resume_state.json"
        restored = self.hf.restore_latest_version(proj["id"], dest, calibration_dest=cal_dest, progress_dest=prog_dest)
        if not restored:
            return None
        local_pt = Path(restored["local_path"])
        self.projects.register_version(
            proj["id"],
            local_pt,
            step=int(restored["step"]),
            metrics=restored.get("specs") or {},
            hf_file_id=restored.get("hf_file_id"),
            version_override=int(restored["version"]),
        )
        rs = restored.get("resume_state") or {}
        stop_note = f", stopped={rs.get('stop_reason')}" if rs.get("stop_reason") else ""
        cyc_note = f", cycle={rs.get('cycle')}" if rs.get("cycle") is not None else ""
        self.log(f"Restored newest valid HF Hub version {restored['name']} (step {restored['step']:,}{cyc_note}{stop_note}) for '{proj['name']}'.")
        return restored

    def _emit_kaggle_beacon(self, event: str, *, note: str = "", notify_remote: bool = True, upload_hf: bool | None = None) -> dict:
        active = self.projects.get_active()
        vers = self.projects.list_versions(active["id"]) if active else []
        tdir = self._train_dir(self.state.get())
        stats = read_json(tdir / "stats.json", {}) if tdir else {}
        res = read_json(tdir / "eval" / "results.json", {}) if tdir else {}
        metrics = {**stats, **({k: res[k] for k in ("cqi", "l_cqi", "prompt_top1_pct") if res.get(k) is not None} if res else {})}
        should_upload_hf = (event != "heartbeat") if upload_hf is None else bool(upload_hf)
        return self.kaggle_guard.emit_beacon(
            event,
            hf_sync=self.hf,
            project=active,
            latest_version=vers[0] if vers else None,
            session_info={
                "elapsed_s": self.monitor.snapshot().get("session_elapsed_s"),
                "remaining_s": self.monitor.snapshot().get("session_remaining_s"),
            },
            metrics=metrics,
            note=note,
            notify_remote=notify_remote,
            upload_hf=should_upload_hf,
        )

    def _perform_session_handoff(self, *, reason: str = "configured lab timer", wait_for_job: bool = False) -> dict:
        with self._lock:
            if self._handoff_done:
                return {"skipped": True}
            self._handoff_done = True
            active_th = self._active_thread
        if wait_for_job and active_th is not None and active_th is not threading.current_thread() and active_th.is_alive():
            grace = float(self.c["server"].get("shutdown_grace", 90))
            active_th.join(timeout=grace)
        self._wait_hf_pool(timeout=60.0)
        active = self.projects.get_active()
        if active and self.hf.has_credentials() and self.hf.ensure_connected():
            try:
                self.sync_project_hf(active["id"])
            except Exception as exc:
                self.log(f"Final HF Hub sync warning during handoff: {scrub(str(exc))}")
        prev_handoff = read_json(self.kaggle_guard.handoff_path, {}) or {}
        resume_count = int(prev_handoff.get("resume_count", 0))
        resume_result = self.kaggle_guard.trigger_official_kernel_resume(resume_count=resume_count, reason=reason)
        beacon = self._emit_kaggle_beacon(
            "auto_resume_triggered" if resume_result.get("triggered") else "handoff_complete",
            note=f"{reason} | resume={resume_result.get('triggered')} ({resume_result.get('reason', '')})",
            notify_remote=True,
        )
        beacon["resume_count"] = int(resume_result.get("resume_count", resume_count))
        write_json(self.kaggle_guard.handoff_path, beacon)
        return {"beacon": beacon, "resume": resume_result}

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
            return (
                self._active_kind is not None
                or self._generating
                or self._confirming
                or self._diag_waiting
                or self._hf_queued > 0
            )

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

    def start_prepare(self, dataset_ids: list[str], *, train_when_ready: bool = False, selection: str | None = None, force: bool = False, _recover=False, image_size=None, loss_type=None, lr_schedule=None, ema_update_every=None, extra_train_options: dict | None = None) -> dict:
        with self._lock:
            self._claim()
            if self.expired():
                raise InterruptedError("Session time budget is exhausted.")
            if self.is_busy():
                raise RuntimeError("Another GPU job is already active.")
            ids = sorted(set(dataset_ids))
            cfg = self._size_config(image_size)
            project = self.projects.get_active()
            if project and cfg["data"]["image_size"] != project["image_size"]:
                raise ValueError(f"Prepare at the active project's fixed size of {project['image_size']} px.")
            if train_when_ready:
                if loss_type not in (None, "sc_hfr_latent"):
                    raise ValueError("Only Fixed SC-HFR is supported for training.")
                merged = dict(extra_train_options or {}, loss_type=loss_type, lr_schedule=lr_schedule, ema_update_every=ema_update_every)
                options = self._training_options(merged)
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
            self._cancel_confirm.clear()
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
                stage="listing", run_base_cycles=self.c["train"].get("cycles"), force=force, stop_requested=False, stop_reason=None, resume_pending=False,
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
                    proc = subprocess.Popen(
                        cmd, cwd=ROOT, stdout=lf, stderr=subprocess.STDOUT,
                        env=worker_env(world=max(1, gpu_count)), **pg_kw,
                    )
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
                self.stop(reason="lab_timer")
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
                                    cwd=ROOT,stdout=lf,stderr=subprocess.STDOUT,
                                    env=worker_env(world=1),start_new_session=os.name=="posix")
            with self._lock:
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
                with self._lock:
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
            width, side = image_wh(self.c)
            self.log(f"Preparing {width} × {side} images from {', '.join(ids)}")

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
            prev_coord = read_json(data_dir / "coordinator.json", {}) or {}
            recovering = bool(
                (prev_coord.get("complete") and not prev_coord.get("failed"))
                or any((data_dir / "units/expected").glob("*.json"))
            )
            expected_total = int((self.plan or {}).get("count") or self._input_count or 0)
            if expected_total > 0:
                write_json(data_dir / "expected_count.json", {"count": expected_total})
            coord_thread.start()
            # An old completion marker must not end a worker before repair requeues its unit.
            if recovering:
                while coord_thread.is_alive():
                    coord_thread.join(timeout=.25)
                    if self.expired():
                        self.stop(reason="lab_timer")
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
                    with self._lock:
                        any_alive = any(p.poll() is None for p in self._prep_procs)
                    if any_alive:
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
                    self._last_stall_hb = None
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
            # Commit prep counts/stage BEFORE flipping top-level stage="ready" so readers never observe kept=0.
            self.state.update_prep(
                stage="ready",
                datasets=manifest["datasets"],
                total=manifest["counts"]["kept"],
                eta=None,
                error=None,
                counts=manifest["counts"],
                reasons=manifest["reasons"],
            )
            self.state.update(stage="ready", error=None)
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
                with self._lock:
                    prep_snapshot = list(self._prep_procs)
                    stage_p = self._stage_proc
                for p in prep_snapshot:
                    _terminate_proc(p)
                if stage_p is not None and stage_p.poll() is None:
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

    def start_train(self,dataset_ids,*,force=False,_recover=False,resume_only=False,selection=None,_verified_inventory=None,cycles=None,add_cycles=None,image_size=None,loss_type=None,lr_schedule=None,ema_update_every=None,extra_train_options: dict | None = None):
        with self._lock:
            self._claim()
            if self.expired():
                raise InterruptedError("Session time budget is exhausted.")
            if self.is_busy():
                raise RuntimeError("Another GPU job is already active.")
            st = self.state.get()
            active_proj = self.projects.get_active()
            if image_size is not None and self._size_config(image_size)["data"]["image_size"] != self.c["data"]["image_size"]:
                raise ValueError("Prepare the dataset at the selected resolution before training.")
            if active_proj and int(active_proj["image_size"]) != int(self.c["data"]["image_size"]):
                pw, ph = image_wh(self._project_config(active_proj))
                raise ValueError(
                    f"Project '{active_proj['name']}' is locked to {pw}x{ph}. "
                    f"Prepare the dataset at {pw}x{ph} or switch projects."
                )
            planned_resume = bool(_recover and st.get("resume_pending"))
            resume_only = bool(resume_only or planned_resume)
            if resume_only and (force or add_cycles is not None):
                raise ValueError("Cannot change datasets or extend cycles during checkpoint recovery.")
            if (_recover or resume_only) and (active_proj or {}).get("id") != st.get("project_id"):
                raise RuntimeError("Active project changed since training was interrupted.")
            allowed = ("ready", "stopped", "finished", "failed")
            if _recover:
                allowed = ("training", "stopped") if planned_resume else ("training",)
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
                self._cancel_confirm.clear()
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
            cand = copy.deepcopy(self.c)
            cand["inventory"] = inv
            binding = read_json(data/"binding.json",{})
            if not matches_data_binding(cand, ids, self.plan, binding.get("id")):
                raise RuntimeError("Dataset fingerprint changed. Prepare the new selection.")
            if loss_type is not None:
                if loss_type != "sc_hfr_latent":
                    raise ValueError("Only Fixed SC-HFR is supported for training.")
                cand["train"]["loss_type"] = loss_type
            if lr_schedule is not None:
                if lr_schedule not in ("wsd", "hold_cosine", "cosine"):
                    raise ValueError("Unsupported lr_schedule.")
                cand["train"]["lr_schedule"] = lr_schedule
            if ema_update_every is not None:
                cand["train"]["ema_update_every"] = max(1, int(ema_update_every))
            if extra_train_options:
                for k, v in extra_train_options.items():
                    if k in ADJUSTABLE_TRAIN_KEYS and (v is not None or k in ("cycles", "grad_clip")):
                        cand["train"][k] = v
            if cycles is not None:
                if cycles != "max" and (type(cycles) is not int or cycles < 1):
                    raise ValueError("cycles must be a positive integer or 'max'")
                cand["train"]["cycles"] = cycles
            base_cycles = cand["train"].get("cycles")
            if active_proj:
                tr = f"project-{active_proj['id']}"
                train = self.projects.model_dir(active_proj["id"])
                cand["project_id"] = active_proj["id"]
                # Enforce single-model persistent memory: continue same checkpoint even if dataset manifest changed.
                manifest_hash = read_json(data / "manifest.json", {}).get("manifest_hash", "")
                checkpoints = list_checkpoints(train)
                existing_last = checkpoints[0] if checkpoints else train / "checkpoints" / "last.pt"
                if existing_last.is_file() and not force and not (_recover or resume_only):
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
                tr = train_run_id(cand, data.name)
                prior_id = st.get("train_run_id")
                if prior_id and (_recover or resume_only or add_cycles is not None):
                    # Explicit extension continues the original checkpoint lineage.
                    # A fresh request with a different duration gets its own ID.
                    base_cycles = st.get("run_base_cycles", base_cycles)
                    original = dict(cand, train=dict(cand["train"], cycles=base_cycles))
                    known_ids = {train_run_id(original, data.name, _schema=v) for v in (1, 2, 3, 4)}
                    if prior_id in known_ids:
                        tr = prior_id
                    elif add_cycles is not None:
                        raise RuntimeError("Restore the original training settings before extending a run.")
                if _recover and st.get("train_run_id") and tr != st["train_run_id"]:
                    raise RuntimeError("Recovery configuration changed")
                train = self.scratch/"runs"/tr
            if resume_only and tr != st.get("train_run_id"):
                raise RuntimeError("Training settings changed. Restore the original run settings to resume.")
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
                cand["train"]["cycles"] = max(1, cur_cyc + int(add_cycles))
            validate_config(cand)
            if _recover and (st.get("stop_requested") or (train/"user_stop").exists()):
                raise RuntimeError("Previous owner requested stop")
            if resume_only and not (list_checkpoints(train) or (train/"checkpoints"/"last.pt").is_file()):
                raise RuntimeError("Restore the saved checkpoint before resuming this paused run.")
            self.c["inventory"] = cand["inventory"]
            self.c["train"] = cand["train"]
            if active_proj:
                self.c["project_id"] = active_proj["id"]
            self._stop_event.clear()
            for marker in ("stop","user_stop","sigterm","cancel"):
                (train/marker).unlink(missing_ok=True)
            count = st.get("restarts",0)+1 if _recover and not planned_resume else 0
            if count > self.c["server"]["max_worker_restarts"]:
                raise RuntimeError("Recovery budget exhausted")
            self._new_attempt()
            options = self._training_options(self.c["train"])
            if active_proj:
                self.projects.update_project(active_proj["id"], last_dataset_ids=ids,
                                             last_subset_id=st.get("subset_id"), **options)
            self.state.update(stage="training",train_run_id=tr,project_id=active_proj["id"] if active_proj else None,
                              training_options=options, run_base_cycles=base_cycles,
                              error=None,stop_requested=False, stop_reason=None, resume_pending=False,
                              force=force,restarts=count,train_when_ready=False,export_error=None,
                              completed_step=None,final_model_id=None)
            self._active_kind = "train"
            self._active_thread = threading.Thread(target=self._run_train_job,
                                                   args=(data, train, force, resume_only), daemon=True)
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
        train_key = train.resolve()
        pending_marker = train / "hf_pending.json"
        ckpt_state_lock = threading.Lock()
        inflight_ckpts: set[Path] = set()
        failed_retry_after: dict[Path, float] = {}

        def finish_uploads(result):
            self._wait_hf_pool(timeout=120.0)
            if not project_id or not self.hf.is_connected() or self._closing:
                return
            project = self.projects.get_project(project_id) or {}
            if not project.get("hf_repo_id"):
                return
            try:
                self.hf.record_project_exit(project_id, result, expected_repo=project["hf_repo_id"])
            except Exception as exc:
                self.log(f"HF checkpoint exit summary was not updated: {scrub(str(exc))}")

        def _dec_pending(ckpt_p: Path, p_key: str, *, drop: bool) -> None:
            self.hf.remove_pending_path(ckpt_p)
            if drop:
                Path(ckpt_p).unlink(missing_ok=True)
            with self._hf_pending_lock:
                counts = self._hf_pending_counts.get(train_key)
                if counts is not None:
                    rem = counts.get(p_key, 1) - 1
                    if rem <= 0:
                        counts.pop(p_key, None)
                    else:
                        counts[p_key] = rem
                    if counts:
                        write_json(pending_marker, {"paths": sorted(counts.keys())})
                    else:
                        self._hf_pending_counts.pop(train_key, None)
                        pending_marker.unlink(missing_ok=True)
            with self._lock:
                self._hf_queued = max(0, self._hf_queued - 1)

        def _submit_hf_ckpt(
            ckpt_p: Path,
            step_val: int,
            *,
            cleanup_after: bool = False,
            filename_override: str | None = None,
            on_result=None,
        ) -> bool:
            if not project_id:
                if cleanup_after:
                    Path(ckpt_p).unlink(missing_ok=True)
                if on_result is not None:
                    on_result(False)
                return False
            p_key = str(Path(ckpt_p).resolve())
            stats_now = read_json(train / "stats.json", {}) or {}
            self.hf.add_pending_path(ckpt_p)
            with self._hf_pending_lock:
                counts = self._hf_pending_counts.setdefault(train_key, {})
                counts[p_key] = counts.get(p_key, 0) + 1
                write_json(pending_marker, {"paths": sorted(counts.keys())})
            with self._lock:
                self._hf_queued += 1

            def _sync_and_clear(
                pid=project_id, tdir=train, cp=ckpt_p, pk=p_key,
                sv=int(step_val), stn=stats_now, drop=cleanup_after,
                fname_ovr=filename_override, cb=on_result,
            ):
                ok = False
                try:
                    _entry, ok = self._sync_checkpoint_version(pid, tdir, cp, sv, stn, filename_override=fname_ovr)
                    return _entry
                except Exception as exc:
                    self.log(f"HF Hub checkpoint upload failed for {cp.name}: {exc}")
                    ok = False
                    return None
                finally:
                    _dec_pending(cp, pk, drop=drop)
                    if cb is not None:
                        cb(ok)

            try:
                fut = self._hf_pool.submit(_sync_and_clear)
            except RuntimeError as exc:
                self.log(f"HF Hub upload skipped (pool shutting down) for {ckpt_p.name}: {scrub(str(exc))}")
                _dec_pending(ckpt_p, p_key, drop=cleanup_after)
                if on_result is not None:
                    on_result(False)
                return False
            with self._lock:
                self._hf_futures = [f for f in self._hf_futures if not f.done()]
                self._hf_futures.append(fut)
            return True

        if self.c.get("tiny"):
            from src.train.train import train_loop
            cyc_mode = self.c["train"].get("cycles")
            def _on_ckpt(ckpt_p, step_val):
                self._queue_model(
                    backup, train, ckpt_p,
                    (cyc_mode is None and step_val == self.c["train"]["total_steps"])
                    or self._stop_event.is_set() or self.expired(),
                )
                _submit_hf_ckpt(Path(ckpt_p), int(step_val))
            res = train_loop(self.c,data,train,force=force,session_deadline=self.budget["stop"],
                             backup_cb=_on_ckpt,
                             is_pending_upload=lambda p: backup.is_pending(p) or self.hf.is_pending_path(p))
            self._wait_hf_pool(timeout=60.0)
            return res
        world = torch.cuda.device_count()
        if world:
            self.log(f"Training on all {world} visible GPUs, one process per GPU.")
        else:
            self.log("No CUDA devices visible. Training will run on CPU.")
        if self._kaggle and not project_id:
            self.log("No active project. Checkpoints are local to this run and will be lost if Kaggle clears temporary storage.")
        elif self._kaggle and not self.hf.has_credentials():
            self.log("Local checkpoints only until HF Hub connects. Check for a synced version before leaving the lab.")
        cfg = train/f"train-{self._attempt}.yaml"
        cfg.write_text(yaml.safe_dump(self.c),encoding="utf8")
        cmd = [sys.executable,"-u"]
        if world > 1:
            cmd += ["-m","torch.distributed.run","--standalone","--nproc-per-node",str(world)]
        cmd += [str(ROOT/"run.py"),"_train_worker","--config",str(cfg),"--data-dir",str(data),"--train-dir",str(train)]
        if force:
            cmd.append("--force")
        before = list_checkpoints(train)
        seen_ckpts = set(before)
        pushed_steps: set[int] = set()
        inflight_steps: set[int] = set()
        ckpt_fail_counts: dict[Path, int] = {}
        best_fail_count = 0
        max_hf_retries = 5
        last = before[0] if before else None
        best_pt = train / "checkpoints" / "best.pt"
        uploaded_best_mtime = 0
        best_retry_after = 0.0
        best_inflight = False
        try:
            uploaded_best_mtime = best_pt.stat().st_mtime_ns if best_pt.is_file() else 0
        except OSError:
            uploaded_best_mtime = 0

        def _scan_and_submit(*, is_final: bool = False) -> None:
            nonlocal last, uploaded_best_mtime, best_retry_after, best_inflight
            now_mono = time.monotonic()
            stats_now = read_json(train / "stats.json", {}) or {}
            target_step = int(stats_now.get("dataset_start_step", 0)) + int(self.c["train"]["total_steps"])
            files = list_checkpoints(train)
            new_files = sorted(f for f in files if f not in seen_ckpts)
            for nf in new_files:
                with ckpt_state_lock:
                    if nf in inflight_ckpts:
                        continue
                    if not is_final and now_mono < failed_retry_after.get(nf, 0.0):
                        continue
                last = nf
                if not is_final and nf.stem != f"step-{target_step:09d}" and not self._stop_event.is_set():
                    self._queue_model(backup, train, nf)
                if project_id:
                    step_num = 0
                    try:
                        step_num = int(nf.stem.split("-", 1)[1])
                    except (ValueError, IndexError):
                        pass
                    eff_step = step_num or int(stats_now.get("step", 0))
                    with ckpt_state_lock:
                        inflight_ckpts.add(nf)
                        if eff_step > 0:
                            inflight_steps.add(eff_step)
                    def _done_ckpt(ok: bool, fp=nf, stp=eff_step):
                        give_up = False
                        with ckpt_state_lock:
                            inflight_ckpts.discard(fp)
                            inflight_steps.discard(stp)
                            if ok:
                                seen_ckpts.add(fp)
                                pushed_steps.add(stp)
                                failed_retry_after.pop(fp, None)
                                ckpt_fail_counts.pop(fp, None)
                            else:
                                fails = ckpt_fail_counts.get(fp, 0) + 1
                                ckpt_fail_counts[fp] = fails
                                pushed_steps.discard(stp)
                                if fails >= max_hf_retries:
                                    seen_ckpts.add(fp)
                                    failed_retry_after.pop(fp, None)
                                    give_up = True
                                else:
                                    seen_ckpts.discard(fp)
                                    delay = min(300.0, 30.0 * (2 ** min(fails - 1, 3)))
                                    failed_retry_after[fp] = time.monotonic() + delay
                        if give_up:
                            self.log(f"HF Hub upload gave up after {max_hf_retries} retries for {fp.name}; releasing disk hold.")
                    _submit_hf_ckpt(nf, eff_step, on_result=_done_ckpt)
                else:
                    seen_ckpts.add(nf)
            # Also push updated best.pt weights when no step-*.pt was saved for that step.
            if project_id and best_pt.is_file():
                try:
                    cur_best_mtime = best_pt.stat().st_mtime_ns
                except OSError:
                    cur_best_mtime = uploaded_best_mtime
                with ckpt_state_lock:
                    best_busy = best_inflight
                    best_wait = now_mono < best_retry_after
                if cur_best_mtime != uploaded_best_mtime and not best_busy and (is_final or not best_wait):
                    snap = train / "checkpoints" / f".hf-best-{secrets.token_hex(4)}.pt"
                    try:
                        try:
                            os.link(best_pt, snap)
                        except OSError:
                            shutil.copyfile(best_pt, snap)
                        try:
                            meta = torch.load(snap, weights_only=True, map_location="cpu", mmap=True)
                            best_step = int(meta.get("step") or 0) if isinstance(meta, dict) else 0
                            del meta
                        except Exception as exc:
                            self.log(f"Skipping best.pt HF snapshot temporarily (could not read checkpoint step: {type(exc).__name__}).")
                            with ckpt_state_lock:
                                best_retry_after = time.monotonic() + 30.0
                            snap.unlink(missing_ok=True)
                            return
                        with ckpt_state_lock:
                            already = best_step in pushed_steps or best_step in inflight_steps
                        if best_step > 0 and not already:
                            with ckpt_state_lock:
                                best_inflight = True
                                inflight_steps.add(best_step)
                            def _done_best(ok: bool, stp=best_step, mt=cur_best_mtime):
                                nonlocal uploaded_best_mtime, best_retry_after, best_inflight, best_fail_count
                                with ckpt_state_lock:
                                    best_inflight = False
                                    inflight_steps.discard(stp)
                                    if ok:
                                        pushed_steps.add(stp)
                                        uploaded_best_mtime = max(uploaded_best_mtime, mt)
                                        best_retry_after = 0.0
                                        best_fail_count = 0
                                    else:
                                        pushed_steps.discard(stp)
                                        best_fail_count += 1
                                        if best_fail_count >= max_hf_retries:
                                            uploaded_best_mtime = max(uploaded_best_mtime, mt)
                                            best_retry_after = 0.0
                                        else:
                                            best_retry_after = time.monotonic() + min(300.0, 30.0 * (2 ** min(best_fail_count - 1, 3)))
                            _submit_hf_ckpt(
                                snap, best_step,
                                cleanup_after=True,
                                filename_override="best.pt",
                                on_result=_done_best,
                            )
                        else:
                            if best_step > 0 and best_step in pushed_steps:
                                uploaded_best_mtime = cur_best_mtime
                            snap.unlink(missing_ok=True)
                    except OSError:
                        with ckpt_state_lock:
                            best_retry_after = time.monotonic() + 30.0
                        snap.unlink(missing_ok=True)

        with self.log_file.open("ab") as out:
            proc = subprocess.Popen(cmd,cwd=ROOT,stdout=out,stderr=subprocess.STDOUT,
                                    env=worker_env(world=max(1, world)),start_new_session=os.name=="posix")
            with self._lock:
                self._active_proc = proc
            try:
                while proc.poll() is None:
                    try:
                        proc.wait(timeout=.5)
                    except subprocess.TimeoutExpired:
                        if self.expired():
                            self.stop(reason="lab_timer")
                        if self._stop_event.is_set() and time.monotonic()-getattr(self,"_stop_at",0) > self.c["server"].get("shutdown_grace",90):
                            raise TimeoutError("Stop grace expired. Last save may be incomplete.")
                        if self.budget["end"] and time.monotonic()>=self.budget["end"]:
                            raise TimeoutError("Session deadline exceeded")
                        # Push every newly saved step checkpoint in ascending order (never skip rapid saves).
                        _scan_and_submit(is_final=False)
                # Final scan after worker exit so checkpoints written in the last <0.5s are never missed.
                _scan_and_submit(is_final=True)
                result = read_json(train/"exit_status.json",{})
                cyc_mode = self.c["train"].get("cycles")
                expected = int(result.get("dataset_start_step", 0)) + self.c["train"]["total_steps"]
                bad_total = (result.get("total") != expected) if cyc_mode is None else (result.get("total", 0) < 1)
                bad_done = (result.get("status") == "finished" and cyc_mode != "max" and result.get("step") != result.get("total"))
                if (proc.returncode or result.get("status") not in ("finished","stopped") or bad_total or bad_done):
                    reports = [read_json(train/f"worker_exit_{r}.json", {}) for r in range(max(1, world))]
                    reports = [r for r in reports if r.get("attempt") == self._attempt]
                    transient = (all(r.get("transient") for r in reports) if reports else
                                 proc.returncode in (-9, -15, 137, 143))
                    error = _TransientWorkerExit if transient and not (train/"user_stop").exists() else RuntimeError
                    kinds = ", ".join(sorted({r.get("type", "unknown") for r in reports}))
                    raise error(f"Training exit {proc.returncode} without a clean result ({kinds or 'worker exit'}). See logs.")
                if result.get("stop_reason") == "disk_space":
                    finish_uploads(result)
                    self.log(f"Low disk space. Last committed checkpoint step: {result.get('committed_step')}.")
                    return result
                ckpt = train/"checkpoints"/f"step-{result['step']:09d}.pt"
                if not ckpt.is_file():
                    ckpt = train/"checkpoints"/"last.pt"
                if not ckpt.is_file():
                    raise RuntimeError("No final recovery point")
                self._queue_model(backup,train,ckpt,True)
                with ckpt_state_lock:
                    already_done = (ckpt in seen_ckpts or int(result["step"]) in pushed_steps or ckpt in inflight_ckpts)
                if not already_done:
                    _submit_hf_ckpt(ckpt, int(result["step"]))
                finish_uploads(result)
                return result
            finally:
                _terminate_proc(proc)
                with self._lock:
                    self._active_proc = None

    def _publish_model(self, data_dir, train_dir, step):
        try:
            self._wait_hf_pool(timeout=120.0)
            self.log("Saving final model weights…")
            info = export_final(self.c, data_dir, train_dir, step)
            saved = dict(self.state.get().get("model_exports", {}))
            saved[info["id"]] = info
            pid = self.state.get().get("project_id")
            metrics_done = False
            with self._hf_sync_lock:
                if pid and self.hf.has_credentials() and self.hf.ensure_connected():
                    try:
                        proj = self.projects.get_project(pid)
                        m_file = model_path(self.c, info["id"])
                        specs = self._build_model_specs(proj, train_dir, step)
                        cal_doc = self._read_calibration_doc(train_dir)
                        self.hf.upload_final_model(
                            pid, m_file, model_info=info, specs=specs, calibration=cal_doc,
                            project_meta={
                                "name": (proj or {}).get("name", pid),
                                "image_size": (proj or {}).get("image_size", self.c["data"]["image_size"]),
                                "arch_preset": (proj or {}).get("arch_preset", "t4_dit_v2"),
                                "loss_type": specs.get("loss_type") or (proj or {}).get("loss_type", "sc_hfr_latent"),
                                "model_config": (proj or {}).get("model_config") or dict(self.c["model"]),
                            },
                        )
                        metrics_done = True
                        self._generate_and_archive_metrics(
                            pid, train_dir, step, tag=f"final_step-{int(step):09d}", specs=specs, upload_hf=True,
                        )
                        self.log(f"HF Hub uploaded final model {info['name']} + permanent logs/metrics/graphs.")
                    except Exception as exc:
                        self.log(f"HF Hub final model upload warning: {scrub(str(exc))}")
                if not metrics_done:
                    try:
                        self._generate_and_archive_metrics(
                            pid, train_dir, step,
                            tag=f"final_step-{int(step):09d}",
                            upload_hf=False,
                        )
                    except Exception:
                        pass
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

    def run_post_training_tests(
        self,
        *,
        sample_steps: int | None = None,
        guidance: float | None = None,
        val_images: int | None = None,
        prompt_images: int | None = None,
        kid_images: int | None = None,
    ) -> dict:
        """Start post-training evaluation suite + PNG graph generation + permanent HF Hub archive."""
        with self._lock:
            self._claim()
            if self.is_busy():
                raise RuntimeError("Wait for the active job to finish before running post-training tests.")
            st = self.state.get()
            data_dir = self._data_dir(st)
            train_dir = self._train_dir(st)
            if not train_dir or not (
                list_checkpoints(train_dir)
                or (train_dir / "checkpoints" / "last.pt").is_file()
                or (train_dir / "checkpoints" / "best.pt").is_file()
            ):
                raise RuntimeError("No checkpoint exists yet. Train the model before running post-training tests.")
            if not data_dir or not (data_dir / "manifest.json").is_file():
                raise RuntimeError("Prepared dataset manifest missing for post-training evaluation.")
            eval_cfg = copy.deepcopy(self.c)
            if sample_steps is not None:
                eval_cfg["sample"]["steps"] = int(sample_steps)
            if guidance is not None:
                eval_cfg["sample"]["guidance"] = float(guidance)
            if val_images is not None:
                eval_cfg["score"]["val_images"] = int(val_images)
            if prompt_images is not None:
                eval_cfg["score"]["prompt_accuracy_images"] = int(prompt_images)
            run_kid = True
            if kid_images is not None:
                ki = int(kid_images)
                if ki < 0:
                    raise ValueError("kid_images must be >= 0")
                if ki < 2:
                    run_kid = False
                else:
                    eval_cfg["score"]["kid_images"] = ki
            validate_config(eval_cfg)
            pid = st.get("project_id")
            self._stop_event.clear()
            self._active_kind = "eval"
            self.state.update(eval_running=True, eval_error=None)
            self._active_thread = threading.Thread(
                target=self._run_eval_job,
                args=(eval_cfg, data_dir, train_dir, pid, run_kid),
                daemon=True,
            )
            try:
                self._active_thread.start()
            except BaseException:
                self._active_kind = self._active_thread = None
                self.state.update(eval_running=False)
                raise
            return {"ok": True, "status": "running"}

    def _run_eval_job(self, eval_cfg: dict, data_dir: Path, train_dir: Path, project_id: str | None, run_kid: bool = True) -> None:
        net = text_enc = vae = store = None
        try:
            import torch
            from src.data.shards import ShardStore
            from src.data.worker import RealTextEncoder, RealVAE
            self.log("Running post-training tests (velocity MSE, CQI, L-CQI, retrieval, sharpness, KID, FP32 checks)…")
            manifest = read_json(data_dir / "manifest.json", {}) or {}
            store = ShardStore(data_dir, manifest)
            dev = torch.device("cuda", 0) if torch.cuda.is_available() and not eval_cfg.get("tiny") else torch.device("cpu")
            m = eval_cfg["model"]
            repa_flag = bool(m.get("repa") or float(eval_cfg["train"].get("repa_weight", 0.0)) > 0.0)
            net = build_dit(m, repa=repa_flag).to(dev)
            best_pt = train_dir / "checkpoints" / "best.pt"
            loaded = None
            if best_pt.is_file():
                try:
                    loaded = load_checkpoint(eval_cfg, train_dir, net, net, None, None, manifest["manifest_hash"], path=best_pt)
                except ValueError:
                    loaded = None
            if not loaded or not loaded["path"]:
                loaded = load_checkpoint(eval_cfg, train_dir, net, net, None, None, manifest["manifest_hash"])
            if not loaded["path"]:
                raise RuntimeError("No valid checkpoint found for post-training evaluation.")
            net.eval()
            step = int(loaded["step"])
            sched = loaded.get("scheduler") or {}
            cycle = int(sched.get("cycle", 0))
            param_count = sum(p.numel() for p in net.parameters())
            non_fp32 = [k for k, v in net.state_dict().items() if v.is_floating_point() and v.dtype != torch.float32]
            non_finite = [k for k, v in net.state_dict().items() if v.is_floating_point() and not torch.isfinite(v).all()]

            cpu = torch.device("cpu")
            text_enc = TinyTextEncoder(eval_cfg, dev) if eval_cfg.get("tiny") else RealTextEncoder(eval_cfg, cpu)
            vae = TinyVAE(eval_cfg, dev) if eval_cfg.get("tiny") else RealVAE(eval_cfg, cpu)
            ev = Evaluator(eval_cfg, text_enc, vae, dev, scaling_factor=float(manifest.get("scaling_factor", vae.config.scaling_factor)))
            val_loss = ev.validation_loss(net, store, manifest)
            if self._stop_event.is_set():
                raise InterruptedError("Evaluation paused for system test.")
            kid_val = None
            if run_kid and int(eval_cfg["score"].get("kid_images", 0)) >= 2:
                try:
                    kid_val = ev.kid_score(net, data_dir, manifest)
                except Exception as exc:
                    self.log(f"Post-training KID skipped: {type(exc).__name__}")
            if self._stop_event.is_set():
                raise InterruptedError("Evaluation paused for system test.")
            results_doc = ev.quality_results(
                net, store, data_dir, manifest,
                step=step, cycle=cycle, val_loss=val_loss, kid_val=kid_val,
                best_ema=sched.get("best_ema"),
                kid_score_active=sched.get("best_kid_score") is not None,
            )
            results_doc["tested_at"] = time.time()
            results_doc["checkpoint"] = loaded["path"].name
            checks = [
                {
                    "name": "FP32 Weights",
                    "status": "PASS" if not non_fp32 else "FAIL",
                    "detail": f"{param_count:,} params" if not non_fp32 else f"{len(non_fp32)} non-fp32 tensors",
                },
                {
                    "name": "Finite Weights",
                    "status": "PASS" if not non_finite else "FAIL",
                    "detail": "No NaN/Inf tensors" if not non_finite else f"{len(non_finite)} non-finite tensors",
                },
                {
                    "name": "Velocity MSE",
                    "status": "PASS" if val_loss is not None else "WARN",
                    "detail": f"{val_loss:.5f}" if val_loss is not None else "No validation latents",
                },
                {
                    "name": "CQI / L-CQI",
                    "status": "PASS" if results_doc.get("cqi") is not None else "WARN",
                    "detail": f"CQI={results_doc.get('cqi')}% · L-CQI={results_doc.get('l_cqi')}%",
                },
                {
                    "name": "Prompt Top-1",
                    "status": "PASS" if results_doc.get("prompt_top1_pct") is not None else "WARN",
                    "detail": f"Top-1={results_doc.get('prompt_top1_pct')}% · Real={results_doc.get('real_top1_pct')}%",
                },
                {
                    "name": "Sharpness Ratio",
                    "status": "PASS" if results_doc.get("sharpness_pct") is not None else "WARN",
                    "detail": f"{results_doc.get('sharpness_pct')}% of VAE reference",
                },
            ]
            report = {
                "step": step,
                "cycle": cycle,
                "checkpoint": loaded["path"].name,
                "param_count": param_count,
                "tested_at": time.time(),
                "results": results_doc,
                "checks": checks,
            }
            write_json(train_dir / "eval" / "results.json", results_doc)
            write_json(train_dir / "eval" / "post_test_report.json", report)
            graphs = self._generate_and_archive_metrics(
                project_id, train_dir, step,
                tag=f"post_test_step-{step:09d}",
                post_checks=checks,
                upload_hf=bool(project_id and self.hf.has_credentials()),
            )
            self.state.update(eval_running=False, eval_error=None, last_eval_at=report["tested_at"])
            self.log(
                f"Post-training tests finished (step {step:,}, val={results_doc.get('val_loss')}, "
                f"CQI={results_doc.get('cqi')}%, Top-1={results_doc.get('prompt_top1_pct')}%, "
                f"{len(graphs)} graph PNG(s) generated)."
            )
        except Exception as exc:
            err = scrub(str(exc))
            self.state.update(eval_running=False, eval_error=err)
            self.log(f"Post-training tests failed: {err}")
        finally:
            if store is not None:
                store.close()
            del net, text_enc, vae
            gc.collect()
            try:
                import torch
                if torch.cuda.is_available():
                    torch.cuda.empty_cache()
            except Exception:
                pass
            with self._lock:
                self._active_kind = None
                self._active_thread = None

    def model_download(self, model_id):
        info = model_info(self.c, model_id)
        if not info:
            raise FileNotFoundError("Model unavailable")
        return model_path(self.c, model_id)

    def _run_train_job(self,data_dir,train_dir,force,resume_only=False):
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
                resume_only = bool(resume_only or list_checkpoints(train_dir)
                                   or (train_dir / "checkpoints" / "last.pt").is_file())
                self.c["require_training_checkpoint"] = resume_only
                try:
                    result = self._run_attempt(data_dir,train_dir,force,backup)
                except Exception as exc:
                    failure = exc
                with self._lock:
                    oom = read_json(train_dir/"oom_batch.json",{})
                    if self._active_proc is not None and self._active_proc.poll() is None:
                        self._closing = True
                        raise RuntimeError("Prior trainer is still running. Recovery blocked.") from failure
                    reduced_batch = bool(failure and oom.get("pending_restart") and
                                         oom.get("attempt") in (None, self._attempt))
                    restart = (self._watchdog_restart_train or reduced_batch or
                               isinstance(failure, _TransientWorkerExit))
                    if (train_dir/"user_stop").exists():
                        restart = False
                    if (not failure and result["status"] == "finished" and
                            self.state.get()["stage"] != "failed" and not self.c.get("benchmark")):
                        self.state.update(stop_reason=None, resume_pending=False)
                        self._active_kind = "export"
                        break
                    if failure and self._stop_event.is_set() and self.state.get()["stage"] != "failed":
                        hb = read_json(train_dir / "heartbeats/train-rank0.json", {})
                        if (hb.get("attempt") in (None, self._attempt) and
                                (hb.get("phase") == "checking_data" or str(hb.get("phase", "")).startswith("Checking shards"))):
                            self.state.update(stage="stopped", error=None)
                            self.log("Stopped before training during dataset verification.")
                            return
                    if not restart or self._stop_event.is_set() or self._closing or self.expired():
                        if failure:
                            raise failure
                        st = self.state.get()
                        reason = st.get("stop_reason") or result.get("stop_reason")
                        if result.get("stop_reason") in ("disk_space", "user"):
                            reason = result["stop_reason"]
                        if st["stage"] != "failed":
                            auto = (result["status"] == "stopped" and not st.get("stop_requested")
                                    and reason in ("lab_timer", "shutdown"))
                            self.state.update(stage=result["status"], stop_reason=reason, resume_pending=auto)
                        detail = f" ({reason})" if reason else ""
                        self.log(f"Training {result['status']}{detail} at step {result['step']}/{result['total']}.")
                        return
                    attempts = self.state.get()["restarts"] + int(not self._watchdog_restart_train)
                    if attempts > self.c["server"]["max_worker_restarts"]:
                        raise RuntimeError("Training retry limit exceeded") from failure
                    if reduced_batch:
                        write_json(train_dir/"oom_batch.json",dict(oom,pending_restart=False))
                    delay = min(30, 2 ** min(attempts, 5))
                    why = "stalled heartbeat" if self._watchdog_restart_train else (
                        "GPU memory pressure" if reduced_batch else str(failure))
                    self.state.update(restarts=attempts)
                    self.log(f"Training retry {attempts} in {delay}s after {why}. Will load the latest compatible checkpoint.")
                self._stop_event.wait(delay)
                with self._lock:
                    if self._stop_event.is_set() or self._closing or self.expired() or (train_dir/"user_stop").exists():
                        self.state.update(stage="stopped")
                        return
                    for marker in ("cancel", "sigterm"):
                        (train_dir/marker).unlink(missing_ok=True)
                    self._new_attempt()
            self._publish_model(data_dir, train_dir, result["step"])
        except Exception as exc:
            self.state.update(stage="failed",error=str(exc),resume_pending=False)
            self.log(f"Training failed: {exc}")
        finally:
            with self._lock:
                self.c.pop("require_training_checkpoint", None)
                self._active_kind = self._active_thread = None
                self._watchdog_restart_train = False

    def stop(self,kind=None,attempt=None,*,reason="user"):
        with self._lock:
            if self._active_kind == "diagnostics":
                if kind in (None, "diagnostics"):
                    self.stop_diagnostics()
                return
            if self._diag_waiting and kind in (None, "diagnostics"):
                self.stop_diagnostics()
                if kind == "diagnostics":
                    return
            if self._confirming and self._active_kind is None and kind in (None, "prepare", "train"):
                self._cancel_confirm.set()
                self.log("Input check cancellation requested.")
                return
            if self._active_kind in (None,"export") or (kind and kind!=self._active_kind) or (attempt and attempt!=self._attempt):
                return
            if self._stop_event.is_set():
                # An explicit stop wins even if a timed pause is already saving.
                if reason != "user" or not self.state.get().get("resume_pending"):
                    return
            else:
                self._stop_event.set()
                self._stop_at = time.monotonic()
            automatic = self._active_kind == "train" and reason in ("lab_timer", "shutdown")
            st = self.state.update(stop_requested=not automatic, train_when_ready=False,
                                   stop_reason=reason, resume_pending=automatic)
            folder = self._data_dir(st) if self._active_kind=="prepare" else self._train_dir(st)
            if folder and folder.is_dir():
                if not automatic:
                    (folder/"user_stop").touch()
                (folder/"stop").touch()
            cause = {"lab_timer": "Configured lab timer reached", "shutdown": "Backend shutting down"}
            self.log(cause.get(reason, "Manual stop requested") + ". Waiting for a safe boundary.")

    def _load_latest_diag_state(self) -> dict[str, Any]:
        latest = read_json(self._diag_dir / "latest.json", None) if self._diag_dir.is_dir() else None
        if isinstance(latest, dict) and latest.get("run_id"):
            latest = dict(latest)
            latest["running"] = False
            if latest.get("phase") not in ("done", "cancelled", "failed"):
                latest["phase"] = "done"
            return latest
        return {
            "running": False,
            "phase": "idle",
            "done": 0,
            "total": 0,
            "current_check": None,
            "run_id": None,
            "started_at": None,
            "finished_at": None,
            "paused_job": None,
            "counts": None,
            "checks": [],
            "logs": [],
            "bundle_ready": False,
            "bundle_name": None,
            "bundle_size": 0,
            "error": None,
        }

    def _diag_summary(self) -> dict[str, Any]:
        with self._lock:
            ds = self._diag_state
            from src.train.system_test import FIDELITY_PROTOCOL
            stages = []
            if ds.get("running") and ds.get("preset") in ("fidelity", "arch_arena", "backward_test"):
                key = "arch_arena" if ds.get("preset") == "backward_test" else ds.get("preset")
                trial = (ds.get("telemetry") or {}).get(key) or {}
                cases = {c["id"]: c for c in trial.get("cases") or []}
                done = {row["id"] for row in trial.get("rows") or []}
                slots = trial.get("live_slots") or {"0": trial.get("live") or {}}
                for slot, live in slots.items():
                    sid = live.get("id")
                    if sid in cases and sid not in done:
                        stages.append(dict(cases[sid], slot=int(slot), last=len(done)+1 == len(cases),
                                           saving=bool(live.get("saving") or live.get("stop")),
                                           ending=sid in ds.get("ending_stage_ids", ())))
            return {
                "running": bool(ds.get("running")),
                "fidelity_protocol": FIDELITY_PROTOCOL,
                "fidelity_stage": stages[0] if stages else None,
                "active_stages": stages,
                "phase": ds.get("phase") or "idle",
                "done": int(ds.get("done") or 0),
                "total": int(ds.get("total") or 0),
                "current_check": ds.get("current_check"),
                "run_id": ds.get("run_id"),
                "preset": ds.get("preset"),
                "started_at": ds.get("started_at"),
                "finished_at": ds.get("finished_at"),
                "paused_job": copy.deepcopy(ds.get("paused_job")),
                "counts": copy.deepcopy(ds.get("counts")),
                "checks_count": len(ds.get("checks") or []),
                "bundle_ready": bool(ds.get("bundle_ready")),
                "bundle_name": ds.get("bundle_name"),
                "bundle_size": int(ds.get("bundle_size") or 0),
                "error": ds.get("error"),
            }

    def _list_diag_runs(self) -> list[dict[str, Any]]:
        if not self._diag_dir.is_dir():
            return []
        runs = []
        cache = {}
        for d in sorted(self._diag_dir.iterdir(), key=lambda p: p.name, reverse=True):
            if not d.is_dir() or not d.name.startswith("diag-"):
                continue
            path, bp = d / "report.json", d / "bundle.zip"
            try:
                info = path.stat()
                size = bp.stat().st_size if bp.is_file() else None
            except OSError:
                continue
            key = (d.name, info.st_mtime_ns, info.st_size, size)
            cached = self._diag_history_cache.get(key)
            if cached is not None:
                runs.append(cached)
                cache[key] = cached
                if len(runs) == 5:
                    break
                continue
            rep = read_json(path, None)
            if isinstance(rep, dict):
                runs.append({
                    "run_id": d.name,
                    "preset": (rep.get("options") or {}).get("preset"),
                    "started_at": rep.get("started_at"),
                    "finished_at": rep.get("finished_at"),
                    "duration_s": rep.get("duration_s"),
                    "counts": rep.get("counts"),
                    "cancelled": bool(rep.get("cancelled")),
                    "bundle_ready": size is not None,
                    "bundle_size": size or 0,
                    "bundle_name": rep.get("bundle_name") or f"lab-diagnostics-{d.name}.zip",
                })
                cache[key] = runs[-1]
                if len(runs) == 5:
                    break
        self._diag_history_cache = cache
        return copy.deepcopy(runs)

    def _prune_old_diag_runs(self, keep: int = 5) -> None:
        if not self._diag_dir.is_dir():
            return
        active_id = self._diag_state.get("run_id") if self._diag_state.get("running") else None
        # Only count completed runs with report.json so failed/empty dirs cannot evict valid history.
        valid_dirs = sorted(
            [
                p for p in self._diag_dir.iterdir()
                if p.is_dir() and p.name.startswith("diag-") and p.name != active_id and (p / "report.json").is_file()
            ],
            key=lambda p: p.name,
            reverse=True,
        )
        for old in valid_dirs[keep:]:
            shutil.rmtree(old, ignore_errors=True)

    def get_diagnostics(self, run_id: str | None = None) -> dict[str, Any]:
        import re
        if run_id:
            if not re.fullmatch(r"[A-Za-z0-9_-]{1,64}", run_id):
                raise ValueError("Invalid diagnostic run ID.")
            target = (self._diag_dir / run_id).resolve()
            if not target.is_relative_to(self._diag_dir.resolve()) or not target.is_dir():
                raise FileNotFoundError("Diagnostic run not found.")
            rep = read_json(target / "report.json", {}) or {}
            log_fp = target / "test_runner.log"
            logs = log_fp.read_text(encoding="utf-8", errors="replace").splitlines()[-250:] if log_fp.is_file() else []
            smi_fp = target / "gpu_nvidia_smi.txt"
            smi = smi_fp.read_text(encoding="utf-8", errors="replace")[:8000] if smi_fp.is_file() else ""
            sum_fp = target / "summary.md"
            summary_md = sum_fp.read_text(encoding="utf-8", errors="replace") if sum_fp.is_file() else ""
            bp = target / "bundle.zip"
            return {
                "running": False,
                "phase": "cancelled" if rep.get("cancelled") else "done",
                "done": len(rep.get("checks") or []),
                "total": len(rep.get("checks") or []),
                "current_check": "complete",
                "run_id": run_id,
                "preset": (rep.get("options") or {}).get("preset"),
                "started_at": rep.get("started_at"),
                "finished_at": rep.get("finished_at"),
                "duration_s": rep.get("duration_s"),
                "paused_job": rep.get("paused_job"),
                "counts": rep.get("counts"),
                "rankings": rep.get("rankings") or {},
                "charts": rep.get("charts") or [],
                "checks": rep.get("checks") or [],
                "telemetry": rep.get("telemetry") or {},
                "logs": logs,
                "nvidia_smi": smi,
                "summary_md": summary_md,
                "bundle_ready": bp.is_file(),
                "bundle_name": rep.get("bundle_name") or f"lab-diagnostics-{run_id}.zip",
                "bundle_size": bp.stat().st_size if bp.is_file() else 0,
                "error": None,
                "runs": self._list_diag_runs(),
            }
        with self._lock:
            ds = copy.deepcopy(self._diag_state)
        from src.train.system_test import FIDELITY_PROTOCOL, PRESETS
        ds["fidelity_protocol"] = FIDELITY_PROTOCOL
        rid = ds.get("run_id")
        if rid and not ds.get("running"):
            if not re.fullmatch(r"[A-Za-z0-9_-]{1,64}", str(rid)):
                rid = None
                ds["run_id"] = None
        if rid and not ds.get("running"):
            target = (self._diag_dir / rid)
            rep = read_json(target / "report.json", None)
            if isinstance(rep, dict):
                ds["telemetry"] = rep.get("telemetry") or {}
                ds["rankings"] = rep.get("rankings") or ds.get("rankings") or {}
                ds["charts"] = rep.get("charts") or []
                ds["preset"] = (rep.get("options") or {}).get("preset") or ds.get("preset")
                ds["duration_s"] = rep.get("duration_s")
                ds["checks"] = rep.get("checks") or ds.get("checks") or []
                ds["counts"] = rep.get("counts") or ds.get("counts")
                log_fp = target / "test_runner.log"
                if log_fp.is_file():
                    ds["logs"] = log_fp.read_text(encoding="utf-8", errors="replace").splitlines()[-250:]
                smi_fp = target / "gpu_nvidia_smi.txt"
                ds["nvidia_smi"] = smi_fp.read_text(encoding="utf-8", errors="replace")[:8000] if smi_fp.is_file() else ""
                sum_fp = target / "summary.md"
                ds["summary_md"] = sum_fp.read_text(encoding="utf-8", errors="replace") if sum_fp.is_file() else ""
                bp = target / "bundle.zip"
                ds["bundle_ready"] = bp.is_file()
                ds["bundle_name"] = rep.get("bundle_name") or f"lab-diagnostics-{rid}.zip"
                ds["bundle_size"] = bp.stat().st_size if bp.is_file() else 0
        ds["runs"] = self._list_diag_runs()
        ds["presets"] = {k: {"label": v["label"], "desc": v["desc"], **{f: v[f] for f in ("mode", "include_ddp", "include_gpu_bench", "include_pipeline", "include_compile", "include_research", "include_generation")}} for k, v in PRESETS.items()}
        return ds

    def diagnostics_chart_path(self, filename: str, run_id: str | None = None) -> Path:
        import re
        if not re.fullmatch(r"[a-z0-9_]+\.png", filename or ""):
            raise ValueError("Invalid chart filename.")
        if run_id and not re.fullmatch(r"[A-Za-z0-9_-]{1,64}", run_id):
            raise ValueError("Invalid diagnostic run ID.")
        with self._lock:
            rid = run_id or self._diag_state.get("run_id")
        if not rid:
            raise FileNotFoundError("No diagnostic report yet.")
        target = (self._diag_dir / rid / filename).resolve()
        if not target.is_relative_to(self._diag_dir.resolve()) or not target.is_file():
            raise FileNotFoundError("Chart not found.")
        return target

    def diagnostics_download_path(self, fmt: str = "zip", run_id: str | None = None) -> tuple[Path, str, str]:
        import re
        fmt = (fmt or "zip").lower()
        if fmt not in ("zip", "txt", "json"):
            raise ValueError("Unsupported diagnostic download format.")
        if run_id and not re.fullmatch(r"[A-Za-z0-9_-]{1,64}", run_id):
            raise ValueError("Invalid diagnostic run ID.")
        with self._lock:
            rid = run_id or self._diag_state.get("run_id")
        if not rid:
            raise FileNotFoundError("No completed diagnostic report available yet.")
        target = (self._diag_dir / rid).resolve()
        if not target.is_relative_to(self._diag_dir.resolve()) or not target.is_dir():
            raise FileNotFoundError("Diagnostic run not found.")
        if fmt == "zip":
            fp = target / "bundle.zip"
            media = "application/zip"
            out_name = f"lab-diagnostics-{rid}.zip"
        elif fmt == "txt":
            fp = target / "summary.md"
            media = "text/plain; charset=utf-8"
            out_name = f"lab-diagnostics-{rid}-summary.txt"
        else:
            fp = target / "report.json"
            media = "application/json"
            out_name = f"lab-diagnostics-{rid}.json"
        if fp.is_symlink() or not fp.resolve().is_relative_to(target):
            raise FileNotFoundError("Diagnostic file not found.")
        return fp, out_name, media

    def start_diagnostics(self, options: dict[str, Any] | None = None) -> dict[str, Any]:
        from src.train.system_test import options_from_preset
        raw = dict(options or {})
        preset = str(raw.get("preset") or "all")
        opts = options_from_preset(preset, raw)
        trial_source = None
        if opts.preset in ("fidelity", "arch_arena", "backward_test"):
            if not raw.get("trial_source"):
                raise ValueError("Select a scanned dataset for this test.")
            trial_source = self.catalog.selected([raw["trial_source"]])[0]
            min_imgs = opts.bw_photos if opts.preset == "backward_test" else (opts.arena_photos if opts.preset == "arch_arena" else 2)
            if trial_source.get("images", 0) < min_imgs:
                raise ValueError(f"Choose a dataset with at least {min_imgs} images.")
            import torch
            if not torch.cuda.is_available() or self.c.get("tiny"):
                raise ValueError("This experiment needs one CUDA GPU and real images.")
        with self._lock:
            self._claim()
            if self._active_kind == "diagnostics" or self._diag_waiting or self._diag_thread is not None:
                raise RuntimeError("System test is already running.")
            prev_kind = self._active_kind
            prev_thread = self._active_thread
            st = self.state.get()
            paused_job = None
            if prev_kind in ("train", "prepare", "eval", "export") or self._generating:
                ds_ids = list(st.get("datasets") or [])
                if not ds_ids and self.plan and isinstance(self.plan.get("sources"), list):
                    ds_ids = [s.get("id") for s in self.plan["sources"] if isinstance(s, dict) and s.get("id")]
                train_dir = self._train_dir(st)
                stats_doc = read_json(train_dir / "stats.json", {}) if train_dir else {}
                paused_job = {
                    "kind": prev_kind or "generate",
                    "datasets": ds_ids,
                    "selection": (self.plan or {}).get("id"),
                    "image_size": st.get("image_size") or self.c["data"]["image_size"],
                    "project_id": st.get("project_id"),
                    "train_when_ready": bool(st.get("train_when_ready")),
                    "force": bool(st.get("force")),
                    "cycles": self.c["train"].get("cycles"),
                    "step": int((stats_doc or {}).get("step") or 0),
                    "paused_at": time.time(),
                    "resumable": prev_kind in ("train", "prepare") and bool(ds_ids),
                }
            # Cancel any queued/in-flight generation requests immediately.
            with self._prompt_lock:
                for _tok, (_ts, ev) in list(self._pending_requests.items()):
                    ev.set()
            if prev_kind in ("train", "prepare", "eval"):
                self._stop_event.set()
                self._stop_at = time.monotonic()
                if prev_kind in ("train", "prepare"):
                    self.state.update(stop_requested=True, train_when_ready=False)
                    folder = self._data_dir(st) if prev_kind == "prepare" else self._train_dir(st)
                    if folder and folder.is_dir():
                        for name in ("user_stop", "stop"):
                            (folder / name).touch()
            run_id = time.strftime("diag-%Y%m%d-%H%M%S") + "-" + secrets.token_hex(2)
            self._diag_stop.clear()
            self._diag_waiting = True
            self._diag_state = {
                "running": True,
                "phase": "pausing" if paused_job else "starting",
                "done": 0,
                "total": (
                    7 + int(opts.fidelity_160)
                    if opts.preset == "fidelity"
                    else (5 if opts.preset == "backward_test" else (3 + len(opts.arena_archs) * ({2: 2, 4: 3, 10: 4}.get(opts.arena_photos, 2)) if opts.preset == "arch_arena" else 12))
                ),
                "current_check": (f"Pausing active {paused_job['kind']} task safely…" if paused_job else "Initializing diagnostics…"),
                "run_id": run_id,
                "preset": opts.preset,
                "started_at": time.time(),
                "finished_at": None,
                "paused_job": paused_job,
                "counts": None,
                "rankings": {},
                "charts": [],
                "checks": [],
                "logs": [f"{time.strftime('%H:%M:%S')}  Test requested (preset={opts.preset}, mode={opts.mode})" + (f" — pausing active '{paused_job['kind']}' task first." if paused_job else ".")],
                "bundle_ready": False,
                "bundle_name": None,
                "bundle_size": 0,
                "error": None,
            }
            self.log(
                f"System test queued ({run_id}, mode={opts.mode})"
                + (f"; pausing active '{paused_job['kind']}' task safely first." if paused_job else ".")
            )
            self._diag_thread = threading.Thread(
                target=self._run_diagnostics_job,
                args=(run_id, opts, prev_kind, prev_thread, paused_job, trial_source),
                name="system-test",
                daemon=True,
            )
            try:
                self._diag_thread.start()
            except BaseException as exc:
                self._diag_waiting = False
                self._diag_thread = None
                self._diag_state.update(running=False, phase="failed", error=f"{type(exc).__name__}: {exc}")
                raise
            return {"ok": True, "status": self._diag_state["phase"], "run_id": run_id, "paused_job": paused_job}

    def end_fidelity_stage(self, run_id: str, stage_id: str) -> dict[str, Any]:
        """A delayed or duplicate request cannot end the next stage or another run."""
        with self._lock:
            ds = self._diag_state
            preset_key = ds.get("preset")
            if preset_key not in ("fidelity", "arch_arena", "backward_test"):
                raise RuntimeError("Stage stop is only supported for Fidelity, Neural Network Arena, or Backward Pass Test.")
            tel_key = "arch_arena" if preset_key == "backward_test" else preset_key
            trial = (ds.get("telemetry") or {}).get(tel_key) or {}
            live_slots = trial.get("live_slots") or ({"0": trial["live"]} if trial.get("live") else {})
            active_match = next(
                (st_s for st_s in live_slots.values() if isinstance(st_s, dict) and st_s.get("id") == stage_id),
                None,
            )
            if (not ds.get("running") or self._diag_stop.is_set() or ds.get("run_id") != run_id
                    or active_match is None
                    or active_match.get("saving")
                    or any(row["id"] == stage_id for row in trial.get("rows", []))):
                raise RuntimeError("That stage is no longer training. Check the current stage before trying again.")
            for runner in list(self._diag_runner_ref):
                if runner.run_id != run_id or runner.options.preset != preset_key:
                    continue
                advance = runner.fidelity_advance
                if advance is None:
                    break
                if stage_id not in ds.setdefault("ending_stage_ids", []):
                    try:
                        advance(stage_id)
                    except OSError as exc:
                        raise RuntimeError("Could not signal the current stage. Retry if it is still running.") from exc
                    ds["ending_stage_ids"].append(stage_id)
                return {"ok": True, "run_id": run_id, "stage_id": stage_id}
        raise RuntimeError("The stage worker has already finished.")

    def stop_diagnostics(self) -> dict[str, Any]:
        self._diag_stop.set()
        for r in list(self._diag_runner_ref):
            procs = list(getattr(r, "active_procs", None) or [])
            single = getattr(r, "active_proc", None)
            if single is not None and single not in procs:
                procs.append(single)
            for proc in procs:
                try:
                    _terminate_proc(proc, grace_s=3)
                except Exception:
                    pass
        with self._lock:
            if self._diag_state.get("running"):
                self._diag_state["current_check"] = "Cancelling…"
                self._diag_state["phase"] = "cancelling"
        self.log("System test cancellation requested.")
        return {"ok": True}

    def dismiss_diag_paused(self) -> dict[str, Any]:
        with self._lock:
            self._diag_state["paused_job"] = None
            latest = read_json(self._diag_dir / "latest.json", None)
            if isinstance(latest, dict):
                latest["paused_job"] = None
                write_json(self._diag_dir / "latest.json", latest)
        return {"ok": True}

    def resume_after_diagnostics(self) -> dict[str, Any]:
        with self._lock:
            if self._diag_state.get("running") or self._diag_waiting:
                raise RuntimeError("Wait for the system test to finish before resuming.")
            pj = copy.deepcopy(self._diag_state.get("paused_job"))
        if not pj or not pj.get("resumable"):
            raise RuntimeError("No paused training or preparation job to resume.")
        kind = pj["kind"]
        ds_ids = list(pj.get("datasets") or [])
        selection = pj.get("selection")
        img_size = pj.get("image_size")
        if kind == "prepare":
            res = self.start_prepare(ds_ids, train_when_ready=bool(pj.get("train_when_ready")), selection=selection, image_size=img_size)
        else:
            prev_cycles = pj.get("cycles")
            if prev_cycles is not None:
                self.c["train"]["cycles"] = prev_cycles
            res = self.start_train(ds_ids, selection=selection, image_size=img_size, force=bool(pj.get("force")))
        # Only dismiss paused_job metadata AFTER restart succeeds so errors never drop the banner!
        self.dismiss_diag_paused()
        return res

    def _run_diagnostics_job(
        self,
        run_id: str,
        opts,
        prev_kind: str | None,
        prev_thread: threading.Thread | None,
        paused_job: dict[str, Any] | None,
        trial_source: dict[str, Any] | None = None,
    ) -> None:
        from src.train.system_test import run_system_diagnostics
        auto_resume_now = False
        try:
            # 1. Wait cleanly for any paused task to release the GPUs.
            if prev_thread is not None and prev_thread.is_alive():
                grace = 90.0 if prev_kind in ("train", "export") else 60.0
                prev_thread.join(timeout=grace)
                if prev_thread.is_alive():
                    with self._lock:
                        procs = [self._active_proc, self._stage_proc, *self._prep_procs]
                    for p in procs:
                        if p is not None and p.poll() is None:
                            try:
                                _terminate_proc(p, grace_s=5)
                            except Exception:
                                pass
                    prev_thread.join(timeout=15.0)
                    if prev_thread.is_alive():
                        raise RuntimeError(f"Previous '{prev_kind}' task did not stop within grace timeout; refusing to touch busy GPUs.")

            # Wait briefly for any in-flight generate/confirm call to finish.
            wait_end = time.monotonic() + 30.0
            while time.monotonic() < wait_end:
                with self._lock:
                    if not self._generating and not self._confirming and self._active_kind is None:
                        break
                if self._diag_stop.is_set() or self._closing:
                    break
                time.sleep(0.2)

            with self._lock:
                if self._diag_stop.is_set() or self._closing:
                    self._diag_waiting = False
                    self._diag_state.update(
                        running=False, phase="cancelled", current_check="cancelled",
                        finished_at=time.time(),
                    )
                    return
                if self._active_kind is not None or self._generating or self._confirming:
                    owner = self._active_kind or ("generation" if self._generating else "confirmation")
                    raise RuntimeError(f"Cannot start test while '{owner}' still owns the GPUs.")
                self._stop_event.clear()
                self._diag_waiting = False
                self._active_kind = "diagnostics"
                self._diag_state["phase"] = "running"
                self._diag_state["current_check"] = "Starting diagnostic checks…"

            gc.collect()
            try:
                import torch
                if torch.cuda.is_available():
                    torch.cuda.empty_cache()
            except Exception:
                pass

            # Snapshot integration statuses (booleans/masked only — ZERO secret values!).
            mg = self.hf.public_status()
            kg = self.kaggle_guard.public_status()
            sd = kg.get("secret_diag") or {}
            with self.catalog.lock:
                rows = list(self.catalog.rows.values())
            cat_summary = {
                "total": len(rows),
                "ready": sum(1 for r in rows if r.get("state") == "ready"),
                "scanning": sum(1 for r in rows if r.get("state") == "scanning"),
                "failed": sum(1 for r in rows if r.get("state") == "failed"),
            }
            ds_ids = list((paused_job or {}).get("datasets") or self.state.get().get("datasets") or [])
            ctx = {
                "trial_source": trial_source,
                "paused_job": paused_job,
                "dataset_ids": ds_ids,
                "integrations": {
                    "hf": {
                        "connected": bool(mg.get("connected")),
                        "configured": bool(mg.get("configured")),
                        "manual_active": bool(mg.get("manual_active")),
                        "repo_id": mg.get("repo_id"),
                        "keep_versions": mg.get("keep_versions"),
                        "free_label": (mg.get("storage") or {}).get("free_label"),
                        "total_label": (mg.get("storage") or {}).get("total_label"),
                        "pending_uploads": mg.get("pending_uploads"),
                        "last_error": mg.get("error"),
                    },
                    "kaggle_guard": {
                        "api_configured": bool(kg.get("api_configured")),
                        "api_verified": bool(kg.get("api_verified")),
                        "auto_resume_enabled": bool(kg.get("auto_resume_enabled")),
                        "rate_limit_retry_in": sd.get("retry_in") or 0,
                        "secret_labels": sd.get("labels") or {},
                        "startup_only": bool(sd.get("startup_only")),
                        "session_remaining_s": self.monitor.snapshot().get("session_remaining_s"),
                    },
                    "catalog": cat_summary,
                },
            }

            def _on_progress(prog: dict[str, Any]) -> None:
                with self._lock:
                    self._diag_state.update(
                        phase=prog["phase"],
                        current_check=prog["current_check"],
                        done=prog["done"],
                        total=prog["total"],
                        checks=prog["checks"],
                        logs=prog["logs"],
                        rankings=prog.get("rankings") or {},
                        charts=prog.get("charts") or [],
                    )
                    if prog.get("fidelity"):
                        self._diag_state["telemetry"] = {"fidelity": prog["fidelity"]}
                    elif prog.get("arch_arena"):
                        self._diag_state["telemetry"] = {"arch_arena": prog["arch_arena"]}

            out_dir = self._diag_dir / run_id
            rep = run_system_diagnostics(
                copy.deepcopy(self.c),
                out_dir,
                run_id=run_id,
                options=opts,
                cancel_event=self._diag_stop,
                progress_cb=_on_progress,
                context=ctx,
                runner_ref=self._diag_runner_ref,
            )
            self._prune_old_diag_runs(keep=5)
            final_phase = "cancelled" if rep.get("cancelled") else "done"
            with self._lock:
                self._diag_state.update(
                    running=False,
                    phase=final_phase,
                    current_check="complete",
                    done=len(rep.get("checks") or []),
                    total=len(rep.get("checks") or []),
                    finished_at=rep.get("finished_at"),
                    counts=rep.get("counts"),
                    rankings=rep.get("rankings") or {},
                    telemetry=rep.get("telemetry") or {},
                    charts=rep.get("charts") or [],
                    checks=rep.get("checks") or [],
                    bundle_ready=bool(rep.get("bundle_size")),
                    bundle_name=rep.get("bundle_name"),
                    bundle_size=int(rep.get("bundle_size") or 0),
                    error=None,
                    ending_stage_ids=[],
                )
                latest_doc = {
                    k: self._diag_state.get(k)
                    for k in (
                        "run_id", "preset", "phase", "started_at", "finished_at", "paused_job",
                        "counts", "rankings", "charts", "bundle_ready", "bundle_name", "bundle_size", "error",
                    )
                }
            write_json(self._diag_dir / "latest.json", latest_doc)
            c = rep.get("counts") or {}
            self.log(
                f"System test complete ({run_id}): {c.get('PASS', 0)} PASS, {c.get('WARN', 0)} WARN, "
                f"{c.get('FAIL', 0)} FAIL, {c.get('SKIP', 0)} SKIP. Downloadable bundle ready."
            )
            auto_resume_now = (
                bool(opts.auto_resume)
                and not rep.get("cancelled")
                and not self._closing
                and bool(paused_job and paused_job.get("resumable"))
            )
        except Exception as exc:
            err = scrub(str(exc))
            with self._lock:
                self._diag_state.update(
                    running=False,
                    phase="failed",
                    current_check="failed",
                    finished_at=time.time(),
                    error=err,
                    ending_stage_ids=[],
                )
                fail_doc = {
                    k: self._diag_state.get(k)
                    for k in (
                        "run_id", "preset", "phase", "started_at", "finished_at", "paused_job",
                        "counts", "bundle_ready", "bundle_name", "bundle_size", "error",
                    )
                }
            write_json(self._diag_dir / "latest.json", fail_doc)
            self.log(f"System test failed: {err}")
        finally:
            with self._lock:
                self._diag_waiting = False
                if self._active_kind == "diagnostics":
                    self._active_kind = None
                self._diag_thread = None
        if auto_resume_now:
            try:
                self.log(f"Auto-resuming previous '{paused_job['kind']}' job after system test…")
                self.resume_after_diagnostics()
            except Exception as exc:
                self.log(f"Auto-resume after test failed: {scrub(str(exc))}")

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
            if request_id is not None and not re.fullmatch(r"[A-Za-z0-9_-]{1,64}", str(request_id)):
                raise ValueError("Invalid request_id.")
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
        with self._cache_lock:
            cached = self._status_cache.get(path)
            if cached and cached[0] == stamp:
                return cached[1]
        doc = read_json(path)
        if not isinstance(doc,dict):
            return {}
        with self._cache_lock:
            if len(self._status_cache)>512:
                self._status_cache.clear()
            self._status_cache[path] = (stamp,doc)
        return doc

    def _read_logs_cursor(self, cursor: int) -> tuple[list[str], int]:
        if not self.log_file.is_file():
            return [], 0
        active_kind = self._get_active_kind()
        with self._log_lock, self.log_file.open("rb") as fh:
            fh.seek(0, 2)
            size = fh.tell()
            reset = not (0 < cursor <= size)
            start = max(0, size - 32000) if reset else cursor
            fh.seek(start)
            raw = fh.read(64000)
            if reset and start > 0:
                nl = raw.find(b"\n")
                if nl >= 0:
                    start += nl + 1
                    raw = raw[nl + 1:]
                else:
                    return [], start
            if raw and not raw.endswith(b"\n") and (active_kind or len(raw) == 64000):
                cut = raw.rfind(b"\n")
                if cut >= 0:
                    raw = raw[: cut + 1]
                elif active_kind:
                    return [], start
            return raw.decode("utf8", errors="replace").splitlines(), start + len(raw)

    def status(self, session_id: str, *, cursor: int | None = None, seen: str | None = None, charts: str | None = None) -> dict[str, Any]:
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
        if latest_ckpt is None and ckpt_dir:
            for fallback_name in ("last.pt", "best.pt"):
                cand = ckpt_dir / fallback_name
                if cand.is_file():
                    latest_ckpt = cand
                    break
        results_doc = self._cached(train_dir / "eval" / "results.json") if train_dir else {}
        post_test_doc = self._cached(train_dir / "eval" / "post_test_report.json") if train_dir else {}
        graphs_list = self.list_graphs()
        prep = dict(st.get("prep", {}))
        has_dino = bool(self.c.get("dino", {}).get("cache_features") or self.c["train"].get("repa_weight", 0) > 0)
        prep.setdefault("counts", {"found": 0, "rejected": 0, "cleaned": 0, "captioned": 0, "encoded": 0})
        prep["cpus"] = worker_cpu_count()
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
        bn = self.monitor.bottleneck(
            hw["gpu"],
            data_wait,
            hw["cpu_pct"],
            hw["free_gb"],
            st.get("stage", ""),
            gpu_mem_util=hw["gpu_mem_util"],
            gpu_power_w=hw["gpu_power_w"],
            gpu_throttle=hw["gpu_throttle"],
        )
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
        elif bk_backend == "working" and bk_compat.get("state") in ("ready", "idle", None):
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
                vals_h = raw_h.get("val", [])
                kids_h = raw_h.get("kid", [])
                lrs_h = raw_h.get("lr", [])
                ips_h = raw_h.get("images_per_sec", [])
                gn_h = raw_h.get("grad_norm", [])
                dw_h = raw_h.get("data_wait_pct", [])
                history_rows = [
                    {
                        "step": steps_h[i],
                        "loss": losses_h[i] if i < len(losses_h) else None,
                        "clip": clips_h[i] if i < len(clips_h) else None,
                        "val": vals_h[i] if i < len(vals_h) else None,
                        "kid": kids_h[i] if i < len(kids_h) else None,
                        "lr": lrs_h[i] if i < len(lrs_h) else None,
                        "images_per_sec": ips_h[i] if i < len(ips_h) else None,
                        "grad_norm": gn_h[i] if i < len(gn_h) else None,
                        "data_wait_pct": dw_h[i] if i < len(dw_h) else None,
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
            best_pt_step = None
            has_best_candidate = any(
                v.get("filename") == "best.pt" and local.get("best.pt", -1) == v.get("size_bytes")
                for v in proj_versions
            )
            best_pt_file = folder / "best.pt"
            if has_best_candidate and best_pt_file.is_file() and not best_pt_file.is_symlink():
                try:
                    bst = best_pt_file.stat()
                    sig = (int(bst.st_ino), int(bst.st_mtime_ns), int(bst.st_size))
                    ckey = str(best_pt_file)
                    hit = self._best_step_cache.get(ckey)
                    if hit is not None and hit[0] == sig:
                        best_pt_step = hit[1]
                    else:
                        best_pt_step = _read_checkpoint_step(best_pt_file)
                        self._best_step_cache[ckey] = (sig, best_pt_step)
                except Exception:
                    best_pt_step = None
            for version in proj_versions:
                fn = version.get("filename")
                avail = local.get(fn, -1) == version.get("size_bytes")
                if avail and fn == "best.pt" and best_pt_step is not None and int(version.get("step") or 0) != best_pt_step:
                    avail = False
                version["available"] = avail
        hf_pub = self.hf.public_status()
        with self._lock:
            hf_queued = self._hf_queued
            hf_pub["startup_retention_scan_done"] = bool(self._startup_retention_scan_done and self._hf_scan_repo == hf_pub.get("repo_id"))
            hf_pub["project_scan"] = dict(self._hf_project_scan) if hf_pub.get("connected") else {"state": "disconnected"}
            hf_pub["last_local_retention_scan"] = dict(self._last_local_retention_scan) if self._last_local_retention_scan else None
        hf_pub["sync_busy"] = self._hf_sync_lock.locked() or hf_queued > 0 or hf_pub.get("pending_uploads", 0) > 0
        hf_pub["version_count"] = len(proj_versions)
        latest_available = next((v for v in proj_versions if v.get("available") or v.get("hf_file_id")), None)
        hf_pub["latest_version"] = latest_available["label"] if latest_available else None
        hf_pub["latest_step"] = latest_available["step"] if latest_available else 0
        # Local registration happens before upload, including when HF is disconnected.
        synced = next((v for v in proj_versions if v.get("hf_file_id")), None)
        hf_pub["last_synced_version"] = synced["label"] if synced else None
        hf_pub["last_synced_step"] = synced["step"] if synced else None
        kg_pub = self.kaggle_guard.public_status()
        return {
            "run_id": st.get("train_run_id"), "data_run_id": st.get("data_run_id"),
            "project": active_proj, "projects": proj_listing, "versions": proj_versions,
            "hf": hf_pub, "kaggle_guard": kg_pub,
            "kaggle": self._kaggle, "models": models, "export_error": st.get("export_error"),
            "completed_step": st.get("completed_step"), "final_model_id": st.get("final_model_id"),
            "attempt": self._attempt, "stop_requested": st.get("stop_requested",False),
            "stop_reason": st.get("stop_reason"), "resume_pending": bool(st.get("resume_pending")),
            "backups": {"data":self._data_backup.info() if self._data_backup else disk_data,
                        "model":self._train_backup.info() if self._train_backup else disk_train},
            "queue": {"pending":len(pending),
                      "oldest_seconds":max([0]+[(time.time_ns()-ts)/1e9 for ts,_ in pending])},
            "running": active_kind == "train",
            "job": active_kind or ("generate" if self._generating else None),
            "input_check": self._inventory_status,
            "busy": self.is_busy(),
            "startup_busy": bool(self._bootstrap_thread and self._bootstrap_thread.is_alive()),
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
            "post_test_report": post_test_doc or None,
            "eval_running": active_kind == "eval",
            "eval_error": st.get("eval_error"),
            "graphs": graphs_list,
            "settings": self.get_settings(),
            "checkpoints": {
                "last": bool(ckpt_dir and (ckpt_dir / "last.pt").is_file()),
                "best": bool(ckpt_dir and (ckpt_dir / "best.pt").is_file()),
                "autoguidance": bool(ckpt_dir and (ckpt_dir / "autoguidance.pt").is_file()),
            },
            "image_size": int(self.c["data"]["image_size"]),
            "training_sizes": self._sizes,
            "default_image_size": self._default_size,
            "image_width": image_wh(self.c)[0],
            "architecture": self.c["model"].get("architecture", "t4_dit_v2"),
            "landscape_360": bool(self.c["model"].get("landscape_360")),
            "caption_delta_weight": self.c["train"].get("caption_delta_weight", 0),
            "grad_accum": self.c["train"]["grad_accum"],
            "minimum_source_side": self._min_side,
            "default_cycles": self.c["train"].get("cycles"),
            "default_steps": int(self.c["sample"]["steps"]),
            "default_guidance": float(self.c["sample"]["guidance"]),
            "default_sampler": self.c["sample"].get("sampler", "am2_pc"),
            "default_rescale_cfg": float(self.c["sample"].get("rescale_cfg", 0.0)),
            "default_preview_decoder": str(self.c["sample"].get("preview_decoder", "sd")),
            "default_autoguidance_weight": float(self.c["sample"].get("autoguidance_weight", 0.0)),
            "default_best_of": int(self.c["sample"].get("best_of", 1)),
            "default_loss_type": str(self.c["train"].get("loss_type", "sc_hfr_latent")),
            "default_lr_schedule": str(self.c["train"].get("lr_schedule", "wsd")),
            "default_ema_update_every": int(self.c["train"].get("ema_update_every", 1)),
            "checkpoint_minutes": float(self.c["train"].get("checkpoint_minutes", 10)),
            "label_mode": "medium",
            "loss": stats.get("loss"),
            "lr": stats.get("lr", self.c["train"].get("lr")),
            "grad_norm": stats.get("grad_norm"),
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
            "resume_available": bool(latest_ckpt and latest_ckpt.name != "best.pt" and st.get("train_run_id")
                                     and st.get("stage") in ("failed", "stopped")),
            "samples": new_samples,
            "prompts": samples_doc.get("prompts") if samples_doc else None,
            "prep": prep,
            "perf": {
                "images_per_sec": ips_val,
                "steady_ips": stats.get("steady_ips"),
                "step_ms_p50": stats.get("step_ms_p50"),
                "step_ms_p95": stats.get("step_ms_p95"),
                "achieved_tflops": stats.get("achieved_tflops"),
                "mfu_pct": stats.get("mfu_pct"),
                "peak_vram_gb": stats.get("peak_vram_gb"),
                "paired_images_rank0": stats.get("paired_images_rank0"),
                "batch_per_gpu": stats.get("batch_per_gpu"),
                "effective_batch": stats.get("effective_batch"),
                "data_wait_pct": data_wait,
                "gpu_mem": hw["gpu_mem"],
                "gpu_mem_util": hw["gpu_mem_util"],
                "gpu_power_w": hw["gpu_power_w"],
                "gpu_clock_mhz": hw["gpu_clock_mhz"],
                "gpu_clock_max_mhz": hw["gpu_clock_max_mhz"],
                "gpu_throttle": hw["gpu_throttle"],
                "cpu_pct": hw["cpu_pct"],
                "bottleneck": bn,
                "free_gb": hw["free_gb"],
            },
            "error": st.get("error"),
            "backup": bk_compat,
            "per_source_cap": self.c["data"].get("per_source_cap"),
            "min_per_source": self.c["data"].get("min_per_source"),
            "plan": self.plan,
            "presets": self._presets,
            "seed": self.c["data"]["sample_seed"],
            "tiny": bool(self.c.get("tiny")),
            "cpu_isolation": core_plan(),
            "diagnostics": self._diag_summary(),
            "session": {
                "elapsed_s": hw["session_elapsed_s"],
                "remaining_s": hw["session_remaining_s"],
                "ending": hw["session_ending"],
            },
        }
