"""Precision Kaggle 3-hour session guard, secret checker, status beacon & official API handoff.

Strictly follows Kaggle platform policies:
- Uses official `kaggle_secrets.UserSecretsClient` and official `KaggleApi` only.
- NEVER spoofs activity, bypasses idle limits, or defeats platform controls.
- Tracks exact remaining time against the 3-hour session cutoff, flushes a verified
  checkpoint + specs + calibration JSON to MEGA before cutoff, emits structured handoff
  messages (console, MEGA `specs/session_handoff_*.json`, and optional push notifications),
  and optionally triggers the next clean session via `kaggle kernels push` ONLY when
  `KAGGLE_KERNEL_SLUG` is explicitly configured and under a bounded retry ceiling.
"""
from __future__ import annotations

import json
import os
import re
import tempfile
import threading
import time
from pathlib import Path
from typing import Any

import httpx

from src.config import read_json, write_json
from src.control.secrets_scanner import scan_kaggle_secrets, scan_mega_secrets, scrub_secrets, secret_diagnostics

DEFAULT_MAX_AUTO_RESUMES = 10


class KaggleGuard:
    """Thread-safe Kaggle API secret verifier, handoff messenger, and session continuation helper."""

    def __init__(
        self,
        scratch_dir: Path,
        *,
        http_client: httpx.Client | None = None,
        use_kaggle_secrets: bool = True,
        max_auto_resumes: int | None = None,
    ):
        self.scratch = Path(scratch_dir)
        self.handoff_path = self.scratch / "kaggle_handoff.json"
        self._http_client = http_client
        self._use_kaggle_secrets = use_kaggle_secrets
        self._lock = threading.RLock()     # fast in-memory state only (never blocks /api/status!)
        self._op_lock = threading.RLock()  # serialized Kaggle API / webhook network calls
        raw_cap = os.getenv("LAB_MAX_AUTO_RESUMES") if max_auto_resumes is None else str(max_auto_resumes)
        try:
            self.max_auto_resumes = max(0, int(raw_cap)) if raw_cap is not None else DEFAULT_MAX_AUTO_RESUMES
        except ValueError:
            self.max_auto_resumes = DEFAULT_MAX_AUTO_RESUMES
        self._api_verified = False
        self._api_username = ""
        self._api_error: str | None = None
        self._last_beacon: dict[str, Any] | None = read_json(self.handoff_path, None)
        self._last_notify_status: str | None = None
        self._resume_triggered = False
        self._cached_status_sources: dict[str, Any] = {}
        self._cached_kernel_slug = ""
        self._cached_api_configured = False
        self._cached_notify_configured = False
        self._cached_status_at = 0.0

    def _http(self) -> httpx.Client:
        return self._http_client if self._http_client is not None else httpx.Client(timeout=20.0)

    def _owns_client(self) -> bool:
        return self._http_client is None

    def scan_and_verify_api(self, *, from_env=False) -> dict[str, Any]:
        """Scan all enabled Kaggle secrets and verify official KaggleApi authentication."""
        with self._op_lock:
            kg = scan_kaggle_secrets(_use_kaggle=self._use_kaggle_secrets and not from_env, force_refresh=True)
            mg = scan_mega_secrets(_use_kaggle=False)
            with self._lock:
                self._cached_status_sources = {**mg["sources"], **kg["sources"]}
                self._api_verified = False
                self._cached_api_configured = bool(kg["configured"])
                self._cached_kernel_slug = str(kg["kernel_slug"])
                self._cached_notify_configured = bool(kg["notify"])
                self._cached_status_at = time.monotonic()
            if kg["api_token"]:
                os.environ["KAGGLE_API_TOKEN"] = kg["api_token"]
            if kg["username"]:
                os.environ["KAGGLE_USERNAME"] = kg["username"]
            if kg["key"]:
                os.environ["KAGGLE_KEY"] = kg["key"]
            if not kg["configured"]:
                with self._lock:
                    self._api_verified = False
                    self._api_username = ""
                    self._api_error = "Enable KAGGLE_API_TOKEN or (KAGGLE_USERNAME + KAGGLE_KEY) in Kaggle Secrets for API handoff."
                return self.public_status()
            try:
                from kaggle.api.kaggle_api_extended import KaggleApi
                api = KaggleApi()
                api.authenticate()
                owner = api.get_config_value(api.CONFIG_NAME_USER) or kg["username"]
                # Loading a configured username alone cannot establish that the key works.
                items = api.dataset_list(mine=True)
                if not owner:
                    lst = items if isinstance(items, list) else list(getattr(items, "datasets", None) or ())
                    if lst:
                        ref = str(getattr(lst[0], "ref", "") or "")
                        if "/" in ref:
                            owner = ref.split("/", 1)[0]
                with self._lock:
                    self._api_verified = True
                    self._api_username = str(owner or "")
                    self._api_error = None
            except (Exception, SystemExit) as exc:
                err_txt = f"Kaggle API verification failed ({type(exc).__name__}). Check credentials and network access."
                with self._lock:
                    self._api_verified = False
                    self._api_username = kg["username"]
                    self._api_error = err_txt
            return self.public_status()

    def build_handoff_message(
        self,
        event: str,
        *,
        project: dict[str, Any] | None = None,
        latest_version: dict[str, Any] | None = None,
        mega_status: dict[str, Any] | None = None,
        session_info: dict[str, Any] | None = None,
        metrics: dict[str, Any] | None = None,
        note: str = "",
    ) -> dict[str, Any]:
        """Build a secret-free structured handoff message for Kaggle logs, MEGA, and notifications."""
        kg = scan_kaggle_secrets(_use_kaggle=self._use_kaggle_secrets)
        mg = scan_mega_secrets(_use_kaggle=self._use_kaggle_secrets)
        all_sources = {**mg["sources"], **kg["sources"]}
        found_secret_names = [v["matched_name"] or k for k, v in all_sources.items() if v["found"]]
        storage = (mega_status or {}).get("storage") or {}
        elapsed_s = int((session_info or {}).get("elapsed_s") or 0)
        remaining_s = (session_info or {}).get("remaining_s")
        ver_label = (latest_version or {}).get("label") or (
            f"v{int((latest_version or {}).get('version', 0)):04d}" if latest_version else "v0000"
        )
        step = int((latest_version or {}).get("step") or (metrics or {}).get("step") or 0)
        proj_name = (project or {}).get("name") or "default"
        proj_id = (project or {}).get("id") or ""
        summary_lines = [
            f"[KAGGLE-GUARD] Event={event} | Project={proj_name} ({proj_id or 'none'})",
            f"Version={ver_label} step={step:,} | Loss={(metrics or {}).get('loss')} | CQI={(metrics or {}).get('cqi')} | L-CQI={(metrics or {}).get('l_cqi')}",
            f"MEGA={'CONNECTED' if (mega_status or {}).get('connected') else 'DISCONNECTED'} | "
            f"Free={storage.get('free_label', 'N/A')} / {storage.get('total_label', 'N/A')}",
            f"Session elapsed={elapsed_s // 60}m | remaining={(str(int(remaining_s) // 60) + 'm') if remaining_s is not None else 'unlimited'}",
            f"Secrets detected ({len(found_secret_names)}): {', '.join(found_secret_names) or 'none'}",
        ]
        if note:
            summary_lines.append(f"Note: {scrub_secrets(note)}")
        return {
            "schema": 1,
            "event": event,
            "ts": time.time(),
            "utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
            "project_id": proj_id,
            "project_name": proj_name,
            "version": ver_label,
            "step": step,
            "metrics": {
                k: (metrics or {}).get(k)
                for k in ("loss", "val", "clip", "clip_top1_pct", "kid", "cqi", "l_cqi", "prompt_top1_pct")
                if (metrics or {}).get(k) is not None
            },
            "mega_connected": bool((mega_status or {}).get("connected")),
            "mega_folder": (mega_status or {}).get("folder_name") or mg["folder_name"],
            "mega_storage_free": storage.get("free_label"),
            "mega_storage_total": storage.get("total_label"),
            "session_elapsed_s": elapsed_s,
            "session_remaining_s": int(remaining_s) if remaining_s is not None else None,
            "secrets_detected": found_secret_names,
            "kaggle_api_verified": self._api_verified,
            "message": "\n".join(summary_lines),
        }

    def _deliver_notifications(self, beacon: dict[str, Any]) -> list[str]:
        kg = scan_kaggle_secrets(_use_kaggle=self._use_kaggle_secrets)
        notify = kg["notify"]
        if not notify:
            return []
        delivered: list[str] = []
        text = beacon["message"]
        client = self._http()
        try:
            if notify.get("NTFY_TOPIC"):
                topic = re.sub(r"[^A-Za-z0-9._-]", "", notify["NTFY_TOPIC"])
                if topic:
                    try:
                        r = client.post(
                            f"https://ntfy.sh/{topic}",
                            content=text.encode("utf-8"),
                            headers={"Title": f"Image Lab: {beacon['event']}", "Priority": "default"},
                        )
                        if r.status_code < 400:
                            delivered.append("ntfy")
                    except Exception:
                        pass
            if notify.get("DISCORD_WEBHOOK_URL"):
                try:
                    r = client.post(notify["DISCORD_WEBHOOK_URL"], json={"content": text[:1900]})
                    if r.status_code < 400:
                        delivered.append("discord")
                except Exception:
                    pass
            if notify.get("TELEGRAM_BOT_TOKEN") and notify.get("TELEGRAM_CHAT_ID"):
                try:
                    tg_url = f"https://api.telegram.org/bot{notify['TELEGRAM_BOT_TOKEN']}/sendMessage"
                    r = client.post(tg_url, json={"chat_id": notify["TELEGRAM_CHAT_ID"], "text": text[:3900]})
                    if r.status_code < 400:
                        delivered.append("telegram")
                except Exception:
                    pass
            if notify.get("WEBHOOK_URL"):
                try:
                    r = client.post(notify["WEBHOOK_URL"], json=beacon)
                    if r.status_code < 400:
                        delivered.append("webhook")
                except Exception:
                    pass
        finally:
            if self._owns_client():
                client.close()
        return delivered

    def emit_beacon(
        self,
        event: str,
        *,
        mega_sync=None,
        project: dict[str, Any] | None = None,
        latest_version: dict[str, Any] | None = None,
        session_info: dict[str, Any] | None = None,
        metrics: dict[str, Any] | None = None,
        note: str = "",
        notify_remote: bool = True,
    ) -> dict[str, Any]:
        """Persist, log, optionally upload to MEGA, and push a precision status/handoff beacon."""
        mega_st = mega_sync.public_status() if mega_sync is not None else None
        beacon = self.build_handoff_message(
            event,
            project=project,
            latest_version=latest_version,
            mega_status=mega_st,
            session_info=session_info,
            metrics=metrics,
            note=note,
        )
        with self._lock:
            write_json(self.handoff_path, beacon)
            self._last_beacon = beacon
        print(beacon["message"], flush=True)

        if mega_sync is not None and mega_sync.is_connected():
            try:
                mega_sync.upload_session_handoff((project or {}).get("id"), beacon)
                beacon["mega_logged"] = True
            except Exception as exc:
                beacon["mega_logged"] = False
                beacon["mega_log_error"] = scrub_secrets(str(exc))

        if notify_remote:
            channels = self._deliver_notifications(beacon)
            beacon["notified_channels"] = channels
            with self._lock:
                self._last_notify_status = f"Sent via {', '.join(channels)}" if channels else "Console & MEGA only"
        return beacon

    def trigger_official_kernel_resume(self, *, resume_count: int = 0, reason: str = "3h session limit") -> dict[str, Any]:
        """Optionally push the configured Kaggle notebook for a clean fresh run via official Kaggle API."""
        with self._op_lock:
            with self._lock:
                if self._resume_triggered:
                    return {"triggered": False, "reason": "Already triggered in this session."}
            kg = scan_kaggle_secrets(_use_kaggle=self._use_kaggle_secrets)
            slug = kg["kernel_slug"].strip()
            auto_flag = os.getenv("LAB_AUTO_RESUME_ON_SHUTDOWN", "0").strip().lower() in ("1", "true", "yes")
            if not slug or "/" not in slug:
                return {
                    "triggered": False,
                    "reason": "Set KAGGLE_KERNEL_SLUG (owner/notebook-slug) in Kaggle Secrets to enable automatic next-session push.",
                }
            if not auto_flag:
                return {"triggered": False, "reason": "LAB_AUTO_RESUME_ON_SHUTDOWN is disabled."}
            if resume_count >= self.max_auto_resumes:
                return {"triggered": False, "reason": f"Reached max auto-resume limit ({self.max_auto_resumes})."}
            if not kg["configured"]:
                return {"triggered": False, "reason": "Kaggle API secret missing."}
            try:
                if kg["api_token"]:
                    os.environ["KAGGLE_API_TOKEN"] = kg["api_token"]
                if kg["username"]:
                    os.environ["KAGGLE_USERNAME"] = kg["username"]
                if kg["key"]:
                    os.environ["KAGGLE_KEY"] = kg["key"]
                from kaggle.api.kaggle_api_extended import KaggleApi
                api = KaggleApi()
                api.authenticate()
                with tempfile.TemporaryDirectory(prefix="lab-resume-") as tmp:
                    tmp_path = Path(tmp)
                    api.kernels_pull(slug, path=str(tmp_path), metadata=True)
                    meta_file = tmp_path / "kernel-metadata.json"
                    if not meta_file.is_file():
                        raise RuntimeError("Pulled kernel metadata missing.")
                    meta = read_json(meta_file, {}) or {}
                    meta["id"] = slug
                    meta["enable_gpu"] = bool(meta.get("enable_gpu", True))
                    meta["enable_internet"] = bool(meta.get("enable_internet", True))
                    write_json(meta_file, meta)
                    api.kernels_push(str(tmp_path))
                with self._lock:
                    self._resume_triggered = True
                return {
                    "triggered": True,
                    "kernel_slug": slug,
                    "resume_count": resume_count + 1,
                    "reason": scrub_secrets(reason),
                }
            except Exception as exc:
                msg = scrub_secrets(str(exc), extra=(kg["key"], kg["api_token"]))
                with self._lock:
                    self._api_error = msg
                return {"triggered": False, "reason": msg}

    def public_status(self) -> dict[str, Any]:
        with self._lock:
            now = time.monotonic()
            ttl = 30.0
            if not self._cached_status_sources or (now - self._cached_status_at) >= ttl:
                kg = scan_kaggle_secrets(_use_kaggle=False)
                mg = scan_mega_secrets(_use_kaggle=False)
                self._cached_status_sources = {**mg["sources"], **kg["sources"]}
                self._cached_api_configured = bool(kg["configured"])
                self._cached_kernel_slug = str(kg["kernel_slug"])
                self._cached_notify_configured = bool(kg["notify"])
                self._cached_status_at = now
            all_sources = dict(self._cached_status_sources)
            found_names = [v["matched_name"] or k for k, v in all_sources.items() if v["found"]]
            return {
                "api_configured": self._cached_api_configured,
                "api_verified": self._api_verified,
                "username": self._api_username,
                "kernel_slug": self._cached_kernel_slug,
                "auto_resume_enabled": bool(
                    self._cached_kernel_slug and os.getenv("LAB_AUTO_RESUME_ON_SHUTDOWN", "0").strip().lower() in ("1", "true", "yes")
                ),
                "max_auto_resumes": self.max_auto_resumes,
                "resume_triggered": self._resume_triggered,
                "found_secret_names": found_names,
                "secrets": all_sources,
                "secret_diag": secret_diagnostics(),
                "notify_configured": self._cached_notify_configured,
                "last_notify_status": self._last_notify_status,
                "last_beacon": self._last_beacon,
                "error": self._api_error,
            }
