"""Hugging Face Hub private-repo cloud storage for models, specs, calibration, logs & graphs.

Design guarantees:
- Uses the official Hugging Face Hub API (`huggingface_hub.HfApi`) with bearer `HF_TOKEN`
  (no anti-bot HTTP 402 login gates, 100 GiB free private repository storage, no credit card).
- Supports automatic one-time discovery from Kaggle Secrets / environment, plus an optional
  session-only in-memory manual `HF_TOKEN` (+ optional `HF_REPO_ID`) entry (never persisted).
- Strict one-time auto-scan rule: if `HF_TOKEN` is missing or fails on the initial check,
  background auto-connect stops permanently (`auto_blocked=True`) until the user explicitly
  enters a token or clicks Reconnect.
- Stores ONLY model weights (`.pt`, `.safetensors`), specs/metrics/calibration JSONs,
  permanent training logs, and generated graph/scorecard PNGs.
  Raw dataset images, shards, and archives are strictly blocked from upload.
- Rolling retention: keeps ONLY the newest N (default 3) `.pt` model checkpoints
  under `project-<id>/models/`, deletes ALL older/stray `.pt` files after each upload,
  and permanently removes verified retired checkpoint objects from Hub storage.
  `progress/`, `logs/`, `specs/`, `graphs/`, `calibration/`, and `final/` are PERMANENT.
"""
from __future__ import annotations

import hashlib
import json
import math
import os
import re
import secrets
import shutil
import ssl
import tempfile
import threading
import time
from pathlib import Path
from typing import Any

from src.config import read_json, write_json
from src.control.hf_storage import purge_retired, tree_oid
from src.control.secrets_scanner import scan_hf_secrets, scrub_secrets, secret_diagnostics

DEFAULT_KEEP_VERSIONS = 3
MODEL_WEIGHT_EXTENSIONS = (".pt", ".safetensors", ".ckpt", ".bin")


def _is_model_weight_name(name: str) -> bool:
    return str(name or "").lower().endswith(MODEL_WEIGHT_EXTENSIONS)
DEFAULT_REPO_NAME = "image-training-lab"
FREE_PRIVATE_LIMIT_BYTES = 100 * 1024**3  # 100 GiB free private storage tier
VERSION_RE = re.compile(r"^v(\d+)_step-(\d+)\.pt$")
ALLOWED_UPLOAD_EXTENSIONS = {".pt", ".safetensors", ".json"}
ALLOWED_LOG_EXTENSIONS = {".log", ".txt", ".json"}
ALLOWED_GRAPH_EXTENSIONS = {".png"}
BLOCKED_DATA_EXTENSIONS = {
    ".jpg", ".jpeg", ".png", ".bmp", ".webp", ".tif", ".tiff", ".gif", ".avif",
    ".zip", ".tar", ".gz", ".sqlite", ".parquet", ".csv",
}
BLOCKED_DATASET_PARTS = {"val_images", "pairs", "shards", "inputs", "input", "datasets"}
PROJECT_PREFIX = "project-"
SUBFOLDERS = ("models", "final", "specs", "calibration", "logs", "graphs", "progress")
PERMANENT_SUBFOLDERS = ("progress", "logs", "specs", "graphs", "calibration", "final")
_REPO_ID_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._-]{0,95}(?:/[A-Za-z0-9][A-Za-z0-9._-]{0,95})?$")
_INVISIBLE_CHARS_RE = re.compile(r"[\ufeff\u200b\u200c\u200d\u200e\u200f\u2060]")
_CTRL_CHARS_RE = re.compile(r"[\x00-\x1f\x7f]")
_CANONICAL_MODEL_RE = re.compile(r"^v\d{4}_step-\d{9}\.pt$")


class HfSyncError(RuntimeError):
    """Raised when a Hugging Face Hub sync operation fails."""

    def __init__(
        self,
        message: str,
        *,
        step: str = "",
        http_status: int | None = None,
        kind: str = "hf_api",
        hint: str = "",
    ):
        super().__init__(message)
        self.step = step
        self.http_status = http_status
        self.kind = kind
        self.hint = hint


class HfRateLimitError(HfSyncError):
    """Raised when too many manual HF token connection attempts occur in a short window."""


def _timestamp(value) -> float:
    try:
        value = float(value)
        return value if math.isfinite(value) and value > 0 else 0.0
    except (TypeError, ValueError, OverflowError):
        return 0.0


def checkpoint_progress(doc: dict | None) -> dict:
    """Only these fields belong in the project index, status and summary panel."""
    if not isinstance(doc, dict):
        return {}
    result = {}
    for key in ("step", "total_steps", "cycle", "total_cycles", "steps_per_cycle", "data_pos",
                "trained_images", "dataset_start_step", "loss", "val", "kid", "lr", "updated_at",
                "committed_step", "observed_step", "best_score", "cqi", "l_cqi"):
        val = doc.get(key)
        if (type(val) is float and math.isfinite(val)) or (type(val) is int and abs(val) < 2**63):
            result[key] = val
    for key in ("stage", "stop_reason"):
        if isinstance(doc.get(key), str) and doc[key]:
            result[key] = scrub_secrets(doc[key], max_len=100)
    if doc.get("total_cycles") == "max":
        result["total_cycles"] = "max"
    return result


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(4 * 1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def _format_bytes(n: int | None) -> str:
    if n is None or n < 0:
        return "–"
    unit = 0
    val = float(n)
    labels = ("B", "KiB", "MiB", "GiB", "TiB")
    while val >= 1024.0 and unit < len(labels) - 1:
        val /= 1024.0
        unit += 1
    return f"{val:.2f} {labels[unit]}"


def _validate_upload_path(local_path: Path, *, category: str = "model") -> None:
    if local_path.is_symlink():
        raise ValueError(f"Cloud storage policy blocks uploading symlink '{local_path.name}'.")
    resolved = local_path.resolve()
    ext = resolved.suffix.lower()
    lower_parts = {p.lower() for p in resolved.parts}
    if lower_parts & BLOCKED_DATASET_PARTS:
        raise ValueError(
            f"Cloud storage policy blocks uploading dataset path '{local_path}'. "
            "Raw training images and dataset folders are never uploaded."
        )
    if category == "graph":
        if ext not in ALLOWED_GRAPH_EXTENSIONS:
            raise ValueError(f"graphs/ only accepts generated PNG charts (got '{local_path.name}').")
        return
    if category == "log":
        if ext not in ALLOWED_LOG_EXTENSIONS:
            raise ValueError(f"logs/ only accepts .log, .txt, or .json files (got '{local_path.name}').")
        return
    if ext in BLOCKED_DATA_EXTENSIONS or ext not in ALLOWED_UPLOAD_EXTENSIONS:
        raise ValueError(
            f"Cloud storage policy blocks uploading '{local_path.name}'. "
            "Only model weights (.pt, .safetensors), specs, and calibration JSON files are allowed."
        )


def _sanitize_repo_path(path_in_repo: str) -> str:
    raw = str(path_in_repo or "")
    if _CTRL_CHARS_RE.search(raw) or "\\" in raw:
        raise ValueError(f"Unsafe repository path rejected: {scrub_secrets(raw)}")
    parts = [p for p in raw.strip("/").split("/") if p]
    if not parts or any(p in (".", "..") for p in parts):
        raise ValueError(f"Unsafe repository path rejected: {scrub_secrets(raw)}")
    return "/".join(parts)


def _read_ckpt_step(path: Path) -> int:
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
def _extract_http_status(exc: Exception) -> int | None:
    resp = getattr(exc, "response", None)
    for obj, field in ((exc, "status_code"), (exc, "code"), (resp, "status_code")):
        val = getattr(obj, field, None)
        if isinstance(val, int) and 100 <= val <= 599:
            return val
    return None


def _classify_exception(exc: Exception, *, step: str) -> HfSyncError:
    if isinstance(exc, HfSyncError):
        if not exc.step:
            exc.step = step
        return exc
    st = _extract_http_status(exc)
    name = type(exc).__name__
    msg_low = str(exc).lower()
    if st == 401 or "invalid token" in msg_low or "unauthorized" in msg_low:
        return HfSyncError(
            "Hugging Face returned HTTP 401 Unauthorized (invalid or revoked HF_TOKEN).",
            step=step,
            http_status=401,
            kind="auth",
            hint="Verify your HF_TOKEN is active and copied cleanly from huggingface.co/settings/tokens.",
        )
    if st == 403 or "forbidden" in msg_low:
        is_quota = "storage limit" in msg_low or "quota" in msg_low
        hint = (
            "Private storage quota may be full. Choose Reclaim HF storage to remove retired checkpoints."
            if is_quota
            else "Grant Write / Create-repo permission (not Read-only) at huggingface.co/settings/tokens."
        )
        return HfSyncError(
            "Hugging Face storage quota exceeded (HTTP 403 Forbidden)." if is_quota else "Hugging Face denied access (HTTP 403 Forbidden).",
            step=step,
            http_status=403,
            kind="quota" if is_quota else "permission",
            hint=hint,
        )
    if st == 404 or "not found" in msg_low:
        return HfSyncError(
            "Hugging Face repository or file was not found (HTTP 404).",
            step=step,
            http_status=404,
            kind="not_found",
            hint="Check HF_REPO_ID format (owner/repo-name) or leave blank to auto-create your private repo.",
        )
    if st == 429 or "rate limit" in msg_low or "too many requests" in msg_low:
        return HfSyncError(
            "Hugging Face rate limit reached (HTTP 429).",
            step=step,
            http_status=429,
            kind="rate_limit",
            hint="Wait a minute before retrying.",
        )
    if st is not None and st >= 500:
        return HfSyncError(
            f"Hugging Face server error (HTTP {st}).",
            step=step,
            http_status=st,
            kind="http",
            hint="Temporary Hugging Face outage; retry shortly.",
        )
    if isinstance(exc, ssl.SSLError) or "ssl" in name.lower() or "certificate" in msg_low:
        return HfSyncError(
            f"TLS/SSL error reaching Hugging Face ({name}).",
            step=step,
            kind="tls",
            hint="Check proxy/firewall TLS interception or system clock.",
        )
    if isinstance(exc, TimeoutError) or "timeout" in name.lower() or "timed out" in msg_low:
        return HfSyncError(
            f"Timed out reaching Hugging Face ({name}).",
            step=step,
            kind="timeout",
            hint="Confirm Kaggle Internet is ON and huggingface.co is reachable.",
        )
    if isinstance(exc, OSError) or "connection" in name.lower() or "connect" in name.lower():
        return HfSyncError(
            f"Network error reaching Hugging Face ({name}).",
            step=step,
            kind="network",
            hint="Confirm Kaggle Internet is ON and outbound HTTPS to huggingface.co works.",
        )
    return HfSyncError(
        f"Hugging Face error during {step or 'request'} ({name}).",
        step=step,
        http_status=st,
        kind="hf_api",
        hint="Inspect the diagnostic trace below for the failing step.",
    )


def _trace_step(
    trace: list[dict[str, Any]] | None,
    step: str,
    ok: bool,
    t0: float,
    *,
    detail: str = "",
    kind: str = "",
    http_status: int | None = None,
    hint: str = "",
) -> None:
    if trace is None:
        return
    entry: dict[str, Any] = {
        "step": step,
        "ok": bool(ok),
        "ms": max(0, int((time.monotonic() - t0) * 1000)),
    }
    if detail:
        entry["detail"] = detail
    if kind:
        entry["kind"] = kind
    if http_status is not None:
        entry["http_status"] = int(http_status)
    if hint:
        entry["hint"] = hint
    trace.append(entry)


def _sanitize_repo_id(raw_repo: str, username: str) -> str:
    txt = _INVISIBLE_CHARS_RE.sub("", str(raw_repo or "")).strip().strip("/")
    if not txt:
        return f"{username}/{DEFAULT_REPO_NAME}"
    if "/" not in txt:
        txt = f"{username}/{txt}"
    if not _REPO_ID_RE.match(txt) or ".." in txt:
        raise HfSyncError(
            "Invalid Hugging Face repo ID format. Use 'owner/repo-name' or a simple repo name.",
            step="validate",
            kind="validation",
        )
    return txt


def _mask_user(name: str) -> str:
    s = str(name or "").strip()
    if not s:
        return ""
    if len(s) <= 3:
        return s[:1] + "***"
    return s[:2] + "***"


class HfHubClient:
    """Thin wrapper over `huggingface_hub.HfApi` supporting injectable fakes for tests."""

    def __init__(self, token: str, *, repo_id: str = "", api: Any | None = None, downloader=None):
        self.token = token
        self.requested_repo_id = repo_id
        self._api = api
        self._downloader = downloader
        self.username: str = ""
        self.repo_id: str = ""
        self.private: bool = False

    def _get_api(self) -> Any:
        if self._api is None:
            from huggingface_hub import HfApi
            self._api = HfApi(token=self.token)
        return self._api

    def _download_file(self, path_in_repo: str, local_dir: Path) -> Path:
        if self._downloader is not None:
            return Path(self._downloader(
                repo_id=self.repo_id,
                filename=path_in_repo,
                repo_type="model",
                local_dir=str(local_dir),
                token=self.token,
            ))
        from huggingface_hub import hf_hub_download
        return Path(hf_hub_download(
            repo_id=self.repo_id,
            filename=path_in_repo,
            repo_type="model",
            local_dir=str(local_dir),
            token=self.token,
        ))

    def connect(self, *, trace: list[dict[str, Any]] | None = None) -> dict[str, Any]:
        api = self._get_api()

        # 1) Validate token & fetch account handle
        t0 = time.monotonic()
        tok_role = ""
        try:
            who = api.whoami(token=self.token)
            if not isinstance(who, dict) or not who.get("name"):
                raise HfSyncError("Unexpected Hugging Face whoami response.", step="whoami", kind="bad_response")
            self.username = str(who["name"])
            tok_info = ((who.get("auth") or {}).get("accessToken") or {})
            tok_role = str(tok_info.get("role") or "")
            role_note = f" (role: {tok_role})" if tok_role else ""
            _trace_step(trace, "whoami", True, t0, detail=f"Authenticated as {_mask_user(self.username)}{role_note}")
        except Exception as exc:
            err = _classify_exception(exc, step="whoami")
            _trace_step(trace, "whoami", False, t0, detail=str(err), kind=err.kind, http_status=err.http_status, hint=err.hint)
            raise err from None

        # 2) Ensure private model repository exists (handle fine-grained tokens scoped to an already-existing repo)
        t0 = time.monotonic()
        try:
            target = _sanitize_repo_id(self.requested_repo_id, self.username)
            if tok_role == "read":
                raise HfSyncError(
                    "Read-only Hugging Face access (HTTP 403; Write permission required for repo creation/uploads).",
                    step="ensure_repo",
                    http_status=403,
                    kind="permission",
                    hint="Enable Write access (or Fine-grained repo Write + Create permissions) at huggingface.co/settings/tokens.",
                )
            try:
                api.create_repo(repo_id=target, repo_type="model", private=True, exist_ok=True, token=self.token)
                # exist_ok can succeed on a pre-existing public repository.
                # Fetch files_metadata once here so storage_usage reuses the same repo_info response.
                existing_info = api.repo_info(repo_id=target, repo_type="model", files_metadata=True, token=self.token)
                if getattr(existing_info, "private", None) is not True:
                    raise HfSyncError("Private repository required for model backups.",
                                      step="ensure_repo", kind="permission")
                self.private = True
                created_note = "Verified private repo"
            except Exception as create_exc:
                if _extract_http_status(create_exc) != 403:
                    raise
                # A fine-grained token scoped to one existing repo gets 403 on create_repo even when the repo exists.
                try:
                    existing_info = api.repo_info(repo_id=target, repo_type="model", files_metadata=True, token=self.token)
                    if getattr(existing_info, "private", None) is not True:
                        raise HfSyncError(
                            f"Refusing non-private Hugging Face repo '{target}'. Only private repositories are allowed.",
                            step="ensure_repo",
                            http_status=403,
                            kind="permission",
                            hint="Change the repository visibility to Private on Hugging Face or choose a new private repo ID.",
                        )
                    self.private = True
                    created_note = "Found existing private repo (scoped token)"
                except HfSyncError:
                    raise
                except Exception:
                    raise create_exc
            self.repo_id = target
            _trace_step(trace, "ensure_repo", True, t0, detail=f"{created_note} {self.repo_id}")
        except Exception as exc:
            err = _classify_exception(exc, step="ensure_repo")
            _trace_step(trace, "ensure_repo", False, t0, detail=str(err), kind=err.kind, http_status=err.http_status, hint=err.hint)
            raise err from None

        # 3) Read repo storage usage (reuse repo_info when already fetched)
        t0 = time.monotonic()
        try:
            usage = self.get_storage_space(repo_info_obj=locals().get("existing_info"))
            _trace_step(
                trace, "storage_usage", True, t0,
                detail=f"{usage['used_label']} used / {usage['total_label']} tier ({usage['repo_file_count']} file(s))",
            )
            return usage
        except Exception as exc:
            err = _classify_exception(exc, step="storage_usage")
            _trace_step(trace, "storage_usage", False, t0, detail=str(err), kind=err.kind, http_status=err.http_status, hint=err.hint)
            raise err from None

    def list_files(self, prefix: str = "") -> list[dict[str, Any]]:
        api = self._get_api()
        path_arg = prefix.strip("/") or None
        try:
            entries = list(api.list_repo_tree(
                repo_id=self.repo_id,
                repo_type="model",
                path_in_repo=path_arg,
                recursive=True,
                token=self.token,
            ))
        except Exception as exc:
            st = _extract_http_status(exc)
            if st == 404 and path_arg:
                return []
            raise _classify_exception(exc, step="list_files") from None
        files: list[dict[str, Any]] = []
        for entry in entries:
            path = getattr(entry, "path", None)
            if path is None and isinstance(entry, dict):
                path = entry.get("path")
            if not path:
                continue
            etype = getattr(entry, "type", None) or (entry.get("type") if isinstance(entry, dict) else None)
            if etype == "directory" or type(entry).__name__ == "RepoFolder":
                continue
            size = getattr(entry, "size", None)
            if size is None and isinstance(entry, dict):
                size = entry.get("size")
            if size is None and not hasattr(entry, "lfs") and not str(path).lower().endswith((".pt", ".safetensors", ".json", ".log", ".png")):
                continue
            last_commit = getattr(entry, "last_commit", None)
            ts = 0.0
            if last_commit is not None:
                dt = getattr(last_commit, "date", None)
                if dt is not None and hasattr(dt, "timestamp"):
                    ts = float(dt.timestamp())
            files.append({
                "path": str(path).lstrip("/"),
                "lfs_sha256": tree_oid(entry),
                "name": Path(str(path)).name,
                "size": int(size or 0),
                "ts": ts,
            })
        return files

    def get_storage_space(self, *, repo_info_obj=None) -> dict[str, Any]:
        api = self._get_api()
        reported = None
        live = 0
        used = 0
        count = 0
        try:
            info = repo_info_obj if repo_info_obj is not None else api.repo_info(repo_id=self.repo_id, repo_type="model", files_metadata=True, token=self.token)
            self.private = getattr(info, "private", None) is True
            if not self.private:
                raise HfSyncError("Repository privacy could not be confirmed.", step="storage_usage", kind="permission")
            siblings = getattr(info, "siblings", None) or []
            for sib in siblings:
                sz = getattr(sib, "size", None)
                if sz is None and isinstance(sib, dict):
                    sz = sib.get("size")
                live += int(sz or 0)
                count += 1
            used = live
            reported = getattr(info, "usedStorage", getattr(info, "used_storage", None))
            if reported is None:
                try:
                    storage = api.repo_info(repo_id=self.repo_id, repo_type="model",
                                            expand=["usedStorage"], token=self.token)
                    reported = getattr(storage, "usedStorage", getattr(storage, "used_storage", None))
                except Exception:
                    pass
            if isinstance(reported, int) and reported >= 0:
                used = reported
        except HfSyncError:
            raise
        except Exception:
            files = self.list_files()
            live = sum(int(f.get("size") or 0) for f in files)
            used = live
            count = len(files)
        history = max(0, used - live)
        total = FREE_PRIVATE_LIMIT_BYTES
        free = max(0, total - used)
        pct = min(100.0, round(100.0 * used / total, 2)) if total > 0 else 0.0
        return {
            "used_bytes": used,
            "usage_reported": isinstance(reported, int) and reported >= 0,
            "live_bytes": live,
            "history_bytes": history,
            "total_bytes": total,
            "free_bytes": free,
            "used_pct": pct,
            "repo_file_count": count,
            "used_label": _format_bytes(used),
            "live_label": _format_bytes(live),
            "history_label": _format_bytes(history),
            "total_label": _format_bytes(total),
            "free_label": _format_bytes(free),
        }

    def upload_file(
        self,
        local_path: Path,
        path_in_repo: str,
        *,
        category: str = "model",
        commit_message: str | None = None,
    ) -> dict[str, Any]:
        _validate_upload_path(local_path, category=category)
        if not self.private:
            raise HfSyncError("Upload requires a verified private repository.", step="upload_file", kind="permission")
        if not local_path.is_file():
            raise FileNotFoundError(f"Missing upload file: {local_path}")
        clean_path = _sanitize_repo_path(path_in_repo)
        msg = commit_message or f"Upload {clean_path}"
        api = self._get_api()
        try:
            api.upload_file(
                path_or_fileobj=str(local_path),
                path_in_repo=clean_path,
                repo_id=self.repo_id,
                repo_type="model",
                commit_message=msg,
                token=self.token,
            )
        except Exception as exc:
            raise _classify_exception(exc, step="upload_file") from None
        return {
            "id": clean_path,
            "path": clean_path,
            "name": Path(clean_path).name,
            "size": local_path.stat().st_size,
        }

    def delete_file(self, path_in_repo: str, *, commit_message: str | None = None, expected_oid: str = "") -> None:
        if not str(path_in_repo or "").strip("/"):
            return
        clean_path = _sanitize_repo_path(path_in_repo)
        api = self._get_api()
        try:
            # Pin the path deletion to the revision we inspected. A concurrent
            # uploader replacing a version must cause a conflict, not data loss.
            info = api.repo_info(repo_id=self.repo_id, repo_type="model", files_metadata=True, token=self.token)
            if not self.private or getattr(info, "private", None) is not True:
                raise HfSyncError("Cleanup requires a private repository.", step="delete_file", kind="permission")
            parent = getattr(info, "sha", None)
            current = next((row for row in info.siblings if row.rfilename == clean_path), None)
            if current is None:
                return
            if not parent or tree_oid(current) != expected_oid:
                raise HfSyncError("Checkpoint changed or revision unavailable. Scan again.", step="delete_file")
            api.delete_file(
                parent_commit=parent,
                path_in_repo=clean_path,
                repo_id=self.repo_id,
                repo_type="model",
                commit_message=commit_message or f"Prune old checkpoint {clean_path}",
                token=self.token,
            )
        except Exception as exc:
            raise _classify_exception(exc, step="delete_file") from None

    def download_file(self, path_in_repo: str, dest_path: Path, *, expected_sha256: str | None = None) -> dict[str, Any]:
        clean_path = _sanitize_repo_path(path_in_repo)
        dest_path.parent.mkdir(parents=True, exist_ok=True)
        with tempfile.TemporaryDirectory(prefix="hf-dl-") as tmp:
            try:
                dl_path = self._download_file(clean_path, Path(tmp))
            except Exception as exc:
                raise _classify_exception(exc, step="download_file") from None
            if not dl_path.is_file():
                raise HfSyncError(f"Downloaded file missing for '{clean_path}'.", step="download_file", kind="not_found")
            digest = _sha256_file(dl_path)
            if expected_sha256 and digest.lower() != expected_sha256.lower():
                raise HfSyncError("SHA-256 checksum mismatch after Hugging Face download.", step="download_file", kind="integrity")
            part = dest_path.with_name(f".{dest_path.name}.{os.getpid()}.{secrets.token_hex(4)}.part")
            try:
                shutil.copyfile(dl_path, part)
                part.replace(dest_path)
            except BaseException:
                part.unlink(missing_ok=True)
                raise
            return {"sha256": digest, "size_bytes": dest_path.stat().st_size}

    def download_json(self, path_in_repo: str) -> dict[str, Any] | None:
        with tempfile.TemporaryDirectory(prefix="hf-json-") as tmp:
            out = Path(tmp) / "item.json"
            try:
                self.download_file(path_in_repo, out)
                data = json.loads(out.read_text(encoding="utf-8"))
                return data if isinstance(data, dict) else None
            except Exception:
                return None


class HfSync:
    """Private Hugging Face Hub storage manager with strict one-time secret scanning."""

    def __init__(
        self,
        scratch_dir: Path,
        *,
        api: Any | None = None,
        downloader=None,
        use_kaggle_secrets: bool = True,
        keep_versions: int = DEFAULT_KEEP_VERSIONS,
    ):
        self.scratch = Path(scratch_dir)
        self.tmp_dir = self.scratch / ".hf_tmp"
        # Private credential vault outside repo & /kaggle/working (0700 dir, 0600 file on POSIX).
        self._vault_path = self.scratch / ".private" / "hf_credentials.json"
        self._api = api
        self._downloader = downloader
        self._use_kaggle_secrets = use_kaggle_secrets
        self._keep_versions = max(1, int(keep_versions))
        self._lock = threading.RLock()
        self._op_lock = threading.RLock()
        self._pending_paths: set[str] = set()
        self._client: HfHubClient | None = None
        self._connected = False
        self._repo_id = ""
        self._masked_user = ""
        self._raw_token = ""
        self._manual_token = ""
        self._manual_repo_id = ""
        self._auth_source = ""
        self._manual_attempts: list[float] = []
        self._storage: dict[str, Any] = {}
        self._connecting = False
        self._last_error: str | None = None
        self._manual_last_error: str | None = None
        self._manual_last_step: str | None = None
        self._manual_last_kind: str = ""
        self._last_diag: list[dict[str, Any]] = []
        self._last_attempt_at: float | None = None
        self._last_attempt_source: str = ""
        self._last_attempt_ok: bool | None = None
        self._auto_blocked = False
        self._auto_block_reason = ""
        self._auth_permanent_fail = False
        self._reconnect_retry_after = 0.0
        self._last_upload_at: float | None = None
        self._last_upload_label: str | None = None
        self._last_retention_scan: dict[str, Any] | None = None
        self._connected_at: float | None = None
        # Load saved token lazily without making any network ping on init.
        saved = self._load_vault()
        if saved is not None:
            self._manual_token = saved["token"]
            self._manual_repo_id = saved["repo_id"]
            self._raw_token = saved["token"]
            self._repo_id = saved["repo_id"]
            self._auth_source = "manual"

    def _save_vault(self, token: str, repo_id: str) -> bool:
        vdir = self._vault_path.parent
        tmp: Path | None = None
        try:
            if vdir.is_symlink() or self._vault_path.is_symlink():
                print("[HF] Warning: refusing to save credentials through a symlink path.", flush=True)
                return False
            vdir.mkdir(parents=True, exist_ok=True)
            if os.name == "posix":
                os.chmod(vdir, 0o700)
            tmp = vdir / f".hf_creds.{os.getpid()}.{secrets.token_hex(6)}.tmp"
            payload = json.dumps({"token": token, "repo_id": repo_id, "saved_at": time.time()}).encode("utf-8")
            flags = os.O_WRONLY | os.O_CREAT | os.O_EXCL
            if hasattr(os, "O_NOFOLLOW"):
                flags |= os.O_NOFOLLOW
            fd = os.open(str(tmp), flags, 0o600)
            try:
                view = memoryview(payload)
                written = 0
                while written < len(view):
                    n = os.write(fd, view[written:])
                    if n <= 0:
                        raise OSError("Short write saving HF vault")
                    written += n
                os.fsync(fd)
            finally:
                os.close(fd)
            tmp.replace(self._vault_path)
            if os.name == "posix":
                os.chmod(self._vault_path, 0o600)
            return True
        except OSError as exc:
            if tmp is not None:
                tmp.unlink(missing_ok=True)
            print(f"[HF] Warning: failed to persist credential vault ({type(exc).__name__}).", flush=True)
            return False

    def _load_vault(self) -> dict[str, str] | None:
        try:
            if self._vault_path.parent.is_symlink() or self._vault_path.is_symlink() or not self._vault_path.is_file():
                return None
            raw = json.loads(self._vault_path.read_text(encoding="utf-8"))
            if not isinstance(raw, dict):
                return None
            tok = _INVISIBLE_CHARS_RE.sub("", str(raw.get("token") or "")).strip()
            repo = _INVISIBLE_CHARS_RE.sub("", str(raw.get("repo_id") or "")).strip().strip("/")
            if not tok or "\x00" in tok or "\r" in tok or "\n" in tok or len(tok) < 8 or len(tok) > 512:
                return None
            if repo and (not _REPO_ID_RE.match(repo) or ".." in repo):
                print("[HF] Invalid saved repository ID. Reconnect to confirm the intended destination.", flush=True)
                return None
            return {"token": tok, "repo_id": repo}
        except (OSError, ValueError, TypeError):
            return None

    def _delete_vault(self) -> None:
        try:
            self._vault_path.unlink(missing_ok=True)
        except OSError:
            pass

    @staticmethod
    def _is_transient_error(exc: Exception) -> bool:
        if isinstance(exc, HfSyncError):
            if exc.kind in ("auth", "permission", "quota", "validation", "integrity", "conflict", "not_found", "bad_response"):
                return False
            if exc.http_status in (400, 401, 403, 404, 422):
                return False
            return True
        classified = _classify_exception(exc, step="op")
        if classified.kind in ("auth", "permission", "quota", "validation", "integrity", "conflict", "not_found", "bad_response"):
            return False
        if classified.http_status in (400, 401, 403, 404, 422):
            return False
        return True

    def has_credentials(self) -> bool:
        """True if a saved manual/vault token or cached env/secret token exists (no network or Kaggle RPC)."""
        with self._lock:
            if self._manual_token:
                return True
        if self._load_vault() is not None:
            return True
        return bool(scan_hf_secrets(_use_kaggle=False).get("configured"))

    def _manual_active_locked(self) -> bool:
        return bool(self._auth_source == "manual" and self._manual_token)

    def _scrub(self, msg: str, extra: tuple[str, ...] = ()) -> str:
        return scrub_secrets(
            msg,
            extra=(self._raw_token, self._manual_token, *extra),
        )

    def _scrub_trace(self, trace: list[dict[str, Any]], extra: tuple[str, ...] = ()) -> list[dict[str, Any]]:
        out: list[dict[str, Any]] = []
        for row in trace[-20:]:
            rec: dict[str, Any] = {
                "step": str(row.get("step", ""))[:40],
                "ok": bool(row.get("ok")),
                "ms": max(0, int(row.get("ms") or 0)),
            }
            if row.get("detail"):
                rec["detail"] = self._scrub(str(row["detail"]), extra=extra)
            if row.get("kind"):
                rec["kind"] = str(row["kind"])[:24]
            if row.get("http_status") is not None:
                rec["http_status"] = int(row["http_status"])
            if row.get("hint"):
                rec["hint"] = self._scrub(str(row["hint"]), extra=extra)
            out.append(rec)
        return out

    def _matches(self, info: dict[str, Any]) -> bool:
        return info["token"] == self._raw_token and (
            not info["repo_id"] or info["repo_id"] == self._repo_id or self._repo_id.endswith("/" + info["repo_id"])
        )

    def is_connected(self) -> bool:
        with self._lock:
            if not (self._connected and self._client is not None and self._raw_token):
                return False
            if self._manual_active_locked():
                return self._raw_token == self._manual_token
            return self._matches(scan_hf_secrets(_use_kaggle=False))

    def add_pending_path(self, path: Path | str) -> None:
        with self._lock:
            self._pending_paths.add(str(path))

    def remove_pending_path(self, path: Path | str) -> None:
        with self._lock:
            self._pending_paths.discard(str(path))

    def is_pending_path(self, path: Path | str) -> bool:
        with self._lock:
            return str(path) in self._pending_paths

    def set_keep_versions(self, keep_versions: int) -> int:
        with self._lock:
            self._keep_versions = max(1, int(keep_versions))
            return self._keep_versions

    def get_keep_versions(self) -> int:
        with self._lock:
            return self._keep_versions

    def _build_client(self, token: str, repo_id: str) -> HfHubClient:
        return HfHubClient(token, repo_id=repo_id, api=self._api, downloader=self._downloader)

    def auto_connect(self, *, from_env: bool = False, override_manual: bool = False, force: bool = False) -> dict[str, Any]:
        """Connect using saved manual/vault token or one-time Kaggle Secrets/env scan."""
        with self._op_lock:
            with self._lock:
                if force:
                    self._auth_permanent_fail = False
                    self._reconnect_retry_after = 0.0
                if not override_manual and not self._manual_token:
                    saved = self._load_vault()
                    if saved is not None:
                        self._manual_token = saved["token"]
                        self._manual_repo_id = saved["repo_id"]
                        self._auth_source = "manual"
                if self._manual_active_locked() and not override_manual:
                    info = {"token": self._manual_token, "repo_id": self._manual_repo_id, "configured": True}
                    auth_src = "manual"
                else:
                    info = None
                    auth_src = "secrets"
            if info is None:
                info = scan_hf_secrets(_use_kaggle=self._use_kaggle_secrets and not from_env, force_refresh=False)
            with self._lock:
                if auth_src == "secrets" and override_manual:
                    self._manual_token = ""
                    self._manual_repo_id = ""
                    self._delete_vault()
                self._raw_token = info["token"]
                self._auth_source = auth_src if info.get("configured") else ""
                self._connected = False
                self._client = None
                self._storage = {}
                self._connected_at = None
                self._last_error = None
                if not info["configured"]:
                    self._auto_blocked = True
                    self._auto_block_reason = "HF_TOKEN not found on one-time scan; automatic scanning disabled."
                    return self.public_status()
                self._connecting = True
            client = self._build_client(info["token"], info.get("repo_id", ""))
            trace: list[dict[str, Any]] = []
            attempt_at = time.time()
            try:
                usage = client.connect(trace=trace)
                clean_trace = self._scrub_trace(trace, extra=(info["token"],))
                with self._lock:
                    self._client = client
                    self._connected = True
                    self._repo_id = client.repo_id
                    self._masked_user = _mask_user(client.username)
                    self._storage = usage
                    self._connected_at = time.time()
                    self._last_error = None
                    if auth_src == "manual":
                        self._manual_repo_id = client.repo_id
                        self._manual_last_error = None
                        self._manual_last_step = None
                        self._manual_last_kind = ""
                    self._last_diag = clean_trace
                    self._last_attempt_at = attempt_at
                    self._last_attempt_source = auth_src
                    self._last_attempt_ok = True
                    self._auto_blocked = False
                    self._auto_block_reason = ""
                    self._auth_permanent_fail = False
                    self._reconnect_retry_after = 0.0
            except Exception as exc:
                err_obj = _classify_exception(exc, step="connect")
                err_txt = self._scrub(str(err_obj), extra=(info["token"],))
                clean_trace = self._scrub_trace(trace, extra=(info["token"],))
                perm_fail = err_obj.kind in ("auth", "permission") or (err_obj.http_status in (401, 403) and err_obj.kind != "quota")
                with self._lock:
                    self._connected = False
                    self._client = None
                    self._storage = {}
                    self._last_error = err_txt
                    if auth_src == "manual":
                        self._manual_last_error = err_txt
                        self._manual_last_step = err_obj.step
                        self._manual_last_kind = err_obj.kind
                    self._last_diag = clean_trace
                    self._last_attempt_at = attempt_at
                    self._last_attempt_source = auth_src
                    self._last_attempt_ok = False
                    if perm_fail:
                        self._auto_blocked = True
                        self._auto_block_reason = f"Connection failed at {err_obj.step or 'connect'}."
                        self._auth_permanent_fail = True
                    else:
                        # Transient or quota error: keep saved token intact and retry on next output after short cooldown.
                        self._auto_blocked = False
                        self._auto_block_reason = ""
                        self._reconnect_retry_after = time.monotonic() + 15.0
            finally:
                with self._lock:
                    self._connecting = False
            return self.public_status()

    def ensure_connected(self, *, force_reconnect: bool = False) -> bool:
        """Connect on demand using saved manual/vault token or cached secret (no continuous pings)."""
        if not force_reconnect and self.is_connected():
            return True
        if not self.has_credentials():
            return False
        with self._lock:
            if not force_reconnect:
                if self._auth_permanent_fail or self._auto_blocked:
                    return False
                if time.monotonic() < self._reconnect_retry_after:
                    return False
        st = self.auto_connect(from_env=True, force=force_reconnect)
        return bool(st.get("connected"))

    def manual_connect(self, token: str, *, repo_id: str | None = None) -> dict[str, Any]:
        """Verify and save a Hugging Face token in private storage (0600, outside repo & /kaggle/working)."""
        clean_tok = _INVISIBLE_CHARS_RE.sub("", str(token or "")).strip()
        clean_repo = _INVISIBLE_CHARS_RE.sub("", str(repo_id or "")).strip().strip("/")
        if not clean_tok or "\x00" in clean_tok or "\r" in clean_tok or "\n" in clean_tok or len(clean_tok) < 8 or len(clean_tok) > 512:
            raise ValueError("Enter a valid Hugging Face token (starts with hf_...).")
        if clean_repo and (not _REPO_ID_RE.match(clean_repo) or ".." in clean_repo):
            raise ValueError("Optional Repo ID must look like 'owner/repo-name' or 'repo-name'.")
        now = time.monotonic()
        with self._lock:
            self._manual_attempts = [ts for ts in self._manual_attempts if (now - ts) < 60.0]
            if len(self._manual_attempts) >= 5:
                retry_in = max(1, math.ceil(60.0 - (now - self._manual_attempts[0])))
                raise HfRateLimitError(
                    f"Too many manual Hugging Face login attempts. Wait {retry_in} seconds and try again.",
                    step="rate_limit",
                    kind="rate_limit",
                )
            self._manual_attempts.append(now)

        with self._op_lock:
            with self._lock:
                self._connecting = True
            client = self._build_client(clean_tok, clean_repo)
            trace: list[dict[str, Any]] = []
            attempt_at = time.time()
            _trace_step(trace, "validate", True, time.monotonic(), detail=(f"Target repo: {clean_repo}" if clean_repo else f"Auto repo: <user>/{DEFAULT_REPO_NAME} (private)"))
            try:
                usage = client.connect(trace=trace)
                clean_trace = self._scrub_trace(trace, extra=(clean_tok,))
                self._save_vault(clean_tok, client.repo_id)
                with self._lock:
                    self._manual_token = clean_tok
                    self._manual_repo_id = client.repo_id
                    self._raw_token = clean_tok
                    self._repo_id = client.repo_id
                    self._masked_user = _mask_user(client.username)
                    self._auth_source = "manual"
                    self._client = client
                    self._connected = True
                    self._storage = usage
                    self._connected_at = time.time()
                    self._last_error = None
                    self._manual_last_error = None
                    self._manual_last_step = None
                    self._manual_last_kind = ""
                    self._last_diag = clean_trace
                    self._last_attempt_at = attempt_at
                    self._last_attempt_source = "manual"
                    self._last_attempt_ok = True
                    self._auto_blocked = False
                    self._auto_block_reason = ""
                    self._auth_permanent_fail = False
                    self._reconnect_retry_after = 0.0
            except Exception as exc:
                err_obj = _classify_exception(exc, step="connect")
                err_txt = self._scrub(str(err_obj), extra=(clean_tok,))
                clean_trace = self._scrub_trace(trace, extra=(clean_tok,))
                with self._lock:
                    if not self._connected:
                        self._last_error = err_txt
                        self._manual_last_error = err_txt
                        self._manual_last_step = err_obj.step
                        self._manual_last_kind = err_obj.kind
                        self._last_diag = clean_trace
                        self._last_attempt_at = attempt_at
                        self._last_attempt_source = "manual"
                        self._last_attempt_ok = False
                status = self.public_status()
                status["connected"] = False
                status["error"] = err_txt
                status["failed_step"] = err_obj.step
                status["error_kind"] = err_obj.kind
                status["login_diag"] = clean_trace
                return status
            finally:
                with self._lock:
                    self._connecting = False
            return self.public_status()

    def clear_manual_credentials(self, *, delete_vault: bool = True) -> dict[str, Any]:
        """Drop in-memory token and disconnect; delete private HF token vault when delete_vault=True."""
        with self._op_lock:
            if delete_vault:
                self._delete_vault()
            with self._lock:
                was_manual = self._auth_source == "manual" or bool(self._manual_token)
                self._manual_token = ""
                self._manual_repo_id = ""
                self._manual_last_error = None
                self._manual_last_step = None
                self._manual_last_kind = ""
                self._auth_permanent_fail = False
                self._reconnect_retry_after = 0.0
                if self._last_attempt_source == "manual":
                    self._last_diag = []
                    self._last_attempt_at = None
                    self._last_attempt_source = ""
                    self._last_attempt_ok = None
                if was_manual:
                    self._auth_source = ""
                    self._raw_token = ""
                    self._repo_id = ""
                    self._masked_user = ""
                    self._connected = False
                    self._client = None
                    self._storage = {}
                    self._connected_at = None
                    self._last_error = None
            return self.public_status()

    def _require_client(self) -> HfHubClient:
        if not self.is_connected():
            self.ensure_connected()
        if not self.is_connected() or self._client is None:
            with self._lock:
                last_err = self._manual_last_error or self._last_error or self._auto_block_reason
            raise HfSyncError(last_err or "Hugging Face is not connected. Add HF_TOKEN in Projects & HF Hub.")
        return self._client

    def _run_with_reconnect(self, op_fn):
        """Run an HF Hub operation, reconnecting once with the saved token on transient disconnect."""
        with self._op_lock:
            client = self._require_client()
            try:
                return op_fn(client)
            except Exception as exc:
                err_obj = _classify_exception(exc, step="op")
                if not self._is_transient_error(err_obj):
                    if err_obj.kind in ("auth", "permission") or (err_obj.http_status in (401, 403) and err_obj.kind != "quota"):
                        with self._lock:
                            self._connected = False
                            self._client = None
                            self._auth_permanent_fail = True
                            self._last_error = self._scrub(str(err_obj))
                            if self._manual_active_locked():
                                self._manual_last_error = self._last_error
                    raise
                with self._lock:
                    self._connected = False
                    self._client = None
                    self._last_error = self._scrub(str(err_obj))
                if not self.ensure_connected(force_reconnect=True):
                    raise
                try:
                    return op_fn(self._require_client())
                except Exception as retry_exc:
                    retry_err = _classify_exception(retry_exc, step="op")
                    with self._lock:
                        self._last_error = self._scrub(str(retry_err))
                        if retry_err.kind in ("auth", "permission") or (retry_err.http_status in (401, 403) and retry_err.kind != "quota"):
                            self._connected = False
                            self._client = None
                            self._auth_permanent_fail = True
                            if self._manual_active_locked():
                                self._manual_last_error = self._last_error
                    raise

    def refresh_storage(self) -> dict[str, Any]:
        with self._op_lock:
            if not self.is_connected():
                return self.public_status()
            try:
                usage = self._require_client().get_storage_space()
                with self._lock:
                    self._storage = usage
                    self._last_error = None
            except Exception as exc:
                err_txt = self._scrub(str(exc))
                with self._lock:
                    self._last_error = err_txt
            return self.public_status()

    def _upload_json(self, client: HfHubClient, remote_path: str, payload: dict[str, Any]) -> dict[str, Any]:
        self.tmp_dir.mkdir(parents=True, exist_ok=True)
        tmp = self.tmp_dir / f".{secrets.token_hex(6)}-{Path(remote_path).name}"
        write_json(tmp, payload)
        try:
            return client.upload_file(tmp, remote_path, category="model", commit_message=f"Update {remote_path}")
        finally:
            tmp.unlink(missing_ok=True)

    def _project_prefix(self, project_id: str) -> str:
        if not re.fullmatch(r"[a-z0-9-]+", project_id):
            raise ValueError("Invalid project ID.")
        return f"{PROJECT_PREFIX}{project_id}"

    def _purge(self, client: HfHubClient, plans: dict, errors: list[str]) -> dict:
        try:
            result = purge_retired(client, plans)
        except Exception as exc:
            err = _classify_exception(exc, step="purge_checkpoints")
            status = err.http_status
            if err.kind == "quota":
                message = "Hub quota still blocks cleanup. Check the repository storage settings."
            elif status in (401, 403):
                message = "Hub denied permanent deletion. Check write and history rewrite access to this private repository."
            elif status == 429:
                message = "Hub rate limit reached during permanent cleanup. Retry the scan later."
            elif isinstance(exc, ValueError):
                message = self._scrub(str(exc))
            else:
                message = f"Could not verify permanent cleanup ({type(exc).__name__}). Retry the scan."
            result = {"verified": False, "warning": message}
        result["deleted_label"] = _format_bytes(int(result.get("deleted_bytes") or 0))
        if result.get("warning"):
            errors.append(result["warning"])
        return result

    def _prune_models_from_files(
        self,
        client: HfHubClient,
        project_id: str,
        files: list[dict[str, Any]],
        *,
        keep_versions: int,
        errors_out: list[str],
        live_out: list[str],
        detail_out: dict[str, Any],
    ) -> list[str]:
        """Prune older versioned, duplicate, and stray/nested weights under `models/`, then re-scan to verify deletion."""
        limit = max(1, int(keep_versions))
        prefix = f"{self._project_prefix(project_id)}/models"
        model_rows = []
        stray_rows: list[dict[str, Any]] = []
        before_entries: list[dict[str, Any]] = []
        for f in files:
            if not f["path"].startswith(prefix + "/"):
                continue
            rel = f["path"][len(prefix) + 1 :]
            if _is_model_weight_name(f["name"]):
                before_entries.append({"name": rel, "path": f["path"], "size_bytes": int(f.get("size") or 0)})
            m = VERSION_RE.match(f["name"]) if f["path"] == f"{prefix}/{f['name']}" else None
            if not m:
                if _is_model_weight_name(f["name"]):
                    stray_rows.append({**f, "_rel": rel})
                else:
                    print(f"[HF] Warning: ignoring unexpected non-model file in {prefix}: {f['path']}", flush=True)
                continue
            is_canonical = 1 if _CANONICAL_MODEL_RE.match(f["name"]) else 0
            model_rows.append((int(m.group(1)), int(m.group(2)), is_canonical, float(f.get("ts") or 0.0), f["name"], {**f, "_rel": rel}))
        model_rows.sort(key=lambda r: (r[0], r[1], r[2], r[3], r[4]), reverse=True)
        seen_keys: set[tuple[int, int]] = set()
        unique_keep: list[dict[str, Any]] = []
        to_delete: list[dict[str, Any]] = []
        for v, s, _canon, _ts, _name, row in model_rows:
            key = (v, s)
            if key in seen_keys:
                to_delete.append(row)
            else:
                seen_keys.add(key)
                unique_keep.append(row)
        keep_rows = unique_keep[:limit]
        to_delete.extend(unique_keep[limit:])
        to_delete.extend(stray_rows)
        expected_keep_rel = [r["_rel"] for r in keep_rows]
        expected_delete_rel = [r["_rel"] for r in to_delete]
        local_errors: list[str] = []
        for row in to_delete:
            deleted = False
            last_exc: Exception | None = None
            for attempt in range(2):
                try:
                    client.delete_file(row["path"], expected_oid=row.get("lfs_sha256", ""),
                                       commit_message=f"Prune {row['_rel']} (keep last {limit})")
                    deleted = True
                    break
                except Exception as exc:
                    last_exc = exc
                    err_obj = _classify_exception(exc, step="delete_file")
                    if err_obj.http_status in (401, 403, 404):
                        if err_obj.http_status == 404:
                            deleted = True
                        break
                    if attempt == 0:
                        time.sleep(0.5)
            if not deleted:
                err_txt = self._scrub(str(last_exc)) if last_exc is not None else "unknown delete failure"
                msg = f"{row['_rel']}: CANNOT DELETE ({err_txt})"
                local_errors.append(msg)
                errors_out.append(msg)

        # Re-list HF Hub after deletions to verify that old weights are genuinely gone.
        verify_error = ""
        after_files = []
        try:
            after_files = client.list_files(prefix)
        except Exception as exc:
            verify_error = self._scrub(str(exc)) or "Remote listing failed"
            local_errors.append(f"verify_rescan: {verify_error}")
            errors_out.append(local_errors[-1])
        actual_after_rel = sorted(
            f["path"][len(prefix) + 1 :] for f in after_files
            if f["path"].startswith(prefix + "/") and _is_model_weight_name(f["name"])
        )
        actual_after_set = set(actual_after_rel)
        expected_keep_set = set(expected_keep_rel)
        missing = sorted(expected_keep_set - actual_after_set)
        if missing:
            local_errors.append("Unable to confirm retained models: " + ", ".join(missing))
            errors_out.append(local_errors[-1])
        deleted_ok = [] if verify_error else [rel for rel in expected_delete_rel if rel not in actual_after_set]
        still_present = [rel for rel in expected_delete_rel if rel in actual_after_set]
        unexpected_after = sorted(actual_after_set - expected_keep_set - set(still_present))
        for rel in still_present:
            if not any(rel in e for e in local_errors):
                msg = f"{rel}: STILL EXISTS ON HF AFTER DELETE CALL"
                local_errors.append(msg)
                errors_out.append(msg)
        verified_clean = not (missing or still_present or unexpected_after or verify_error)
        live_out[:] = actual_after_rel
        detail_out.update({
            "missing_kept": missing,
            "retained_oids": {row["_rel"]: row.get("lfs_sha256") for row in keep_rows if row.get("lfs_sha256")},
            "removed_oids": {row["_rel"]: row.get("lfs_sha256") for row in to_delete if row.get("lfs_sha256")},
            "before": len(before_entries),
            "before_models": sorted(e["name"] for e in before_entries),
            "before_sizes": {e["name"]: e["size_bytes"] for e in before_entries},
            "expected_keep": expected_keep_rel,
            "expected_delete": expected_delete_rel,
            "deleted_ok": deleted_ok,
            "pruned_versions": deleted_ok,
            "still_present": still_present,
            "unexpected_after": unexpected_after,
            "actual_after": actual_after_rel,
            "after": len(actual_after_rel),
            "live_models": actual_after_rel,
            "prune_errors": local_errors,
            "verify_error": verify_error or None,
            "verified_clean": verified_clean,
        })
        return deleted_ok

    def _prune_old_model_versions(
        self, client: HfHubClient, project_id: str, *, keep_versions: int,
        errors_out: list[str], live_out: list[str], detail_out: dict,
    ) -> list[str]:
        files = client.list_files(f"{self._project_prefix(project_id)}/models")
        deleted = self._prune_models_from_files(
            client, project_id, files, keep_versions=keep_versions, errors_out=errors_out,
            live_out=live_out, detail_out=detail_out,
        )
        cleanup = self._purge(client, {project_id: detail_out}, errors_out)
        detail_out["permanent_cleanup"] = cleanup
        detail_out["verified_clean"] &= cleanup["verified"]
        return deleted

    def scan_and_enforce_retention(self, *, keep_versions: int | None = None, mode: str = "manual") -> dict[str, Any]:
        """Scan ALL project folders in the HF Hub repo, delete models exceeding `keep_versions`, and verify via re-scan."""
        retention = max(1, int(self.get_keep_versions() if keep_versions is None else keep_versions))

        def _do(client: HfHubClient) -> dict[str, Any]:
            files = client.list_files()
            project_ids = sorted({
                f["path"].split("/", 1)[0][len(PROJECT_PREFIX):]
                for f in files
                if f["path"].startswith(PROJECT_PREFIX) and "/" in f["path"]
                and re.fullmatch(r"[a-z0-9-]+", f["path"].split("/", 1)[0][len(PROJECT_PREFIX):])
            })
            per_project: dict[str, dict[str, Any]] = {}
            total_pruned = 0
            total_still_present = 0
            projects_pruned = 0
            all_errors: list[str] = []
            for pid in project_ids:
                pfx = f"{self._project_prefix(pid)}/models/"
                mfiles = [f for f in files if f["path"].startswith(pfx)]
                errs: list[str] = []
                live: list[str] = []
                detail: dict[str, Any] = {}
                pruned = self._prune_models_from_files(
                    client, pid, mfiles,
                    keep_versions=retention,
                    errors_out=errs,
                    live_out=live,
                    detail_out=detail,
                )
                if pruned:
                    projects_pruned += 1
                    total_pruned += len(pruned)
                total_still_present += len(detail.get("still_present") or [])
                if errs:
                    all_errors.extend(f"{pid}/{e}" for e in errs)
                per_project[pid] = detail
            cleanup = self._purge(client, per_project, all_errors)
            usage = None
            try:
                usage = client.get_storage_space()
            except Exception:
                pass
            now = time.time()
            verified_clean = cleanup["verified"] and all(bool(d.get("verified_clean")) for d in per_project.values()) and total_still_present == 0
            summary = {
                "scanned_at": now,
                "mode": mode,
                "keep_versions": retention,
                "projects_scanned": len(project_ids),
                "projects_pruned": projects_pruned,
                "total_pruned": total_pruned,
                "total_still_present": total_still_present,
                "verified_clean": verified_clean,
                "history_squashed": False,
                "permanent_cleanup": cleanup,
                "storage_used_label": (usage or {}).get("used_label"),
                "storage_live_label": (usage or {}).get("live_label"),
                "storage_history_label": (usage or {}).get("history_label"),
                "storage_history_bytes": int((usage or {}).get("history_bytes") or 0),
                "errors": all_errors,
                "per_project": per_project,
            }
            with self._lock:
                self._last_retention_scan = summary
                if usage is not None:
                    self._storage = usage
            return summary

        return self._run_with_reconnect(_do)

    def prune_project_models(self, project_id: str, *, keep_versions: int | None = None) -> dict[str, Any]:
        """Immediately enforce rolling model retention and remove retired checkpoint objects for a project on HF Hub."""
        retention = max(1, int(self.get_keep_versions() if keep_versions is None else keep_versions))
        def _do(client: HfHubClient) -> dict[str, Any]:
            errs: list[str] = []
            live: list[str] = []
            detail: dict[str, Any] = {}
            pruned = self._prune_old_model_versions(
                client, project_id, keep_versions=retention,
                errors_out=errs, live_out=live, detail_out=detail,
            )
            usage = None
            try:
                usage = client.get_storage_space()
            except Exception:
                pass
            if usage is not None:
                with self._lock:
                    self._storage = usage
            return {
                "keep_versions": retention,
                "pruned_versions": pruned,
                "live_models": live,
                "prune_errors": errs,
                "permanent_cleanup": detail["permanent_cleanup"],
                "verified_clean": detail["verified_clean"],
                "storage": usage,
            }
        return self._run_with_reconnect(_do)

    def upload_model_version(
        self,
        project_id: str,
        local_path: Path,
        *,
        version: int,
        step: int,
        sha256: str | None = None,
        specs: dict[str, Any] | None = None,
        calibration: dict[str, Any] | None = None,
        project_meta: dict[str, Any] | None = None,
        progress_state: dict[str, Any] | None = None,
        keep_versions: int | None = None,
    ) -> dict[str, Any]:
        _validate_upload_path(local_path, category="model")
        if not local_path.is_file():
            raise FileNotFoundError(f"Checkpoint missing: {local_path}")
        if int(version) < 1:
            raise ValueError("Version number must be >= 1.")
        checksum = sha256 or _sha256_file(local_path)
        retention = max(1, int(self.get_keep_versions() if keep_versions is None else keep_versions))
        proj_prefix = self._project_prefix(project_id)
        self.add_pending_path(local_path)
        try:
            def _do_upload(client: HfHubClient) -> dict[str, Any]:
                remote_name = f"v{int(version):04d}_step-{int(step):09d}.pt"
                remote_model_path = f"{proj_prefix}/models/{remote_name}"
                recovery = None
                try:
                    uploaded = client.upload_file(local_path, remote_model_path, category="model")
                except HfSyncError as err:
                    if err.kind != "quota":
                        raise
                    # Quota may block the upload before the normal retention
                    # pass. Never evict a retained checkpoint to make room.
                    existing = client.list_files(f"{proj_prefix}/models")
                    retained = {row["path"].removeprefix(f"{proj_prefix}/models/"): row.get("lfs_sha256")
                                for row in existing if _is_model_weight_name(row["name"])}
                    plan = {"actual_after": list(retained), "retained_oids": retained, "deleted_ok": []}
                    recovery = self._purge(client, {project_id: plan}, [])
                    if not recovery.get("verified") or not recovery.get("deleted"):
                        if recovery.get("warning"):
                            raise HfSyncError(f"{err} {recovery['warning']}", kind="quota", step="upload_file") from None
                        raise
                    uploaded = client.upload_file(local_path, remote_model_path, category="model")
                prune_errors: list[str] = []
                live_models: list[str] = []
                ret_detail: dict[str, Any] = {}
                pruned = self._prune_old_model_versions(
                    client, project_id, keep_versions=retention,
                    errors_out=prune_errors, live_out=live_models,
                    detail_out=ret_detail,
                )
                if recovery:
                    cleanup = ret_detail["permanent_cleanup"]
                    for key in ("candidates", "deleted", "deleted_bytes"):
                        cleanup[key] = cleanup.get(key, 0) + recovery.get(key, 0)
                    cleanup["deleted_label"] = _format_bytes(cleanup["deleted_bytes"])
                now = time.time()
                post_scan_summary = {
                    "scanned_at": now,
                    "mode": "post_upload",
                    "keep_versions": retention,
                    "projects_scanned": 1,
                    "projects_pruned": 1 if pruned else 0,
                    "total_pruned": len(pruned),
                    "total_still_present": len(ret_detail.get("still_present") or []),
                    "verified_clean": bool(ret_detail.get("verified_clean")),
                    "history_squashed": False,
                    "permanent_cleanup": ret_detail["permanent_cleanup"],
                    "errors": list(prune_errors),
                    "per_project": {project_id: ret_detail},
                }
                spec_doc = {
                    "schema": 1,
                    "kind": "checkpoint",
                    "project_id": project_id,
                    "project": project_meta or {},
                    "version": int(version),
                    "label": f"v{int(version):04d}",
                    "step": int(step),
                    "filename": remote_name,
                    "hf_file_id": uploaded["path"],
                    "hf_repo_id": client.repo_id,
                    "sha256": checksum,
                    "size_bytes": local_path.stat().st_size,
                    "uploaded_at": now,
                    "specs": specs or {},
                    "has_calibration": bool(calibration),
                    "keep_versions": retention,
                    "live_models": live_models,
                    "pruned_versions": pruned,
                    "still_present": ret_detail.get("still_present") or [],
                    "verified_clean": bool(ret_detail.get("verified_clean")),
                    "retention_check": ret_detail,
                    "history_squashed": False,
                    "permanent_cleanup": ret_detail["permanent_cleanup"],
                }
                if prune_errors:
                    spec_doc["prune_errors"] = prune_errors
                cal_remote = f"{proj_prefix}/calibration/v{int(version):04d}_calibration.json" if calibration else None
                self._upload_json(client, f"{proj_prefix}/specs/v{int(version):04d}_step-{int(step):09d}_specs.json", spec_doc)
                if calibration and cal_remote:
                    self._upload_json(client, cal_remote, {
                        "schema": 1, "project_id": project_id, "version": int(version),
                        "step": int(step), "saved_at": now, **calibration,
                    })
                self._upload_json(client, f"{proj_prefix}/specs/project_meta_v{int(version):04d}.json", {
                    "project_id": project_id, "latest_version": int(version), "latest_step": int(step),
                    "latest_filename": remote_name, "latest_sha256": checksum, "updated_at": now,
                    "keep_versions": retention, "live_models": live_models, "project": project_meta or {}, "specs": specs or {},
                })
                resume_doc = {
                    "schema": 1,
                    "kind": "resume_state",
                    "resume_ready": True,
                    "project_id": project_id,
                    "project_name": (project_meta or {}).get("name") or project_id,
                    "project": project_meta or {},
                    "latest_version": int(version),
                    "latest_label": f"v{int(version):04d}",
                    "latest_filename": remote_name,
                    "latest_hf_path": uploaded["path"],
                    "latest_sha256": checksum,
                    "step": int(step),
                    "keep_versions": retention,
                    "live_models": live_models,
                    "pruned_models": pruned,
                    "has_calibration": bool(calibration),
                    "calibration_path": cal_remote,
                    "updated_at": now,
                    "specs": specs or {},
                    **(progress_state or {}),
                }
                self._upload_json(client, f"{proj_prefix}/progress/resume_state.json", resume_doc)
                self._upload_json(client, f"{proj_prefix}/progress/stop_step-{int(step):09d}.json", resume_doc)
                usage = None
                try:
                    usage = client.get_storage_space()
                except Exception:
                    pass
                if usage:
                    for key in ("used_label", "live_label", "history_label", "history_bytes"):
                        post_scan_summary["storage_" + key] = usage[key]
                with self._lock:
                    self._last_upload_at = now
                    self._last_upload_label = f"{project_id}/{remote_name}"
                    self._last_retention_scan = post_scan_summary
                    self._last_error = None
                    if usage is not None:
                        self._storage = usage
                return spec_doc

            return self._run_with_reconnect(_do_upload)
        except Exception as exc:
            err_txt = self._scrub(str(exc))
            with self._lock:
                self._last_error = err_txt
            raise HfSyncError(err_txt) from None
        finally:
            self.remove_pending_path(local_path)

    def upload_final_model(
        self,
        project_id: str,
        local_path: Path,
        *,
        model_info: dict[str, Any],
        specs: dict[str, Any] | None = None,
        calibration: dict[str, Any] | None = None,
        project_meta: dict[str, Any] | None = None,
    ) -> dict[str, Any]:
        _validate_upload_path(local_path)
        if not local_path.is_file():
            raise FileNotFoundError(f"Final model missing: {local_path}")
        checksum = _sha256_file(local_path)
        proj_prefix = self._project_prefix(project_id)
        try:
            def _do_final(client: HfHubClient) -> dict[str, Any]:
                remote_path = f"{proj_prefix}/final/{local_path.name}"
                uploaded = client.upload_file(local_path, remote_path, category="model")
                now = time.time()
                spec_doc = {
                    "schema": 1,
                    "kind": "final_model",
                    "project_id": project_id,
                    "project": project_meta or {},
                    "model_id": model_info.get("id"),
                    "name": local_path.name,
                    "step": int(model_info.get("step", 0)),
                    "image_size": int(model_info.get("image_size", 0)),
                    "size_bytes": local_path.stat().st_size,
                    "sha256": checksum,
                    "hf_file_id": uploaded["path"],
                    "hf_repo_id": client.repo_id,
                    "uploaded_at": now,
                    "specs": specs or {},
                }
                self._upload_json(client, f"{proj_prefix}/specs/{local_path.stem}_final_specs.json", spec_doc)
                if calibration:
                    self._upload_json(client, f"{proj_prefix}/calibration/final_s{int(model_info.get('step', 0))}_calibration.json", {
                        "schema": 1, "project_id": project_id, "step": int(model_info.get("step", 0)),
                        "saved_at": now, **calibration,
                    })
                usage = None
                try:
                    usage = client.get_storage_space()
                except Exception:
                    pass
                with self._lock:
                    self._last_upload_at = now
                    self._last_upload_label = f"{project_id}/final/{local_path.name}"
                    self._last_error = None
                    if usage is not None:
                        self._storage = usage
                return spec_doc

            return self._run_with_reconnect(_do_final)
        except Exception as exc:
            err_txt = self._scrub(str(exc))
            with self._lock:
                self._last_error = err_txt
            raise HfSyncError(err_txt) from None

    def upload_metrics_bundle(
        self,
        project_id: str,
        *,
        tag: str,
        train_dir: Path,
        log_path: Path | None = None,
        graph_paths: list[Path] | None = None,
        specs: dict[str, Any] | None = None,
        max_log_bytes: int = 5 * 1024 * 1024,
    ) -> dict[str, Any]:
        safe_tag = re.sub(r"[^A-Za-z0-9._-]", "_", tag).strip("_") or f"s{int(time.time())}"
        proj_prefix = self._project_prefix(project_id)
        def _do_bundle(client: HfHubClient) -> dict[str, list[str]]:
            uploaded_files: dict[str, list[str]] = {"logs": [], "specs": [], "graphs": []}
            metrics_payload: dict[str, Any] = {
                "schema": 1,
                "kind": "metrics_bundle",
                "tag": safe_tag,
                "project_id": project_id,
                "archived_at": time.time(),
                "specs": specs or {},
                "stats": read_json(train_dir / "stats.json", {}) or {},
                "results": read_json(train_dir / "eval" / "results.json", {}) or {},
                "post_test_report": read_json(train_dir / "eval" / "post_test_report.json", {}) or {},
                "history": read_json(train_dir / "eval" / "history.json", {}) or {},
            }
            mname = f"metrics_{safe_tag}.json"
            self._upload_json(client, f"{proj_prefix}/specs/{mname}", metrics_payload)
            uploaded_files["specs"].append(mname)

            if log_path is not None and log_path.is_file():
                self.tmp_dir.mkdir(parents=True, exist_ok=True)
                snap_log = self.tmp_dir / f".log-{secrets.token_hex(6)}.log"
                try:
                    size = log_path.stat().st_size
                    with log_path.open("rb") as src_fh:
                        if size > max_log_bytes:
                            src_fh.seek(size - max_log_bytes)
                            src_fh.readline()
                        raw_text = src_fh.read().decode("utf-8", errors="replace")
                    scrubbed = "\n".join(self._scrub(ln) for ln in raw_text.splitlines())
                    snap_log.write_text(scrubbed + ("\n" if scrubbed else ""), encoding="utf-8")
                    lname = f"train_{safe_tag}.log"
                    client.upload_file(snap_log, f"{proj_prefix}/logs/{lname}", category="log")
                    uploaded_files["logs"].append(lname)
                finally:
                    snap_log.unlink(missing_ok=True)

            for gp in graph_paths or []:
                gp_path = Path(gp)
                if not gp_path.is_file():
                    continue
                _validate_upload_path(gp_path, category="graph")
                gname = f"{safe_tag}_{gp_path.name}"
                client.upload_file(gp_path, f"{proj_prefix}/graphs/{gname}", category="graph")
                uploaded_files["graphs"].append(gname)

            try:
                usage = client.get_storage_space()
                with self._lock:
                    self._storage = usage
            except Exception:
                pass
            return uploaded_files

        return self._run_with_reconnect(_do_bundle)

    def upload_session_handoff(self, project_id: str | None, handoff: dict[str, Any]) -> dict[str, Any]:
        stamp = time.strftime("%Y%m%d_%H%M%S", time.gmtime())
        def _do(client: HfHubClient) -> dict[str, Any]:
            if project_id:
                pfx = self._project_prefix(project_id)
                res = self._upload_json(client, f"{pfx}/progress/handoff_{stamp}.json", handoff)
                self._upload_json(client, f"{pfx}/specs/session_handoff_{stamp}.json", handoff)
                return res
            return self._upload_json(client, f"session_logs/session_handoff_{stamp}.json", handoff)
        return self._run_with_reconnect(_do)

    @staticmethod
    def _meta_sort_key(row: dict[str, Any]) -> tuple[int, float, str]:
        m = re.match(r"^project_meta_v(\d+)\.json$", str(row.get("name") or ""))
        vnum = int(m.group(1)) if m else -1
        return (vnum, float(row.get("ts") or 0.0), str(row.get("name") or ""))

    def _fetch_latest_project_meta(
        self,
        client: HfHubClient,
        files: list[dict[str, Any]],
        project_id: str,
    ) -> dict[str, Any]:
        proj_prefix = f"{self._project_prefix(project_id)}/"
        meta_candidates = [
            f for f in files
            if f["path"].startswith(proj_prefix + "specs/") and f["name"].startswith("project_meta_v") and f["name"].endswith(".json")
        ]
        meta_candidates.sort(key=self._meta_sort_key, reverse=True)
        for cand in meta_candidates:
            doc = client.download_json(cand["path"])
            if doc:
                return doc
        return {}

    def _collect_project_versions(
        self,
        client: HfHubClient,
        files: list[dict[str, Any]],
        project_id: str,
    ) -> list[dict[str, Any]]:
        proj_prefix = f"{self._project_prefix(project_id)}/"
        cal_by_v: dict[int, str] = {}
        model_entries: list[tuple[dict[str, Any], int, int]] = []

        for f in files:
            if f["path"].startswith(proj_prefix + "calibration/"):
                m = re.match(r"^v(\d+)_calibration\.json$", f["name"])
                if m:
                    cal_by_v[int(m.group(1))] = f["path"]
            elif f["path"].startswith(proj_prefix + "models/"):
                m = VERSION_RE.fullmatch(f["name"]) if f["path"] == proj_prefix + "models/" + f["name"] else None
                if m:
                    model_entries.append((f, int(m.group(1)), int(m.group(2))))

        if not model_entries:
            return []

        # Only fetch specs for live models (rolling window) instead of all permanent archived specs.
        active_keys = {(vnum, step) for _, vnum, step in model_entries}
        active_vnums = {vnum for _, vnum, _ in model_entries}
        specs_by_key: dict[tuple[int, int], dict[str, Any]] = {}
        specs_by_v_fallback: dict[int, dict[str, Any]] = {}
        latest_meta: dict[str, Any] = {}
        meta_candidates: list[dict[str, Any]] = []
        spec_files = [f for f in files if f["path"].startswith(proj_prefix + "specs/") and f["name"].endswith(".json")]
        spec_files.sort(key=lambda r: (float(r.get("ts") or 0.0), str(r.get("name") or "")), reverse=True)
        for sf in spec_files:
            m_full = re.match(r"^v(\d+)_step-(\d+)_specs\.json$", sf["name"])
            if m_full:
                key = (int(m_full.group(1)), int(m_full.group(2)))
                if key in active_keys and key not in specs_by_key:
                    doc = client.download_json(sf["path"])
                    if doc:
                        specs_by_key[key] = doc
                        specs_by_v_fallback.setdefault(key[0], doc)
                continue
            m = re.match(r"^v(\d+)_.*_specs\.json$", sf["name"])
            if m:
                vnum = int(m.group(1))
                if vnum in active_vnums and vnum not in specs_by_v_fallback:
                    doc = client.download_json(sf["path"])
                    if doc:
                        specs_by_v_fallback[vnum] = doc
            elif sf["name"].startswith("project_meta_v"):
                meta_candidates.append(sf)

        meta_candidates.sort(key=self._meta_sort_key, reverse=True)
        need_meta = any(
            not (specs_by_key.get((vnum, step)) or specs_by_v_fallback.get(vnum) or {}).get("project")
            for _, vnum, step in model_entries
        )
        if meta_candidates and need_meta:
            for cand in meta_candidates:
                doc = client.download_json(cand["path"])
                if doc:
                    latest_meta = doc
                    break

        model_rows: list[dict[str, Any]] = []
        for f, vnum, step in model_entries:
            sp = specs_by_key.get((vnum, step)) or specs_by_v_fallback.get(vnum) or {}
            model_rows.append({
                "hf_file_id": f["path"],
                "path": f["path"],
                "name": f["name"],
                "project_id": project_id,
                "version": vnum,
                "label": f"v{vnum:04d}",
                "step": step,
                "sha256": sp.get("sha256") or f.get("lfs_sha256"),
                "size_bytes": int(f.get("size") or sp.get("size_bytes") or 0),
                "uploaded_at": _timestamp(sp.get("uploaded_at") or f.get("ts")),
                "specs": sp["specs"] if isinstance(sp.get("specs"), dict) else {},
                "project_meta": sp.get("project") or latest_meta.get("project") or {},
                "calibration_path": cal_by_v.get(vnum),
            })
        model_rows.sort(key=lambda r: (r["version"], r["step"], r["uploaded_at"] or 0), reverse=True)
        return model_rows

    def list_versions(self, project_id: str) -> list[dict[str, Any]]:
        def _do(client: HfHubClient) -> list[dict[str, Any]]:
            files = client.list_files(self._project_prefix(project_id))
            return [
                {k: v for k, v in row.items() if k not in ("calibration_path",)}
                for row in self._collect_project_versions(client, files, project_id)
            ]
        return self._run_with_reconnect(_do)

    @staticmethod
    def _progress_for(client, pid, files, model, *, latest=None):
        """A stale resume pointer must never supply the position for different weights."""
        if not model:
            return {}
        root = f"project-{pid}/progress/"
        paths = {f["path"] for f in files}
        step = int(model["step"])

        def matches(doc):
            return (isinstance(doc, dict) and doc.get("project_id", pid) == pid
                    and doc.get("step") == step
                    and doc.get("latest_version", model["version"]) == model["version"]
                    and doc.get("latest_filename", model["name"]) == model["name"]
                    and doc.get("latest_hf_path", model["path"]) == model["path"]
                    and not (doc.get("latest_sha256") and model.get("sha256")
                             and doc["latest_sha256"] != model["sha256"]))

        if not matches(latest):
            stop_path = root + f"stop_step-{step:09d}.json"
            latest = client.download_json(stop_path) if stop_path in paths else None
        result = dict(latest) if matches(latest) else {}
        exit_path = root + f"exit_step-{step:09d}.json"
        if exit_path in paths:
            event = client.download_json(exit_path)
            if matches(event) and _timestamp(event.get("updated_at")) >= _timestamp(result.get("updated_at")):
                result.pop("stop_reason", None)
                result.update(checkpoint_progress(event))
        return result

    def record_project_exit(self, project_id, result, *, expected_repo=None):
        """Publish the exit reason even if the last upload finished before the worker stopped."""
        step = result.get("committed_step", result.get("step"))
        if step is None or result.get("status") not in ("finished", "stopped"):
            return False
        def publish(client):
            if expected_repo and client.repo_id != expected_repo:
                return False
            prefix = self._project_prefix(project_id)
            pointer = client.download_json(f"{prefix}/progress/resume_state.json") or {}
            if pointer.get("project_id") != project_id or pointer.get("step") != step:
                return False
            doc = {k: pointer[k] for k in ("project_id", "latest_version", "latest_filename",
                                          "latest_hf_path", "latest_sha256") if k in pointer}
            doc.update(step=step, observed_step=result.get("step"), committed_step=step,
                       stage=result["status"], stop_reason=result.get("stop_reason"),
                       total_steps=result.get("total"), updated_at=time.time())
            if step == result.get("step"):
                for key in ("cycle", "total_cycles", "data_pos", "dataset_start_step"):
                    if result.get(key) is not None:
                        doc[key] = result[key]
            self._upload_json(client, f"{prefix}/progress/exit_step-{step:09d}.json", doc)
            return True
        return self._run_with_reconnect(publish)

    def _project_log(self, client, pid, files, model):
        if not model:
            return [], None
        step = model["step"]
        base = f"project-{pid}/logs/train_"
        paths = {f["path"]: f for f in files}
        for tag in (f"final_step-{step:09d}", f"v{model['version']:04d}_step-{step:09d}",
                    f"step-{step:09d}", f"post_test_step-{step:09d}"):
            key = base + tag + ".log"
            if key not in paths or not 0 < paths[key]["size"] <= 6 * 1024**2:
                continue
            try:
                with tempfile.TemporaryDirectory(prefix="hf-log-") as tmp:
                    path = Path(tmp) / "training.log"
                    client.download_file(key, path)
                    with path.open("rb") as fh:
                        fh.seek(max(0, path.stat().st_size - 64 * 1024))
                        lines = fh.read(64 * 1024).decode("utf-8", "replace").splitlines()
                # Older archives contain the end of a shared session log. Show
                # only the final monotone training sequence for this checkpoint.
                tail = []
                bound = step
                for line in reversed(lines):
                    if re.search(r"(Switched to project|Created project|Starting training for)", line):
                        break
                    match = re.search(r"\bstep (\d+)/(\d+) \| loss=", line)
                    if not match:
                        continue
                    current = int(match[1])
                    if current > bound or (tail and current == bound):
                        break
                    tail.append(self._scrub(line[match.start():][:320]))
                    bound = current
                    if len(tail) >= 30:
                        break
                if tail:
                    return tail[::-1], key
            except Exception:
                continue
        return [], None

    def scan_remote_projects(self, *, project_id=None, include_log=False, expected_repo=None) -> list[dict[str, Any]]:
        def _do(client: HfHubClient) -> list[dict[str, Any]]:
            if expected_repo and expected_repo != client.repo_id:
                raise HfSyncError("This project belongs to a different Hugging Face repository.")
            prefix = self._project_prefix(project_id) if project_id else ""
            groups = {}
            for entry in client.list_files(prefix):
                match = re.match(r"^project-([a-z0-9-]+)/", entry["path"])
                if match and (not project_id or match[1] == project_id):
                    groups.setdefault(match[1], []).append(entry)
            discovered = []
            for pid, files in groups.items():
                try:
                    root = self._project_prefix(pid) + "/"
                    resume_path = root + "progress/resume_state.json"
                    raw = (client.download_json(resume_path) or {}) if any(f["path"] == resume_path for f in files) else {}
                    versions = self._collect_project_versions(client, files, pid)
                    newest = versions[0] if versions else None
                    resume = self._progress_for(client, pid, files, newest, latest=raw)
                    meta = resume.get("project") or (newest or {}).get("project_meta")
                    if not isinstance(meta, dict) or not meta:
                        meta = self._fetch_latest_project_meta(client, files, pid).get("project")
                    if not meta and raw.get("project_id", pid) == pid:
                        meta = raw.get("project")
                    meta = meta if isinstance(meta, dict) else {}
                    progress = checkpoint_progress(resume)
                    if newest:
                        progress.setdefault("step", newest["step"])
                    if not resume and newest:
                        progress.update({k: v for k, v in checkpoint_progress(newest["specs"]).items()
                                         if k not in ("stage", "stop_reason", "step")})
                    row = {
                        "id": pid, "name": self._scrub(str(meta.get("name") or resume.get("project_name") or pid)),
                        "image_size": int(meta.get("image_size") or resume.get("image_size") or 360),
                        "arch_preset": str(meta.get("arch_preset") or "nn4_umem"),
                        "loss_type": str(meta.get("loss_type") or "sc_hfr_latent"),
                        "model_config": dict(meta.get("model_config") or {}),
                        "hf_repo_id": client.repo_id, "latest_version": newest["version"] if newest else 0,
                        "latest_step": newest["step"] if newest else 0, "latest_specs": (newest or {}).get("specs") or {},
                        "updated_at": max(_timestamp((newest or {}).get("uploaded_at")), _timestamp(resume.get("updated_at"))),
                        "stop_reason": progress.get("stop_reason"), "stopped_stage": progress.get("stage"),
                        "data_pos": progress.get("data_pos"), "live_models": [r["name"] for r in versions],
                        "resume_state": resume or None, "hf_progress": progress,
                        "versions": [{k: v for k, v in r.items() if k != "calibration_path"} for r in versions],
                        "finals": [{"name": f["name"], "size_bytes": f["size"]} for f in files
                                   if f["path"].startswith(root + "final/") and _is_model_weight_name(f["name"])],
                    }
                    if include_log:
                        row["log"], row["log_path"] = self._project_log(client, pid, files, newest)
                        models = {f["path"].removeprefix(root + "models/"): f["lfs_sha256"] for f in files
                                  if f["path"].startswith(root + "models/") and _is_model_weight_name(f["name"])}
                        plan = {"actual_after": list(models), "retained_oids": models, "deleted_ok": []}
                        try:
                            audit = purge_retired(client, {pid: plan}, verify_only=True)
                        except Exception as exc:
                            audit = {"verified": False, "warning": "Storage verification unavailable (" + type(exc).__name__ + ")."}
                        audit["extra_visible"] = max(0, len(models) - min(len(versions), self.get_keep_versions()))
                        audit["verified"] = bool(audit.get("verified") and not audit["extra_visible"])
                        row["storage_check"] = audit
                    discovered.append(row)
                except (ValueError, TypeError, KeyError, OverflowError) as exc:
                    if project_id:
                        raise HfSyncError(f"Invalid saved metadata for {pid}.") from exc
                    print(f"[HF] Skipped invalid project metadata for {pid} ({type(exc).__name__}).", flush=True)
            discovered.sort(key=lambda r: (r["updated_at"], r["latest_step"]), reverse=True)
            return discovered
        return self._run_with_reconnect(_do)

    def restore_latest_version(
        self,
        project_id: str,
        dest_dir: Path,
        *,
        calibration_dest: Path | None = None,
        progress_dest: Path | None = None,
    ) -> dict[str, Any] | None:
        def _do(client: HfHubClient) -> dict[str, Any] | None:
            proj_pfx = self._project_prefix(project_id)
            files = client.list_files(proj_pfx)
            resume_path = f"{proj_pfx}/progress/resume_state.json"
            resume_doc = client.download_json(resume_path) if any(f["path"] == resume_path for f in files) else None
            versions = self._collect_project_versions(client, files, project_id)
            if not versions:
                return None
            dest_dir.mkdir(parents=True, exist_ok=True)
            for item in versions:
                name = item["name"]
                out = dest_dir / name
                try:
                    dl = client.download_file(item["path"], out, expected_sha256=item.get("sha256"))
                    if not item.get("sha256") and out.suffix.lower() == ".pt":
                        import zipfile
                        if not zipfile.is_zipfile(out):
                            with out.open("rb") as fh:
                                hdr = fh.read(2)
                            if out.stat().st_size < 64 or not hdr.startswith(b"\x80"):
                                raise HfSyncError("Downloaded checkpoint failed header sanity check.", step="restore", kind="integrity")
                    step_name = dest_dir / f"step-{item['step']:09d}.pt"
                    if step_name.exists() and _sha256_file(step_name) != dl["sha256"]:
                        raise FileExistsError(f"Local checkpoint {step_name.name} differs from remote version {name}.")
                    last_pt = dest_dir / "last.pt"
                    if last_pt.is_file():
                        local_last_step = _read_ckpt_step(last_pt)
                        if local_last_step > int(item["step"]):
                            raise FileExistsError(
                                f"Local last.pt (step {local_last_step}) is newer than remote version {name} (step {item['step']})."
                            )
                    if not step_name.exists():
                        try:
                            os.link(out, step_name)
                        except OSError:
                            shutil.copyfile(out, step_name)
                    last_tmp = dest_dir / f".last.{secrets.token_hex(6)}.part"
                    try:
                        try:
                            os.link(out, last_tmp)
                        except OSError:
                            shutil.copyfile(out, last_tmp)
                        last_tmp.replace(last_pt)
                    finally:
                        last_tmp.unlink(missing_ok=True)
                    # Remove temporary version-prefixed download once step-*.pt and last.pt are committed.
                    if out != step_name:
                        out.unlink(missing_ok=True)
                    resume_doc = self._progress_for(client, project_id, files, item, latest=resume_doc)
                    cal_saved = False
                    if calibration_dest is not None and item.get("calibration_path"):
                        cal_doc = client.download_json(item["calibration_path"])
                        if (cal_doc and cal_doc.get("project_id", project_id) == project_id
                                and cal_doc.get("step") == item["step"]):
                            write_json(calibration_dest, cal_doc)
                            cal_saved = True
                    prog_saved = False
                    if progress_dest is not None:
                        # Replace stale metadata even when only the verified step is known.
                        write_json(progress_dest, resume_doc or {"project_id": project_id, "step": item["step"]})
                        prog_saved = bool(resume_doc)
                    return {
                        "hf_file_id": item["hf_file_id"],
                        "hf_repo_id": client.repo_id,
                        "name": name,
                        "version": item["version"],
                        "label": item["label"],
                        "step": item["step"],
                        "sha256": dl["sha256"],
                        "size_bytes": dl["size_bytes"],
                        "specs": item.get("specs") or {},
                        "calibration_restored": cal_saved,
                        "progress_restored": prog_saved,
                        "resume_state": resume_doc,
                        "local_path": str(step_name),
                    }
                except FileExistsError as exc:
                    out.unlink(missing_ok=True)
                    raise HfSyncError(str(exc), step="restore", kind="conflict") from exc
                except HfSyncError as exc:
                    out.unlink(missing_ok=True)
                    if exc.kind in ("auth", "permission", "quota") or exc.http_status in (401, 403):
                        raise
                    continue
                except Exception:
                    out.unlink(missing_ok=True)
                    continue
            raise HfSyncError("No valid Hugging Face checkpoint passed integrity verification.", step="restore", kind="integrity")
        return self._run_with_reconnect(_do)

    def public_status(self) -> dict[str, Any]:
        with self._lock:
            info = scan_hf_secrets(_use_kaggle=False)
            diag = secret_diagnostics()
            manual_active = self._manual_active_locked()
            vault = self._load_vault()
            has_saved_token = bool(vault and (not self._manual_token or (
                vault["token"] == self._manual_token and vault["repo_id"] == self._manual_repo_id)))
            if manual_active:
                connected = bool(self._connected and self._client is not None and self._raw_token == self._manual_token)
                auth_source = "manual"
                configured = True
                repo_id = self._repo_id or self._manual_repo_id
                error = self._manual_last_error or self._last_error
                if not connected and not error:
                    error = "Saved HF token ready — will auto-reconnect on next model output."
            else:
                current = self._matches(info)
                connected = bool(current and self._connected and self._client is not None)
                uses_manual_secret = (info["sources"].get("HF_TOKEN") or {}).get("source") == "manual"
                auth_source = ("manual_secrets" if uses_manual_secret else "secrets") if connected else ""
                configured = info["configured"]
                repo_id = self._repo_id or info["repo_id"]
                error = self._last_error if current else None
                if not info["configured"]:
                    if diag["hf_scan_done"]:
                        error = diag["hint"] or "HF_TOKEN was not found during the one-time startup scan. Enter it manually."
                    elif diag["kaggle_env"] and not diag["last_poll"]:
                        error = "Waiting for one-time Kaggle Secrets check…"
                    elif "HF_TOKEN" in diag["failed_names"]:
                        error = "HF_TOKEN lookup did not succeed on the one-time scan. " + (diag["hint"] or "Add HF_TOKEN manually below.")
                    else:
                        error = "Add HF_TOKEN manually below (or attach HF_TOKEN in Kaggle Secrets before starting)."
                if not connected and self._manual_last_error and self._last_attempt_source == "manual":
                    error = self._manual_last_error
            failed_step = self._manual_last_step if self._last_attempt_source == "manual" else next(
                (r["step"] for r in reversed(self._last_diag) if not r.get("ok")), None
            )
            return {
                "provider": "huggingface",
                "configured": configured,
                "connected": connected,
                "connecting": self._connecting,
                "auth_source": auth_source,
                "manual_active": manual_active,
                "has_saved_token": has_saved_token,
                "portable_mode": True,
                "account": self._masked_user if connected else "",
                "repo_id": repo_id if connected else (info["repo_id"] or ""),
                "private": bool(self._client.private) if (connected and self._client is not None) else None,
                "storage": dict(self._storage) if connected else {},
                "no_raw_data_policy": True,
                "keep_versions": self._keep_versions,
                "pending_uploads": len(self._pending_paths),
                "permanent_folders": list(PERMANENT_SUBFOLDERS),
                "secrets": info["sources"],
                "secret_diag": diag,
                "connected_at": self._connected_at if connected else None,
                "last_upload_at": self._last_upload_at,
                "last_upload_label": self._last_upload_label,
                "last_retention_scan": dict(self._last_retention_scan) if self._last_retention_scan else None,
                "error": error,
                "manual_last_error": self._manual_last_error,
                "manual_last_step": self._manual_last_step,
                "manual_last_kind": self._manual_last_kind,
                "failed_step": failed_step,
                "last_attempt_at": self._last_attempt_at,
                "last_attempt_source": self._last_attempt_source,
                "last_attempt_ok": self._last_attempt_ok,
                "auto_blocked": self._auto_blocked,
                "auto_block_reason": self._auto_block_reason,
                "login_diag": [dict(row) for row in self._last_diag],
            }
