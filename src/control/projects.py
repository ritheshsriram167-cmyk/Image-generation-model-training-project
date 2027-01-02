"""Project-scoped persistent memory: one project always trains the SAME model again and again."""
from __future__ import annotations

import hashlib
import json
import re
import secrets
import threading
import time
from functools import lru_cache
from pathlib import Path
from typing import Any

from src.config import TRAINING_SIZES, read_json, write_json

ALLOWED_IMAGE_SIZES = TRAINING_SIZES


@lru_cache(maxsize=32)
def _sha256_file(path: Path, inode: int, modified_ns: int, size: int) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(4 * 1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def _slugify(name: str) -> str:
    s = re.sub(r"[^a-z0-9]+", "-", name.strip().lower()).strip("-")
    return s[:28] or "project"


class ProjectStore:
    """Persists projects, locked fixed resolution/architecture, and append-only checkpoint versions."""

    def __init__(self, scratch_dir: Path):
        self.scratch = Path(scratch_dir)
        self.root = self.scratch / "projects"
        self.index_path = self.scratch / "projects_index.json"
        self._lock = threading.RLock()

    def _index(self) -> dict[str, Any]:
        if self.index_path.is_file():
            raw = json.loads(self.index_path.read_text(encoding="utf8"))
            if not isinstance(raw, dict) or not isinstance(raw.get("projects"), dict):
                raise ValueError(f"Corrupt projects index: {self.index_path}")
            return raw
        return {"active_id": None, "projects": {}}

    def _save_index(self, idx: dict[str, Any]) -> None:
        self.scratch.mkdir(parents=True, exist_ok=True)
        write_json(self.index_path, idx)

    def list_projects(self) -> dict[str, Any]:
        with self._lock:
            idx = self._index()
            items = []
            for pid, meta in idx["projects"].items():
                versions = self.list_versions(pid)
                items.append({
                    **meta,
                    "version_count": len(versions),
                    "latest_version": versions[0]["version"] if versions else 0,
                    "latest_step": versions[0]["step"] if versions else 0,
                    "latest_hf_synced": bool(versions and versions[0].get("hf_file_id")),
                })
            items.sort(key=lambda r: float(r.get("updated_at") or 0.0), reverse=True)
            return {"active_id": idx.get("active_id"), "projects": items}

    def get_active(self) -> dict[str, Any] | None:
        with self._lock:
            idx = self._index()
            aid = idx.get("active_id")
            if not aid or aid not in idx["projects"]:
                return None
            return dict(idx["projects"][aid])

    def get_project(self, project_id: str) -> dict[str, Any] | None:
        with self._lock:
            idx = self._index()
            row = idx["projects"].get(project_id)
            return dict(row) if row else None

    def model_dir(self, project_id: str) -> Path:
        if not re.fullmatch(r"[a-z0-9-]+", project_id):
            raise ValueError("Invalid project ID.")
        return self.root / project_id / "model"

    def create_project(
        self,
        name: str,
        *,
        image_size: int = 360,
        arch_preset: str = "nn4_umem",
        loss_type: str = "sc_hfr_latent",
        model_config: dict[str, Any] | None = None,
        set_active: bool = True,
    ) -> dict[str, Any]:
        if loss_type != "sc_hfr_latent":
            raise ValueError("Only Fixed SC-HFR is supported for training.")
        clean = name.strip()
        if not clean or len(clean) > 80:
            raise ValueError("Project name must be 1–80 characters.")
        size = int(image_size)
        if size not in ALLOWED_IMAGE_SIZES and size != 32:
            raise ValueError(f"Choose a fixed image size from {ALLOWED_IMAGE_SIZES}.")
        with self._lock:
            idx = self._index()
            pid = f"{_slugify(clean)}-{secrets.token_hex(3)}"
            mdir = self.model_dir(pid)
            (mdir / "checkpoints").mkdir(parents=True, exist_ok=True)
            now = time.time()
            rec = {
                "id": pid,
                "name": clean,
                "image_size": size,
                "arch_preset": str(arch_preset),
                "loss_type": str(loss_type),
                "model_config": dict(model_config or {}),
                "model_dir": str(mdir),
                "hf_repo_id": None,
                "created_at": now,
                "updated_at": now,
            }
            idx["projects"][pid] = rec
            if set_active:
                idx["active_id"] = pid
            self._save_index(idx)
            write_json(self.root / pid / "project.json", rec)
            return dict(rec)

    def import_remote_project(
        self,
        remote: dict[str, Any],
        *,
        set_active: bool = False,
    ) -> dict[str, Any]:
        """Register or update a project discovered in Hugging Face Hub on restart."""
        pid = str(remote["id"])
        if not re.fullmatch(r"[a-z0-9-]+", pid):
            raise ValueError("Invalid remote project ID.")
        with self._lock:
            idx = self._index()
            mdir = self.model_dir(pid)
            (mdir / "checkpoints").mkdir(parents=True, exist_ok=True)
            existing = idx["projects"].get(pid)
            now = time.time()
            if existing:
                rec = dict(existing)
                rec["hf_repo_id"] = remote.get("hf_repo_id") or rec.get("hf_repo_id")
                rec["updated_at"] = max(float(rec.get("updated_at") or 0.0), float(remote.get("updated_at") or now))
                if remote.get("model_config") and not rec.get("model_config"):
                    rec["model_config"] = dict(remote["model_config"])
            else:
                raw_size = remote.get("image_size")
                try:
                    size = int(raw_size) if raw_size is not None else 360
                except (TypeError, ValueError) as exc:
                    raise ValueError(f"Unsupported remote project image_size: {raw_size}") from exc
                if size not in ALLOWED_IMAGE_SIZES and size != 32:
                    raise ValueError(f"Unsupported remote project image_size: {raw_size} (allowed: {ALLOWED_IMAGE_SIZES}).")
                loss_t = str(remote.get("loss_type") or "sc_hfr_latent")
                if loss_t != "sc_hfr_latent":
                    loss_t = "sc_hfr_latent"
                rec = {
                    "id": pid,
                    "name": str(remote.get("name") or pid),
                    "image_size": size,
                    "arch_preset": str(remote.get("arch_preset") or "nn4_umem"),
                    "loss_type": loss_t,
                    "model_config": dict(remote.get("model_config") or {}),
                    "model_dir": str(mdir),
                    "hf_repo_id": remote.get("hf_repo_id"),
                    "created_at": float(remote.get("updated_at") or now),
                    "updated_at": float(remote.get("updated_at") or now),
                }
            idx["projects"][pid] = rec
            if set_active:
                idx["active_id"] = pid
            self._save_index(idx)
            write_json(self.root / pid / "project.json", rec)
            # Merge remote version records without losing local entries.
            rows = self.list_versions(pid)
            by_key = {(int(r.get("version", 0)), int(r.get("step", 0))): r for r in rows}
            for rv in remote.get("versions") or []:
                key = (int(rv["version"]), int(rv["step"]))
                if key in by_key:
                    if rv.get("hf_file_id"):
                        by_key[key]["hf_file_id"] = rv["hf_file_id"]
                    if rv.get("specs") and not by_key[key].get("metrics"):
                        by_key[key]["metrics"] = dict(rv["specs"])
                else:
                    by_key[key] = {
                        "version": int(rv["version"]),
                        "label": f"v{int(rv['version']):04d}",
                        "step": int(rv["step"]),
                        "filename": f"step-{int(rv['step']):09d}.pt",
                        "hf_filename": rv.get("name") or f"v{int(rv['version']):04d}_step-{int(rv['step']):09d}.pt",
                        "sha256": rv.get("sha256"),
                        "size_bytes": int(rv.get("size_bytes") or 0),
                        "created_at": float(rv.get("uploaded_at") or now),
                        "hf_file_id": rv.get("hf_file_id"),
                        "synced_at": float(rv.get("uploaded_at") or now),
                        "metrics": dict(rv.get("specs") or {}),
                    }
            merged = sorted(by_key.values(), key=lambda r: (int(r.get("version", 0)), int(r.get("step", 0))), reverse=True)
            write_json(self._versions_path(pid), merged)
            return dict(rec)

    def select_project(self, project_id: str) -> dict[str, Any]:
        with self._lock:
            idx = self._index()
            if project_id not in idx["projects"]:
                raise ValueError(f"Unknown project: {project_id}")
            idx["active_id"] = project_id
            idx["projects"][project_id]["updated_at"] = time.time()
            self._save_index(idx)
            write_json(self.root / project_id / "project.json", idx["projects"][project_id])
            return dict(idx["projects"][project_id])

    def update_project(self, project_id: str, **fields) -> dict[str, Any]:
        with self._lock:
            idx = self._index()
            if project_id not in idx["projects"]:
                raise ValueError(f"Unknown project: {project_id}")
            rec = idx["projects"][project_id]
            if fields.get("loss_type", "sc_hfr_latent") != "sc_hfr_latent":
                raise ValueError("Only Fixed SC-HFR is supported for training.")
            for k, v in fields.items():
                if k in (
                    "hf_repo_id", "model_config", "last_dataset_ids", "last_subset_id",
                    "loss_type", "arch_preset", "lr_schedule", "ema_update_every", "ema_decay", "dual_ema",
                    "lr", "final_lr", "warmup_steps", "weight_decay", "grad_clip", "optimizer",
                    "batch_per_gpu", "grad_accum", "cycles", "eval_every_cycles", "patience",
                    "time_shift", "min_snr_gamma", "direction_loss_weight", "repa_weight",
                    "caption_dropout",
                    "checkpoint_minutes", "show_results_after_training", "results_every_cycles",
                ):
                    rec[k] = v
            rec["updated_at"] = time.time()
            self._save_index(idx)
            write_json(self.root / project_id / "project.json", rec)
            return dict(rec)

    def _versions_path(self, project_id: str) -> Path:
        return self.model_dir(project_id) / "versions.json"

    def list_versions(self, project_id: str) -> list[dict[str, Any]]:
        rows = read_json(self._versions_path(project_id), [])
        if not isinstance(rows, list):
            return []
        return sorted(rows, key=lambda r: (int(r.get("version", 0)), int(r.get("step", 0))), reverse=True)

    def register_version(
        self,
        project_id: str,
        ckpt_path: Path,
        *,
        step: int,
        metrics: dict[str, Any] | None = None,
        hf_file_id: str | None = None,
        version_override: int | None = None,
        filename_override: str | None = None,
    ) -> dict[str, Any]:
        """Append a new immutable version record (never deletes prior version entries)."""
        stat = ckpt_path.stat()
        size_b = stat.st_size
        stamp = (stat.st_ino, stat.st_mtime_ns, size_b)
        sha = _sha256_file(ckpt_path, *stamp)
        with self._lock:
            current = ckpt_path.stat()
            if (current.st_ino, current.st_mtime_ns, current.st_size) != stamp:
                raise RuntimeError("Checkpoint changed during registration")
            rows = self.list_versions(project_id)
            next_v = int(version_override) if version_override else ((rows[0]["version"] + 1) if rows else 1)
            # Reuse existing record if exact same filename/step already registered.
            for existing in rows:
                if existing.get("step") == int(step) and existing.get("sha256") == sha and sha:
                    if hf_file_id and not existing.get("hf_file_id"):
                        existing["hf_file_id"] = hf_file_id
                        existing["synced_at"] = time.time()
                        write_json(self._versions_path(project_id), rows)
                    return dict(existing)
            entry = {
                "version": next_v,
                "label": f"v{next_v:04d}",
                "step": int(step),
                "filename": filename_override or ckpt_path.name,
                "hf_filename": f"v{next_v:04d}_step-{int(step):09d}.pt",
                "sha256": sha,
                "size_bytes": size_b,
                "created_at": time.time(),
                "hf_file_id": hf_file_id,
                "synced_at": time.time() if hf_file_id else None,
                "metrics": {
                    k: (metrics or {}).get(k)
                    for k in ("loss", "val", "cqi", "l_cqi", "clip", "clip_top1_pct", "kid", "prompt_top1_pct", "loss_type", "cycle")
                    if (metrics or {}).get(k) is not None
                },
            }
            rows.append(entry)
            rows.sort(key=lambda r: (int(r.get("version", 0)), int(r.get("step", 0))), reverse=True)
            write_json(self._versions_path(project_id), rows)
            self.update_project(project_id)
            return dict(entry)

    def mark_version_synced(self, project_id: str, version: int, hf_file_id: str, *, hf_repo_id: str | None = None) -> None:
        with self._lock:
            rows = self.list_versions(project_id)
            for row in rows:
                if int(row.get("version", 0)) == int(version):
                    row["hf_file_id"] = hf_file_id
                    row["synced_at"] = time.time()
                    break
            write_json(self._versions_path(project_id), rows)
            if hf_repo_id:
                self.update_project(project_id, hf_repo_id=hf_repo_id)
