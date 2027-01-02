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
                    "hf_model_count": sum(bool(v.get("hf_file_id")) for v in versions),
                    "latest_version": versions[0]["version"] if versions else 0,
                    "latest_step": versions[0]["step"] if versions else 0,
                    "latest_hf_step": next((v["step"] for v in versions if v.get("hf_file_id")), None),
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
                if rec.get("hf_repo_id") and remote.get("hf_repo_id") and rec["hf_repo_id"] != remote["hf_repo_id"]:
                    raise ValueError("Project ID already belongs to another Hugging Face repository.")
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
            rec["hf_progress"] = dict(remote.get("hf_progress") or {})
            rec["hf_checked_at"] = now
            rec["hf_model_count"] = len(remote.get("versions") or [])
            idx["projects"][pid] = rec
            if set_active:
                idx["active_id"] = pid
            self._save_index(idx)
            write_json(self.root / pid / "project.json", rec)
            # Merge remote version records without losing local entries.
            rows = self.list_versions(pid)
            by_key = {(int(r.get("version", 0)), int(r.get("step", 0))): r for r in rows}
            if "versions" in remote:
                live_paths = {rv.get("hf_file_id") for rv in remote.get("versions") or []}
                for row in rows:
                    if row.get("hf_file_id") and row["hf_file_id"] not in live_paths:
                        row["hf_file_id"] = None
                        row["pruned_remote_at"] = now
            for rv in remote.get("versions") or []:
                key = (int(rv["version"]), int(rv["step"]))
                if key in by_key:
                    if rv.get("hf_file_id"):
                        current = by_key[key]
                        current["hf_file_id"] = rv["hf_file_id"]
                        current["hf_filename"] = rv.get("name") or Path(rv["hf_file_id"]).name
                        current.pop("pruned_remote_at", None)
                        if not current.get("sha256"):
                            current["sha256"] = rv.get("sha256")
                        if not current.get("size_bytes"):
                            current["size_bytes"] = int(rv.get("size_bytes") or 0)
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
                    if existing.get("local_deleted") and ckpt_path.is_file():
                        existing.pop("local_deleted", None)
                        existing.pop("pruned_local_at", None)
                        existing["filename"] = filename_override or ckpt_path.name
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

    def enforce_model_retention(
        self,
        project_id: str,
        *,
        keep_versions: int = 3,
        protected_paths: set[str] | None = None,
        live_remote_names: set[str] | None = None,
    ) -> dict[str, Any]:
        """Scan a local project's checkpoints & versions.json; delete older `step-*.pt` files past `keep_versions`."""
        limit = max(1, int(keep_versions))
        with self._lock:
            mdir = self.model_dir(project_id)
            ckpt_dir = mdir / "checkpoints"
            protected = {str(Path(p).resolve()) for p in (protected_paths or ()) if p}
            pending_doc = read_json(mdir / "hf_pending.json", {}) or {}
            protected.update(str(Path(p).resolve()) for p in (pending_doc.get("paths") or ()) if p)
            rows = self.list_versions(project_id)
            reserved_names = {"last.pt", "best.pt", "autoguidance.pt"}
            keep_filenames: set[str] = set()
            for r in rows[:limit]:
                fn = r.get("filename")
                if fn:
                    keep_filenames.add(str(fn))
            deleted_files: list[str] = []
            deleted_versions: list[int] = []
            protected_kept: list[str] = []
            failed_delete: list[str] = []
            before_files: list[str] = []
            expected_keep: list[str] = []
            expected_delete: list[str] = []
            after_files: list[str] = []
            errors: list[str] = []
            now = time.time()

            if ckpt_dir.is_dir():
                root_res = self.root.resolve()
                dir_res = ckpt_dir.resolve()
                # Also rank physical step-*.pt files descending by step so unregistered extras are trimmed too.
                disk_steps: list[tuple[int, Path]] = []
                for fp in ckpt_dir.glob("step-*.pt"):
                    if fp.is_symlink() or not fp.is_file():
                        continue
                    try:
                        step_num = int(fp.stem.split("-", 1)[1])
                    except (ValueError, IndexError):
                        continue
                    disk_steps.append((step_num, fp))
                disk_steps.sort(key=lambda pair: (pair[0], pair[1].name), reverse=True)
                before_files = [fp.name for _, fp in disk_steps]
                keep_disk_names = {fp.name for _, fp in disk_steps[:limit]} | keep_filenames | reserved_names
                expected_keep = sorted(name for name in before_files if name in keep_disk_names)
                expected_delete = [name for name in before_files if name not in keep_disk_names]

                for _step_num, fp in disk_steps:
                    if fp.name in keep_disk_names:
                        continue
                    try:
                        resolved = fp.resolve()
                        if resolved.parent != dir_res or not resolved.is_relative_to(root_res):
                            continue
                        if str(resolved) in protected:
                            protected_kept.append(fp.name)
                            continue
                        fp.unlink(missing_ok=True)
                        if fp.exists():
                            failed_delete.append(fp.name)
                            errors.append(f"{fp.name}: CANNOT DELETE (still exists on disk)")
                        else:
                            deleted_files.append(fp.name)
                    except OSError as exc:
                        failed_delete.append(fp.name)
                        errors.append(f"{fp.name}: CANNOT DELETE ({exc})")
                after_files = sorted(
                    fp.name for fp in ckpt_dir.glob("step-*.pt")
                    if not fp.is_symlink() and fp.is_file()
                )

            # Update versions.json metadata (keep version history, flag deleted local/remote weights cleanly).
            changed = False
            for idx, r in enumerate(rows):
                fn = str(r.get("filename") or "")
                if idx >= limit and fn in deleted_files and not r.get("local_deleted"):
                    r["local_deleted"] = True
                    r["pruned_local_at"] = now
                    deleted_versions.append(int(r.get("version") or 0))
                    changed = True
                if live_remote_names is not None and r.get("hf_file_id"):
                    rname = str(r.get("hf_filename") or Path(str(r["hf_file_id"])).name)
                    if rname not in live_remote_names:
                        r["hf_file_id"] = None
                        r["pruned_remote_at"] = now
                        changed = True
            if changed:
                write_json(self._versions_path(project_id), rows)

            return {
                "project_id": project_id,
                "keep_versions": limit,
                "before_files": before_files,
                "expected_keep": expected_keep,
                "expected_delete": expected_delete,
                "deleted_files": deleted_files,
                "deleted_versions": deleted_versions,
                "protected_kept": protected_kept,
                "still_present": failed_delete,
                "after_files": after_files,
                "verified_clean": bool(not failed_delete and len(after_files) <= max(limit, len(expected_keep) + len(protected_kept))),
                "errors": errors,
            }

    def enforce_all_projects_retention(
        self,
        *,
        keep_versions: int = 3,
        protected_fn=None,
        remote_live_by_project: dict[str, set[str]] | None = None,
    ) -> dict[str, Any]:
        """Scan every local project and delete older local model checkpoints exceeding `keep_versions`."""
        with self._lock:
            idx = self._index()
            pids = sorted(idx["projects"].keys())
        per_project: dict[str, dict[str, Any]] = {}
        total_deleted = 0
        for pid in pids:
            prot = protected_fn(pid) if protected_fn is not None else None
            live_rem = (remote_live_by_project or {}).get(pid)
            res = self.enforce_model_retention(
                pid,
                keep_versions=keep_versions,
                protected_paths=prot,
                live_remote_names=live_rem,
            )
            per_project[pid] = res
            total_deleted += len(res["deleted_files"])
        return {
            "keep_versions": max(1, int(keep_versions)),
            "projects_scanned": len(pids),
            "total_deleted_local": total_deleted,
            "per_project": per_project,
        }
