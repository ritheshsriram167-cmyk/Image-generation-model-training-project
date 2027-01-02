"""Atomic state machine and heartbeat tracking persisted to state.json."""
import copy
import threading
import time
from pathlib import Path
from typing import Any

from src.config import read_json, write_json

STATES = (
    "not_started",
    "listing",
    "processing",
    "verifying",
    "ready",
    "training",
    "finished",
    "stopped",
    "failed",
)
ACTIVE_STATES = {"listing", "processing", "verifying", "training"}


class StateStore:
    """Thread-safe atomic JSON state manager returning deep copies to callers."""

    def __init__(self, path: Path):
        self.path = path
        self._lock = threading.Lock()
        self.data = self._load()

    def _default(self) -> dict[str, Any]:
        return {
            "stage": "not_started",
            "datasets": [],
            "subset_id": None,
            "data_run_id": None,
            "train_run_id": None,
            "stop_requested": False,
            "stop_reason": None,
            "resume_pending": False,
            "train_when_ready": False,
            "model_exports": {},
            "final_model_id": None,
            "completed_step": None,
            "export_error": None,
            "error": None,
            "restarts": 0,
            "last_heartbeat": None,
            "updated_at": time.time(),
            "prep": {
                "stage": "not_started",
                "datasets": [],
                "total": 0,
                "eta": None,
                "error": None,
                "counts": {"found": 0, "rejected": 0, "cleaned": 0, "captioned": 0, "encoded": 0},
                "reasons": {},
            },
        }

    def _load(self) -> dict[str, Any]:
        raw = read_json(self.path)
        if not isinstance(raw, dict):
            return self._default()
        base = self._default()
        base.update(raw)
        if base.get("stage") not in STATES:
            base["stage"] = "not_started"
        return base

    def get(self) -> dict[str, Any]:
        with self._lock:
            return copy.deepcopy(self.data)

    def update(self, **fields) -> dict[str, Any]:
        with self._lock:
            if "stage" in fields and fields["stage"] not in STATES:
                raise ValueError(f"Invalid state: {fields['stage']}")
            self.data.update(copy.deepcopy(fields))
            self.data["updated_at"] = time.time()
            write_json(self.path, self.data)
            return copy.deepcopy(self.data)

    def update_prep(self, **fields) -> dict[str, Any]:
        with self._lock:
            prep = copy.deepcopy(self.data.get("prep", {}))
            prep.update(copy.deepcopy(fields))
            self.data["prep"] = prep
            if prep.get("stage") in ("listing","processing","verifying"):
                self.data["last_heartbeat"] = time.time()
            self.data["updated_at"] = time.time()
            write_json(self.path, self.data)
            return copy.deepcopy(self.data)

    def touch_heartbeat(self, ts: float | None = None) -> None:
        with self._lock:
            self.data["last_heartbeat"] = ts or time.time()
            self.data["updated_at"] = time.time()
            write_json(self.path, self.data)

    def invalidate_selection(self, datasets: list[str], subset_id: str | None = None) -> None:
        with self._lock:
            clean_ds = sorted(set(datasets))
            self.data.update({
                "stage": "not_started",
                "datasets": clean_ds,
                "subset_id": subset_id,
                "data_run_id": None,
                "train_run_id": None,
                "stop_requested": False,
                "stop_reason": None,
                "resume_pending": False,
                "train_when_ready": False,
                "force": False,
                "eval_running": False,
                "eval_error": None,
                "completed_step": None,
                "final_model_id": None,
                "export_error": None,
                "error": None,
                "restarts": 0,
                "prep": {
                    "stage": "not_started",
                    "datasets": clean_ds,
                    "total": 0,
                    "eta": None,
                    "error": None,
                    "counts": {"found": 0, "rejected": 0, "cleaned": 0, "captioned": 0, "encoded": 0},
                    "reasons": {},
                },
                "updated_at": time.time(),
            })
            write_json(self.path, self.data)
