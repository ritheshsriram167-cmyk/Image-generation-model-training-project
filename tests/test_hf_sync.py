"""Tests for private Hugging Face Hub cloud storage, rolling retention, strict one-time secret scan & manual token UI."""
from __future__ import annotations

import hashlib
import json
import shutil
from pathlib import Path
from types import SimpleNamespace

import pytest
from fastapi.testclient import TestClient

from src.config import load_config
from src.control import hf_sync as hf_mod
from src.control import secrets_scanner as ss
from src.control.hf_sync import HfSync
from src.server.api import create_app


class _FakeHttpError(RuntimeError):
    def __init__(self, msg: str, status_code: int):
        super().__init__(msg)
        self.response = SimpleNamespace(status_code=status_code)


class _FakeHfApi:
    """In-memory mock matching the `huggingface_hub.HfApi` calls used by `HfHubClient`."""

    def __init__(self, valid_token: str, username: str = "demo-user", *, fail_whoami_status: int | None = None, fail_create_status: int | None = None):
        self.valid_token = valid_token
        self.username = username
        self.fail_whoami_status = fail_whoami_status
        self.fail_create_status = fail_create_status
        self.repos: dict[str, dict[str, bytes]] = {}
        self.calls: list[tuple[str, str]] = []

    def _check_tok(self, token: str):
        if token != self.valid_token:
            raise _FakeHttpError("401 Unauthorized: invalid token", 401)

    def whoami(self, *, token: str):
        self.calls.append(("whoami", token))
        if self.fail_whoami_status is not None:
            raise _FakeHttpError(f"HTTP {self.fail_whoami_status}", self.fail_whoami_status)
        self._check_tok(token)
        return {"name": self.username, "type": "user"}

    def create_repo(self, *, repo_id: str, repo_type: str, private: bool, exist_ok: bool, token: str):
        self.calls.append(("create_repo", repo_id))
        if self.fail_create_status is not None:
            raise _FakeHttpError(f"HTTP {self.fail_create_status}", self.fail_create_status)
        self._check_tok(token)
        assert repo_type == "model" and private is True
        self.repos.setdefault(repo_id, {})

    def repo_info(self, *, repo_id: str, repo_type: str, files_metadata: bool, token: str):
        self._check_tok(token)
        files = self.repos.get(repo_id, {})
        siblings = [SimpleNamespace(rfilename=p, size=len(b)) for p, b in files.items()]
        return SimpleNamespace(private=True, siblings=siblings, usedStorage=sum(len(b) for b in files.values()))

    def list_repo_tree(self, *, repo_id: str, repo_type: str, path_in_repo: str | None, recursive: bool, token: str):
        self._check_tok(token)
        files = self.repos.get(repo_id, {})
        prefix = (path_in_repo.strip("/") + "/") if path_in_repo else ""
        out = []
        for idx, (path, data) in enumerate(sorted(files.items())):
            if prefix and not path.startswith(prefix):
                continue
            out.append(SimpleNamespace(path=path, size=len(data), last_commit=None))
        return out

    def upload_file(self, *, path_or_fileobj: str, path_in_repo: str, repo_id: str, repo_type: str, commit_message: str, token: str):
        self._check_tok(token)
        self.repos.setdefault(repo_id, {})[path_in_repo] = Path(path_or_fileobj).read_bytes()

    def delete_file(self, *, path_in_repo: str, repo_id: str, repo_type: str, commit_message: str, token: str):
        self._check_tok(token)
        self.repos.setdefault(repo_id, {}).pop(path_in_repo, None)

    def make_downloader(self):
        def _dl(*, repo_id: str, filename: str, repo_type: str, local_dir: str, token: str) -> str:
            self._check_tok(token)
            data = self.repos[repo_id][filename]
            out = Path(local_dir) / filename
            out.parent.mkdir(parents=True, exist_ok=True)
            out.write_bytes(data)
            return str(out)
        return _dl


def test_hf_strict_one_time_scan_never_repeats_when_missing(monkeypatch):
    import sys
    ss.reset_secret_cache()
    for k in ("HF_TOKEN", "HF_REPO_ID", "HUGGINGFACE_TOKEN"):
        monkeypatch.delenv(k, raising=False)

    lookups = {"hf": 0}

    class _CountingSecretsClient:
        def get_secret(self, name: str):
            if "HF" in name.upper():
                lookups["hf"] += 1
            raise KeyError(name)

    monkeypatch.setitem(sys.modules, "kaggle_secrets", SimpleNamespace(UserSecretsClient=_CountingSecretsClient))
    ss.refresh_live_secrets(full=True, force=True, include_hf=True)
    assert ss.secret_diagnostics()["hf_scan_done"] is True
    first_count = lookups["hf"]
    assert first_count >= 1

    # Subsequent calls MUST NOT re-scan HF_TOKEN / HF_REPO_ID ever again in this session!
    ss.refresh_live_secrets(full=True, force=True, include_hf=True)
    ss.scan_hf_secrets(_use_kaggle=True, force_refresh=True)
    assert lookups["hf"] == first_count
    ss.reset_secret_cache()


def test_hf_sync_upload_rolling_ten_retention_restore_and_raw_block(tmp_path, monkeypatch):
    ss.reset_secret_cache()
    tok = "hf_DummyWriteToken_123456789"
    fake = _FakeHfApi(tok, username="studio-dev")
    hs = HfSync(tmp_path / "sync", api=fake, downloader=fake.make_downloader(), use_kaggle_secrets=False, keep_versions=10)

    # Connect manually (session-only memory)
    st = hs.manual_connect(tok, repo_id="studio-dev/my-lab-private")
    assert st["connected"] is True
    assert st["repo_id"] == "studio-dev/my-lab-private"
    assert st["manual_active"] is True
    assert st["storage"]["total_bytes"] == 100 * 1024**3
    assert tok not in json.dumps(st)

    # Upload 12 checkpoints -> keep ONLY newest 10 in models/; keep ALL specs/calibration permanently.
    pid = "cars-360-aaa111"
    for v in range(1, 13):
        ckpt = tmp_path / f"step-{v * 100:09d}.pt"
        ckpt.write_bytes(f"weights-v{v}".encode("utf-8"))
        hs.upload_model_version(
            pid, ckpt, version=v, step=v * 100,
            specs={"loss": 1.0 / v, "cqi": 40.0 + v},
            calibration={"step": v * 100, "updates": v},
            project_meta={"name": "Cars 360", "image_size": 360},
            keep_versions=10,
        )

    repo_files = fake.repos["studio-dev/my-lab-private"]
    model_files = sorted(p for p in repo_files if p.startswith(f"project-{pid}/models/"))
    spec_files = sorted(p for p in repo_files if p.startswith(f"project-{pid}/specs/v"))
    assert len(model_files) == 10
    assert f"project-{pid}/models/v0001_step-000000100.pt" not in repo_files
    assert f"project-{pid}/models/v0002_step-000000200.pt" not in repo_files
    assert f"project-{pid}/models/v0012_step-000001200.pt" in repo_files
    assert len(spec_files) == 12

    # Metrics bundle archives logs & generated graph PNGs permanently.
    tdir = tmp_path / "train"
    (tdir / "eval").mkdir(parents=True)
    (tdir / "stats.json").write_text('{"step": 1200}', encoding="utf-8")
    log_p = tmp_path / "lab.log"
    log_p.write_text(f"train ok token={tok}\n", encoding="utf-8")
    graph_p = tmp_path / "loss_curve.png"
    graph_p.write_bytes(b"\x89PNG\r\n\x1a\nchart")
    bundle = hs.upload_metrics_bundle(pid, tag="v0012", train_dir=tdir, log_path=log_p, graph_paths=[graph_p])
    assert bundle["logs"] == ["train_v0012.log"]
    assert bundle["graphs"] == ["v0012_loss_curve.png"]
    assert tok.encode() not in repo_files[f"project-{pid}/logs/train_v0012.log"]

    # Raw dataset image strictly rejected.
    raw_img = tmp_path / "val_images" / "photo.png"
    raw_img.parent.mkdir(parents=True)
    raw_img.write_bytes(b"\x89PNG")
    with pytest.raises(ValueError):
        hs.upload_model_version(pid, raw_img, version=13, step=1300)

    # Restore newest valid checkpoint + calibration JSON (and leave no orphaned v*_step-*.pt duplicate).
    restored = hs.restore_latest_version(pid, tmp_path / "restored", calibration_dest=tmp_path / "cal.json")
    assert restored is not None and restored["version"] == 12 and restored["calibration_restored"] is True
    assert (tmp_path / "restored" / "last.pt").read_bytes() == b"weights-v12"
    assert (tmp_path / "restored" / "step-000001200.pt").read_bytes() == b"weights-v12"
    assert not list((tmp_path / "restored").glob("v*_step-*.pt"))
    assert json.loads((tmp_path / "cal.json").read_text(encoding="utf-8"))["updates"] == 12

    # Listing versions must only fetch specs for live models (10), never pruned archived specs (v1, v2).
    dl_paths: list[str] = []
    orig_dl = fake.make_downloader()
    def _spy_dl(**kw):
        dl_paths.append(kw["filename"])
        return orig_dl(**kw)
    hs_spy = HfSync(tmp_path / "spy", api=fake, downloader=_spy_dl, use_kaggle_secrets=False, keep_versions=10)
    hs_spy.manual_connect(tok, repo_id="studio-dev/my-lab-private")
    vers = hs_spy.list_versions(pid)
    assert len(vers) == 10
    assert len([p for p in dl_paths if p.endswith("_specs.json")]) == 10
    assert not any("/v0001_" in p or "/v0002_" in p for p in dl_paths)

    # Scan remote projects discovers project cleanly.
    discovered = hs.scan_remote_projects()
    assert len(discovered) == 1 and discovered[0]["id"] == pid and discovered[0]["latest_version"] == 12


def test_hf_api_endpoints_diagnostics_security_and_no_mega_ui(tmp_path, monkeypatch):
    from src.control import controller as ctrl_mod
    ss.reset_secret_cache()
    tok = "hf_ValidEndpointToken_999"
    bad_tok = "hf_WrongEndpointToken_000"
    fake = _FakeHfApi(tok, username="api-user")
    monkeypatch.setattr(ctrl_mod, "HfSync", lambda *a, **kw: HfSync(*a, api=fake, downloader=fake.make_downloader(), **kw))
    for k in ("HF_TOKEN", "HF_REPO_ID"):
        monkeypatch.delenv(k, raising=False)

    c = load_config(tiny=True, overrides={"storage": {"scratch_dir": str(tmp_path), "backup": "none"}})
    with TestClient(create_app(c, "tok-hf-ui")) as client:
        # Unauth rejected
        assert client.post("/api/hf/manual-connect", json={"token": tok}).status_code == 401
        client.get("/?token=tok-hf-ui")

        # Cross-origin rejected
        assert client.post("/api/hf/manual-connect", json={"token": tok}, headers={"Origin": "https://evil.example"}).status_code == 403

        # Wrong token surfaces scrubbed 401 diag and is not masked on /api/status
        bad = client.post("/api/hf/manual-connect", json={"token": bad_tok})
        assert bad.status_code == 200
        bd = bad.json()
        assert bd["connected"] is False and bd["failed_step"] == "whoami"
        assert bad_tok not in json.dumps(bd)
        st_after = client.get("/api/status").json()["hf"]
        assert st_after["manual_last_error"] == bd["error"]
        assert st_after["error"] == bd["error"]

        # Valid token connects, reports 100 GiB tier, never echoes token
        ok = client.post("/api/hf/manual-connect", json={"token": tok, "repo_id": "api-user/lab-test"})
        assert ok.status_code == 200
        od = ok.json()
        assert od["connected"] is True and od["repo_id"] == "api-user/lab-test"
        assert od["manual_active"] is True
        assert tok not in json.dumps(od)

        # Clear wipes token from memory
        cl = client.post("/api/hf/manual-clear", json={}).json()
        assert cl["connected"] is False and cl["manual_active"] is False

        # Old MEGA routes are gone
        assert client.get("/api/mega/status").status_code == 404

    html = (Path(__file__).resolve().parents[1] / "web/index.html").read_text(encoding="utf-8")
    assert "mega" not in html.lower()
    assert "console.log" not in html
    for marker in ('id="hfManualForm"', 'id="hfManualToken"', 'id="hfDiagWrap"', 'id="hfDiagLog"', 'action("hf/manual-connect"'):
        assert marker in html


def test_hf_scoped_token_403_on_create_falls_back_to_existing_repo_and_read_only_rejected(tmp_path):
    ss.reset_secret_cache()
    tok = "hf_ScopedExistingRepo_123"
    # Existing repo succeeds via repo_info fallback when create_repo returns 403.
    fake_scoped = _FakeHfApi(tok, username="scoped-user", fail_create_status=403)
    fake_scoped.repos["scoped-user/image-training-lab"] = {}
    hs = HfSync(tmp_path / "scoped", api=fake_scoped, downloader=fake_scoped.make_downloader(), use_kaggle_secrets=False)
    st = hs.manual_connect(tok)
    assert st["connected"] is True
    assert st["repo_id"] == "scoped-user/image-training-lab"

    # Read-only role fails fast with clean non-redacted hint.
    class _ReadOnlyApi(_FakeHfApi):
        def whoami(self, *, token: str):
            return {"name": "ro-user", "auth": {"accessToken": {"role": "read"}}}

    ro_hs = HfSync(tmp_path / "ro", api=_ReadOnlyApi(tok), use_kaggle_secrets=False)
    ro_st = ro_hs.manual_connect(tok)
    assert ro_st["connected"] is False
    assert ro_st["failed_step"] == "ensure_repo"
    assert "[REDACTED]" not in ro_st["error"]
    hint = [r for r in ro_st["login_diag"] if r["step"] == "ensure_repo"][0].get("hint", "")
    assert "[REDACTED]" not in hint


def test_hf_rolling_ten_deletes_previous_ten_and_reports_prune_errors(tmp_path, monkeypatch):
    """Uploading 20 updates keeps only v0011..v0020; transient delete error retries; persistent error reports."""
    ss.reset_secret_cache()
    monkeypatch.setattr(hf_mod.time, "sleep", lambda _s: None)
    tok = "hf_RollingRetentionToken_456"

    class _FlakyDeleteApi(_FakeHfApi):
        def __init__(self, *a, **kw):
            super().__init__(*a, **kw)
            self.fail_once: set[str] = set()
            self.fail_always: set[str] = set()
            self.delete_attempts: dict[str, int] = {}

        def delete_file(self, *, path_in_repo: str, repo_id: str, repo_type: str, commit_message: str, token: str):
            self.delete_attempts[path_in_repo] = self.delete_attempts.get(path_in_repo, 0) + 1
            if path_in_repo in self.fail_always:
                raise RuntimeError("HTTP 500 permanent delete failure")
            if path_in_repo in self.fail_once:
                self.fail_once.discard(path_in_repo)
                raise RuntimeError("HTTP 429 transient rate limit")
            return super().delete_file(
                path_in_repo=path_in_repo, repo_id=repo_id, repo_type=repo_type,
                commit_message=commit_message, token=token,
            )

    fake = _FlakyDeleteApi(tok, username="roll-user")
    hs = HfSync(tmp_path / "roll", api=fake, downloader=fake.make_downloader(), use_kaggle_secrets=False, keep_versions=10)
    hs.manual_connect(tok, repo_id="roll-user/auto-ten")

    pid = "auto-ten-123"
    fake.fail_once.add(f"project-{pid}/models/v0001_step-000000100.pt")
    for v in range(1, 21):
        ckpt = tmp_path / f"m_{v:02d}.pt"
        ckpt.write_bytes(f"w-{v}".encode("utf-8"))
        spec = hs.upload_model_version(pid, ckpt, version=v, step=v * 100, keep_versions=10)
        assert not spec.get("prune_errors")

    repo_files = fake.repos["roll-user/auto-ten"]
    models = sorted(p.rsplit("/", 1)[-1] for p in repo_files if p.startswith(f"project-{pid}/models/"))
    assert models == [f"v{v:04d}_step-{v * 100:09d}.pt" for v in range(11, 21)]
    assert fake.delete_attempts[f"project-{pid}/models/v0001_step-000000100.pt"] == 2
    specs = [p for p in repo_files if p.startswith(f"project-{pid}/specs/v")]
    assert len(specs) == 20

    # Persistent delete failure must be surfaced in prune_errors instead of silently swallowed.
    stuck = f"project-{pid}/models/v0011_step-000001100.pt"
    fake.fail_always.add(stuck)
    ckpt21 = tmp_path / "m_21.pt"
    ckpt21.write_bytes(b"w-21")
    spec21 = hs.upload_model_version(pid, ckpt21, version=21, step=2100, keep_versions=10)
    assert spec21.get("prune_errors") and any("v0011_step-000001100.pt" in e for e in spec21["prune_errors"])
    assert fake.delete_attempts[stuck] == 2


def test_hf_portable_vault_persists_and_auto_reconnects_on_output(tmp_path, monkeypatch):
    """Saved token persists in private vault (0 network on init), reconnects on upload & after transient drop."""
    ss.reset_secret_cache()
    monkeypatch.delenv("HF_TOKEN", raising=False)
    monkeypatch.delenv("HF_REPO_ID", raising=False)
    tok = "hf_PortableVaultToken_789"
    sync_dir = tmp_path / "portable"

    class _DropOnceApi(_FakeHfApi):
        def __init__(self, *a, **kw):
            super().__init__(*a, **kw)
            self.drop_next_upload = False
        def upload_file(self, **kw):
            if self.drop_next_upload and kw["path_in_repo"].endswith(".pt"):
                self.drop_next_upload = False
                raise ConnectionError("network reset by peer")
            return super().upload_file(**kw)

    fake1 = _DropOnceApi(tok, username="port-user")
    hs1 = HfSync(sync_dir, api=fake1, downloader=fake1.make_downloader(), use_kaggle_secrets=False)
    st = hs1.manual_connect(tok, repo_id="port-user/portable-lab")
    assert st["connected"] is True and st["has_saved_token"] is True
    assert tok not in json.dumps(st)
    vault_file = sync_dir / ".private" / "hf_credentials.json"
    assert vault_file.is_file()

    # Simulate backend restart: brand-new HfSync loads vault with ZERO network calls until an output arrives.
    fake2 = _DropOnceApi(tok, username="port-user")
    fake2.repos["port-user/portable-lab"] = {}
    hs2 = HfSync(sync_dir, api=fake2, downloader=fake2.make_downloader(), use_kaggle_secrets=False)
    assert hs2.is_connected() is False
    assert hs2.has_credentials() is True
    assert hs2.public_status()["has_saved_token"] is True
    assert len(fake2.calls) == 0

    # Uploading while disconnected MUST auto-reconnect with the saved key, AND survive a transient drop mid-upload.
    ckpt = tmp_path / "step-000000100.pt"
    ckpt.write_bytes(b"portable-weights")
    fake2.drop_next_upload = True
    spec = hs2.upload_model_version("proj-p1", ckpt, version=1, step=100)
    assert spec["hf_repo_id"] == "port-user/portable-lab"
    assert hs2.is_connected() is True
    assert "project-proj-p1/models/v0001_step-000000100.pt" in fake2.repos["port-user/portable-lab"]
    assert sum(1 for k, _ in fake2.calls if k == "whoami") == 2  # initial connect + 1 reconnect after drop

    # Clearing removes both memory and vault file.
    cleared = hs2.clear_manual_credentials()
    assert cleared["connected"] is False and cleared["has_saved_token"] is False
    assert not vault_file.exists()


def test_hf_keep_three_stray_prune_lfs_squash_and_progress_resume(tmp_path):
    """Default retention keeps ONLY latest 3 weights, deletes strays, squashes LFS history, and saves progress/resume_state.json."""
    from src.control.controller import Controller

    ss.reset_secret_cache()
    assert hf_mod.DEFAULT_KEEP_VERSIONS == 3
    cfg_default = load_config("configs/default.yaml")
    assert cfg_default["storage"]["hf_keep_versions"] == 3

    squash_calls: list[dict] = []

    class _SquashSpyApi(_FakeHfApi):
        def super_squash_history(self, *, repo_id: str, branch: str, commit_message: str, repo_type: str, token: str):
            self._check_tok(token)
            squash_calls.append({"repo_id": repo_id, "branch": branch, "msg": commit_message, "repo_type": repo_type})

    tok = "hf_KeepThreeSquashToken_321"
    fake = _SquashSpyApi(tok, username="trim-user")
    pid = "cars-keep3-999"
    repo = "trim-user/keep-three"
    fake.repos[repo] = {
        f"project-{pid}/models/best.pt": b"stray-best",
        f"project-{pid}/models/nested/old.pt": b"stray-nested",
    }
    hs = HfSync(tmp_path / "k3", api=fake, downloader=fake.make_downloader(), use_kaggle_secrets=False)
    assert hs.get_keep_versions() == 3
    st = hs.manual_connect(tok, repo_id=repo)
    assert st["connected"] is True and st["keep_versions"] == 3

    for v in range(1, 9):
        ckpt = tmp_path / f"ckpt_v{v}.pt"
        ckpt.write_bytes(f"weights-k3-v{v}".encode("utf-8"))
        spec = hs.upload_model_version(
            pid,
            ckpt,
            version=v,
            step=v * 100,
            specs={"loss": 1.0 / v, "cqi": 50.0 + v},
            calibration={"step": v * 100, "updates": v},
            project_meta={"name": "Cars Keep3", "image_size": 360},
            progress_state={
                "step": v * 100,
                "total_steps": 2000,
                "cycle": v * 2,
                "total_cycles": 40,
                "data_pos": v * 64,
                "stage": "stopped" if v == 8 else "training",
                "stop_reason": "user_stop" if v == 8 else None,
            },
        )
        assert not spec.get("prune_errors")
        assert spec["keep_versions"] == 3
        assert spec["history_squashed"] is (v in (1, 4, 5, 6, 7, 8))

    files = fake.repos[repo]
    live_models = sorted(p.rsplit("/", 1)[-1] for p in files if p.startswith(f"project-{pid}/models/"))
    assert live_models == [
        "v0006_step-000000600.pt",
        "v0007_step-000000700.pt",
        "v0008_step-000000800.pt",
    ]
    assert f"project-{pid}/models/best.pt" not in files
    assert f"project-{pid}/models/nested/old.pt" not in files
    assert len(squash_calls) == 6 and all(c["branch"] == "main" for c in squash_calls)

    # Permanent progress/ & specs/ & calibration/ are all preserved cleanly with zero raw images.
    resume_key = f"project-{pid}/progress/resume_state.json"
    stop_key = f"project-{pid}/progress/stop_step-000000800.json"
    assert resume_key in files and stop_key in files
    resume_doc = json.loads(files[resume_key].decode("utf-8"))
    assert resume_doc["resume_ready"] is True
    assert resume_doc["step"] == 800
    assert resume_doc["cycle"] == 16
    assert resume_doc["data_pos"] == 512
    assert resume_doc["stop_reason"] == "user_stop"
    assert resume_doc["keep_versions"] == 3
    assert sorted(resume_doc["live_models"]) == live_models
    assert len([p for p in files if p.startswith(f"project-{pid}/specs/v")]) == 8
    assert len([p for p in files if p.startswith(f"project-{pid}/calibration/v")]) == 8

    # Scan & restore read exact progress/resume_state.json cleanly.
    discovered = hs.scan_remote_projects()
    assert len(discovered) == 1
    assert discovered[0]["stop_reason"] == "user_stop"
    assert discovered[0]["data_pos"] == 512
    assert discovered[0]["latest_step"] == 800

    restored = hs.restore_latest_version(
        pid,
        tmp_path / "restore_k3",
        calibration_dest=tmp_path / "cal_k3.json",
        progress_dest=tmp_path / "prog_k3.json",
    )
    assert restored is not None and restored["progress_restored"] is True
    assert json.loads((tmp_path / "prog_k3.json").read_text(encoding="utf-8"))["step"] == 800

    # Immediate prune_project_models shrinks an older 10-model repo down to 3.
    pid2 = "legacy-ten-777"
    for v in range(1, 11):
        files[f"project-{pid2}/models/v{v:04d}_step-{v * 50:09d}.pt"] = f"old-{v}".encode("utf-8")
    pres = hs.prune_project_models(pid2)
    assert len(pres["pruned_versions"]) == 7
    assert pres["history_squashed"] is True
    assert sorted(p.rsplit("/", 1)[-1] for p in files if p.startswith(f"project-{pid2}/models/")) == [
        "v0008_step-000000400.pt",
        "v0009_step-000000450.pt",
        "v0010_step-000000500.pt",
    ]

    # Controller migrates legacy state.json hf_keep_versions=10 (non-explicit) cleanly to 3.
    scratch = tmp_path / "ctrl_mig"
    scratch.mkdir()
    (scratch / "state.json").write_text(
        json.dumps({"stage": "idle", "storage_options": {"hf_keep_versions": 10}}),
        encoding="utf-8",
    )
    c = load_config(tiny=True, overrides={"storage": {"scratch_dir": str(scratch), "backup": "none"}})
    ctrl = Controller(c)
    try:
        ctrl._claim()
        assert ctrl.c["storage"]["hf_keep_versions"] == 3
        assert ctrl.hf.get_keep_versions() == 3
    finally:
        ctrl.shutdown()


def test_retention_scanner_hf_and_local_projects_and_api(tmp_path, monkeypatch):
    """Scanning system trims ALL HF projects (>3) with a single LFS squash, trims local project files (>3), and protects pending/reserved weights."""
    from src.control import controller as ctrl_mod

    ss.reset_secret_cache()
    squash_count = 0

    class _MultiSquashApi(_FakeHfApi):
        def super_squash_history(self, *, repo_id: str, branch: str, commit_message: str, repo_type: str, token: str):
            nonlocal squash_count
            self._check_tok(token)
            squash_count += 1

    tok = "hf_RetentionScannerToken_555"
    repo = "scan-user/multi-proj"
    fake = _MultiSquashApi(tok, username="scan-user")
    fake.repos[repo] = {}
    # Project A: 6 versioned models + 1 stray -> keep v4, v5, v6 (delete 4)
    for v in range(1, 7):
        fake.repos[repo][f"project-proj-a/models/v{v:04d}_step-{v * 100:09d}.pt"] = f"a-{v}".encode()
    fake.repos[repo]["project-proj-a/models/stray.pt"] = b"stray"
    # Project B: 2 models -> untouched (0 deleted)
    for v in range(1, 3):
        fake.repos[repo][f"project-proj-b/models/v{v:04d}_step-{v * 100:09d}.pt"] = f"b-{v}".encode()
    # Project C: 5 models -> keep v3, v4, v5 (delete 2)
    for v in range(1, 6):
        fake.repos[repo][f"project-proj-c/models/v{v:04d}_step-{v * 100:09d}.pt"] = f"c-{v}".encode()
    # Permanent folder file must never be deleted
    fake.repos[repo]["project-proj-a/logs/train_v0001.log"] = b"keep log"
    fake.repos[repo]["project-proj-a/progress/resume_state.json"] = json.dumps({"step": 600, "resume_ready": True}).encode()

    hs = HfSync(tmp_path / "scan_hf", api=fake, downloader=fake.make_downloader(), use_kaggle_secrets=False)
    hs.manual_connect(tok, repo_id=repo)
    summary = hs.scan_and_enforce_retention()
    assert summary["keep_versions"] == 3
    assert summary["projects_scanned"] == 3
    assert summary["projects_pruned"] == 2
    assert summary["total_pruned"] == 6  # proj-a: 4 (v1,v2,v3,stray) + proj-c: 2 (v1,v2)
    assert summary["history_squashed"] is True and squash_count == 1  # single squash across whole repo scan!
    assert "project-proj-a/logs/train_v0001.log" in fake.repos[repo]
    assert "project-proj-a/progress/resume_state.json" in fake.repos[repo]
    assert sorted(p.rsplit("/", 1)[-1] for p in fake.repos[repo] if p.startswith("project-proj-a/models/")) == [
        "v0004_step-000000400.pt", "v0005_step-000000500.pt", "v0006_step-000000600.pt",
    ]
    assert sorted(p.rsplit("/", 1)[-1] for p in fake.repos[repo] if p.startswith("project-proj-b/models/")) == [
        "v0001_step-000000100.pt", "v0002_step-000000200.pt",
    ]
    assert sorted(p.rsplit("/", 1)[-1] for p in fake.repos[repo] if p.startswith("project-proj-c/models/")) == [
        "v0003_step-000000300.pt", "v0004_step-000000400.pt", "v0005_step-000000500.pt",
    ]
    # Second scan is a clean no-op (0 deletions, 0 extra squashes).
    summary2 = hs.scan_and_enforce_retention()
    assert summary2["total_pruned"] == 0 and summary2["history_squashed"] is False and squash_count == 1
    assert hs.public_status()["last_retention_scan"]["projects_scanned"] == 3

    # Local ProjectStore scanner trims older step-*.pt past 3 while preserving reserved & pending files + version history.
    monkeypatch.setattr(ctrl_mod, "HfSync", lambda *a, **kw: HfSync(*a, api=fake, downloader=fake.make_downloader(), **kw))
    c = load_config(tiny=True, overrides={"storage": {"scratch_dir": str(tmp_path / "api_ret"), "backup": "none"}})
    with TestClient(create_app(c, "tok-ret-scan")) as client:
        client.get("/?token=tok-ret-scan")
        proj = client.post("/api/projects", json={"name": "Local Trim", "image_size": 256}).json()
        mdir = Path(proj["model_dir"])
        ck_dir = mdir / "checkpoints"
        ck_dir.mkdir(parents=True, exist_ok=True)
        for name in ("last.pt", "best.pt", "autoguidance.pt"):
            (ck_dir / name).write_bytes(b"reserved")
        from src.control.projects import ProjectStore
        ps = ProjectStore(tmp_path / "api_ret")
        for v in range(1, 6):
            fp = ck_dir / f"step-{v * 100:09d}.pt"
            fp.write_bytes(f"local-{v}".encode())
            ps.register_version(proj["id"], fp, step=v * 100, metrics={"loss": 1.0 / v}, hf_file_id=f"old/v{v}.pt")
        # Pin step-000000200.pt inside hf_pending.json — must NOT be deleted while pending upload.
        (mdir / "hf_pending.json").write_text(json.dumps({"paths": [str(ck_dir / "step-000000200.pt")]}), encoding="utf-8")

        res = client.post("/api/hf/enforce-retention", json={})
        assert res.status_code == 200
        body = res.json()
        assert body["keep_versions"] == 3
        assert body["local"]["total_deleted_local"] == 1  # step-100 deleted; step-200 protected by hf_pending.json
        assert not (ck_dir / "step-000000100.pt").exists()
        assert (ck_dir / "step-000000200.pt").exists()
        for keep_name in ("step-000000300.pt", "step-000000400.pt", "step-000000500.pt", "last.pt", "best.pt", "autoguidance.pt"):
            assert (ck_dir / keep_name).exists()
        vers = ps.list_versions(proj["id"])
        assert len(vers) == 5  # history preserved
        assert next(r for r in vers if r["step"] == 100)["local_deleted"] is True

        # UI button & handler present
        html = Path("web/index.html").read_text(encoding="utf-8")
        assert 'id="hfPruneBtn"' in html and 'action("hf/enforce-retention"' in html


def test_hf_one_time_scan_latch_post_upload_verify_and_silent_delete_failure_logs(tmp_path, monkeypatch):
    """Startup scan latches once; post-upload & manual scans re-list HF and log CANNOT DELETE even on silent no-op deletes."""
    from src.control import controller as ctrl_mod
    from src.control.controller import Controller

    ss.reset_secret_cache()
    tok = "hf_SilentDeleteTrap_888"
    repo = "verify-user/trap-repo"
    pid = "trap-proj-123"

    class _SilentNoOpDeleteApi(_FakeHfApi):
        def __init__(self, *a, **kw):
            super().__init__(*a, **kw)
            self.block_delete: set[str] = set()
            self.list_calls = 0

        def list_repo_tree(self, **kw):
            self.list_calls += 1
            return super().list_repo_tree(**kw)

        def delete_file(self, *, path_in_repo: str, repo_id: str, repo_type: str, commit_message: str, token: str):
            self._check_tok(token)
            if path_in_repo in self.block_delete:
                # Simulate remote backend returning 200 OK while leaving the file on HF!
                return
            return super().delete_file(
                path_in_repo=path_in_repo, repo_id=repo_id, repo_type=repo_type,
                commit_message=commit_message, token=token,
            )

    fake = _SilentNoOpDeleteApi(tok, username="verify-user")
    fake.repos[repo] = {
        f"project-{pid}/models/v{v:04d}_step-{v * 100:09d}.pt": f"w-{v}".encode()
        for v in range(1, 6)
    }
    fake.block_delete.add(f"project-{pid}/models/v0001_step-000000100.pt")

    monkeypatch.setattr(ctrl_mod, "HfSync", lambda *a, **kw: HfSync(*a, api=fake, downloader=fake.make_downloader(), **kw))
    c = load_config(tiny=True, overrides={"storage": {"scratch_dir": str(tmp_path / "trap_ctrl"), "backup": "none"}})
    ctrl = Controller(c)
    try:
        ctrl.hf.manual_connect(tok, repo_id=repo)
        # 1st scan_and_import_hf_projects runs ONE-TIME startup retention scan, detects silent no-op delete of v0001!
        ctrl.scan_and_import_hf_projects()
        assert ctrl._startup_retention_scan_done is True
        st_scan = ctrl.hf.public_status()["last_retention_scan"]
        assert st_scan["mode"] == "startup"
        assert st_scan["verified_clean"] is False
        assert st_scan["total_still_present"] == 1
        p_inf = st_scan["per_project"][pid]
        assert "v0001_step-000000100.pt" in p_inf["still_present"]
        assert "v0002_step-000000200.pt" in p_inf["deleted_ok"]
        log_text = ctrl.log_file.read_text(encoding="utf-8")
        assert "CANNOT DELETE" in log_text and "v0001_step-000000100.pt" in log_text

        # 2nd scan_and_import_hf_projects MUST NOT re-run automatic retention scan (one-time latch!).
        calls_before = fake.list_calls
        ctrl.scan_and_import_hf_projects()
        assert ctrl.hf.public_status()["last_retention_scan"]["scanned_at"] == st_scan["scanned_at"]
        assert fake.list_calls - calls_before == 1  # only scan_remote_projects()

        # Manual scan ALWAYS runs on demand — now unblock v0001 and verify it becomes VERIFIED CLEAN!
        fake.block_delete.clear()
        mres = ctrl.enforce_retention()
        assert mres["mode"] == "manual"
        assert mres["hf"]["verified_clean"] is True
        assert mres["hf"]["total_pruned"] == 1
        assert mres["hf"]["total_still_present"] == 0
        assert sorted(mres["hf"]["per_project"][pid]["actual_after"]) == [
            "v0003_step-000000300.pt",
            "v0004_step-000000400.pt",
            "v0005_step-000000500.pt",
        ]

        # Post-upload verification scan runs after every upload and updates last_retention_scan to mode='post_upload'.
        ckpt6 = tmp_path / "step-000000600.pt"
        ckpt6.write_bytes(b"w-6")
        spec6 = ctrl.hf.upload_model_version(pid, ckpt6, version=6, step=600)
        assert spec6["verified_clean"] is True
        assert spec6["still_present"] == []
        assert spec6["retention_check"]["deleted_ok"] == ["v0003_step-000000300.pt"]
        assert ctrl.hf.public_status()["last_retention_scan"]["mode"] == "post_upload"
        assert ctrl.status("s1")["hf"]["startup_retention_scan_done"] is True

        # UI includes manual scan buttons in BOTH upload cards and dedicated retention diff log box.
        html = Path("web/index.html").read_text(encoding="utf-8")
        for marker in ('id="hfPruneTop"', 'id="hfPruneBtn"', 'id="hfRetentionWrap"', 'id="hfRetentionLog"', 'id="hfRetentionCopyBtn"'):
            assert marker in html
    finally:
        ctrl.shutdown()
