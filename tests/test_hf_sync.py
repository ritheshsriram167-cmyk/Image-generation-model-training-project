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
