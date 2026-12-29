"""Google Drive API v3 OAuth 2.0 (Client ID + PKCE) with append-only versioned model backup.

Rules enforced strictly:
- Uses least-privilege scope: https://www.googleapis.com/auth/drive.file
- NEVER deletes old model versions from Google Drive (increments v0001, v0002, v0003, ...).
- Streams checkpoints via Drive v3 resumable uploads (8 MiB chunks, bounded RAM).
- Recovers the highest valid version number on session restart (with checksum verification).
- Never returns client_secret, access_token, or refresh_token via status APIs or logs.
"""
from __future__ import annotations

import base64
import hashlib
import json
import os
import re
import secrets
import threading
import time
from pathlib import Path
from typing import Any
from urllib.parse import urlencode

import httpx

from src.config import read_json, write_json

DRIVE_SCOPE = "https://www.googleapis.com/auth/drive.file openid email"
AUTH_ENDPOINT = "https://accounts.google.com/o/oauth2/v2/auth"
TOKEN_ENDPOINT = "https://oauth2.googleapis.com/token"
USERINFO_ENDPOINT = "https://www.googleapis.com/oauth2/v3/userinfo"
DRIVE_API = "https://www.googleapis.com/drive/v3"
DRIVE_UPLOAD_API = "https://www.googleapis.com/upload/drive/v3/files"
VERSION_RE = re.compile(r"^v(\d+)_step-(\d+)\.pt$")
CHUNK_BYTES = 8 * 1024 * 1024  # 8 MiB (multiple of 256 KiB required by Drive resumable API)


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(4 * 1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def _chmod_private(path: Path) -> None:
    if os.name == "posix":
        try:
            os.chmod(path, 0o600)
        except OSError:
            pass


def _pkce_pair() -> tuple[str, str]:
    verifier = base64.urlsafe_b64encode(secrets.token_bytes(32)).rstrip(b"=").decode("ascii")
    challenge = base64.urlsafe_b64encode(hashlib.sha256(verifier.encode("ascii")).digest()).rstrip(b"=").decode("ascii")
    return verifier, challenge


def _scrub_secret(msg: str, secrets_list: tuple[str, ...] = ()) -> str:
    out = str(msg or "")
    for s in secrets_list:
        if s and len(s) >= 4:
            out = out.replace(s, "[REDACTED]")
    out = re.sub(r"ya29\.[A-Za-z0-9._-]+", "[REDACTED]", out)
    out = re.sub(r"1//[A-Za-z0-9._-]+", "[REDACTED]", out)
    return " ".join(out.split())[:240]


class DriveAuthorizationError(RuntimeError):
    """A Drive operation cannot continue with the current authorization."""


class _DriveAuth(httpx.Auth):
    """Refresh once on an early 401, including for streaming downloads."""

    def __init__(self, drive):
        self.drive = drive

    def sync_auth_flow(self, request):
        token = self.drive._get_access_token()
        request.headers["Authorization"] = f"Bearer {token}"
        response = yield request
        if response.status_code == 401:
            response.read()
            fresh = self.drive._get_access_token(rejected=token)
            request.headers["Authorization"] = f"Bearer {fresh}"
            yield request


class GoogleDriveSync:
    """Thread-safe OAuth2 + append-only versioned Google Drive model storage."""

    def __init__(self, scratch_dir: Path, *, http_client: httpx.Client | None = None):
        self.scratch = Path(scratch_dir)
        self.secrets_dir = self.scratch / ".secrets"
        self.cfg_path = self.secrets_dir / "gdrive_config.json"
        self.tok_path = self.secrets_dir / "gdrive_token.json"
        self.pkce_path = self.secrets_dir / "gdrive_pkce.json"
        self._lock = threading.RLock()
        self._client = http_client  # injectable fake client for offline tests
        self._last_error: str | None = None
        self._last_upload_at: float | None = None
        self._auth = _DriveAuth(self)

    def _save_private(self, path: Path, data: dict) -> None:
        self.secrets_dir.mkdir(mode=0o700, parents=True, exist_ok=True)
        if os.name == "posix":
            self.secrets_dir.chmod(0o700)
        write_json(path, data)
        _chmod_private(path)

    def _credentials(self, cfg: dict) -> dict:
        tok = read_json(self.tok_path, {}) or {}
        if not isinstance(tok, dict) or not cfg["client_id"]:
            return {}
        # Older workspaces saved the OAuth client only in the adjacent config file.
        if tok.get("client_id", cfg["client_id"]) != cfg["client_id"]:
            return {}
        return tok

    @staticmethod
    def _valid_access(tok: dict) -> bool:
        return bool(tok.get("access_token") and isinstance(tok.get("expires_at"), (int, float))
                    and tok["expires_at"] > time.time())

    def _http(self) -> httpx.Client:
        return self._client if self._client is not None else httpx.Client(timeout=120.0)

    def _owns_client(self) -> bool:
        return self._client is None

    def load_config(self) -> dict[str, Any]:
        raw = read_json(self.cfg_path, {}) or {}
        return {
            "client_id": str(raw.get("client_id", "")).strip(),
            "client_secret": str(raw.get("client_secret", "")).strip(),
            "redirect_uri": str(raw.get("redirect_uri", "http://localhost")).strip() or "http://localhost",
            "folder_name": str(raw.get("folder_name", "ImageTrainingLab")).strip() or "ImageTrainingLab",
            "auto_sync": bool(raw.get("auto_sync", True)),
            "root_folder_id": raw.get("root_folder_id"),
        }

    def save_config(
        self,
        *,
        client_id: str,
        client_secret: str | None = None,
        redirect_uri: str | None = None,
        folder_name: str | None = None,
        auto_sync: bool = True,
    ) -> dict[str, Any]:
        cid = client_id.strip()
        if not cid or "\x00" in cid:
            raise ValueError("Enter a valid Google OAuth Client ID.")
        with self._lock:
            prev = self.load_config()
            same_client = prev["client_id"] == cid
            secret = (client_secret or "").strip() or (prev["client_secret"] if same_client else "")
            effective_folder = re.sub(r"[^A-Za-z0-9 _.-]", "", (folder_name or prev["folder_name"] or "ImageTrainingLab")).strip() or "ImageTrainingLab"
            cfg = {
                "client_id": cid,
                "client_secret": secret,
                "redirect_uri": (redirect_uri or prev["redirect_uri"] or "http://localhost").strip(),
                "folder_name": effective_folder,
                "auto_sync": bool(auto_sync),
                "root_folder_id": prev.get("root_folder_id") if same_client and prev["folder_name"] == effective_folder else None,
            }
            if not same_client:
                self.tok_path.unlink(missing_ok=True)
            if not same_client or cfg["redirect_uri"] != prev["redirect_uri"]:
                self.pkce_path.unlink(missing_ok=True)
            self._save_private(self.cfg_path, cfg)
            self._last_error = None
        return self.public_status()

    def build_auth_url(self, *, redirect_uri: str | None = None) -> dict[str, Any]:
        with self._lock:
            cfg = self.load_config()
            if not cfg["client_id"]:
                raise ValueError("Save your Google OAuth Client ID first.")
            if self._credentials(cfg).get("refresh_token"):
                return self.public_status()
            redir = (redirect_uri or cfg["redirect_uri"] or "http://localhost").strip()
            verifier, challenge = _pkce_pair()
            state = secrets.token_urlsafe(18)
            self._save_private(self.pkce_path, {"verifier": verifier, "state": state, "client_id": cfg["client_id"],
                                               "redirect_uri": redir, "ts": time.time()})
            params = {
                "client_id": cfg["client_id"],
                "redirect_uri": redir,
                "response_type": "code",
                "scope": DRIVE_SCOPE,
                "access_type": "offline",
                "prompt": "consent",
                "state": state,
                "code_challenge": challenge,
                "code_challenge_method": "S256",
            }
            return {"url": f"{AUTH_ENDPOINT}?{urlencode(params)}", "state": state, "redirect_uri": redir}

    def exchange_code(self, code: str, *, state: str | None = None) -> dict[str, Any]:
        raw_code = code.strip()
        if not raw_code:
            raise ValueError("Authorization code is required.")
        with self._lock:
            cfg = self.load_config()
            pkce = read_json(self.pkce_path, {}) or {}
            if not cfg["client_id"]:
                raise ValueError("Google OAuth Client ID is not configured.")
            if (not pkce.get("state") or not pkce.get("verifier") or pkce.get("client_id") != cfg["client_id"]
                    or time.time() - pkce.get("ts", 0) > 900):
                raise ValueError("This sign-in has expired. Open Google Sign-In again.")
            if state is not None and not secrets.compare_digest(state.encode(), pkce["state"].encode()):
                raise ValueError("OAuth state mismatch. Restart Google Drive sign-in.")
            data = {
                "client_id": cfg["client_id"],
                "code": raw_code,
                "grant_type": "authorization_code",
                "redirect_uri": pkce.get("redirect_uri") or cfg["redirect_uri"],
            }
            if pkce.get("verifier"):
                data["code_verifier"] = pkce["verifier"]
            if cfg["client_secret"]:
                data["client_secret"] = cfg["client_secret"]

            client = self._http()
            try:
                resp = client.post(TOKEN_ENDPOINT, data=data)
                if resp.status_code >= 400:
                    raise DriveAuthorizationError(f"Google sign-in failed ({resp.status_code}). Check the client settings and request a new code.")
                tok = resp.json()
                if not tok.get("refresh_token") or not tok.get("access_token"):
                    raise DriveAuthorizationError("Google did not grant offline access. Reopen Google Sign-In and approve Drive access.")
                if tok.get("scope") and DRIVE_SCOPE.split()[0] not in tok["scope"].split():
                    raise DriveAuthorizationError("Google Drive permission was not granted. Approve Drive access to connect.")
                email = ""
                try:
                    u = client.get(USERINFO_ENDPOINT, headers={"Authorization": f"Bearer {tok['access_token']}"})
                    if u.status_code == 200:
                        email = str(u.json().get("email", ""))
                except Exception:
                    pass
                saved = {
                    "access_token": tok["access_token"],
                    "client_id": cfg["client_id"],
                    "refresh_token": tok["refresh_token"],
                    "expires_at": time.time() + float(tok.get("expires_in", 3600)) - 60.0,
                    "email": email,
                    "connected_at": time.time(),
                }
                if cfg.get("root_folder_id"):
                    self._save_private(self.cfg_path, dict(cfg, root_folder_id=None))
                self._save_private(self.tok_path, saved)
                self.pkce_path.unlink(missing_ok=True)
                self._last_error = None
            finally:
                if self._owns_client():
                    client.close()
        return self.public_status()

    def disconnect(self) -> dict[str, Any]:
        with self._lock:
            self.tok_path.unlink(missing_ok=True)
            self.pkce_path.unlink(missing_ok=True)
            self._last_error = None
        return self.public_status()

    def is_connected(self) -> bool:
        tok = self._credentials(self.load_config())
        return bool(tok.get("refresh_token") or self._valid_access(tok))

    def _get_access_token(self, *, rejected: str | None = None) -> str:
        with self._lock:
            cfg = self.load_config()
            tok = self._credentials(cfg)
            if self._valid_access(tok) and tok["access_token"] != rejected:
                return str(tok["access_token"])
            refresh = tok.get("refresh_token")
            if not refresh or not cfg["client_id"]:
                raise DriveAuthorizationError("Google Drive is not connected. Sign in via Projects & Drive.")
            data = {
                "client_id": cfg["client_id"],
                "refresh_token": refresh,
                "grant_type": "refresh_token",
            }
            if cfg["client_secret"]:
                data["client_secret"] = cfg["client_secret"]
            client = self._http()
            try:
                try:
                    resp = client.post(TOKEN_ENDPOINT, data=data, timeout=15.0)
                    fresh = resp.json()
                except (httpx.RequestError, ValueError):
                    self._last_error = "Google Drive is temporarily unavailable. Your sign-in is saved."
                    raise DriveAuthorizationError(self._last_error) from None
                if not isinstance(fresh, dict):
                    fresh = {}
                if resp.status_code >= 400 or not fresh.get("access_token"):
                    if resp.status_code in (400, 401) and fresh.get("error") == "invalid_grant":
                        self.tok_path.unlink(missing_ok=True)
                        self._last_error = "Google authorization expired or was revoked. Sign in to Drive again."
                    elif fresh.get("error") == "invalid_client":
                        self._last_error = "Check the saved OAuth client ID and secret. Your sign-in is saved."
                    else:
                        self._last_error = f"Drive refresh unavailable ({resp.status_code}). Your sign-in is saved."
                    raise DriveAuthorizationError(self._last_error)
                tok["client_id"] = cfg["client_id"]
                tok["access_token"] = fresh["access_token"]
                tok["expires_at"] = time.time() + float(fresh.get("expires_in", 3600)) - 60.0
                if fresh.get("refresh_token"):
                    tok["refresh_token"] = fresh["refresh_token"]
                self._save_private(self.tok_path, tok)
                self._last_error = None
                return str(tok["access_token"])
            finally:
                if self._owns_client():
                    client.close()

    def resume(self) -> dict[str, Any]:
        if self.is_connected():
            try:
                self._get_access_token()
            except DriveAuthorizationError:
                pass  # Status distinguishes revoked permission from transient refresh errors.
        return self.public_status()

    def _find_or_create_folder(self, name: str, parent_id: str | None = None) -> str:
        safe_name = name.replace("'", "")
        clauses = [
            f"name = '{safe_name}'",
            "mimeType = 'application/vnd.google-apps.folder'",
            "trashed = false",
        ]
        if parent_id:
            clauses.append(f"'{parent_id}' in parents")
        q = " and ".join(clauses)
        client = self._http()
        try:
            resp = client.get(
                f"{DRIVE_API}/files",
                auth=self._auth,
                params={"q": q, "fields": "files(id,name)", "pageSize": 5},
            )
            resp.raise_for_status()
            files = resp.json().get("files", [])
            if files:
                return str(files[0]["id"])
            meta: dict[str, Any] = {"name": name, "mimeType": "application/vnd.google-apps.folder"}
            if parent_id:
                meta["parents"] = [parent_id]
            created = client.post(
                f"{DRIVE_API}/files",
                auth=self._auth, headers={"Content-Type": "application/json"},
                json=meta,
                params={"fields": "id"},
            )
            created.raise_for_status()
            return str(created.json()["id"])
        finally:
            if self._owns_client():
                client.close()

    def ensure_project_folder(self, project_id: str) -> str:
        with self._lock:
            cfg = self.load_config()
            root_id = cfg.get("root_folder_id") or self._find_or_create_folder(cfg["folder_name"])
            if not cfg.get("root_folder_id"):
                cfg["root_folder_id"] = root_id
                self._save_private(self.cfg_path, cfg)
            return self._find_or_create_folder(f"project-{project_id}", parent_id=root_id)

    def _upload_resumable(self, local_path: Path, name: str, folder_id: str, mime: str, app_props: dict[str, str]) -> dict[str, Any]:
        total = local_path.stat().st_size
        metadata = {"name": name, "parents": [folder_id], "appProperties": app_props}
        client = self._http()
        try:
            init = client.post(
                f"{DRIVE_UPLOAD_API}?uploadType=resumable&fields=id,name,size,sha256Checksum,md5Checksum",
                auth=self._auth,
                headers={
                    "Content-Type": "application/json; charset=UTF-8",
                    "X-Upload-Content-Type": mime,
                    "X-Upload-Content-Length": str(total),
                },
                json=metadata,
            )
            init.raise_for_status()
            upload_url = init.headers["Location"]
            destination = httpx.URL(upload_url)
            upload_auth = self._auth if destination.scheme == "https" and destination.host in (
                "www.googleapis.com", "upload.googleapis.com", "content.googleapis.com"
            ) else None
            with local_path.open("rb") as fh:
                offset = 0
                while offset < total or total == 0:
                    chunk = fh.read(CHUNK_BYTES)
                    if not chunk and total > 0:
                        break
                    end = offset + len(chunk) - 1 if chunk else 0
                    content_range = f"bytes {offset}-{end}/{total}" if total > 0 else "bytes */0"
                    for attempt in range(4):
                        resp = client.put(
                            upload_url,
                            auth=upload_auth,
                            headers={"Content-Range": content_range, "Content-Type": mime},
                            content=chunk,
                        )
                        if resp.status_code in (200, 201):
                            return resp.json()
                        if resp.status_code == 308:
                            accepted = re.fullmatch(r"bytes=0-(\d+)", resp.headers.get("Range", ""))
                            next_offset = int(accepted.group(1)) + 1 if accepted else 0
                            if next_offset < 0 or next_offset > end + 1:
                                raise RuntimeError("Drive returned an invalid upload range.")
                            if next_offset <= offset:
                                if attempt < 3:
                                    time.sleep(2 ** attempt)
                                    continue
                                raise RuntimeError("Drive did not acknowledge the uploaded bytes.")
                            fh.seek(next_offset)
                            offset = next_offset
                            break
                        if resp.status_code in (429, 500, 502, 503, 504) and attempt < 3:
                            time.sleep(2 ** attempt)
                            continue
                        resp.raise_for_status()
                        raise RuntimeError(f"Unexpected Drive upload response ({resp.status_code})")
                    if total == 0:
                        break
            raise RuntimeError("Drive resumable upload ended without confirmation.")
        finally:
            if self._owns_client():
                client.close()

    def upload_model_version(
        self,
        project_id: str,
        local_path: Path,
        *,
        version: int,
        step: int,
        sha256: str | None = None,
        folder_id: str | None = None,
        manifest_entry: dict[str, Any] | None = None,
    ) -> dict[str, Any]:
        """Append-only upload: NEVER deletes prior versions; names file vXXXX_step-YYYYYYYYY.pt."""
        if not local_path.is_file():
            raise FileNotFoundError(f"Checkpoint missing: {local_path}")
        if int(version) < 1:
            raise ValueError("Version number must be >= 1.")
        checksum = sha256 or _sha256_file(local_path)
        fid = folder_id or self.ensure_project_folder(project_id)
        remote_name = f"v{int(version):04d}_step-{int(step):09d}.pt"
        props = {
            "project_id": project_id,
            "version": str(int(version)),
            "step": str(int(step)),
            "sha256": checksum,
        }
        try:
            uploaded = self._upload_resumable(local_path, remote_name, fid, "application/octet-stream", props)
            if uploaded.get("sha256Checksum") and uploaded["sha256Checksum"].lower() != checksum.lower():
                raise RuntimeError("Drive checkpoint checksum does not match the local file.")
            # Also store an append-only JSON ledger file for this exact version (never deletes older versions).
            meta_obj = {
                "project_id": project_id,
                "version": int(version),
                "step": int(step),
                "filename": remote_name,
                "drive_file_id": uploaded.get("id"),
                "sha256": checksum,
                "size_bytes": local_path.stat().st_size,
                "uploaded_at": time.time(),
                **(manifest_entry or {}),
            }
            meta_tmp = self.secrets_dir / f".meta-{project_id}-v{int(version):04d}.json"
            self.secrets_dir.mkdir(parents=True, exist_ok=True)
            write_json(meta_tmp, meta_obj)
            try:
                self._upload_resumable(meta_tmp, f"v{int(version):04d}_meta.json", fid, "application/json", props)
            finally:
                meta_tmp.unlink(missing_ok=True)
            with self._lock:
                self._last_upload_at = time.time()
                self._last_error = None
            return meta_obj
        except Exception as exc:
            cfg = self.load_config()
            with self._lock:
                self._last_error = _scrub_secret(str(exc), (cfg["client_secret"],))
            raise RuntimeError(self._last_error) from None

    def list_versions(self, project_id: str, *, folder_id: str | None = None) -> list[dict[str, Any]]:
        """List every preserved version in descending version order (highest version first)."""
        fid = folder_id or self.ensure_project_folder(project_id)
        client = self._http()
        items: list[dict[str, Any]] = []
        page_token: str | None = None
        try:
            while True:
                params: dict[str, Any] = {
                    "q": f"'{fid}' in parents and trashed = false",
                    "fields": "nextPageToken,files(id,name,size,createdTime,sha256Checksum,appProperties)",
                    "pageSize": 100,
                }
                if page_token:
                    params["pageToken"] = page_token
                resp = client.get(f"{DRIVE_API}/files", auth=self._auth, params=params)
                resp.raise_for_status()
                body = resp.json()
                for f in body.get("files", []):
                    name = str(f.get("name", ""))
                    m = VERSION_RE.match(name)
                    if not m:
                        continue
                    props = f.get("appProperties") or {}
                    if props.get("project_id") and props["project_id"] != project_id:
                        continue
                    if (str(props.get("version", int(m.group(1)))) != str(int(m.group(1)))
                            or str(props.get("step", int(m.group(2)))) != str(int(m.group(2)))):
                        continue
                    items.append({
                        "drive_file_id": str(f["id"]),
                        "name": name,
                        "version": int(props.get("version") or m.group(1)),
                        "step": int(props.get("step") or m.group(2)),
                        "sha256": props.get("sha256") or f.get("sha256Checksum"),
                        "size_bytes": int(f.get("size") or 0),
                        "created_time": f.get("createdTime"),
                    })
                page_token = body.get("nextPageToken")
                if not page_token:
                    break
        finally:
            if self._owns_client():
                client.close()
        items.sort(key=lambda r: (r["version"], r["step"]), reverse=True)
        return items

    def restore_latest_version(
        self,
        project_id: str,
        dest_dir: Path,
        *,
        folder_id: str | None = None,
    ) -> dict[str, Any] | None:
        """Select highest version number from Drive, verify SHA-256, fall back if corrupt."""
        versions = self.list_versions(project_id, folder_id=folder_id)
        if not versions:
            return None
        dest_dir.mkdir(parents=True, exist_ok=True)
        client = self._http()
        try:
            for item in versions:
                name = item["name"]
                out = dest_dir / name
                part = dest_dir / f".{name}.{os.getpid()}.part"
                try:
                    with client.stream(
                        "GET",
                        f"{DRIVE_API}/files/{item['drive_file_id']}",
                        auth=self._auth,
                        params={"alt": "media"},
                    ) as resp:
                        resp.raise_for_status()
                        h = hashlib.sha256()
                        with part.open("wb") as fh:
                            for chunk in resp.iter_bytes(4 * 1024 * 1024):
                                fh.write(chunk)
                                h.update(chunk)
                    if (not item.get("sha256") or h.hexdigest().lower() != str(item["sha256"]).lower()
                            or (item.get("size_bytes") and part.stat().st_size != item["size_bytes"])):
                        part.unlink(missing_ok=True)
                        continue
                    step_name = dest_dir / f"step-{item['step']:09d}.pt"
                    if step_name.exists() and _sha256_file(step_name) != h.hexdigest():
                        raise FileExistsError(f"Local checkpoint {step_name.name} differs from the Drive version.")
                    part.replace(out)
                    if not step_name.exists():
                        try:
                            os.link(out, step_name)
                        except OSError:
                            import shutil
                            shutil.copyfile(out, step_name)
                    last_pt = dest_dir / "last.pt"
                    last_tmp = dest_dir / f".last.{secrets.token_hex(8)}.part"
                    try:
                        try:
                            os.link(out, last_tmp)
                        except OSError:
                            import shutil
                            shutil.copyfile(out, last_tmp)
                        last_tmp.replace(last_pt)
                    finally:
                        last_tmp.unlink(missing_ok=True)
                    return {**item, "local_path": str(step_name)}
                except DriveAuthorizationError:
                    part.unlink(missing_ok=True)
                    raise
                except FileExistsError as exc:
                    part.unlink(missing_ok=True)
                    raise RuntimeError(str(exc)) from exc
                except Exception:
                    part.unlink(missing_ok=True)
                    continue
        finally:
            if self._owns_client():
                client.close()
        raise RuntimeError("No valid Google Drive checkpoint passed checksum verification.")

    def public_status(self) -> dict[str, Any]:
        cfg = self.load_config()
        tok = self._credentials(cfg)
        renewable = bool(tok.get("refresh_token"))
        connected = renewable or self._valid_access(tok)
        return {
            "configured": bool(cfg["client_id"]),
            "client_id": cfg["client_id"],
            "has_secret": bool(cfg["client_secret"]),
            "redirect_uri": cfg["redirect_uri"],
            "folder_name": cfg["folder_name"],
            "auto_sync": cfg["auto_sync"],
            "connected": connected,
            "renewable": renewable,
            "refresh_due": renewable and not self._valid_access(tok),
            "email": str(tok.get("email", "")) if connected else "",
            "last_upload_at": self._last_upload_at,
            "error": self._last_error,
        }
