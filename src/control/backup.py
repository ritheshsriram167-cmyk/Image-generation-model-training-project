"""Dual cross-session backup: private HF repos + batched incremental Kaggle Datasets + working dir."""
import hashlib
import os
import re
import shutil
import tempfile
import threading
import time
import zipfile
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from src.config import is_kaggle, record_timing, read_json, resolve_output_dir, write_json


def scrub(text: str, extra: tuple[str, ...] = ()) -> str:
    try:
        from src.control.secrets_scanner import scrub_secrets
        return scrub_secrets(text, extra=extra, max_len=260)
    except Exception:
        cleaned = str(text or "")
        for val in extra:
            if val and len(val) >= 3:
                cleaned = cleaned.replace(val, "[REDACTED]")
        cleaned = re.sub(r"hf_[A-Za-z0-9_-]{8,}", "[REDACTED]", cleaned)
        cleaned = re.sub(r"KGAT_[A-Za-z0-9_-]+", "[REDACTED]", cleaned)
        cleaned = re.sub(r"https?://(?:www\.)?ntfy\.sh/[^/\s\"'?,;)]+", "https://ntfy.sh/[REDACTED]", cleaned)
        cleaned = re.sub(r"ntfy\.sh/[^/\s\"'?,;)]+", "ntfy.sh/[REDACTED]", cleaned)
        cleaned = re.sub(r"https?://[^\s\"']*(?:webhook|hook)[^\s\"']*", "[REDACTED_URL]", cleaned, flags=re.I)
        cleaned = re.sub(r"(?i)(bearer|secret|passwd|password|api[_-]?key|token|authorization|sid|mfa|totp)([:= ]+)[^\s,;\"']+", r"\1\2[REDACTED]", cleaned)
        cleaned = re.sub(r"(?i)\bkey([:=]+)[^\s,;\"']+", r"key\1[REDACTED]", cleaned)
        cleaned = re.sub(r"https?://\S+", "[URL]", cleaned)
        return " ".join(cleaned.split())[:260]


def _read_secret(name: str) -> str:
    from src.control.secrets_scanner import read_secret
    return read_secret(name)


def _with_retries(fn, label: str, attempts: int = 3):
    last_exc = None
    for idx in range(attempts):
        try:
            return fn()
        except Exception as exc:
            last_exc = exc
            if idx + 1 < attempts:
                time.sleep(2 ** (idx + 1))
    raise RuntimeError(f"[{label}] failed after {attempts} attempts: {scrub(str(last_exc))}") from None


def _normalize_status(value) -> str:
    if value is None:
        return ""
    raw = str(value.name if hasattr(value, "name") else (value.value if hasattr(value, "value") else value))
    raw = raw.strip().lower()
    return raw.rsplit(".", 1)[-1] if "." in raw else raw


def _http_status(exc: BaseException) -> int | None:
    for v in (
        getattr(exc, "status_code", None),
        getattr(getattr(exc, "response", None), "status_code", None),
        getattr(exc, "status", None),
        getattr(exc, "code", None),
    ):
        if isinstance(v, int):
            return v
        if isinstance(v, str) and v.isdigit():
            return int(v)
    return None


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(4 * 2**20), b""):
            h.update(chunk)
    return h.hexdigest()


def _link_or_copy(src: Path, dst: Path) -> None:
    dst.parent.mkdir(parents=True, exist_ok=True)
    if dst.exists():
        dst.unlink(missing_ok=True)
    try:
        os.link(src, dst)
    except OSError:
        shutil.copyfile(src, dst)


def _flat_name(rel_path: str) -> str:
    norm = rel_path.replace("\\", "/").lstrip("/")
    h = hashlib.sha1(norm.encode("utf8")).hexdigest()[:10]
    base = re.sub(r"[^A-Za-z0-9._-]", "_", Path(norm).name)
    return f"{h}__{base}"


def _safe_rel(rel_path: str) -> str:
    parts = [p for p in rel_path.replace("\\", "/").split("/") if p and p != "."]
    if not parts or any(p == ".." for p in parts):
        raise ValueError(f"Unsafe backup relative path: {rel_path}")
    return "/".join(parts)


class HFBackup:
    """Private Hugging Face Hub dataset/model backup backend with unified {run_key}/... layout."""

    def __init__(self, data_repo: str, model_repo: str, token: str):
        self.data_repo = data_repo.strip()
        self.model_repo = model_repo.strip()
        self.token = token.strip()

    def _api(self):
        from huggingface_hub import HfApi
        return HfApi(token=self.token)

    def _ensure_private(self, api, repo_id: str, repo_type: str) -> None:
        api.create_repo(repo_id=repo_id, repo_type=repo_type, private=True, exist_ok=True)
        info = api.repo_info(repo_id=repo_id, repo_type=repo_type)
        if not info.private:
            raise RuntimeError(f"Refusing non-private Hugging Face repo: {repo_id}")

    def upload_file(self, local_path: Path, path_in_repo: str, *, kind: str = "data") -> str:
        repo_id = self.model_repo if kind == "model" else self.data_repo
        repo_type = "model" if kind == "model" else "dataset"
        if not repo_id:
            raise RuntimeError(f"storage.hf_{kind}_repo is not configured.")
        norm_rel = _safe_rel(path_in_repo)

        def _do():
            api = self._api()
            self._ensure_private(api, repo_id, repo_type)
            api.upload_file(
                path_or_fileobj=str(local_path),
                path_in_repo=norm_rel,
                repo_id=repo_id,
                repo_type=repo_type,
            )
            return f"{repo_type}:{repo_id}/{norm_rel}"

        return _with_retries(_do, f"HF upload {norm_rel}")

    def restore_prefix(self, dest_dir: Path, prefix: str, *, kind: str = "data") -> int:
        from huggingface_hub import hf_hub_download
        repo_id = self.model_repo if kind == "model" else self.data_repo
        repo_type = "model" if kind == "model" else "dataset"
        if not repo_id:
            return 0
        norm_prefix = prefix.replace("\\", "/").lstrip("/")
        if norm_prefix and not norm_prefix.endswith("/"):
            norm_prefix += "/"

        def _do():
            api = self._api()
            if not api.repo_exists(repo_id=repo_id, repo_type=repo_type):
                return 0
            info = api.repo_info(repo_id=repo_id, repo_type=repo_type)
            if not info.private:
                raise RuntimeError(f"Refusing non-private Hugging Face repo: {repo_id}")
            files = [f for f in api.list_repo_files(repo_id=repo_id, repo_type=repo_type) if f.startswith(norm_prefix)]
            dest_resolved = dest_dir.resolve()
            count = 0
            for rel in files:
                sub = _safe_rel(rel[len(norm_prefix):])
                out = (dest_dir / sub).resolve()
                if not out.is_relative_to(dest_resolved):
                    raise RuntimeError(f"Unsafe restore target rejected: {sub}")
                local = hf_hub_download(repo_id=repo_id, filename=rel, repo_type=repo_type, token=self.token)
                out.parent.mkdir(parents=True, exist_ok=True)
                shutil.copyfile(local, out)
                count += 1
            return count

        return _with_retries(_do, f"HF restore {norm_prefix}")


class KaggleBackup:
    """Private Kaggle Datasets backend with incremental mirror, batched versions, and checkpoint pruning."""

    def __init__(self, run_key: str, *, mirror_root: Path | None = None):
        self.run_key = re.sub(r"[^a-zA-Z0-9-]", "-", run_key.lower())[:20]
        self.mirror_root = Path(mirror_root) if mirror_root else Path(tempfile.gettempdir()) / "lab-v2-kaggle-mirror"
        self._lock = threading.Lock()

    def _mirror_dir(self, kind: str) -> Path:
        d = self.mirror_root / f"{kind}-{self.run_key}"
        d.mkdir(parents=True, exist_ok=True)
        return d

    def _connect(self):
        from src.control.secrets_scanner import scoped_kaggle_api_env
        token = _read_secret("KAGGLE_API_TOKEN")
        user = _read_secret("KAGGLE_USERNAME")
        key = _read_secret("KAGGLE_KEY")
        if not (token or (user and key)):
            raise RuntimeError("No Kaggle API secret configured.")
        kg = {"username": user, "key": key, "api_token": token}
        from kaggle.api.kaggle_api_extended import KaggleApi
        with scoped_kaggle_api_env(kg):
            api = KaggleApi()
            api.authenticate()
            owner = api.get_config_value(api.CONFIG_NAME_USER) or user
            if not owner:
                items = api.dataset_list(mine=True, page_size=1)
                lst = items if isinstance(items, list) else list(getattr(items, "datasets", None) or ())
                if lst:
                    ref = getattr(lst[0], "ref", "") or ""
                    if "/" in ref:
                        owner = ref.split("/", 1)[0]
        if not owner:
            raise RuntimeError("Could not determine Kaggle username. Add KAGGLE_USERNAME secret.")
        return api, owner

    def _exists(self, api, ref: str) -> bool:
        from kagglesdk.datasets.types.dataset_api_service import ApiGetDatasetRequest
        owner, slug = ref.split("/", 1)
        req = ApiGetDatasetRequest()
        req.owner_slug, req.dataset_slug = owner, slug
        try:
            with api.build_kaggle_client() as client:
                info = client.datasets.dataset_api_client.get_dataset(req)
                if getattr(info, "is_private", None) is not True:
                    raise RuntimeError(f"Refusing public Kaggle dataset: {ref}")
                return True
        except Exception as exc:
            code = _http_status(exc)
            if code == 404:
                return False
            if code == 403:
                resp = api.dataset_list(mine=True, search=slug, page=1, page_size=20)
                items = resp if isinstance(resp, list) else list(getattr(resp, "datasets", None) or ())
                for item in items:
                    item_ref = getattr(item, "ref", "") or ""
                    if item_ref.lower() == ref.lower():
                        raise RuntimeError(f"Access denied to existing Kaggle dataset: {ref}") from None
                return False
            raise

    def upload_file(self, local_path: Path, path_in_repo: str, *, kind: str = "data") -> str:
        return self.upload_batch([(local_path, path_in_repo)], kind=kind)

    def prune_checkpoints(self, keep_rels: set[str], *, kind: str = "model") -> int:
        """Remove superseded checkpoints from mirror & backup-index.json so dataset size stays bounded."""
        removed = 0
        with self._lock:
            mirror = self._mirror_dir(kind)
            index_path = mirror / "backup-index.json"
            index: dict = read_json(index_path, {"files": {}})
            files_map: dict = dict(index.get("files", {}))
            for flat, meta in list(files_map.items()):
                rel = str(meta.get("rel", ""))
                if rel.startswith("checkpoints/") and rel not in keep_rels:
                    (mirror / flat).unlink(missing_ok=True)
                    files_map.pop(flat, None)
                    removed += 1
            if removed:
                write_json(index_path, {"run_key": self.run_key, "kind": kind, "files": files_map})
        return removed

    def upload_batch(self, items: list[tuple[Path, str]], *, kind: str = "data") -> str:
        """Stage and upload one or many files inside a single Kaggle dataset version."""
        cleaned = [(p, _safe_rel(rel)) for p, rel in items if p.is_file()]
        if not cleaned:
            return ""
        label = cleaned[-1][1] if len(cleaned) == 1 else f"{len(cleaned)} files ({cleaned[-1][1]})"

        def _do():
            with self._lock:
                mirror = self._mirror_dir(kind)
                index_path = mirror / "backup-index.json"
                index: dict = read_json(index_path, {"files": {}})
                prev_files_map: dict = dict(index.get("files", {}))
                new_files_map: dict = dict(prev_files_map)
                pending_entries: list[tuple[str, Path]] = []
                for local_path, rel in cleaned:
                    flat = _flat_name(rel)
                    digest_hex = _sha256_file(local_path)
                    pending_entries.append((flat, local_path))
                    new_files_map[flat] = {"rel": rel, "sha256": digest_hex, "size": local_path.stat().st_size, "ts": time.time()}

                api, owner = self._connect()
                slug = f"lab-v2-{kind}-{self.run_key}"
                ref = f"{owner}/{slug}"
                with tempfile.TemporaryDirectory(prefix=f"labv2_kg_{kind}_") as tmp_str:
                    stage = Path(tmp_str)
                    for fname in list(prev_files_map.keys()):
                        src_f = mirror / fname
                        if src_f.is_file():
                            _link_or_copy(src_f, stage / fname)
                    for flat, local_path in pending_entries:
                        _link_or_copy(local_path, stage / flat)
                    stage_index = stage / "backup-index.json"
                    write_json(stage_index, {"run_key": self.run_key, "kind": kind, "files": new_files_map})
                    write_json(stage / "dataset-metadata.json", {
                        "id": ref,
                        "title": f"Lab v2 {kind.title()} {self.run_key}",
                        "licenses": [{"name": "other"}],
                        "description": "Private Image Training Lab v2 incremental backup.",
                    })
                    if self._exists(api, ref):
                        resp = api.dataset_create_version(
                            str(stage),
                            version_notes=f"Backup {label} ({len(new_files_map)} total)",
                            quiet=True,
                            convert_to_csv=False,
                            delete_old_versions=False,
                        )
                    else:
                        resp = api.dataset_create_new(
                            str(stage),
                            public=False,
                            quiet=True,
                            convert_to_csv=False,
                        )
                if getattr(resp, "error", None):
                    raise RuntimeError(scrub(str(resp.error)))
                status = _normalize_status(getattr(resp, "status", None))
                if status and status != "ok":
                    raise RuntimeError(f"Kaggle upload status: {status}")
                # Commit local mirror & backup-index.json strictly AFTER remote upload succeeds.
                for flat, local_path in pending_entries:
                    _link_or_copy(local_path, mirror / flat)
                write_json(index_path, {"run_key": self.run_key, "kind": kind, "files": new_files_map})
                return f"kaggle:{ref}/{cleaned[-1][1]}"

        return _with_retries(_do, f"Kaggle upload {label}")

    def restore(self, dest_dir: Path, *, kind: str = "data") -> int:
        def _do():
            api, owner = self._connect()
            ref = f"{owner}/lab-v2-{kind}-{self.run_key}"
            if not self._exists(api, ref):
                return 0
            dest_dir.mkdir(parents=True, exist_ok=True)
            dest_resolved = dest_dir.resolve()
            with tempfile.TemporaryDirectory(prefix=f"labv2_kg_restore_{kind}_") as tmp_str:
                tmp = Path(tmp_str)
                tmp_resolved = tmp.resolve()
                api.dataset_download_files(ref, path=str(tmp), force=True, quiet=True, unzip=True)
                for zpath in list(tmp.glob("*.zip")):
                    if zipfile.is_zipfile(zpath):
                        with zipfile.ZipFile(zpath) as zf:
                            for member in zf.infolist():
                                target = (tmp / member.filename).resolve()
                                if not target.is_relative_to(tmp_resolved):
                                    raise RuntimeError(f"Unsafe ZIP member rejected: {member.filename}")
                            zf.extractall(tmp)
                index = read_json(tmp / "backup-index.json", {})
                files_map = index.get("files") if isinstance(index, dict) else None
                count = 0
                if isinstance(files_map, dict) and files_map:
                    mirror = self._mirror_dir(kind)
                    for flat, meta in files_map.items():
                        if Path(flat).name != flat or flat in (".",".."):
                            raise ValueError("Invalid mirror name")
                        src = tmp / flat
                        if not src.is_file():
                            raise ValueError("Incomplete Kaggle download")
                        if meta.get("sha256") and _sha256_file(src) != meta["sha256"]:
                            raise RuntimeError(f"Checksum mismatch restoring {meta.get('rel', flat)}")
                        rel = _safe_rel(str(meta["rel"]))
                        out = (dest_dir / rel).resolve()
                        if not out.is_relative_to(dest_resolved):
                            raise RuntimeError(f"Unsafe restore target rejected: {rel}")
                        out.parent.mkdir(parents=True, exist_ok=True)
                        shutil.copyfile(src, out)
                        _link_or_copy(out, mirror / flat)
                        count += 1
                    if (tmp / "backup-index.json").is_file():
                        shutil.copyfile(tmp / "backup-index.json", mirror / "backup-index.json")
                    return count
                for src in tmp.rglob("*"):
                    if src.is_file() and src.name not in ("dataset-metadata.json", "backup-meta.json", "backup-index.json") and src.suffix != ".zip":
                        rel = _safe_rel(str(src.relative_to(tmp)))
                        out = (dest_dir / rel).resolve()
                        if not out.is_relative_to(dest_resolved):
                            continue
                        out.parent.mkdir(parents=True, exist_ok=True)
                        shutil.copyfile(src, out)
                        count += 1
                return count

        return _with_retries(_do, f"Kaggle restore {kind}-{self.run_key}")


class BackupManager:
    """One durable FIFO per run. Only the controller owns the uploader."""

    def __init__(self, c, run_key, status_path, *, kind="data"):
        if not re.fullmatch(r"[a-zA-Z0-9_-]+",run_key):
            raise ValueError("Invalid backup run ID")
        self.c, self.run_key, self.kind = c, run_key, kind
        self.status_path = status_path
        self.spool_dir = status_path.parent / ".backup_spool" / run_key
        self.pool = ThreadPoolExecutor(1)
        self._lock = threading.RLock()
        self._active = False
        self._stage_lock = threading.Lock()
        self._future = None
        self._closed = False
        self.backend_name, self.backend = self._select_backend(c,run_key,kind=kind,
                                                             mirror_root=status_path.parent/"kaggle_mirror")
        error = f"Configure {kind} backup before continuing." if self.backend_name.endswith("_unconfigured") else None
        self.status = {"backend":self.backend_name,"run_key":run_key,"kind":kind,"pending":0,
                       "state":"error" if error else ("off" if self.backend is None else "ready"),
                       "last_uploaded":None,"error":error}
        self._jobs = {}
        if self.backend_name == "none" and is_kaggle():
            self.status.update(destination=self._destination(), submitted_bytes=0, pending_bytes=0)
            return
        for p in sorted(self.spool_dir.glob("job-*.json")):
            doc = read_json(p)
            if (not doc or doc.get("run_key") != run_key or doc.get("id") != p.stem
                    or not re.fullmatch(r"job-[0-9]+-[0-9a-f]+",p.stem) or not doc.get("files")
                    or any(row.get("blob") != f"{p.stem}-{i}.bin" for i,row in enumerate(doc["files"]))):
                raise ValueError("Damaged upload journal")
            if doc["destination"] != self._destination():
                raise ValueError("Pending upload destination changed. Restore original backup settings.")
            self._jobs[p.stem] = doc
        previous = read_json(self.spool_dir/"status.json",{})
        if previous.get("destination") != self._destination():
            previous = {}
        self.status["destination"] = self._destination()
        self.status["submitted_bytes"] = previous.get("submitted_bytes",0)
        if previous.get("verified_at"):
            self.status["verified_at"] = previous["verified_at"]
            self.status["last_uploaded"] = previous.get("last_uploaded")
        self._persist()
        if self._jobs and self.backend is not None:
            self.retry_pending()

    def _destination(self):
        return [self.backend_name, str(self.backend) if self.backend_name == "working" else
                self.c["storage"].get(f"hf_{self.kind}_repo","") if self.backend_name == "hf" else self.run_key]

    @staticmethod
    def _select_backend(c: dict, run_key: str, *, kind="data", mirror_root: Path | None = None):
        st = c["storage"]
        mode = st.get("backup", "auto")
        if is_kaggle() or mode == "none":
            return "none", None
        if mode == "working":
            return "working", resolve_output_dir(c)
        hf_token = _read_secret("HF_TOKEN")
        hf_ready = bool(hf_token and st.get(f"hf_{kind}_repo"))
        kaggle_ready = bool(
            _read_secret("KAGGLE_API_TOKEN")
            or (_read_secret("KAGGLE_USERNAME") and _read_secret("KAGGLE_KEY"))
        )
        if mode == "hf":
            if not hf_ready:
                return "hf_unconfigured", None
            return "hf", HFBackup(st.get("hf_data_repo", ""), st.get("hf_model_repo", ""), hf_token)
        if mode == "kaggle":
            if not kaggle_ready:
                return "kaggle_unconfigured", None
            return "kaggle", KaggleBackup(run_key, mirror_root=mirror_root)
        # auto: prefer private Hugging Face repos -> private Kaggle Datasets -> working directory.
        if hf_ready:
            return "hf", HFBackup(st.get("hf_data_repo", ""), st.get("hf_model_repo", ""), hf_token)
        if kaggle_ready:
            return "kaggle", KaggleBackup(run_key, mirror_root=mirror_root)
        return "working", resolve_output_dir(c)

    def _persist(self):
        self.status["pending"] = sum(len(j["files"]) for j in self._jobs.values())
        self.status["pending_bytes"] = sum(j["bytes"] for j in self._jobs.values())
        if self.backend is not None:
            write_json(self.spool_dir/"status.json", self.status)
        if not self._closed or read_json(self.status_path,{}).get("run_key") == self.run_key:
            write_json(self.status_path, self.status)

    def info(self):
        with self._lock:
            info = dict(self.status)
            if "verified_at" in info:
                info["age_seconds"] = max(0, int(time.time()-info["verified_at"]))
            return info

    def is_pending(self, local_path):
        target = str(Path(local_path).resolve())
        with self._lock:
            return any(target == str(Path(r["source"]).resolve()) for j in self._jobs.values() for r in j["files"])

    def prune_checkpoints(self, keep_rels, *, kind="model"):
        # Prune in the uploader after committing its replacement.
        return 0

    def queue_file(self, local_path, path_in_repo, *, kind="data"):
        self.queue_files_batch([(local_path,path_in_repo)],kind=kind)

    def queue_files_batch(self, items, *, kind="data", publish=False):
        # Serialize reservations without holding the status or upload lock during hashing.
        with self._stage_lock:
            return self._enqueue(items,kind=kind,publish=publish)

    def _enqueue(self, items, *, kind, publish):
        if not items or self.backend_name == "none":
            return
        if self.backend is None:
            raise RuntimeError(self.status["error"])
        if self._closed:
            raise RuntimeError("Backup queue closed")
        st = self.c["storage"]
        files = [(Path(p),_safe_rel(rel)) for p,rel in items]
        size = sum(p.stat().st_size for p,_ in files)
        job_id = f"job-{time.time_ns():020d}-{os.urandom(6).hex()}"
        doc = dict(id=job_id,run_key=self.run_key,kind=kind,files=[],bytes=size,publish=publish,
                   created=time.time(),destination=self._destination())
        with self._lock:
            if (self.status["pending"] + len(files) > st.get("max_pending",8192)
                    or self.status["pending_bytes"] + size > st.get("spool_gb",8)*2**30):
                self.status.update(state="error",error="Backup queue full. Retain local files and retry.")
                self._persist()
                raise RuntimeError(self.status["error"])
        staged = []
        try:
            for i,(src,rel) in enumerate(files):
                dest = self.spool_dir/f"{job_id}-{i}.bin"
                staged.append(dest)
                # Immutable, atomically published shards/checkpoints may share an inode.
                if src.suffix in (".safetensors",".pt") and publish:
                    _link_or_copy(src,dest)
                else:
                    shutil.copyfile(src,dest)
                doc["files"].append(dict(blob=dest.name,source=str(src),rel=rel,sha256=_sha256_file(dest)))
            with self._lock:
                write_json(self.spool_dir/(job_id+".json"),doc)
                self._jobs[job_id] = doc
                self._persist()
                self._start()
        except BaseException:
            if job_id not in self._jobs:
                for p in staged:
                    p.unlink(missing_ok=True)
            raise

    def _start(self):
        if not self._active and self._jobs and not self._closed:
            self._active = True
            self.status.update(state="uploading",error=None)
            self._persist()
            self._future = self.pool.submit(self._drain)

    def _drain(self):
        try:
            while True:
                with self._lock:
                    if not self._jobs:
                        self._active = False
                        return
                    job_id, doc = next(iter(self._jobs.items()))
                start = time.monotonic()
                if self._remaining() <= 0:
                    raise TimeoutError("Session ended. Pending transfers retained.")
                if (self.backend_name in ("hf","kaggle") and
                        self.status["submitted_bytes"] + doc["bytes"] > self.c["storage"].get("remote_gb",32)*2**30):
                    raise RuntimeError("Remote payload budget exceeded. Pending transfer retained.")
                ref = self._upload_batch(doc,doc["kind"])
                if not ref:
                    raise RuntimeError("Backup was not acknowledged")
                with self._lock:
                    (self.spool_dir/(job_id+".json")).unlink()
                    self._jobs.pop(job_id)
                    self.status["submitted_bytes"] += doc["bytes"]
                    self.status.update(state="uploading" if self._jobs else "verified",error=None,
                                       verified_at=time.time(),last_uploaded=ref,seconds=time.monotonic()-start)
                    self._persist()
                if doc["kind"] == "model":
                    record_timing(self.status_path.parent, "upload", time.monotonic()-start)
                for row in doc["files"]:
                    (self.spool_dir/row["blob"]).unlink(missing_ok=True)
        except Exception as exc:
            with self._lock:
                self._active = False
                self.status.update(state="error",error=scrub(str(exc)))
                self._persist()

    def _upload_batch(self, doc, kind):
        return self._execute("push", doc, kind)

    def _execute(self, action, value, kind):
        if self._remaining()<=0:
            raise TimeoutError("Session budget expired")
        if self.backend_name in ("hf","kaggle") and not self.c.get("tiny"):
            import multiprocessing as mp
            ctx = mp.get_context("spawn")
            recv,send = ctx.Pipe(duplex=False)
            cred_recv, cred_send = ctx.Pipe(duplex=False)
            creds = {
                k: _read_secret(k)
                for k in ("HF_TOKEN", "KAGGLE_API_TOKEN", "KAGGLE_USERNAME", "KAGGLE_KEY")
                if _read_secret(k)
            }
            p = ctx.Process(target=_remote_job,args=(send,cred_recv,self.c,self.run_key,self.spool_dir,action,value,kind,self._destination()))
            p.start()
            send.close()
            cred_recv.close()
            try:
                try:
                    cred_send.send(creds)
                finally:
                    cred_send.close()
                    creds.clear()
                if not recv.poll(self._remaining()):
                    raise TimeoutError("Remote backup deadline exceeded")
                ok, result = recv.recv()
                if not ok:
                    raise RuntimeError(result)
                return result
            finally:
                try:
                    cred_send.close()
                except OSError:
                    pass
                creds.clear()
                recv.close()
                p.join(2)
                if p.is_alive():
                    p.kill()
                    p.join(5)
        return self._transfer(action,value,kind)

    def _transfer(self, action, value, kind):
        if action == "pull":
            dest = value
            if self.backend_name == "kaggle":
                return self.backend.restore(dest,kind=kind)
            if self.backend_name == "hf":
                return self.backend.restore_prefix(dest,self.run_key+"/",kind=kind)
            src = self.backend/"backup"/self.run_key
            if not src.is_dir():
                return 0
            shutil.copytree(src,dest,dirs_exist_ok=True)
            return sum(p.is_file() for p in dest.rglob("*"))
        doc = value
        files = []
        for row in doc["files"]:
            path = self.spool_dir / row["blob"]
            if path.parent != self.spool_dir or _sha256_file(path) != row["sha256"]:
                raise ValueError("Staged upload checksum mismatch")
            files.append((path,_safe_rel(row["rel"])))
        marker = None
        if doc["publish"]:
            # Immutable objects. Publish the index only after every payload succeeds.
            index = {"schema":1,"kind":kind,"run":self.run_key,"id":doc["id"],
                     "objects":{r["rel"]: r["sha256"] for r in doc["files"]}}
            files = [(p,"objects/"+row["sha256"]) for (p,_),row in zip(files,doc["files"])]
            marker = self.spool_dir/(doc["id"]+".commit")
            write_json(marker,index)
            files += [(marker,"commits/"+doc["id"]+".json")]
        try:
            if self.backend_name == "kaggle":
                ref = self.backend.upload_batch(files,kind=kind)
                # Verify committed generations (publish=True); avoid re-downloading the whole dataset on incremental chunks.
                if doc["publish"]:
                    with tempfile.TemporaryDirectory(dir=self.spool_dir) as tmp:
                        self.backend.restore(Path(tmp),kind=kind)
                        for p,rel in files:
                            if _sha256_file(Path(tmp)/rel) != _sha256_file(p):
                                raise ValueError("Kaggle verification failed")
            elif self.backend_name == "hf":
                from huggingface_hub import hf_hub_download
                repo = self.backend.model_repo if kind=="model" else self.backend.data_repo
                for p,rel in files:
                    remote = f"{self.run_key}/{rel}"
                    ref = self.backend.upload_file(p,remote,kind=kind)
                    actual = hf_hub_download(repo_id=repo,filename=remote,repo_type="model" if kind=="model" else "dataset",
                                             token=self.backend.token)
                    if _sha256_file(Path(actual)) != _sha256_file(p):
                        raise ValueError("HF verification failed")
            else:
                base = self.backend/"backup"/self.run_key
                for p,rel in files:
                    dest = base/rel
                    if not dest.resolve().is_relative_to(base.resolve()):
                        raise ValueError("Invalid local backup destination")
                    dest.parent.mkdir(parents=True,exist_ok=True)
                    part = dest.with_suffix("."+doc["id"]+".part")
                    try:
                        if not dest.exists() or _sha256_file(dest) != _sha256_file(p):
                            shutil.copyfile(p,part)
                            if _sha256_file(part) != _sha256_file(p):
                                raise ValueError("Backup verification failed")
                            part.replace(dest)
                    finally:
                        part.unlink(missing_ok=True)
                    ref = str(dest)
                if doc["publish"]:
                    keep = max(2,self.c["train"]["keep_checkpoints"])
                    commits = sorted((base/"commits").glob("job-*.json"),reverse=True)
                    if len(commits)>keep:
                        def _commit_objs(cp: Path) -> set[str]:
                            raw = read_json(cp, None)
                            objs = raw.get("objects") if isinstance(raw, dict) else None
                            return set(objs.values()) if isinstance(objs, dict) else set()
                        retained = set().union(*(_commit_objs(p) for p in commits[:keep]))
                        for old in commits[keep:]:
                            obsolete = _commit_objs(old) - retained
                            old.unlink(missing_ok=True)
                            for key in obsolete:
                                if isinstance(key, str) and re.fullmatch("[0-9a-f]{64}",key):
                                    (base/"objects"/key).unlink(missing_ok=True)
            return ref
        finally:
            if marker is not None:
                marker.unlink(missing_ok=True)

    def retry_pending(self):
        with self._lock:
            if self._active or self._closed or self.backend is None:
                return 0
            self._start()
            return self.status["pending"]

    def restore(self,dest_dir,*,kind="data",prefix=""):
        if self.backend is None:
            return 0
        dest_dir.parent.mkdir(parents=True,exist_ok=True)
        with tempfile.TemporaryDirectory(dir=dest_dir.parent) as tmp:
            stage = Path(tmp)
            if not self._execute("pull",stage,kind):
                return 0
            commits = sorted((stage/"commits").glob("job-*.json"),reverse=True)
            if commits:
                for marker in commits:
                    doc = read_json(marker,{})
                    if (doc.get("run") != self.run_key or doc.get("kind") != kind
                            or doc.get("id") != marker.stem or doc.get("schema") != 1
                            or not isinstance(doc.get("objects"),dict) or not doc["objects"]):
                        continue
                    files = []
                    for rel,h in doc["objects"].items():
                        if not isinstance(h,str) or not re.fullmatch("[0-9a-f]{64}",h):
                            break
                        p = stage/"objects"/h
                        if not p.is_file() or _sha256_file(p) != h:
                            break
                        files.append((p,_safe_rel(rel)))
                    else:
                        break
                else:
                    raise ValueError("No complete backup generation")
            else:
                if (stage/"objects").exists():
                    raise ValueError("Uncommitted backup")
                files = [(p,p.relative_to(stage).as_posix()) for p in stage.rglob("*") if p.is_file()]
            dest_dir.mkdir(parents=True,exist_ok=True)
            for p,rel in sorted(files,key=lambda pair:pair[1]=="manifest.json"):
                out = dest_dir/rel
                if not out.resolve().is_relative_to(dest_dir.resolve()):
                    raise ValueError("Invalid restore location")
                out.parent.mkdir(parents=True,exist_ok=True)
                part = out.with_name(out.name+".restore-part")
                try:
                    shutil.copyfile(p,part)
                    part.replace(out)
                except BaseException:
                    part.unlink(missing_ok=True)
                    raise
            return len(files)

    def _remaining(self):
        timeout = self.c["storage"].get("upload_timeout",300)
        end = self.c.get("budget",{}).get("end")
        return max(0,min(timeout,end-time.monotonic())) if end else timeout

    def close(self,wait=True):
        with self._stage_lock, self._lock:
            self._closed = True
            fut = self._future
        if wait and fut is not None:
            try:
                fut.result(timeout=self._remaining()+1)
            except TimeoutError:
                with self._lock:
                    self.status.update(state="error",error="Shutdown deadline. Upload journal retained.")
                    self._persist()
        self.pool.shutdown(wait=False)


def _remote_job(send, cred_recv, c, key, spool, action, value, kind, destination):
    saved_env: dict[str, str | None] = {}
    try:
        creds = cred_recv.recv() if cred_recv is not None else {}
        if isinstance(creds, dict):
            for k in ("HF_TOKEN", "KAGGLE_API_TOKEN", "KAGGLE_USERNAME", "KAGGLE_KEY"):
                if creds.get(k):
                    saved_env[k] = os.environ.get(k)
                    os.environ[k] = str(creds[k])
        obj = object.__new__(BackupManager)
        obj.c,obj.run_key,obj.spool_dir = c,key,spool
        obj.backend_name,obj.backend = obj._select_backend(c,key,kind=kind,mirror_root=spool.parent.parent/"kaggle_mirror")
        obj.kind = kind
        if obj.backend_name not in ("hf","kaggle") or obj._destination() != destination:
            raise RuntimeError("Remote credentials unavailable in worker")
        send.send((True,obj._transfer(action,value,kind)))
    except BaseException as exc:
        send.send((False,scrub(str(exc))))
    finally:
        for k, old_v in saved_env.items():
            if old_v is None:
                os.environ.pop(k, None)
            else:
                os.environ[k] = old_v
        if cred_recv is not None:
            cred_recv.close()
        send.close()
