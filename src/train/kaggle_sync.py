"""Short-lived Kaggle client. Credentials never enter the trainer, arguments or result file."""
import hashlib
import inspect
import os
import re
import sys
import time
from pathlib import Path

from src.core import read, write

FINAL = "image-generation-model-1-test-1"
TITLE = "Image Generation Model 1 Test 1"
MARKER = "image-lab.json"
POLL_ATTEMPTS = 24  # 24 * 5s = 120s per status wait, keeping 2 files well inside backup timeout.
POLL_INTERVAL = 5


class Unsafe(RuntimeError):
    """Only sanitized messages defined here may be shown on the dashboard."""


class MissingCredentials(Unsafe):
    """Raised when no Kaggle API secret has been configured yet."""


def scrub(text: str, extra: tuple[str, ...] = ()) -> str:
    """Remove tokens, keys, URLs with query strings, and control chars from diagnostics."""
    cleaned = str(text or "")
    for value in extra:
        if value and len(value) >= 4:
            cleaned = cleaned.replace(value, "[REDACTED]")
    cleaned = re.sub(r"KGAT_[A-Za-z0-9_-]+", "[REDACTED]", cleaned)
    cleaned = re.sub(r"(?i)(bearer|token|key|password|authorization)([:= ]+)[^\s,;\"']+", r"\1\2[REDACTED]", cleaned)
    cleaned = re.sub(r"https?://\S+", "[URL]", cleaned)
    cleaned = " ".join(cleaned.split())
    return cleaned[:220]


def normalize_status(value) -> str:
    """Normalize enum/string statuses returned across Kaggle API 1.x and 2.x."""
    if value is None:
        return ""
    if hasattr(value, "name"):
        raw = str(value.name)
    elif hasattr(value, "value"):
        raw = str(value.value)
    else:
        raw = str(value)
    raw = raw.strip().lower()
    if "." in raw:
        raw = raw.rsplit(".", 1)[-1]
    return raw


def _http_status(exc: BaseException) -> int | None:
    for value in (
        getattr(exc, "status_code", None),
        getattr(getattr(exc, "response", None), "status_code", None),
        getattr(exc, "status", None),
        getattr(exc, "code", None),
    ):
        if isinstance(value, int):
            return value
        if isinstance(value, str) and value.isdigit():
            return int(value)
    return None


def is_not_found(exc: BaseException) -> bool:
    """Recognize HTTP 404 across kagglesdk, requests, and urllib exceptions without masking other errors."""
    if _http_status(exc) == 404:
        return True
    name = type(exc).__name__.lower()
    msg = str(exc).lower()
    if any(tag in name for tag in ("http", "api", "notfound", "clienterror", "kaggle")):
        if "404" in msg or "not found" in msg:
            return True
    return False


def is_forbidden(exc: BaseException) -> bool:
    """Recognize HTTP 403 across kagglesdk, requests, and urllib exceptions."""
    if _http_status(exc) == 403:
        return True
    name = type(exc).__name__.lower()
    msg = str(exc).lower()
    if any(tag in name for tag in ("http", "api", "forbidden", "clienterror", "kaggle")):
        if "403" in msg or "forbidden" in msg:
            return True
    return False


def error_detail(op: str, exc: BaseException, extra: tuple[str, ...] = ()) -> str:
    """Return operation name, exception class, and scrubbed message/response body."""
    parts = [f"[{op}] {type(exc).__name__}: {exc}"]
    resp = getattr(exc, "response", None)
    body = getattr(resp, "text", None)
    if isinstance(body, str) and body.strip():
        parts.append(body.strip()[:160])
    return scrub(" | ".join(parts), extra)


def _extract_datasets(resp) -> list:
    if resp is None:
        return []
    if isinstance(resp, list):
        return resp
    items = getattr(resp, "datasets", None)
    return list(items) if items is not None else []


def _dataset_ref(item) -> str:
    ref = getattr(item, "ref", None)
    if isinstance(ref, str) and "/" in ref:
        return ref.strip()
    owner = getattr(item, "owner_name", None) or getattr(item, "owner_slug", None)
    slug = getattr(item, "slug", None)
    if isinstance(owner, str) and isinstance(slug, str) and owner and slug:
        return f"{owner.strip()}/{slug.strip()}"
    return ""


def _list_mine(api, **kwargs) -> list:
    fn = api.dataset_list
    try:
        params = inspect.signature(fn).parameters
    except (TypeError, ValueError):
        params = {}
    filtered = {k: v for k, v in kwargs.items() if not params or k in params}
    return _extract_datasets(fn(mine=True, **filtered))


def _dataset_exists_in_mine(api, ref: str, owner: str) -> bool:
    """Safely distinguish Kaggle's obfuscated 403 for missing datasets from real auth failures."""
    slug = ref.split("/", 1)[1]
    target = ref.lower()
    seen_owners = set()

    def scan_items(items) -> bool:
        for item in items:
            item_ref = _dataset_ref(item)
            if "/" in item_ref:
                actual_owner = item_ref.split("/", 1)[0]
                seen_owners.add(actual_owner)
                if item_ref.lower() == target:
                    return True
        return False

    try:
        if scan_items(_list_mine(api, search=slug, page=1, page_size=20)):
            return True
        # Also scan recent owned datasets without search in case Kaggle's search index lags.
        for page in range(1, 6):
            batch = _list_mine(api, page=page, page_size=20)
            if scan_items(batch):
                return True
            if len(batch) < 20:
                break
    except Exception as exc:
        status = _http_status(exc)
        if status in (401, 403) or is_forbidden(exc):
            raise Unsafe(
                "Kaggle rejected dataset access during backup check "
                f"({error_detail('dataset_list', exc)}). Check your Kaggle API secret "
                "(use KGAT_... for KAGGLE_API_TOKEN, or KAGGLE_USERNAME + KAGGLE_KEY)."
            ) from None
        raise

    if seen_owners and all(o.lower() != owner.lower() for o in seen_owners):
        actual = sorted(seen_owners)[0]
        raise Unsafe(
            f"Kaggle username mismatch: secret accesses '{actual}', not '{owner}'. "
            "Fix or remove KAGGLE_USERNAME in Kaggle Secrets."
        )
    return False


def _read_secret(client, name: str) -> str:
    try:
        value = client.get_secret(name)
    except Exception:
        return ""
    return value.strip() if isinstance(value, str) else ""


def credentials_available() -> bool:
    """Boolean-only check for UI readiness. Never exposes or stores secret values."""
    if os.getenv("KAGGLE_API_TOKEN", "").strip():
        return True
    if os.getenv("KAGGLE_USERNAME", "").strip() and os.getenv("KAGGLE_KEY", "").strip():
        return True
    try:
        from kaggle_secrets import UserSecretsClient
        client = UserSecretsClient()
    except Exception:
        return False
    if _read_secret(client, "KAGGLE_API_TOKEN"):
        return True
    return bool(_read_secret(client, "KAGGLE_USERNAME") and _read_secret(client, "KAGGLE_KEY"))


def credentials(client):
    token = _read_secret(client, "KAGGLE_API_TOKEN")
    user = _read_secret(client, "KAGGLE_USERNAME")
    key = _read_secret(client, "KAGGLE_KEY")
    if token:
        # Preserve optional KAGGLE_USERNAME hint when token auth is used.
        return {"KAGGLE_API_TOKEN": token, **({"KAGGLE_USERNAME": user} if user else {})}
    if user and key:
        return {"KAGGLE_USERNAME": user, "KAGGLE_KEY": key}
    raise MissingCredentials(
        "No Kaggle backup secret found. Enable KAGGLE_API_TOKEN (or KAGGLE_USERNAME and KAGGLE_KEY) in Kaggle Secrets."
    )


def _valid_owner(owner) -> str:
    if isinstance(owner, str):
        owner = owner.strip()
        if owner and re.fullmatch(r"[a-zA-Z0-9_-]+", owner):
            return owner
    return ""


def _resolve_owner(api, auth: dict) -> str:
    """Resolve authenticated username for both legacy (user+key) and modern KAGGLE_API_TOKEN auth."""
    owner = _valid_owner(api.get_config_value(api.CONFIG_NAME_USER))
    if owner:
        return owner
    owner = _valid_owner(auth.get("KAGGLE_USERNAME"))
    if owner:
        return owner
    # Try SDK identity endpoints if present in the installed kagglesdk version.
    build_client = getattr(api, "build_kaggle_client", None)
    if callable(build_client):
        try:
            with build_client() as client:
                for group_name, method_name in (
                    ("users", "get_current_user"),
                    ("security", "get_current_user"),
                    ("users", "whoami"),
                ):
                    group = getattr(client, group_name, None)
                    fn = getattr(group, method_name, None)
                    if callable(fn):
                        info = fn()
                        for attr in ("username", "user_name", "slug", "ref"):
                            candidate = _valid_owner(getattr(info, attr, None))
                            if candidate:
                                return candidate
        except Exception:
            pass
    # Fallback: check the owner of the caller's own datasets.
    dataset_list = getattr(api, "dataset_list", None)
    if callable(dataset_list):
        try:
            items = _list_mine(api, page_size=1)
            if items:
                ref = _dataset_ref(items[0])
                if "/" in ref:
                    candidate = _valid_owner(ref.split("/", 1)[0])
                    if candidate:
                        return candidate
        except Exception:
            pass
    raise Unsafe(
        "Kaggle authenticated, but could not determine your username. "
        "Add KAGGLE_USERNAME alongside KAGGLE_API_TOKEN in Kaggle Secrets, or use KAGGLE_USERNAME + KAGGLE_KEY."
    )


def connect(folder):
    from kaggle_secrets import UserSecretsClient
    auth = credentials(UserSecretsClient())
    for key in ("KAGGLE_USERNAME", "KAGGLE_KEY", "KAGGLE_API_TOKEN", "KAGGLE_TOKEN"):
        os.environ.pop(key, None)
    os.environ.update(auth, KAGGLE_CONFIG_DIR=str(folder / "auth"), HOME=str(folder))
    (folder / "auth").mkdir(mode=0o700, exist_ok=True)
    # Import KaggleApi class and authenticate explicitly after environment setup.
    from kaggle.api.kaggle_api_extended import KaggleApi
    api = KaggleApi()
    api.authenticate()
    owner = _resolve_owner(api, auth)
    if "KAGGLE_USERNAME" in auth and auth["KAGGLE_USERNAME"] != owner:
        raise Unsafe("Kaggle account mismatch.")
    return api, owner, tuple(auth.values())


def sha256(path):
    h = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(4 * 2**20), b""):
            h.update(block)
    return h.hexdigest()


def lookup(api, ref):
    from kagglesdk.datasets.types.dataset_api_service import ApiGetDatasetRequest
    owner, slug = ref.split("/", 1)
    req = ApiGetDatasetRequest()
    req.owner_slug, req.dataset_slug = owner, slug
    try:
        with api.build_kaggle_client() as client:
            return client.datasets.dataset_api_client.get_dataset(req)
    except Exception as e:
        if is_not_found(e):
            return None
        # Kaggle returns HTTP 403 for non-existent private/missing dataset slugs to prevent
        # enumeration. Verify against dataset_list(mine=True) before treating 403 as missing.
        if is_forbidden(e):
            if _dataset_exists_in_mine(api, ref, owner):
                raise Unsafe(
                    "Kaggle denied access to your existing backup dataset "
                    f"({error_detail('lookup', e)}). Check token permissions and phone verification."
                ) from None
            return None
        raise


def current(api, ref, previous=None):
    # Never interpret a timeout, 403 or processing version as a missing dataset.
    for attempt in range(POLL_ATTEMPTS):
        info = lookup(api, ref)
        if info is None:
            if previous is None:
                return None
        else:
            if getattr(info, "is_private", None) is not True or str(getattr(info, "ref", "")).lower() != ref.lower():
                raise Unsafe("Refusing a public or mismatched Kaggle dataset.")
            status = normalize_status(api.dataset_status(ref))
            if status in ("failed", "deleted", "error"):
                raise Unsafe("The latest Kaggle dataset version is unavailable. Check it on Kaggle.")
            number = getattr(info, "current_version_number", None)
            if status == "ready" and number and (previous is None or number > previous):
                return int(number)
        if attempt + 1 < POLL_ATTEMPTS:
            time.sleep(POLL_INTERVAL)
    raise Unsafe("Kaggle is still processing this dataset. Retry sync later.")


def fetch(api, ref, version, name, folder):
    folder.mkdir(exist_ok=True)
    fn = api.dataset_download_file
    kwargs = dict(path=str(folder), force=True, quiet=True, unzip=True)
    try:
        params = inspect.signature(fn).parameters
    except (TypeError, ValueError):
        params = {}
    if "dataset_version_number" in params:
        fn(ref, name, dataset_version_number=version, **kwargs)
    else:
        fn(f"{ref}/{version}", name, **kwargs)
    path = folder / name
    if not path.is_file():
        archive = folder / (name + ".zip")
        if archive.is_file():
            import zipfile
            with zipfile.ZipFile(archive) as z:
                z.extract(name, folder)
            archive.unlink(missing_ok=True)
    if not path.is_file() or path.is_symlink():
        raise Unsafe("A required file is missing from the private Kaggle version.")
    return path


def metadata(api, ref, version, folder, kind):
    path = fetch(api, ref, version, MARKER, folder)
    if path.stat().st_size > 4096:
        raise Unsafe("Unexpected backup metadata.")
    m = read(path)
    if (not isinstance(m, dict) or m.get("format") != "image-lab-v1" or m.get("kind") != kind
            or type(m.get("step")) is not int or m["step"] < 1
            or not re.fullmatch("[0-9a-f]{64}", str(m.get("sha256", "")))):
        raise Unsafe("This dataset is not a compatible Image Training Lab backup.")
    return m


def transfer(api, owner, folder, request):
    kind = request["kind"]
    model = kind == "model"
    key = request["run"]
    ref = owner + "/" + (FINAL if model else "image-lab-resume-" + key)
    title = TITLE if model else "Image Lab Resume " + key
    name = "image-lab.safetensors" if model else "resume.pt"
    step = "lookup"
    try:
        version = current(api, ref)
        step = "metadata"
        old = metadata(api, ref, version, folder / "read", kind) if version else None
        if old and not model and (old.get("run") != key or old.get("fingerprint") != request["fingerprint"]):
            raise Unsafe("Checkpoint selection or content changed. Restore the original inputs or start a new experiment.")
        if request["action"] == "restore":
            if not old or old["step"] < request["step"]:
                return dict(ref=ref, step=0)
            local = Path(request["local"]) if request.get("local") else None
            if old["step"] == request["step"] and local and local.is_file() and sha256(local) == old["sha256"]:
                return dict(ref=ref, step=old["step"])
            step = "fetch"
            path = fetch(api, ref, version, name, folder / "read")
            if sha256(path) != old["sha256"]:
                raise Unsafe("Downloaded checkpoint checksum mismatch. Local progress was preserved.")
            return dict(ref=ref, step=old["step"], downloaded=True)
        path = folder / "upload" / name
        if not path.is_file():
            raise Unsafe("Upload file is missing from staging. Retry backup after saving.")
        mark = dict(format="image-lab-v1", run=key, kind=kind, step=request["step"],
                    fingerprint=request["fingerprint"], sha256=sha256(path))
        if old and old.get("run") == key:
            if old == mark:
                return dict(ref=ref, step=old["step"])
            if old["step"] >= mark["step"]:
                raise Unsafe("Kaggle already has a newer or conflicting checkpoint. No version was replaced.")
        write(path.parent / MARKER, mark)
        write(path.parent / "dataset-metadata.json",
              dict(id=ref, title=title, licenses=[dict(name="other")],
                   description="Private Image Training Lab backup. No redistribution license is granted."))
        step = "recheck"
        if current(api, ref) != version:
            raise Unsafe("The Kaggle version changed during upload staging. Retry after checking other sessions.")
        if version:
            step = "create_version"
            response = api.dataset_create_version(str(path.parent), version_notes=f"Image Lab step {mark['step']}",
                                                  quiet=True, convert_to_csv=False, delete_old_versions=False)
        else:
            step = "create_new"
            response = api.dataset_create_new(str(path.parent), public=False, quiet=True, convert_to_csv=False)
        err = getattr(response, "error", None)
        resp_status = normalize_status(getattr(response, "status", None))
        if err or (resp_status and resp_status != "ok"):
            detail = scrub(err or resp_status)
            raise RuntimeError(f"Kaggle did not accept the upload ({detail})")
        step = "verify"
        number = current(api, ref, previous=version or 0)
        if metadata(api, ref, number, folder / "verify", kind) != mark:
            raise Unsafe("Kaggle returned different version metadata. Check for another training session.")
        return dict(ref=ref, step=mark["step"])
    except Unsafe:
        raise
    except Exception as exc:
        raise RuntimeError(error_detail(step, exc)) from None


def main(folder):
    request = read(folder / "request.json")
    result = dict(error="Kaggle sync failed. Check Internet, API access, private dataset and storage quota.")
    secrets_seen: tuple[str, ...] = ()
    try:
        api, owner, secrets_seen = connect(folder)
        for attempt in range(3):
            try:
                result = transfer(api, owner, folder, request)
                break
            except Unsafe:
                raise
            except Exception as exc:
                result = dict(
                    error="Kaggle sync failed. Check Internet, API access, private dataset and storage quota.",
                    detail=scrub(str(exc) if isinstance(exc, RuntimeError) and str(exc).startswith("[")
                                 else error_detail("transfer", exc, secrets_seen), secrets_seen),
                )
                if attempt < 2:
                    time.sleep(3 * (attempt + 1))
    except MissingCredentials as error:
        result = dict(error=str(error), code="unconfigured")
    except Unsafe as error:
        result = dict(error=str(error))
    except (Exception, SystemExit) as exc:
        result = dict(
            error="Kaggle sync failed. Check Internet, API access, private dataset and storage quota.",
            detail=error_detail("connect", exc, secrets_seen),
        )
    write(folder / "result.json", result)


if __name__ == "__main__":
    main(Path(sys.argv[1]))
