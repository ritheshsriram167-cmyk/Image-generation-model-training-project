"""Short-lived Kaggle client. Credentials never enter the trainer, arguments or result file."""
import hashlib
import json
import os
import re
import sys
import time
from pathlib import Path

from src.core import read, write

FINAL = "image-generation-model-1-test-1"
TITLE = "Image Generation Model 1 Test 1"
MARKER = "image-lab.json"


class Unsafe(RuntimeError):
    """Only messages defined here may be shown on the dashboard."""


def credentials(client):
    def secret(name):
        try:
            return client.get_secret(name).strip()
        except Exception:
            return ""
    token = secret("KAGGLE_API_TOKEN")
    if token:
        return {"KAGGLE_API_TOKEN": token}
    user, key = secret("KAGGLE_USERNAME"), secret("KAGGLE_KEY")
    if user and key:
        return {"KAGGLE_USERNAME": user, "KAGGLE_KEY": key}
    raise Unsafe("Enable KAGGLE_API_TOKEN or both KAGGLE_USERNAME and KAGGLE_KEY in Kaggle Secrets.")


def connect(folder):
    from kaggle_secrets import UserSecretsClient
    auth = credentials(UserSecretsClient())
    for key in ("KAGGLE_USERNAME", "KAGGLE_KEY", "KAGGLE_API_TOKEN", "KAGGLE_TOKEN"):
        os.environ.pop(key, None)
    os.environ.update(auth, KAGGLE_CONFIG_DIR=str(folder / "auth"), HOME=str(folder))
    (folder / "auth").mkdir(mode=0o700, exist_ok=True)
    from kaggle import api
    owner = api.get_config_value(api.CONFIG_NAME_USER)
    if not owner or not re.fullmatch(r"[a-zA-Z0-9_-]+", owner):
        raise Unsafe("Kaggle authentication failed. Check the enabled API secret and Internet access.")
    if "KAGGLE_USERNAME" in auth and auth["KAGGLE_USERNAME"] != owner:
        raise Unsafe("Kaggle account mismatch.")
    return api, owner


def sha256(path):
    h = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(4 * 2**20), b""):
            h.update(block)
    return h.hexdigest()


def lookup(api, ref):
    from kagglesdk.datasets.types.dataset_api_service import ApiGetDatasetRequest
    req = ApiGetDatasetRequest()
    req.owner_slug, req.dataset_slug = ref.split("/")
    try:
        with api.build_kaggle_client() as client:
            return client.datasets.dataset_api_client.get_dataset(req)
    except Exception as e:
        if getattr(getattr(e, "response", None), "status_code", None) == 404:
            return None
        raise


def current(api, ref, previous=None):
    # Never interpret a timeout, 403 or processing version as a missing dataset.
    for _ in range(36):
        info = lookup(api, ref)
        if info is None:
            if previous is None:
                return None
        else:
            if info.is_private is not True or info.ref.lower() != ref.lower():
                raise Unsafe("Refusing a public or mismatched Kaggle dataset.")
            status = api.dataset_status(ref)
            if status in ("failed", "deleted"):
                raise Unsafe("The latest Kaggle dataset version is unavailable. Check it on Kaggle.")
            number = info.current_version_number
            if status == "ready" and number and (previous is None or number > previous):
                return number
        time.sleep(5)
    raise Unsafe("Kaggle is still processing this dataset. Retry sync later.")


def fetch(api, ref, version, name, folder):
    folder.mkdir(exist_ok=True)
    api.dataset_download_file(f"{ref}/{version}", name, path=str(folder), force=True, quiet=True, unzip=True)
    path = folder / name
    if not path.is_file() or path.is_symlink():
        raise Unsafe("A required file is missing from the private Kaggle version.")
    return path


def metadata(api, ref, version, folder, kind):
    path = fetch(api, ref, version, MARKER, folder)
    if path.stat().st_size > 4096:
        raise Unsafe("Unexpected backup metadata.")
    m = read(path)
    if (m.get("format") != "image-lab-v1" or m.get("kind") != kind
            or type(m.get("step")) is not int or m["step"] < 1
            or not re.fullmatch("[0-9a-f]{64}", m.get("sha256", ""))):
        raise Unsafe("This dataset is not a compatible Image Training Lab backup.")
    return m


def transfer(api, owner, folder, request):
    kind = request["kind"]
    model = kind == "model"
    key = request["run"]
    ref = owner + "/" + (FINAL if model else "image-lab-resume-" + key)
    title = TITLE if model else "Image Lab Resume " + key
    name = "image-lab.safetensors" if model else "resume.pt"
    version = current(api, ref)
    old = metadata(api, ref, version, folder / "read", kind) if version else None
    if old and not model and (old["run"] != key or old["fingerprint"] != request["fingerprint"]):
        raise Unsafe("Checkpoint selection or content changed. Restore the original inputs or start a new experiment.")
    if request["action"] == "restore":
        if not old or old["step"] < request["step"]:
            return dict(ref=ref, step=0)
        if old["step"] == request["step"] and sha256(Path(request["local"])) == old["sha256"]:
            return dict(ref=ref, step=old["step"])
        path = fetch(api, ref, version, name, folder / "read")
        if sha256(path) != old["sha256"]:
            raise Unsafe("Downloaded checkpoint checksum mismatch. Local progress was preserved.")
        return dict(ref=ref, step=old["step"], downloaded=True)
    path = folder / "upload" / name
    mark = dict(format="image-lab-v1", run=key, kind=kind, step=request["step"],
                fingerprint=request["fingerprint"], sha256=sha256(path))
    if old and old["run"] == key:
        if old == mark:
            return dict(ref=ref, step=old["step"])
        if old["step"] >= mark["step"]:
            raise Unsafe("Kaggle already has a newer or conflicting checkpoint. No version was replaced.")
    write(path.parent / MARKER, mark)
    write(path.parent / "dataset-metadata.json",
          dict(id=ref, title=title, licenses=[dict(name="other")],
               description="Private Image Training Lab backup. No redistribution license is granted."))
    if current(api, ref) != version:
        raise Unsafe("The Kaggle version changed during upload staging. Retry after checking other sessions.")
    if version:
        response = api.dataset_create_version(str(path.parent), version_notes=f"Image Lab step {mark['step']}",
                                              quiet=True, convert_to_csv=False, delete_old_versions=False)
    else:
        response = api.dataset_create_new(str(path.parent), public=False, quiet=True, convert_to_csv=False)
    if response.error or response.status.lower() != "ok":
        raise RuntimeError("Kaggle did not accept the upload")
    number = current(api, ref, previous=version or 0)
    if metadata(api, ref, number, folder / "verify", kind) != mark:
        raise Unsafe("Kaggle returned different version metadata. Check for another training session.")
    return dict(ref=ref, step=mark["step"])


def main(folder):
    request = read(folder / "request.json")
    result = dict(error="Kaggle sync failed. Check Internet, API access, private dataset and storage quota.")
    try:
        api, owner = connect(folder)
        for attempt in range(3):
            try:
                result = transfer(api, owner, folder, request)
                break
            except Unsafe:
                raise
            except Exception:
                if attempt < 2:
                    time.sleep(3 * (attempt+1))
    except Unsafe as error:
        result = dict(error=str(error))
    except (Exception, SystemExit):
        pass
    write(folder / "result.json", result)


if __name__ == "__main__":
    main(Path(sys.argv[1]))
