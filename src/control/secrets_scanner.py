"""Single writer for live Kaggle credentials. Public reports contain label metadata only."""
from __future__ import annotations

from contextlib import contextmanager
import json
import os
import re
import threading
import time

from src.control.secret_reader import CORE, TEMPORARY, Reader, clean, error_kind

MAX_MANUAL_SECRETS = 32
_MANUAL_RATE_MAX = 30
_MANUAL_RATE_WINDOW_S = 60.0
_MANUAL_NAME_RE = re.compile(r"^[A-Za-z][A-Za-z0-9 _.-]{0,63}$")
_ENV_MISSING = object()


class ManualSecretRateLimitError(RuntimeError):
    """Raised when too many manual secret updates occur within the rate-limit window."""

# Ordered candidate names per logical secret (first match wins).
MEGA_EMAIL_NAMES = (
    "MEGA_EMAIL",
    "MEGA_MAIL",
    "Mega_Email",
    "Mega_Mail",
    "Mega_email",
    "Mega_mail",
    "Mega mail",
    "MEGA MAIL",
    "mega_email",
    "mega_mail",
    "MEGA_USER",
    "MEGA_USERNAME",
)
MEGA_PASSWORD_NAMES = (
    "MEGA_PASSWORD",
    " MEGA_PASSWORD",
    "MEGA_PASS",
    "Mega_Password",
    "Mega_password",
    "Mega password",
    "MEGA PASSWORD",
    "mega_password",
    "mega_pass",
    "MEGA_PWD",
)
MEGA_COMBINED_NAMES = ("MEGA", "Mega", "mega", "MEGA_CREDENTIALS")
MEGA_FOLDER_NAMES = ("MEGA_FOLDER", "Mega_Folder", "mega_folder")

KAGGLE_TOKEN_NAMES = ("KAGGLE_API_TOKEN", "Kaggle_Api_Token", "KAGGLE_TOKEN", "kaggle_api_token")
KAGGLE_USER_NAMES = ("KAGGLE_USERNAME", "Kaggle_Username", "kaggle_username", "KAGGLE_USER")
KAGGLE_KEY_NAMES = ("KAGGLE_KEY", "Kaggle_Key", "kaggle_key", "Kaggle key", "KAGGLE KEY")
KAGGLE_SLUG_NAMES = ("KAGGLE_KERNEL_SLUG", "LAB_AUTO_RESUME_KERNEL", "KAGGLE_NOTEBOOK_SLUG")

NOTIFY_SECRET_GROUPS = {
    "NTFY_TOPIC": ("NTFY_TOPIC", "ntfy_topic"),
    "DISCORD_WEBHOOK_URL": ("DISCORD_WEBHOOK_URL", "discord_webhook_url"),
    "TELEGRAM_BOT_TOKEN": ("TELEGRAM_BOT_TOKEN", "telegram_bot_token"),
    "TELEGRAM_CHAT_ID": ("TELEGRAM_CHAT_ID", "telegram_chat_id"),
    "WEBHOOK_URL": ("WEBHOOK_URL", "LAB_WEBHOOK_URL", "webhook_url"),
}


def mask_email(email: str) -> str:
    s = str(email or "").strip()
    if not s or "@" not in s:
        return "" if not s else (s[:2] + "***")
    local, domain = s.split("@", 1)
    shown = local[:2] if len(local) > 2 else local[:1]
    return f"{shown}***@{domain}"


def scrub_secrets(text: str, extra: tuple[str, ...] = ()) -> str:
    """Remove tokens, passwords, session IDs, emails, manual secrets, and webhook URLs from logs/errors."""
    out = str(text or "")
    for secret in (*manual_secret_values(), *extra):
        if secret and len(secret) >= 3:
            out = out.replace(secret, "[REDACTED]")
    out = re.sub(r"KGAT_[A-Za-z0-9_-]+", "[REDACTED]", out)
    out = re.sub(r"hf_[A-Za-z0-9_-]{8,}", "[REDACTED]", out)
    out = re.sub(r"https?://(?:discord(?:app)?\.com/api/webhooks|api\.telegram\.org/bot)\S+", "[REDACTED_URL]", out)
    out = re.sub(r"(?i)(password|passwd|secret|token|authorization|api[_-]?key|sid)([:= ]+)[^\s,;\"']+", r"\1\2[REDACTED]", out)
    out = re.sub(r"(?i)\b(csid|tsid|privk|mfa|totp|uh)([:=]+)[^\s,;\"']+", r"\1\2[REDACTED]", out)
    return " ".join(out.split())[:260]


_GROUPS = {
    "MEGA_PASSWORD": MEGA_PASSWORD_NAMES,
    "KAGGLE_KEY": KAGGLE_KEY_NAMES,
    "KAGGLE_USERNAME": KAGGLE_USER_NAMES,
    "MEGA_EMAIL": MEGA_EMAIL_NAMES,
    "KAGGLE_API_TOKEN": KAGGLE_TOKEN_NAMES,
    "MEGA": MEGA_COMBINED_NAMES,
    "MEGA_FOLDER": MEGA_FOLDER_NAMES,
    "HF_TOKEN": ("HF_TOKEN",),
    "KAGGLE_KERNEL_SLUG": KAGGLE_SLUG_NAMES,
    **NOTIFY_SECRET_GROUPS,
}
_MEGA = tuple(k for k in _GROUPS if k.startswith("MEGA"))
_KAGGLE = tuple(k for k in _GROUPS if k not in _MEGA)
# Only SDKs that actually use the environment need exported credentials.
_EXPORT = ("HF_TOKEN", "KAGGLE_USERNAME", "KAGGLE_KEY", "KAGGLE_API_TOKEN")
_STATE = threading.RLock()
_SCAN = threading.Lock()
_ENV_LOCK = threading.RLock()
_KAGGLE_CLIENT_CACHE = None
_live = {}         # key -> (value, provider, matched label), never returned as public status
_manual = {}       # canonical key -> (value, "manual", label, updated_at), session memory only
_manual_custom = {}  # casefolded name -> (value, "manual", label, updated_at), session memory only
_manual_attempts = []
_results = {}      # key -> last lookup outcome, independent of retained credentials
_exported = {}     # key -> (original environment value, last value written by the lab)
_checked = 0.0
_completed = 0.0
_retry_after = 0.0
_scanning = False
_client_error = ""
_relay = False

# The notebook launcher already checked these labels. Keep the same results through
# server updates. The marker contains status only, never the credential values.
STARTUP_ONLY = "LAB_SECRET_SNAPSHOT" in os.environ
if STARTUP_ONLY:
    try:
        _startup = json.loads(os.environ["LAB_SECRET_SNAPSHOT"])
        _checked = float(_startup["checked"])
        for _key in CORE:
            _state = _startup["labels"].get(_key, "unavailable")
            if _state not in ("found", "env", "missing", "invalid", "denied", "rate_limited", "timeout", "unavailable"):
                _state = "unavailable"
            if _state == "found":
                _value = clean(_key, os.getenv(_key))
                if _key == "KAGGLE_KEY" and not _value:
                    _value = clean(_key, os.getenv("KAGGLE_API_TOKEN"))
                if _value:
                    _live[_key] = (_value, "notebook", _key)
                    _relay = True
                else:
                    _state = "unavailable"
            _results[_key] = _state
    except (ValueError, TypeError, KeyError, AttributeError):
        _results.update(dict.fromkeys(CORE, "unavailable"))
    _value = None


def _get_kaggle_client():
    global _KAGGLE_CLIENT_CACHE, _client_error
    if STARTUP_ONLY:
        return None
    with _STATE:
        if _KAGGLE_CLIENT_CACHE is not None:
            return _KAGGLE_CLIENT_CACHE
    try:
        from kaggle_secrets import UserSecretsClient
        client = UserSecretsClient()
        error = ""
    except Exception as exc:
        client = None
        kind = error_kind(exc)
        error = {
            "denied": "Kaggle did not authorize the notebook Secrets client.",
            "no_session": "Kaggle Secrets client is unavailable in this runtime.",
        }.get(kind, "A transient secrets outage prevented client startup.")
    with _STATE:
        _client_error = error
        _KAGGLE_CLIENT_CACHE = client
    return client


def _environment(key):
    for label in _GROUPS[key]:
        raw = os.getenv(label)
        if label in _exported and _exported[label][1] == raw:
            raw = _exported[label][0]
        if value := clean(key, raw):
            return value, "env", label
    return "", "", ""


def _export(key, value):
    """Only undo writes owned by the lab, preserving pre-existing environment settings."""
    current = os.getenv(key)
    previous, written = _exported.get(key, (current, None))
    if current != written:
        previous = current
    if value:
        os.environ[key] = value
        _exported[key] = (previous, value)
    elif key in _exported:
        if current == written:
            if previous is None:
                os.environ.pop(key, None)
            else:
                os.environ[key] = previous
        _exported.pop(key, None)


def _normalize_manual_name(raw_name: str) -> tuple[str, str, bool]:
    """Validate a manual secret name and map known aliases to their canonical _GROUPS key."""
    name = str(raw_name or "").strip()
    if not name or "\x00" in name or "\r" in name or "\n" in name or not _MANUAL_NAME_RE.match(name):
        raise ValueError("Enter a valid secret name (letters, numbers, _, -, ., or spaces; max 64 chars).")
    low = name.lower()
    snake = re.sub(r"[\s-]+", "_", name).upper()
    for canon_key, aliases in _GROUPS.items():
        if low == canon_key.lower() or snake == canon_key:
            return canon_key, canon_key, True
        if any(low == a.strip().lower() for a in aliases):
            return canon_key, name, True
    return name.casefold(), name, False


def manual_secret_values() -> tuple[str, ...]:
    """Internal scrubber helper. NEVER expose returned values via any API or log."""
    with _STATE:
        return tuple(
            entry[0]
            for entry in (*_manual.values(), *_manual_custom.values())
            if entry and entry[0]
        )


def list_manual_secrets() -> list[dict]:
    """Public metadata only (name, canonical key, timestamp). Values are never included."""
    with _STATE:
        entries = []
        for canon_key, (_val, _src, label, ts) in _manual.items():
            entries.append({
                "name": label,
                "canonical_key": canon_key,
                "is_known": True,
                "updated_at": ts,
            })
        for _cf_key, (_val, _src, label, ts) in _manual_custom.items():
            entries.append({
                "name": label,
                "canonical_key": None,
                "is_known": False,
                "updated_at": ts,
            })
    entries.sort(key=lambda r: (not r["is_known"], (r["canonical_key"] or r["name"]).lower()))
    return entries


def set_manual_secret(raw_name: str, raw_value: str) -> dict:
    """Store a secret strictly in session memory (never persisted, logged, or exported to os.environ)."""
    key, label, is_known = _normalize_manual_name(raw_name)
    if not isinstance(raw_value, str) or "\x00" in raw_value or "\r" in raw_value or "\n" in raw_value:
        raise ValueError("Enter a valid single-line secret value.")
    val = raw_value if (is_known and key == "MEGA_PASSWORD") else raw_value.strip()
    if not val or not val.strip() or len(val) > 4096:
        raise ValueError("Enter a valid secret value (non-empty, max 4096 chars).")
    now_mono = time.monotonic()
    now_wall = time.time()
    with _STATE:
        _manual_attempts[:] = [ts for ts in _manual_attempts if (now_mono - ts) < _MANUAL_RATE_WINDOW_S]
        if len(_manual_attempts) >= _MANUAL_RATE_MAX:
            raise ManualSecretRateLimitError("Too many manual secret updates. Wait 60 seconds and try again.")
        _manual_attempts.append(now_mono)
        exists = (key in _manual) if is_known else (key in _manual_custom)
        if not exists and (len(_manual) + len(_manual_custom)) >= MAX_MANUAL_SECRETS:
            raise ValueError(f"Maximum of {MAX_MANUAL_SECRETS} manual secrets reached. Remove an entry first.")
        record = (val, "manual", label, now_wall)
        if is_known:
            _manual[key] = record
        else:
            _manual_custom[key] = record
    return {
        "name": label,
        "canonical_key": key if is_known else None,
        "is_known": is_known,
        "updated_at": now_wall,
    }


def delete_manual_secret(raw_name: str) -> dict:
    """Remove a single manual secret from session memory."""
    key, label, is_known = _normalize_manual_name(raw_name)
    with _STATE:
        if is_known:
            removed = _manual.pop(key, None) is not None
        else:
            removed = _manual_custom.pop(key, None) is not None
    return {
        "name": label,
        "canonical_key": key if is_known else None,
        "is_known": is_known,
        "removed": removed,
    }


def clear_manual_secrets() -> int:
    """Wipe all session-only manual secrets from memory (does not alter Kaggle Secrets cache or os.environ)."""
    with _STATE:
        count = len(_manual) + len(_manual_custom)
        _manual.clear()
        _manual_custom.clear()
        return count


@contextmanager
def scoped_kaggle_api_env(kg: dict):
    """Temporarily expose manual Kaggle API creds to KaggleApi.authenticate() only, then restore os.environ."""
    sources = kg.get("sources") or {}
    has_manual = any((sources.get(k) or {}).get("source") == "manual" for k in ("KAGGLE_USERNAME", "KAGGLE_KEY", "KAGGLE_API_TOKEN"))
    if not has_manual:
        yield
        return
    keys = ("KAGGLE_USERNAME", "KAGGLE_KEY", "KAGGLE_API_TOKEN")
    with _ENV_LOCK:
        saved = {k: os.environ[k] if k in os.environ else _ENV_MISSING for k in keys}
        try:
            mapping = {
                "KAGGLE_USERNAME": kg.get("username") or "",
                "KAGGLE_KEY": kg.get("key") or "",
                "KAGGLE_API_TOKEN": kg.get("api_token") or "",
            }
            for k, v in mapping.items():
                if v:
                    os.environ[k] = v
                else:
                    os.environ.pop(k, None)
            yield
        finally:
            for k, old_val in saved.items():
                if old_val is _ENV_MISSING:
                    os.environ.pop(k, None)
                else:
                    os.environ[k] = old_val


def reset_secret_cache():
    global _KAGGLE_CLIENT_CACHE, _checked, _completed, _client_error, _relay, _retry_after
    if STARTUP_ONLY:
        return
    with _SCAN, _STATE, _ENV_LOCK:
        for key in tuple(_exported):
            _export(key, "")
        _live.clear()
        _manual.clear()
        _manual_custom.clear()
        _manual_attempts.clear()
        _results.clear()
        _KAGGLE_CLIENT_CACHE = None
        _checked = _completed = _retry_after = 0.0
        _client_error = ""
        _relay = False


def _labels(key, previous, full):
    # The first configured Kaggle label can differ from the app's internal key.
    names = [_GROUPS[key][0], key]
    if previous:
        names.append(previous)
    if key in CORE:
        names.extend((" " + key, key + " ", " " + key + " "))
    if full:
        names.extend(_GROUPS[key])
    return tuple(dict.fromkeys(names))


def _read_batch(reader, keys, old, full):
    """Try each primary label before spending time on variants of missing labels."""
    found, outcomes = {}, {}
    names = {k: _labels(k, old[k][2] if k in old else "", full) for k in keys}
    # A slow optional integration must not starve the four account labels.
    for group in ([k for k in keys if k in CORE], [k for k in keys if k not in CORE]):
        for pos in range(max((len(names[k]) for k in group), default=0)):
            for key in group:
                if key in found or pos >= len(names[key]):
                    continue
                label = names[key][pos]
                if pos and outcomes.get(key) not in ("missing", "invalid"):
                    # Keep the internal spelling and a previously working alias as fallbacks.
                    if label not in (key, old.get(key, ("", "", ""))[2], " " + key):
                        continue
                value, state, source = reader.read(key, label)
                if value:
                    found[key] = (value, source, label)
                    outcomes[key] = "found"
                elif key not in outcomes or label == old.get(key, ("", "", ""))[2]:
                    # An optional spelling must never turn a confirmed result for the
                    # actual label into a different failure (e.g. invalid whitespace).
                    outcomes[key] = state
    return found, outcomes


def _snapshot_live(keys):
    with _STATE:
        return {key: _live[key] if key in _live else _environment(key) for key in keys}


def _snapshot(keys):
    with _STATE:
        out = {}
        for key in keys:
            if key in _manual:
                out[key] = _manual[key][:3]
            elif key in _live:
                out[key] = _live[key]
            else:
                out[key] = _environment(key)
        return out


def _sdk_credentials(rows):
    # A modern access token is sometimes saved under the legacy KEY label.
    # Pass it to the SDK as a token while preserving the original label in the UI.
    values = {key: rows[key][0] for key in _EXPORT}
    if values["KAGGLE_KEY"].startswith("KGAT_"):
        values["KAGGLE_API_TOKEN"] = values["KAGGLE_API_TOKEN"] or values["KAGGLE_KEY"]
        values["KAGGLE_KEY"] = ""
    return values


def refresh_live_secrets(*, full=False, force=True, stop=None):
    """Publish one consistent snapshot. Status readers never wait for network I/O."""
    global _KAGGLE_CLIENT_CACHE, _checked, _completed, _scanning, _relay, _retry_after
    if STARTUP_ONLY:
        return set()
    requested = time.monotonic()
    with _SCAN:
        with _STATE:
            if requested < _retry_after:
                return set()
            if _completed and not force and (_completed > requested or requested - _completed < 30):
                return set()
            if force or _completed:
                _KAGGLE_CLIENT_CACHE = None
            old = dict(_live)
            before = _snapshot(_GROUPS)
            _scanning = True
        try:
            reader = Reader(_get_kaggle_client(), stop=stop)
            found, outcomes = _read_batch(reader, _GROUPS, old, full)
            if stop is not None and stop.is_set():
                return set()
            with _STATE:
                # Never authenticate a changed account using the other half of a stale pair.
                for pair in (("MEGA_EMAIL", "MEGA_PASSWORD"), ("KAGGLE_USERNAME", "KAGGLE_KEY")):
                    if (all(k in old for k in pair) and any(outcomes[k] in TEMPORARY for k in pair)
                            and any(k in found and old[k][0] != found[k][0] for k in pair)):
                        for k in pair:
                            if k in found:
                                outcomes[k] = "unavailable"
                for key, state in outcomes.items():
                    if state == "found":
                        _live[key] = found[key]
                    elif state in ("missing", "invalid", "denied"):
                        _live.pop(key, None)
                    # Transport errors keep the last working value, marked stale in the UI.
                _results.update(outcomes)
                _relay = reader.used_notebook
                after_live = _snapshot_live(_GROUPS)
                with _ENV_LOCK:
                    for key, value in _sdk_credentials(after_live).items():
                        _export(key, value)
                after = _snapshot(_GROUPS)
                _checked = time.time()
                _completed = time.monotonic()
                _retry_after = _completed + 120 if reader.throttled else 0.0
                return {key for key in _GROUPS if before[key][0] != after[key][0]}
        except Exception:
            with _STATE:
                _results.update(dict.fromkeys(_GROUPS, "service_error"))
                _checked = time.time()
                _completed = time.monotonic()
            raise
        finally:
            with _STATE:
                _scanning = False


def secret_diagnostics():
    """Fixed messages only. The SDK can include response bodies in exception text."""
    with _STATE:
        states = dict(_results)
        manual_entries = list_manual_secrets()
        manual_keys = set(_manual.keys())
        manual_names = sorted(r["name"] for r in manual_entries)
        manual_custom_names = sorted(r["name"] for r in manual_entries if not r["is_known"])
        cached = [k for k in _live if k not in manual_keys and states.get(k) in TEMPORARY]
        failed = [k for k in CORE if k not in manual_keys and states.get(k) in TEMPORARY | {"denied", "invalid"}]
        kinds = {states[k] for k in failed}
        client_error = _client_error if not _relay else ""
        if STARTUP_ONLY and "rate_limited" in kinds:
            hint = "Kaggle rate limit reached. Wait for it to clear before rerunning the launcher."
        elif STARTUP_ONLY and kinds:
            hint = "Check notebook access and rerun the launcher when ready. Automatic secret checks are off."
        elif "rate_limited" in kinds:
            hint = "Kaggle is limiting requests. The lab will retry automatically."
        elif "denied" in kinds:
            hint = "Kaggle denied access. Check that the labels are attached to this notebook session."
        elif client_error:
            hint = client_error
        elif kinds & TEMPORARY:
            hint = "Kaggle could not complete some lookups. Check notebook connectivity. Retrying automatically."
        elif "invalid" in kinds:
            hint = "A secret is empty or invalid. Check the indicated label."
        else:
            hint = ""
        return {
            "kaggle_env": bool(os.getenv("KAGGLE_KERNEL_RUN_TYPE") or os.path.isdir("/kaggle/working")),
            "has_secrets_token_env": bool(os.getenv("KAGGLE_USER_SECRETS_TOKEN")),
            "client_ready": _KAGGLE_CLIENT_CACHE is not None or _relay,
            "last_poll": _checked,
            "startup_only": STARTUP_ONLY,
            "retry_in": max(0, int(_retry_after - time.monotonic() + 0.999)),
            "scanning": _scanning,
            "notebook_reader": _relay,
            "service_unavailable": bool(kinds & TEMPORARY),
            "client_error": client_error,
            "lookup_error": hint,
            "failed_names": failed,
            "cached_names": cached,
            "manual_names": manual_names,
            "manual_custom_names": manual_custom_names,
            "manual_entries": manual_entries,
            "labels": states,
            "hint": hint,
        }


def _resolve(keys, client, use_kaggle, force):
    if client is not None:
        found, _ = _read_batch(Reader(client, notebook=False), keys, {}, True)
        with _STATE:
            return {
                key: _manual[key][:3] if key in _manual else (found[key] if key in found else _environment(key))
                for key in keys
            }
    if use_kaggle:
        refresh_live_secrets(full=True, force=force)
    return _snapshot(keys)


def _sources(rows):
    return {k: {"found": bool(v), "source": src, "matched_name": name}
            for k, (v, src, name) in rows.items()}


def read_secret(name):
    with _STATE:
        if name not in _GROUPS:
            cf = str(name or "").strip().casefold()
            return _manual_custom[cf][0] if cf in _manual_custom else ""
    if name in _EXPORT:
        return _sdk_credentials(_snapshot(_EXPORT))[name]
    return _snapshot((name,))[name][0]


def _parse_combined_mega(raw: str) -> dict[str, str]:
    """Parse optional combined MEGA secret (JSON dict, email:password, or folder name)."""
    txt = str(raw or "").strip()
    if not txt:
        return {}
    if txt.startswith("{"):
        try:
            obj = json.loads(txt)
            if isinstance(obj, dict):
                out: dict[str, str] = {}
                for k in ("email", "mail", "user", "username", "MEGA_EMAIL", "MEGA_MAIL"):
                    if obj.get(k):
                        out["email"] = str(obj[k]).strip()
                        break
                for k in ("password", "pass", "pwd", "MEGA_PASSWORD"):
                    if obj.get(k):
                        out["password"] = str(obj[k])
                        break
                for k in ("folder", "folder_name", "MEGA_FOLDER"):
                    if obj.get(k):
                        out["folder"] = str(obj[k]).strip()
                        break
                return out
        except ValueError:
            return {}
    if ":" in txt and "@" in txt.split(":", 1)[0]:
        email, password = txt.split(":", 1)
        if email.strip() and password.strip():
            return {"email": email.strip(), "password": password.strip()}
    # Treat a plain non-email string inside "MEGA" as optional root folder name.
    if "@" not in txt and len(txt) <= 100:
        return {"folder": txt}
    return {}


def _mega_info(rows):
    rows = {k: rows[k] for k in _MEGA}
    combined, src, label = rows["MEGA"]
    parsed = _parse_combined_mega(combined)
    for field, key in (("email", "MEGA_EMAIL"), ("password", "MEGA_PASSWORD"), ("folder", "MEGA_FOLDER")):
        if not rows[key][0] and parsed.get(field):
            rows[key] = (parsed[field], src, label)
    folder = rows["MEGA_FOLDER"][0]
    email, password = rows["MEGA_EMAIL"][0], rows["MEGA_PASSWORD"][0]
    return {
        "email": email, "password": password,
        "folder_name": re.sub(r"[^A-Za-z0-9 _.-]", "", folder).strip() or "ImageTrainingLab",
        "has_email": bool(email), "has_password": bool(password),
        "has_mega_secret": bool(combined), "configured": bool(email and password),
        "sources": _sources(rows),
    }


def _kaggle_info(rows):
    rows = {k: rows[k] for k in _KAGGLE}
    credentials = _sdk_credentials(rows)
    token = credentials["KAGGLE_API_TOKEN"]
    user, key = credentials["KAGGLE_USERNAME"], credentials["KAGGLE_KEY"]
    return {
        "api_token": token, "username": user, "key": key,
        "kernel_slug": rows["KAGGLE_KERNEL_SLUG"][0], "hf_token": rows["HF_TOKEN"][0],
        "notify": {k: rows[k][0] for k in NOTIFY_SECRET_GROUPS if rows[k][0]},
        "configured": bool(token or (user and key)), "sources": _sources(rows),
    }


def scan_mega_secrets(*, client=None, _use_kaggle=True, force_refresh=False):
    return _mega_info(_resolve(_MEGA, client, _use_kaggle, force_refresh))


def scan_kaggle_secrets(*, client=None, _use_kaggle=True, force_refresh=False):
    return _kaggle_info(_resolve(_KAGGLE, client, _use_kaggle, force_refresh))


def _report(rows, client):
    mega, kaggle = _mega_info(rows), _kaggle_info(rows)
    sources = {**mega["sources"], **kaggle["sources"]}
    return {
        "kaggle_secrets_available": client is not None or secret_diagnostics()["client_ready"],
        "mega_ready": mega["configured"], "kaggle_api_ready": kaggle["configured"],
        "found_names": list(dict.fromkeys(v["matched_name"] for v in sources.values() if v["found"])),
        "secrets": sources,
    }


def load_secrets_into_env(*, client=None, _use_kaggle=True):
    """Compatibility helper for callers explicitly requesting environment hydration (never exports manual secrets)."""
    rows = _resolve(_GROUPS, client, _use_kaggle, True)
    with _STATE, _ENV_LOCK:
        for key, (value, src, _) in rows.items():
            if value and src != "manual" and not os.getenv(key):
                _export(key, value)
    return _report(rows, client)


def public_secret_report(*, client=None, _use_kaggle=True):
    return _report(_resolve(_GROUPS, client, _use_kaggle, False), client)
