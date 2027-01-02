"""Single writer for live Kaggle credentials with strict one-time HF secret scanning.

Design:
- Zero MEGA references.
- Hugging Face Hub (`HF_TOKEN`, optional `HF_REPO_ID`) is checked AT MOST ONCE from Kaggle Secrets
  per session/launch. If not found on that single check, `_hf_scan_done` is latched True and
  automatic scanning stops permanently — the user can enter `HF_TOKEN` manually (session memory only).
- Public reports contain label metadata only, never values.
"""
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
_INVISIBLE_CHARS_RE = re.compile(r"[\ufeff\u200b\u200c\u200d\u200e\u200f\u2060]")
_ENV_MISSING = object()


class ManualSecretRateLimitError(RuntimeError):
    """Raised when too many manual secret updates occur within the rate-limit window."""


# Ordered candidate names per logical secret (first match wins).
HF_TOKEN_NAMES = (
    "HF_TOKEN",
    "HUGGINGFACE_TOKEN",
    "HUGGING_FACE_HUB_TOKEN",
    "HF_API_TOKEN",
    "Hf_Token",
    "hf_token",
)
HF_REPO_NAMES = (
    "HF_REPO_ID",
    "HF_REPO",
    "HUGGINGFACE_REPO_ID",
    "Hf_Repo_Id",
    "hf_repo_id",
)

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


def scrub_secrets(text: str, extra: tuple[str, ...] = (), *, max_len: int | None = 512) -> str:
    """Remove tokens, passwords, session IDs, live/manual secrets, and webhook URLs from logs/errors."""
    out = str(text or "")
    with _STATE:
        live_vals = tuple(entry[0] for entry in _live.values() if entry and entry[0])
    for secret in (*manual_secret_values(), *live_vals, *extra):
        if secret and len(secret) >= 3:
            out = out.replace(secret, "[REDACTED]")
    out = re.sub(r"KGAT_[A-Za-z0-9_-]+", "[REDACTED]", out)
    out = re.sub(r"hf_[A-Za-z0-9_-]{8,}", "[REDACTED]", out)
    out = re.sub(r"https?://(?:discord(?:app)?\.com/api/webhooks|api\.telegram\.org/bot|hooks\.slack\.com/services)\S+", "[REDACTED_URL]", out)
    out = re.sub(r"https?://(?:www\.)?ntfy\.sh/[^/\s\"'?,;)]+", "https://ntfy.sh/[REDACTED]", out)
    out = re.sub(r"ntfy\.sh/[^/\s\"'?,;)]+", "ntfy.sh/[REDACTED]", out)
    out = re.sub(r"https?://[^\s\"']*(?:webhook|hook)[^\s\"']*", "[REDACTED_URL]", out, flags=re.I)
    out = re.sub(
        r'(?i)(password|passwd|secret|token|authorization|bearer|api[_-]?key|sid)("\s*:\s*"|\s*[:=]\s*"?|[ ]+)([^\s,;\"\']+)',
        r"\1\2[REDACTED]",
        out,
    )
    out = re.sub(r"(?i)\bkey(\"\s*:\s*\"|\s*[:=]\s*\"?)([^\s,;\"\']+)", r"key\1[REDACTED]", out)
    out = re.sub(r"(?i)\b(mfa|totp)(\"\s*:\s*\"|\s*[:=]\s*\"?|[ ]+)([^\s,;\"\']+)", r"\1\2[REDACTED]", out)
    collapsed = " ".join(out.split())
    return collapsed[:max_len] if (max_len is not None and max_len > 0) else collapsed


_GROUPS = {
    "HF_TOKEN": HF_TOKEN_NAMES,
    "HF_REPO_ID": HF_REPO_NAMES,
    "KAGGLE_KEY": KAGGLE_KEY_NAMES,
    "KAGGLE_USERNAME": KAGGLE_USER_NAMES,
    "KAGGLE_API_TOKEN": KAGGLE_TOKEN_NAMES,
    "KAGGLE_KERNEL_SLUG": KAGGLE_SLUG_NAMES,
    **NOTIFY_SECRET_GROUPS,
}
_HF = ("HF_TOKEN", "HF_REPO_ID")
_KAGGLE = tuple(k for k in _GROUPS if k not in _HF)
_EXPORT = ("HF_TOKEN", "KAGGLE_USERNAME", "KAGGLE_KEY", "KAGGLE_API_TOKEN")
_STATE = threading.RLock()
_SCAN = threading.Lock()
_ENV_LOCK = threading.RLock()
_KAGGLE_CLIENT_CACHE = None
_live = {}           # key -> (value, provider, matched label), never returned as public status
_manual = {}         # canonical key -> (value, "manual", label, updated_at), session memory only
_manual_custom = {}  # casefolded name -> (value, "manual", label, updated_at), session memory only
_manual_attempts = []
_results = {}        # key -> last lookup outcome
_exported = {}       # key -> (original environment value, last value written by the lab)
_checked = 0.0
_completed = 0.0
_retry_after = 0.0
_scanning = False
_client_error = ""
_relay = False
_hf_scan_done = False

STARTUP_ONLY = "LAB_SECRET_SNAPSHOT" in os.environ
if STARTUP_ONLY:
    try:
        _startup = json.loads(os.environ["LAB_SECRET_SNAPSHOT"])
        _checked = float(_startup["checked"])
        for _key in (*CORE, "HF_REPO_ID"):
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
        _hf_scan_done = True
    except (ValueError, TypeError, KeyError, AttributeError):
        _results.update(dict.fromkeys(CORE, "unavailable"))
        _hf_scan_done = True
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
    name = _INVISIBLE_CHARS_RE.sub("", str(raw_name or "")).strip()
    if not name or "\x00" in name or "\r" in name or "\n" in name or not _MANUAL_NAME_RE.match(name):
        raise ValueError("Enter a valid secret name (letters, numbers, _, -, ., or spaces; max 64 chars).")
    low = name.lower()
    snake = re.sub(r"[\s-]+", "_", name).upper()
    for canon_key, aliases in _GROUPS.items():
        if low == canon_key.lower() or snake == canon_key:
            return canon_key, canon_key, True
        if any(low == a.strip().lower() or snake == re.sub(r"[\s-]+", "_", a.strip()).upper() for a in aliases):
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
    val = _INVISIBLE_CHARS_RE.sub("", raw_value).strip()
    if not val or len(val) > 4096:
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
    with _STATE:
        count = len(_manual) + len(_manual_custom)
        _manual.clear()
        _manual_custom.clear()
        return count


@contextmanager
def scoped_kaggle_api_env(kg: dict):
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
    global _KAGGLE_CLIENT_CACHE, _checked, _completed, _client_error, _relay, _retry_after, _hf_scan_done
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
        _hf_scan_done = False


def _labels(key, previous, full):
    names = [_GROUPS[key][0], key]
    if previous:
        names.append(previous)
    if key in CORE:
        names.extend((" " + key, key + " ", " " + key + " "))
    if full:
        names.extend(_GROUPS[key])
    return tuple(dict.fromkeys(names))


def _read_batch(reader, keys, old, full, *, exact_hf=False):
    found, outcomes = {}, {}
    names = {k: _labels(k, old[k][2] if k in old else "", full) for k in keys}
    if exact_hf:
        # A missing token must cost at most one request, even in a full scan.
        for key in _HF:
            if key in names:
                names[key] = (key,)
    for group in ([k for k in keys if k in _HF], [k for k in keys if k in CORE and k not in _HF],
                  [k for k in keys if k not in CORE and k not in _HF]):
        for pos in range(max((len(names[k]) for k in group), default=0)):
            for key in group:
                if key in found or pos >= len(names[key]):
                    continue
                label = names[key][pos]
                if pos and outcomes.get(key) not in ("missing", "invalid"):
                    if label not in (key, old.get(key, ("", "", ""))[2], " " + key):
                        continue
                value, state, source = reader.read(key, label)
                if value:
                    found[key] = (value, source, label)
                    outcomes[key] = "found"
                elif key not in outcomes or label == old.get(key, ("", "", ""))[2]:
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
    values = {key: rows.get(key, ("", "", ""))[0] for key in _EXPORT}
    if values["KAGGLE_KEY"].startswith("KGAT_"):
        values["KAGGLE_API_TOKEN"] = values["KAGGLE_API_TOKEN"] or values["KAGGLE_KEY"]
        values["KAGGLE_KEY"] = ""
    return values


def refresh_live_secrets(*, full=False, force=True, stop=None, include_hf=True):
    """Run a bounded Kaggle Secrets scan.

    Strict one-time rule for HF secrets: once `_hf_scan_done` is latched True (after the
    first scan finds HF_TOKEN missing/unavailable or completes), HF_TOKEN and HF_REPO_ID are
    NEVER scanned from Kaggle Secrets again in this session.
    """
    global _KAGGLE_CLIENT_CACHE, _checked, _completed, _scanning, _relay, _retry_after, _hf_scan_done
    if STARTUP_ONLY:
        return set()
    requested = time.monotonic()
    with _SCAN:
        with _STATE:
            if requested < _retry_after:
                return set()
            if (_completed and not force and not (include_hf and not _hf_scan_done)
                    and (_completed > requested or requested - _completed < 30)):
                return set()
            if force or _completed:
                _KAGGLE_CLIENT_CACHE = None
            old = dict(_live)
            before = _snapshot(_GROUPS)
            scan_keys = list(_GROUPS.keys())
            if _hf_scan_done or not include_hf:
                scan_keys = [k for k in scan_keys if k not in _HF]
            did_scan_hf = any(k in _HF for k in scan_keys)
            for key in _HF:
                if key in scan_keys and before[key][0]:
                    scan_keys.remove(key)
                    _results[key] = "env" if before[key][1] == "env" else "found"
            if not scan_keys:
                if did_scan_hf:
                    _hf_scan_done = True
                return set()
            _scanning = True
        try:
            reader = Reader(_get_kaggle_client(), stop=stop)
            found, outcomes = _read_batch(reader, scan_keys, old, full, exact_hf=True)
            if stop is not None and stop.is_set():
                return set()
            with _STATE:
                pair = ("KAGGLE_USERNAME", "KAGGLE_KEY")
                if all(k in outcomes for k in pair):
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
                _results.update(outcomes)
                if did_scan_hf:
                    # Latch permanently after the single startup check for HF_TOKEN / HF_REPO_ID.
                    _hf_scan_done = True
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
                _results.update(dict.fromkeys(scan_keys, "service_error"))
                if did_scan_hf:
                    _hf_scan_done = True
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
        if _hf_scan_done and "HF_TOKEN" not in _live and "HF_TOKEN" not in _manual and not _environment("HF_TOKEN")[0]:
            outcome = states.get("HF_TOKEN", "unavailable")
            hint = {
                "missing": "HF_TOKEN was not attached at startup.",
                "invalid": "HF_TOKEN was empty or invalid.",
                "denied": "Kaggle denied access to HF_TOKEN.",
                "timeout": "Kaggle timed out while reading HF_TOKEN.",
                "rate_limited": "Kaggle rate-limited the HF_TOKEN lookup.",
            }.get(outcome, "Kaggle Secrets could not verify HF_TOKEN at startup.")
            hint += " Enter a token manually or attach HF_TOKEN and rerun the launcher. Automatic retries are off."
        elif STARTUP_ONLY and "rate_limited" in kinds:
            hint = "Kaggle rate limit reached on startup scan. Automatic secret checks are off."
        elif STARTUP_ONLY and kinds:
            hint = "Check notebook secrets and rerun the launcher when ready. Automatic secret checks are off."
        elif "rate_limited" in kinds:
            hint = "Kaggle is limiting secret requests. Use manual entry below."
        elif "denied" in kinds:
            hint = "Kaggle denied access. Check that the labels are attached to this notebook session."
        elif client_error:
            hint = client_error
        elif kinds & TEMPORARY:
            hint = "Kaggle could not complete some lookups. Use manual entry below."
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
            "hf_scan_done": _hf_scan_done,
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
        with _STATE:
            want_hf = any(k in _HF for k in keys)
            want_other = any(k not in _HF for k in keys)
            should_scan = ((not _completed or force) if want_other else (not _hf_scan_done))
        if should_scan:
            refresh_live_secrets(full=True, force=force, include_hf=(want_hf and not _hf_scan_done))
    return _snapshot(keys)


def _sources(rows):
    return {k: {"found": bool(v), "source": src, "matched_name": name}
            for k, (v, src, name) in rows.items()}


def read_secret(name):
    raw_clean = _INVISIBLE_CHARS_RE.sub("", str(name or "")).strip()
    if not raw_clean:
        return ""
    canon_key = raw_clean
    is_known = raw_clean in _GROUPS
    if not is_known:
        try:
            canon_key, _label, is_known = _normalize_manual_name(raw_clean)
        except ValueError:
            is_known = False
    if not is_known:
        cf = raw_clean.casefold()
        with _STATE:
            return _manual_custom[cf][0] if cf in _manual_custom else ""
    if canon_key in _EXPORT:
        return _sdk_credentials(_snapshot(_EXPORT))[canon_key]
    return _snapshot((canon_key,))[canon_key][0]


def _hf_info(rows):
    rows = {k: rows[k] for k in _HF}
    token = rows["HF_TOKEN"][0]
    repo_id = rows["HF_REPO_ID"][0]
    return {
        "token": token,
        "repo_id": repo_id,
        "has_token": bool(token),
        "configured": bool(token),
        "sources": _sources(rows),
    }


def _kaggle_info(rows):
    all_keys = {k: rows[k] for k in (*_KAGGLE, "HF_TOKEN")}
    credentials = _sdk_credentials(all_keys)
    token = credentials["KAGGLE_API_TOKEN"]
    user, key = credentials["KAGGLE_USERNAME"], credentials["KAGGLE_KEY"]
    kg_rows = {k: rows[k] for k in _KAGGLE}
    return {
        "api_token": token, "username": user, "key": key,
        "kernel_slug": kg_rows["KAGGLE_KERNEL_SLUG"][0],
        "hf_token": credentials["HF_TOKEN"],
        "notify": {k: kg_rows[k][0] for k in NOTIFY_SECRET_GROUPS if kg_rows[k][0]},
        "configured": bool(token or (user and key)),
        "sources": _sources(kg_rows),
    }


def scan_hf_secrets(*, client=None, _use_kaggle=True, force_refresh=False):
    return _hf_info(_resolve(_HF, client, _use_kaggle, force_refresh))


def scan_kaggle_secrets(*, client=None, _use_kaggle=True, force_refresh=False):
    return _kaggle_info(_resolve(list(_GROUPS.keys()), client, _use_kaggle, force_refresh))


def _report(rows, client):
    hf, kaggle = _hf_info(rows), _kaggle_info(rows)
    sources = {**hf["sources"], **kaggle["sources"]}
    return {
        "kaggle_secrets_available": client is not None or secret_diagnostics()["client_ready"],
        "hf_ready": hf["configured"],
        "kaggle_api_ready": kaggle["configured"],
        "hf_scan_done": secret_diagnostics()["hf_scan_done"],
        "found_names": list(dict.fromkeys(v["matched_name"] for v in sources.values() if v["found"])),
        "secrets": sources,
    }


def load_secrets_into_env(*, client=None, _use_kaggle=True):
    rows = _resolve(_GROUPS, client, _use_kaggle, True)
    with _STATE, _ENV_LOCK:
        for key, (value, src, _) in rows.items():
            if value and src != "manual" and not os.getenv(key):
                _export(key, value)
    return _report(rows, client)


def public_secret_report(*, client=None, _use_kaggle=True):
    return _report(_resolve(_GROUPS, client, _use_kaggle, False), client)
