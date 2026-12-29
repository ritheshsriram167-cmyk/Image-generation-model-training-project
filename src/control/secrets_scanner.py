"""Safe scanner for Kaggle Secrets and environment variables.

Rules strictly enforced:
- Never prints, logs, or returns raw secret values in any public status payload.
- Scans os.environ first, then kaggle_secrets.UserSecretsClient() when available.
- Supports the exact secret names configured by the user (e.g. MEGA_EMAIL, MEGA_PASSWORD,
  MEGA, plus spacing/casing variants like "Mega mail", "Mega password", KAGGLE_KEY, etc.).
"""
from __future__ import annotations

import json
import os
import re
import threading
import time
from typing import Any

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
    """Remove tokens, passwords, session IDs, emails, and webhook URLs from logs/errors."""
    out = str(text or "")
    for secret in extra:
        if secret and len(secret) >= 3:
            out = out.replace(secret, "[REDACTED]")
    out = re.sub(r"KGAT_[A-Za-z0-9_-]+", "[REDACTED]", out)
    out = re.sub(r"hf_[A-Za-z0-9_-]{8,}", "[REDACTED]", out)
    out = re.sub(r"https?://(?:discord(?:app)?\.com/api/webhooks|api\.telegram\.org/bot)\S+", "[REDACTED_URL]", out)
    out = re.sub(r"(?i)(password|passwd|secret|token|authorization|api[_-]?key|sid)([:= ]+)[^\s,;\"']+", r"\1\2[REDACTED]", out)
    return " ".join(out.split())[:260]


_KAGGLE_CLIENT_LOCK = threading.Lock()
_KAGGLE_CLIENT_UNSET = object()
_KAGGLE_CLIENT_CACHE: Any = _KAGGLE_CLIENT_UNSET
_KAGGLE_CLIENT_RETRY_AT = 0.0
_KAGGLE_SECRET_CACHE: dict[str, tuple[float, str]] = {}
_KAGGLE_SECRET_TTL_S = 3600.0        # Positive secret hits are stable for the kernel run.
_KAGGLE_SECRET_NEG_TTL_S = 30.0      # Retry missing/failed secrets quickly (never stick for 1 hour!).
_KAGGLE_DIAG: dict[str, Any] = {
    "client_error": "",
    "lookup_error": "",
    "failed_names": [],
}


def reset_secret_cache() -> None:
    """Clear cached Kaggle Secrets client, negative/positive TTL cache, and diagnostics."""
    global _KAGGLE_CLIENT_CACHE, _KAGGLE_CLIENT_RETRY_AT
    with _KAGGLE_CLIENT_LOCK:
        _KAGGLE_CLIENT_CACHE = _KAGGLE_CLIENT_UNSET
        _KAGGLE_CLIENT_RETRY_AT = 0.0
        _KAGGLE_SECRET_CACHE.clear()
        _KAGGLE_DIAG["client_error"] = ""
        _KAGGLE_DIAG["lookup_error"] = ""
        _KAGGLE_DIAG["failed_names"] = []


def secret_diagnostics() -> dict[str, Any]:
    """Return strictly non-sensitive diagnostics explaining why secrets were or weren't readable."""
    has_tok_env = bool(os.getenv("KAGGLE_USER_SECRETS_TOKEN", "").strip())
    is_kaggle_env = bool(os.getenv("KAGGLE_KERNEL_RUN_TYPE", "").strip() or os.path.isdir("/kaggle/working"))
    with _KAGGLE_CLIENT_LOCK:
        client_ready = _KAGGLE_CLIENT_CACHE not in (_KAGGLE_CLIENT_UNSET, None)
        client_err = str(_KAGGLE_DIAG["client_error"])
        lookup_err = str(_KAGGLE_DIAG["lookup_error"])
        failed_names = list(_KAGGLE_DIAG["failed_names"][:6])
    hint = ""
    if is_kaggle_env and not has_tok_env:
        hint = (
            "KAGGLE_USER_SECRETS_TOKEN is missing in this session. After toggling secrets ON in "
            "Add-ons -> Secrets, restart the Kaggle kernel (Run -> Restart & run all) so Kaggle attaches them."
        )
    elif client_err:
        hint = f"UserSecretsClient error: {client_err}"
    elif lookup_err:
        hint = f"Kaggle secret lookup error: {lookup_err}"
    return {
        "kaggle_env": is_kaggle_env,
        "has_secrets_token_env": has_tok_env,
        "client_ready": client_ready,
        "client_error": client_err,
        "lookup_error": lookup_err,
        "failed_names": failed_names,
        "hint": hint,
    }


def _get_kaggle_client():
    global _KAGGLE_CLIENT_CACHE, _KAGGLE_CLIENT_RETRY_AT
    now = time.monotonic()
    with _KAGGLE_CLIENT_LOCK:
        if _KAGGLE_CLIENT_CACHE is _KAGGLE_CLIENT_UNSET:
            try:
                from kaggle_secrets import UserSecretsClient
                _KAGGLE_CLIENT_CACHE = UserSecretsClient()
                _KAGGLE_DIAG["client_error"] = ""
            except Exception as exc:
                _KAGGLE_CLIENT_CACHE = None
                _KAGGLE_CLIENT_RETRY_AT = now + 10.0
                _KAGGLE_DIAG["client_error"] = scrub_secrets(f"{type(exc).__name__}: {exc}")[:140]
        return _KAGGLE_CLIENT_CACHE


def _resolve_client(*, force_refresh: bool = False):
    global _KAGGLE_CLIENT_CACHE
    now = time.monotonic()
    with _KAGGLE_CLIENT_LOCK:
        if _KAGGLE_CLIENT_CACHE is None and (force_refresh or now >= _KAGGLE_CLIENT_RETRY_AT):
            _KAGGLE_CLIENT_CACHE = _KAGGLE_CLIENT_UNSET
    return _get_kaggle_client()


def _lookup_secret(candidates: tuple[str, ...], client=None, *, force_refresh: bool = False, use_cache: bool = True) -> tuple[str, str, str]:
    """Return (value, source, matched_name) where source is 'env', 'kaggle_secret', or ''.

    Environment lookups are always live; positive Kaggle secret hits cache for 1 hour, while
    missing/error results retry after 30 s (or immediately on force_refresh).
    """
    for name in candidates:
        val = os.getenv(name)
        if isinstance(val, str) and val.strip():
            return val.strip(), "env", name
    if client is None:
        return "", "", ""
    now = time.monotonic()
    for name in candidates:
        if use_cache and not force_refresh:
            with _KAGGLE_CLIENT_LOCK:
                cached = _KAGGLE_SECRET_CACHE.get(name)
                if cached is not None:
                    ttl = _KAGGLE_SECRET_TTL_S if cached[1] else _KAGGLE_SECRET_NEG_TTL_S
                    if (now - cached[0]) < ttl:
                        if cached[1]:
                            return cached[1], "kaggle_secret", name
                        continue
        val_clean = ""
        try:
            raw_val = client.get_secret(name)
            if isinstance(raw_val, str) and raw_val.strip():
                val_clean = raw_val.strip()
        except Exception as exc:
            err_txt = scrub_secrets(f"{type(exc).__name__}: {exc}")[:140]
            with _KAGGLE_CLIENT_LOCK:
                if "not found" not in err_txt.lower() and "does not exist" not in err_txt.lower():
                    _KAGGLE_DIAG["lookup_error"] = err_txt
                    if name not in _KAGGLE_DIAG["failed_names"]:
                        _KAGGLE_DIAG["failed_names"].append(name)
            val_clean = ""
        if use_cache:
            with _KAGGLE_CLIENT_LOCK:
                _KAGGLE_SECRET_CACHE[name] = (now, val_clean)
        if val_clean:
            return val_clean, "kaggle_secret", name
    return "", "", ""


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
                        out["password"] = str(obj[k]).strip()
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


def scan_mega_secrets(*, client=None, _use_kaggle: bool = True, force_refresh: bool = False) -> dict[str, Any]:
    """Resolve MEGA credentials & metadata from env / Kaggle Secrets without exposing values in reports."""
    explicit = client is not None
    kc = client if explicit else (_resolve_client(force_refresh=force_refresh) if _use_kaggle else None)
    use_cache = not explicit
    email, email_src, email_name = _lookup_secret(MEGA_EMAIL_NAMES, kc, force_refresh=force_refresh, use_cache=use_cache)
    password, pw_src, pw_name = _lookup_secret(MEGA_PASSWORD_NAMES, kc, force_refresh=force_refresh, use_cache=use_cache)
    combined_raw, comb_src, comb_name = _lookup_secret(MEGA_COMBINED_NAMES, kc, force_refresh=force_refresh, use_cache=use_cache)
    folder, folder_src, folder_name = _lookup_secret(MEGA_FOLDER_NAMES, kc, force_refresh=force_refresh, use_cache=use_cache)

    parsed = _parse_combined_mega(combined_raw)
    if not email and parsed.get("email"):
        email, email_src, email_name = parsed["email"], comb_src, comb_name
    if not password and parsed.get("password"):
        password, pw_src, pw_name = parsed["password"], comb_src, comb_name
    if not folder and parsed.get("folder"):
        folder, folder_src, folder_name = parsed["folder"], comb_src, comb_name

    clean_folder = re.sub(r"[^A-Za-z0-9 _.-]", "", folder or "ImageTrainingLab").strip() or "ImageTrainingLab"
    return {
        "email": email,
        "password": password,
        "folder_name": clean_folder,
        "has_email": bool(email),
        "has_password": bool(password),
        "has_mega_secret": bool(combined_raw),
        "configured": bool(email and password),
        "sources": {
            "MEGA_EMAIL": {"found": bool(email), "source": email_src, "matched_name": email_name},
            "MEGA_PASSWORD": {"found": bool(password), "source": pw_src, "matched_name": pw_name},
            "MEGA": {"found": bool(combined_raw), "source": comb_src, "matched_name": comb_name},
            "MEGA_FOLDER": {"found": bool(folder), "source": folder_src, "matched_name": folder_name},
        },
    }


def scan_kaggle_secrets(*, client=None, _use_kaggle: bool = True, force_refresh: bool = False) -> dict[str, Any]:
    """Scan Kaggle API secrets and optional continuation/notification secrets."""
    explicit = client is not None
    kc = client if explicit else (_resolve_client(force_refresh=force_refresh) if _use_kaggle else None)
    use_cache = not explicit
    token, tok_src, tok_name = _lookup_secret(KAGGLE_TOKEN_NAMES, kc, force_refresh=force_refresh, use_cache=use_cache)
    user, usr_src, usr_name = _lookup_secret(KAGGLE_USER_NAMES, kc, force_refresh=force_refresh, use_cache=use_cache)
    key, key_src, key_name = _lookup_secret(KAGGLE_KEY_NAMES, kc, force_refresh=force_refresh, use_cache=use_cache)
    slug, slug_src, slug_name = _lookup_secret(KAGGLE_SLUG_NAMES, kc, force_refresh=force_refresh, use_cache=use_cache)
    hf_tok, hf_src, hf_name = _lookup_secret(("HF_TOKEN",), kc, force_refresh=force_refresh, use_cache=use_cache)

    notify_found: dict[str, dict[str, Any]] = {}
    notify_values: dict[str, str] = {}
    for canonical, candidates in NOTIFY_SECRET_GROUPS.items():
        val, src, matched = _lookup_secret(candidates, kc, force_refresh=force_refresh, use_cache=use_cache)
        notify_found[canonical] = {"found": bool(val), "source": src, "matched_name": matched}
        if val:
            notify_values[canonical] = val

    return {
        "api_token": token,
        "username": user,
        "key": key,
        "kernel_slug": slug,
        "hf_token": hf_tok,
        "notify": notify_values,
        "configured": bool(token or (user and key)),
        "sources": {
            "KAGGLE_API_TOKEN": {"found": bool(token), "source": tok_src, "matched_name": tok_name},
            "KAGGLE_USERNAME": {"found": bool(user), "source": usr_src, "matched_name": usr_name},
            "KAGGLE_KEY": {"found": bool(key), "source": key_src, "matched_name": key_name},
            "KAGGLE_KERNEL_SLUG": {"found": bool(slug), "source": slug_src, "matched_name": slug_name},
            "HF_TOKEN": {"found": bool(hf_tok), "source": hf_src, "matched_name": hf_name},
            **notify_found,
        },
    }


def load_secrets_into_env(*, client=None, _use_kaggle: bool = True) -> dict[str, Any]:
    """Hydrate standard environment variables from Kaggle Secrets once at runtime setup."""
    kc = client if client is not None else (_get_kaggle_client() if _use_kaggle else None)
    mega = scan_mega_secrets(client=kc, _use_kaggle=False, force_refresh=True)
    kaggle = scan_kaggle_secrets(client=kc, _use_kaggle=False, force_refresh=True)

    if mega["email"] and not os.getenv("MEGA_EMAIL"):
        os.environ["MEGA_EMAIL"] = mega["email"]
    if mega["password"] and not os.getenv("MEGA_PASSWORD"):
        os.environ["MEGA_PASSWORD"] = mega["password"]
    if mega["sources"]["MEGA_FOLDER"]["found"] and not os.getenv("MEGA_FOLDER"):
        os.environ["MEGA_FOLDER"] = mega["folder_name"]
    if kaggle["api_token"] and not os.getenv("KAGGLE_API_TOKEN"):
        os.environ["KAGGLE_API_TOKEN"] = kaggle["api_token"]
    if kaggle["username"] and not os.getenv("KAGGLE_USERNAME"):
        os.environ["KAGGLE_USERNAME"] = kaggle["username"]
    if kaggle["key"] and not os.getenv("KAGGLE_KEY"):
        os.environ["KAGGLE_KEY"] = kaggle["key"]
    if kaggle["kernel_slug"] and not os.getenv("KAGGLE_KERNEL_SLUG"):
        os.environ["KAGGLE_KERNEL_SLUG"] = kaggle["kernel_slug"]
    if kaggle["hf_token"] and not os.getenv("HF_TOKEN"):
        os.environ["HF_TOKEN"] = kaggle["hf_token"]
    return public_secret_report(client=kc, _use_kaggle=False)


def public_secret_report(*, client=None, _use_kaggle: bool = True) -> dict[str, Any]:
    """Return strictly non-sensitive secret availability report (names & booleans only)."""
    kc = client if client is not None else (_get_kaggle_client() if _use_kaggle else None)
    mega = scan_mega_secrets(client=kc, _use_kaggle=False, force_refresh=True)
    kaggle = scan_kaggle_secrets(client=kc, _use_kaggle=False, force_refresh=True)
    sources = {**mega["sources"], **kaggle["sources"]}
    found_names = [
        info["matched_name"] or key
        for key, info in sources.items()
        if info["found"]
    ]
    return {
        "kaggle_secrets_available": kc is not None,
        "mega_ready": mega["configured"],
        "kaggle_api_ready": kaggle["configured"],
        "found_names": found_names,
        "secrets": sources,
    }
