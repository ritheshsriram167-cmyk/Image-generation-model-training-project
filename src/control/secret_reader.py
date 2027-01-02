"""Bounded, per-label Kaggle Secrets reads. No values or exception text in diagnostics."""
from __future__ import annotations

import json
import os
import socket
import threading
import time

CORE = ("HF_TOKEN", "KAGGLE_USERNAME", "KAGGLE_KEY")
TEMPORARY = {"offline", "timeout", "rate_limited", "service_error", "unavailable"}
ERRORS = TEMPORARY | {"denied", "no_session", "missing", "invalid"}
_CHANNEL = None
_PROTOCOL = os.environ.pop("LAB_NOTEBOOK_SECRET_PROTOCOL", "1")
_fd = os.environ.pop("LAB_NOTEBOOK_SECRET_FD", "")
if _fd.isdigit():
    try:
        _CHANNEL = socket.socket(fileno=int(_fd))
        _CHANNEL.set_inheritable(False)
    except (OSError, ValueError):
        _CHANNEL = None


def error_kind(exc):
    """Kaggle may wrap HTTPError in ConnectionError. Walk full __cause__/__context__ chain."""
    codes, messages = set(), []
    cur = exc
    seen: set[int] = set()
    for _ in range(6):
        if cur is None or id(cur) in seen:
            break
        seen.add(id(cur))
        resp = getattr(cur, "response", None)
        for obj, field in ((cur, "code"), (cur, "status_code"), (resp, "status_code")):
            val = getattr(obj, field, None)
            if isinstance(val, int):
                codes.add(val)
        if isinstance(cur, KeyError) or type(cur).__name__ == "NotFoundError":
            codes.add(404)
        if type(cur).__name__ == "CredentialError":
            codes.add(403)
        messages.append(str(cur).lower())
        cur = cur.__cause__ or cur.__context__
    message = " ".join(messages)
    if 429 in codes or "rate limit" in message or "too many requests" in message:
        return "rate_limited"
    if codes & {401, 403}:
        return "denied"
    if 400 in codes or 422 in codes:
        return "invalid"
    if any(c >= 500 for c in codes):
        return "service_error"
    if 404 in codes or any(s in message for s in ("no user secrets exist", "no user secret exists",
                                                  "secret not found", "does not exist", "not attached")):
        return "missing"
    if isinstance(exc, TimeoutError) or "timeout" in message or "timed out" in message:
        return "timeout"
    if isinstance(exc, ImportError):
        return "no_session"
    if isinstance(exc, OSError) or "connection error" in message:
        return "offline"
    return "service_error"


import re

_INVISIBLE_CHARS_RE = re.compile(r"[\ufeff\u200b\u200c\u200d\u200e\u200f\u2060]")


def clean(key, raw):
    if not isinstance(raw, str) or "\x00" in raw:
        return ""
    stripped = _INVISIBLE_CHARS_RE.sub("", raw).strip()
    return stripped


# A timed-out lookup may still run inside Kaggle's SDK. Isolate it from unrelated
# labels, but never accumulate unbounded workers when the service is offline.
_sdk_slot = threading.BoundedSemaphore(4)


def _bounded_read(client, label, timeout):
    if timeout <= 0 or not _sdk_slot.acquire(blocking=False):
        return "", "timeout"
    done = threading.Event()
    result = ("", "service_error")

    def work():
        nonlocal result
        try:
            result = (client.get_secret(label), "found")
        except Exception as exc:
            result = ("", error_kind(exc))
        finally:
            _sdk_slot.release()
            done.set()

    try:
        threading.Thread(target=work, name="kaggle-label", daemon=True).start()
    except RuntimeError:
        _sdk_slot.release()
        return "", "unavailable"
    return result if done.wait(timeout) else ("", "timeout")


class Reader:
    """A single scan. Use the notebook context first for the four account labels."""

    def __init__(self, client, *, notebook=True, timeout=16.0, stop=None):
        self.client = client
        self.stop = stop
        self.channel = _CHANNEL if notebook else None
        self.deadline = time.monotonic() + timeout
        self.direct_error = "" if client is not None else "no_session"
        self.timeouts = set()
        self.relay_error = ""
        self.legacy = None
        self.used_notebook = False
        self.throttled = False

    def _notebook(self, label):
        if self.legacy is not None:
            if label not in self.legacy:
                return "", "unavailable"
            val = self.legacy.get(label)
            if val is None or (isinstance(val, str) and not _INVISIBLE_CHARS_RE.sub("", val).strip()):
                return "", "missing"
            return val, "found"
        tag = os.urandom(16)
        end = min(self.deadline, time.monotonic() + 4.0)
        try:
            self.channel.settimeout(0.5)
            self.channel.send(tag + (label.encode("utf8") if _PROTOCOL == "2" else b""))
            while True:
                remaining = end - time.monotonic()
                if remaining <= 0:
                    raise TimeoutError
                self.channel.settimeout(remaining)
                packet = self.channel.recv(65536)
                if not packet:
                    raise ConnectionError("secret relay closed")
                if packet[:16] != tag:
                    continue
                data = json.loads(packet[16:])
                if not isinstance(data, dict):
                    raise ValueError
                if _PROTOCOL != "2":
                    self.legacy = {k: data[k] for k in CORE if k in data}
                    return self._notebook(label)
                state = data.get("state")
                if state not in ERRORS and state != "found":
                    raise ValueError
                return data.get("value", ""), state
        except (OSError, ValueError, TypeError) as exc:
            self.relay_error = "timeout" if isinstance(exc, TimeoutError) else "unavailable"
            return "", self.relay_error

    def read(self, key, label):
        if self.stop is not None and self.stop.is_set():
            return "", "unavailable", ""
        if self.throttled:
            return "", "rate_limited", ""
        if time.monotonic() >= self.deadline:
            return "", "timeout", ""
        relay_state = ""
        if key in CORE and self.channel is not None and not self.relay_error:
            raw, relay_state = self._notebook(label)
            if relay_state == "found":
                cleaned = clean(key, raw)
                if cleaned:
                    self.used_notebook = True
                    return cleaned, "found", "notebook"
                return "", "invalid", ""
            if relay_state == "missing":
                return "", "missing", ""
            if relay_state == "rate_limited":
                self.throttled = True
                return "", relay_state, ""
        if key in self.timeouts:
            return "", "timeout", ""
        if self.direct_error:
            return "", (relay_state or self.relay_error or self.direct_error), ""
        raw, state = _bounded_read(self.client, label, min(2.5, self.deadline - time.monotonic()))
        if state == "timeout":
            self.timeouts.add(key)
        if state == "rate_limited":
            self.throttled = True
        value = clean(key, raw)
        if state == "found":
            return (value, "found", "kaggle_secret") if value else ("", "invalid", "")
        return "", state, ""
