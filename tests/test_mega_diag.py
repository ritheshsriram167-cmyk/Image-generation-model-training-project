"""Regression tests for MEGA manual connection hardening, protocol edge cases, diagnostics, and scrubbing."""
from __future__ import annotations

import hashlib
import json
import secrets
import time
from pathlib import Path

import httpx
import pytest
from fastapi.testclient import TestClient

from src.config import load_config
from src.control import mega_sync as ms_mod
from src.control import secrets_scanner as ss
from src.control.mega_sync import (
    MegaClient,
    MegaSync,
    _a32_to_base64,
    _a32_to_str,
    _b64_url_encode,
    _encrypt_key,
    _str_to_a32,
)
from src.server.api import create_app


def _mpi_encode(val: int) -> bytes:
    bl = max(1, val.bit_length())
    raw = val.to_bytes((bl + 7) // 8, "big")
    return bytes([(bl >> 8) & 0xFF, bl & 0xFF]) + raw


def _make_mock_mega(
    email: str,
    password: str,
    *,
    mode: str = "v2",
    require_mfa: str | None = None,
    use_csid: bool = False,
    salt_override: dict | int | None = None,
    fail_uq: bool = False,
    short_tsid: bool = False,
    bad_privk: bool = False,
    custom_handler=None,
):
    master_key = (0x10203040, 0x50607080, 0x90A0B0C0, 0xD0E0F011)
    salt = secrets.token_bytes(16)
    pbkdf2 = hashlib.pbkdf2_hmac("sha512", password.encode("utf-8"), salt, 100_000, dklen=32)
    pw_aes = _str_to_a32(pbkdf2[:16])
    expected_uh = _b64_url_encode(pbkdf2[16:])
    enc_master = _a32_to_base64(_encrypt_key(master_key, pw_aes))

    raw_sid = secrets.token_bytes(43)
    raw_sid_prefix = secrets.token_bytes(16)
    valid_tsid = _b64_url_encode(
        (raw_sid_prefix[:8] if short_tsid else raw_sid_prefix + _a32_to_str(_encrypt_key(_str_to_a32(raw_sid_prefix), master_key)))
    )

    # Small deterministic RSA keypair (>= 344 bits for csid test) using cryptography library.
    privk_b64 = ""
    csid_b64 = ""
    if use_csid:
        from cryptography.hazmat.primitives.asymmetric import rsa
        rsa_key = rsa.generate_private_key(public_exponent=65537, key_size=1024)
        nums = rsa_key.private_numbers()
        p, q, d = nums.p, nums.q, nums.d
        u = pow(p, -1, q)
        n = p * q
        priv_raw = _mpi_encode(p) + _mpi_encode(q) + _mpi_encode(d) + _mpi_encode(u)
        pad = (-len(priv_raw)) % 16
        priv_raw += b"\x00" * pad
        if bad_privk:
            privk_b64 = _b64_url_encode(b"\x01\x02\x03")
        else:
            privk_b64 = _a32_to_base64(_encrypt_key(_str_to_a32(priv_raw), master_key))
        mod_len = (n.bit_length() + 7) // 8
        padded_sid = raw_sid + secrets.token_bytes(mod_len - len(raw_sid))
        # Ensure integer < n (clear top byte if needed)
        if int.from_bytes(padded_sid, "big") >= n:
            padded_sid = b"\x00" + padded_sid[1:]
        enc_int = pow(int.from_bytes(padded_sid, "big"), 65537, n)
        csid_b64 = _b64_url_encode(_mpi_encode(enc_int))

    nodes: list[dict] = [{"h": "root0001", "p": "", "t": 2, "u": "u1", "ts": 1}]
    counts: dict[str, int] = {}
    seen_us_payloads: list[dict] = []

    def handler(request: httpx.Request) -> httpx.Response:
        if custom_handler is not None:
            out = custom_handler(request)
            if out is not None:
                return out
        payload = json.loads(request.content.decode("utf-8"))[0]
        act = str(payload.get("a"))
        counts[act] = counts.get(act, 0) + 1
        if act == "us0":
            if salt_override is not None:
                return httpx.Response(200, json=[salt_override])
            return httpx.Response(200, json=[{"v": 2, "s": _b64_url_encode(salt)} if mode == "v2" else {"v": 1}])
        if act == "us":
            seen_us_payloads.append(dict(payload))
            if payload.get("user") != email.lower() or payload.get("uh") != expected_uh:
                return httpx.Response(200, json=[-9])
            if require_mfa and payload.get("mfa") != require_mfa:
                return httpx.Response(200, json=[-26])
            body: dict = {"k": enc_master, "u": "u1"}
            if use_csid:
                body["privk"] = privk_b64
                body["csid"] = csid_b64
            else:
                body["tsid"] = valid_tsid
            return httpx.Response(200, json=[body])
        if act == "f":
            return httpx.Response(200, json=[{"f": list(nodes)}])
        if act == "p":
            new_id = f"dir{counts['p']:03d}"
            nodes.append({"h": new_id, "p": payload["t"], "t": 1, "a": payload["n"][0]["a"], "k": f"u1:{payload['n'][0]['k']}", "ts": 2})
            return httpx.Response(200, json=[{"f": [{"h": new_id}]}])
        if act == "uq":
            if fail_uq:
                return httpx.Response(200, json=[-4])
            return httpx.Response(200, json=[{"cstrg": 1000, "mstrg": 20 * 1024**3}])
        return httpx.Response(200, json=[{}])

    client = httpx.Client(transport=httpx.MockTransport(handler))
    expected_sid = _b64_url_encode(raw_sid) if use_csid else valid_tsid
    return client, counts, seen_us_payloads, expected_sid


def test_mega_manual_diag_failures_scrubbed_and_not_masked_by_secrets(tmp_path, monkeypatch):
    dummy_email = "diag-user@example.com"
    dummy_pw = "Diag Secret Pass! 77"
    wrong_pw = "Wrong Diag Pass! 00"

    ss.reset_secret_cache()
    for k in ("MEGA_EMAIL", "MEGA_PASSWORD", "MEGA", "MEGA_FOLDER"):
        monkeypatch.delenv(k, raising=False)
    monkeypatch.setenv("KAGGLE_KERNEL_RUN_TYPE", "Interactive")

    class _RateLimitedClient:
        def get_secret(self, _name: str) -> str:
            raise RuntimeError("429 Too Many Requests: rate limit exceeded")

    monkeypatch.setattr(ss, "_KAGGLE_CLIENT_CACHE", _RateLimitedClient())
    ss.refresh_live_secrets(force=True)

    fake_http, counts, _us, _sid = _make_mock_mega(dummy_email, dummy_pw)
    real_mc = ms_mod.MegaClient
    monkeypatch.setattr(ms_mod, "MegaClient", lambda **_kw: real_mc(http_client=fake_http))

    c = load_config(tiny=True, overrides={"storage": {"scratch_dir": str(tmp_path), "backup": "none"}})
    try:
        with TestClient(create_app(c, "tok-diag")) as client:
            client.get("/?token=tok-diag")

            # Wrong password fails at us_auth with code -9 and stays visible after /api/status poll!
            resp = client.post("/api/mega/manual-connect", json={"email": dummy_email, "password": wrong_pw})
            assert resp.status_code == 200
            doc = resp.json()
            assert doc["connected"] is False
            assert doc["failed_step"] == "us_auth"
            assert doc["error_code"] == -9
            assert doc["manual_last_step"] == "us_auth"
            assert doc["manual_last_code"] == -9
            assert any(r["step"] == "us0_salt" and r["ok"] for r in doc["login_diag"])
            assert any(r["step"] == "us_auth" and not r["ok"] and r.get("code") == -9 for r in doc["login_diag"])

            # /api/status MUST NOT overwrite manual_last_error with Kaggle Secrets rate limit error.
            st = client.get("/api/status").json()
            mg = st["mega"]
            assert mg["connected"] is False
            assert mg["manual_last_error"] == doc["error"]
            assert mg["error"] == doc["error"]
            assert mg["last_attempt_source"] == "manual"
            assert len(mg["login_diag"]) >= 3
            assert any("MEGA manual connect failed" in line and "us_auth" in line and "-9" in line for line in st["logs"])

            # Zero leakage of dummy credentials anywhere.
            for blob in (json.dumps(doc), json.dumps(st)):
                assert dummy_email not in blob
                assert wrong_pw not in blob
                assert dummy_pw not in blob

            # No accidental redaction of ordinary English inside our static hint.
            assert "[REDACTED]" not in doc["error"]

            # Clearing manual session wipes manual_last_error and restores Kaggle Secrets view.
            cl = client.post("/api/mega/manual-clear", json={}).json()
            assert cl["manual_last_error"] is None
            assert cl["login_diag"] == []
            assert cl["error"] != doc["error"]
            assert any(tok in (cl["error"] or "").lower() for tok in ("kaggle secrets", "rate limit", "verify"))
    finally:
        ss.reset_secret_cache()


def test_mega_login_fetches_nodes_once_and_supports_mfa_and_csid(tmp_path, monkeypatch):
    monkeypatch.setattr(time, "sleep", lambda _s: None)
    ss.reset_secret_cache()
    monkeypatch.delenv("MEGA_EMAIL", raising=False)
    monkeypatch.delenv("MEGA_PASSWORD", raising=False)

    dummy_email = "mfa-user@example.com"
    dummy_pw = "Mfa Dummy Pass! 55"
    dummy_mfa = "654321"

    fake_http, counts, seen_us, expected_sid = _make_mock_mega(
        dummy_email, dummy_pw, require_mfa=dummy_mfa, use_csid=True
    )
    ms = MegaSync(tmp_path / "mfa", http_client=fake_http, use_kaggle_secrets=False)

    # Without MFA -> -26 at us_auth with actionable hint and no [REDACTED] mangling.
    bad = ms.manual_connect(dummy_email, dummy_pw)
    assert bad["connected"] is False
    assert bad["failed_step"] == "us_auth"
    assert bad["error_code"] == -26
    assert "2fa" in bad["error"].lower() or "mfa" in bad["error"].lower()
    mfa_step = [r for r in bad["login_diag"] if r["step"] == "us_auth"][0]
    assert "6-digit" in mfa_step.get("hint", "")
    assert "[REDACTED]" not in mfa_step.get("hint", "")
    assert dummy_mfa not in json.dumps(bad)

    # Invalid MFA format rejected with ValueError.
    with pytest.raises(ValueError):
        ms.manual_connect(dummy_email, dummy_pw, mfa="abc")

    # With valid MFA + RSA csid -> connects, sends mfa, fetches nodes EXACTLY ONCE, zero leak!
    counts.clear()
    ok = ms.manual_connect(f"\ufeff  {dummy_email} \u200b ", dummy_pw, mfa="654 321")
    assert ok["connected"] is True
    assert ok["auth_source"] == "manual"
    assert counts["f"] == 1, f"Expected single fetch_nodes during login, got {counts['f']}"
    assert seen_us[-1].get("mfa") == dummy_mfa
    assert ms._client is not None and ms._client.sid == expected_sid
    blob = json.dumps(ok)
    for secret_val in (dummy_email, dummy_pw, dummy_mfa, expected_sid):
        assert secret_val not in blob


@pytest.mark.parametrize(
    ("case", "expected_step", "expected_kind"),
    [
        ("connect_timeout", "us0_salt", "timeout"),
        ("read_timeout", "us0_salt", "timeout"),
        ("connect_error", "us0_salt", "connect"),
        ("http_503", "us0_salt", "http"),
        ("http_403", "us0_salt", "http"),
        ("http_402", "us_auth", "anti_bot_challenge"),
        ("html_body", "us0_salt", "bad_response"),
        ("empty_array", "us0_salt", "bad_response"),
        ("missing_v2_salt", "us0_salt", "bad_response"),
        ("us0_enoent", "us0_salt", "mega_api"),
        ("short_tsid", "decrypt_session", "crypto"),
        ("bad_privk", "decrypt_session", "crypto"),
        ("uq_fail", "storage_quota", "mega_api"),
    ],
)
def test_mega_manual_classified_errors_and_steps(tmp_path, monkeypatch, case, expected_step, expected_kind):
    monkeypatch.setattr(time, "sleep", lambda _s: None)
    ss.reset_secret_cache()
    dummy_email = "case-user@example.com"
    dummy_pw = "Case Dummy Pass! 12"

    def _fail_handler(req: httpx.Request):
        if case == "connect_timeout":
            raise httpx.ConnectTimeout("connect timed out", request=req)
        if case == "read_timeout":
            raise httpx.ReadTimeout("read timed out", request=req)
        if case == "connect_error":
            raise httpx.ConnectError("DNS lookup failed", request=req)
        if case == "http_503":
            return httpx.Response(503, text="service unavailable")
        if case == "http_403":
            return httpx.Response(403, text="<html>forbidden</html>")
        if case == "http_402":
            if b'"a": "us"' in req.content or b'"a":"us"' in req.content:
                return httpx.Response(402, text="")
            return None
        if case == "html_body":
            return httpx.Response(200, headers={"content-type": "text/html"}, content=b"<html>blocked</html>")
        if case == "empty_array":
            return httpx.Response(200, json=[])
        return None

    fake_http, _counts, _us, _sid = _make_mock_mega(
        dummy_email,
        dummy_pw,
        use_csid=(case == "bad_privk"),
        bad_privk=(case == "bad_privk"),
        short_tsid=(case == "short_tsid"),
        fail_uq=(case == "uq_fail"),
        salt_override=({"v": 2} if case == "missing_v2_salt" else (-9 if case == "us0_enoent" else None)),
        custom_handler=(_fail_handler if case in ("connect_timeout", "read_timeout", "connect_error", "http_503", "http_403", "http_402", "html_body", "empty_array") else None),
    )
    ms = MegaSync(tmp_path / case, http_client=fake_http, use_kaggle_secrets=False)
    res = ms.manual_connect(dummy_email, dummy_pw)
    assert res["connected"] is False
    assert res["failed_step"] == expected_step, f"{case}: got {res['failed_step']} / {res['error']}"
    assert res["error_kind"] == expected_kind, f"{case}: got {res['error_kind']} / {res['error']}"
    assert any(r["step"] == expected_step and not r["ok"] for r in res["login_diag"])
    blob = json.dumps(res)
    assert dummy_email not in blob
    assert dummy_pw not in blob


def test_mega_diag_ui_elements_and_no_console_log():
    html = (Path(__file__).resolve().parents[1] / "web/index.html").read_text(encoding="utf-8")
    for token in (
        'id="megaManualMfa"',
        'id="megaDiagWrap"',
        'id="megaDiagLog"',
        'id="megaDiagCopyBtn"',
        'action("mega/manual-connect",{email,password})',
        '$("megaManualMfa").value=""',
        "manual_last_error",
        "login_diag",
    ):
        assert token in html, f"Missing UI element: {token}"
    assert "console.log" not in html


def test_mega_auto_block_stops_repeated_attempts_on_missing_secrets_and_402(tmp_path, monkeypatch):
    from src.control.mega_sync import MegaError

    ss.reset_secret_cache()
    for k in ("MEGA_EMAIL", "MEGA_PASSWORD", "MEGA", "MEGA_FOLDER"):
        monkeypatch.delenv(k, raising=False)

    scan_calls = {"n": 0}
    real_scan = ms_mod.scan_mega_secrets

    def _counting_scan(*args, **kwargs):
        scan_calls["n"] += 1
        return real_scan(*args, **kwargs)

    monkeypatch.setattr(ms_mod, "scan_mega_secrets", _counting_scan)
    ms = MegaSync(tmp_path / "missing", use_kaggle_secrets=False)
    st = ms.auto_connect(from_env=True)
    assert st["connected"] is False
    assert st["auto_blocked"] is True
    calls_after_first = scan_calls["n"]
    with pytest.raises(MegaError) as exc_info:
        ms._require_client()
    assert exc_info.value.kind == "auto_blocked"
    assert scan_calls["n"] == calls_after_first

    # HTTP 402 on manual connect also sets auto_blocked so background operations never retry MEGA.
    dummy_email = "blk-user@example.com"
    dummy_pw = "Block Dummy Pw! 1"

    def _block_us(req: httpx.Request):
        if b'"a":"us"' in req.content or b'"a": "us"' in req.content:
            return httpx.Response(402, text="")
        return None

    fake_http, counts, _us, _sid = _make_mock_mega(dummy_email, dummy_pw, custom_handler=_block_us)
    ms2 = MegaSync(tmp_path / "blk402", http_client=fake_http, use_kaggle_secrets=False)
    res402 = ms2.manual_connect(dummy_email, dummy_pw)
    assert res402["connected"] is False
    assert res402["auto_blocked"] is True
    us_before = counts.get("us", 0)
    with pytest.raises(MegaError) as exc_info2:
        ms2._require_client()
    assert exc_info2.value.kind == "auto_blocked"
    assert counts.get("us", 0) == us_before
    # Clear resets auto_blocked cleanly.
    cl = ms2.clear_manual_credentials()
    assert cl["auto_blocked"] is False
