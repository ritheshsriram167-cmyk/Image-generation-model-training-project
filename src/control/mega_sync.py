"""Pure-Python MEGA.nz end-to-end-encrypted model storage client & project sync.

Design guarantees:
- Zero external unmaintained `mega.py` / legacy `tenacity` dependency; built on `httpx` + `cryptography`.
- Supports BOTH MEGA v1 (prepare_key/stringhash) and v2 (PBKDF2-HMAC-SHA512 100k) accounts.
- Supports BOTH `tsid` and RSA `csid` session authentication (pure-Python modular exponentiation).
- Automatically discovers credentials from Kaggle Secrets / environment, with an optional
  session-only in-memory manual fallback when Kaggle Secrets is rate limited (never persisted).
- Stores ONLY model outputs, final weights, named specs/accuracy metrics, calibration JSONs,
  permanent training logs, and generated graph/scorecard PNGs.
  Raw dataset images/shards/archives are strictly blocked from upload.
- Rolling retention: keeps ONLY the newest N (default 10) versioned `.pt` model checkpoints
  under `models/` and automatically deletes older `.pt` files after each verified upload.
  `logs/`, `specs/`, `graphs/`, `calibration/`, and `final/` are PERMANENT and never auto-deleted.
- Verifies MEGA CBC-MAC (`meta_mac`) and SHA-256 on download; automatically falls back to prior
  valid versions if the newest file is corrupted.
"""
from __future__ import annotations

import base64
import hashlib
import json
import math
import os
import re
import secrets
import shutil
import struct
import threading
import time
from pathlib import Path
from typing import Any

import httpx
from cryptography.hazmat.primitives.ciphers import Cipher, algorithms, modes

from src.config import read_json, write_json
from src.control.secrets_scanner import mask_email, scan_mega_secrets, scrub_secrets, secret_diagnostics

MEGA_API_URL = "https://g.api.mega.co.nz/cs"
VERSION_RE = re.compile(r"^v(\d+)_step-(\d+)\.pt$")
DEFAULT_KEEP_VERSIONS = 10
ALLOWED_UPLOAD_EXTENSIONS = {".pt", ".safetensors", ".json"}
ALLOWED_LOG_EXTENSIONS = {".log", ".txt", ".json"}
ALLOWED_GRAPH_EXTENSIONS = {".png"}
BLOCKED_DATA_EXTENSIONS = {
    ".jpg", ".jpeg", ".png", ".bmp", ".webp", ".tif", ".tiff", ".gif", ".avif",
    ".zip", ".tar", ".gz", ".sqlite", ".parquet", ".csv",
}
BLOCKED_DATASET_PARTS = {"val_images", "pairs", "shards", "inputs", "datasets"}
PROJECT_PREFIX = "project-"
SUBFOLDERS = ("models", "final", "specs", "calibration", "logs", "graphs")
PERMANENT_SUBFOLDERS = ("logs", "specs", "graphs", "calibration", "final")


class MegaError(RuntimeError):
    """Raised when a MEGA API call fails or returns an error code."""


class MegaRateLimitError(MegaError):
    """Raised when too many manual login attempts occur in a short window."""


MEGA_ERROR_CODES = {
    -1: "Internal error",
    -2: "Invalid argument",
    -3: "Temporary congestion (retry)",
    -4: "Rate limit exceeded",
    -5: "Upload failed",
    -6: "Too many concurrent requests",
    -7: "Out of range",
    -8: "Expired",
    -9: "Account or object not found (check MEGA_EMAIL / MEGA_PASSWORD)",
    -11: "Access denied",
    -12: "Already exists",
    -13: "Incomplete",
    -14: "Crypto error",
    -15: "Invalid or expired MEGA session",
    -16: "Account blocked",
    -17: "Over storage quota",
    -18: "Temporarily unavailable",
    -26: "Account requires 2FA verification (use an account or app session without blocking 2FA)",
}


# ---------------------------------------------------------------------------
# MEGA cryptographic primitives (using `cryptography` — Python 3.11/3.12+ safe)
# ---------------------------------------------------------------------------

def _b64_url_encode(data: bytes) -> str:
    return base64.urlsafe_b64encode(data).rstrip(b"=").decode("ascii")


def _b64_url_decode(data: str) -> bytes:
    cleaned = data.strip().replace(",", "")
    cleaned += "=" * ((4 - len(cleaned) % 4) % 4)
    return base64.urlsafe_b64decode(cleaned)


def _str_to_a32(data: bytes) -> tuple[int, ...]:
    if len(data) % 4:
        data = data + b"\x00" * (4 - (len(data) % 4))
    if not data:
        return ()
    return struct.unpack(f">{len(data) // 4}I", data)


def _a32_to_str(arr: tuple[int, ...] | list[int]) -> bytes:
    return struct.pack(f">{len(arr)}I", *(int(x) & 0xFFFFFFFF for x in arr))


def _base64_to_a32(s: str) -> tuple[int, ...]:
    return _str_to_a32(_b64_url_decode(s))


def _a32_to_base64(arr: tuple[int, ...] | list[int]) -> str:
    return _b64_url_encode(_a32_to_str(arr))


def _aes_ecb_encrypt(data: bytes, key: bytes) -> bytes:
    enc = Cipher(algorithms.AES(key), modes.ECB()).encryptor()
    return enc.update(data) + enc.finalize()


def _aes_ecb_decrypt(data: bytes, key: bytes) -> bytes:
    dec = Cipher(algorithms.AES(key), modes.ECB()).decryptor()
    return dec.update(data) + dec.finalize()


def _aes_cbc_encrypt(data: bytes, key: bytes, iv: bytes = b"\x00" * 16) -> bytes:
    enc = Cipher(algorithms.AES(key), modes.CBC(iv)).encryptor()
    return enc.update(data) + enc.finalize()


def _aes_cbc_decrypt(data: bytes, key: bytes, iv: bytes = b"\x00" * 16) -> bytes:
    dec = Cipher(algorithms.AES(key), modes.CBC(iv)).decryptor()
    return dec.update(data) + dec.finalize()


def _encrypt_key(a: tuple[int, ...] | list[int], key: tuple[int, ...] | list[int]) -> tuple[int, ...]:
    raw = _aes_ecb_encrypt(_a32_to_str(a), _a32_to_str(key))
    return _str_to_a32(raw)


def _decrypt_key(a: tuple[int, ...] | list[int], key: tuple[int, ...] | list[int]) -> tuple[int, ...]:
    raw = _aes_ecb_decrypt(_a32_to_str(a), _a32_to_str(key))
    return _str_to_a32(raw)


def _prepare_key_v1(password_a32: tuple[int, ...]) -> tuple[int, ...]:
    pkey = (0x93C467E3, 0x7DB0C7A4, 0xD1BE3F81, 0x0152CB56)
    for _ in range(0x10000):
        for j in range(0, len(password_a32), 4):
            key = [password_a32[i + j] if i + j < len(password_a32) else 0 for i in range(4)]
            pkey = _str_to_a32(_aes_ecb_encrypt(_a32_to_str(pkey), _a32_to_str(key)))
    return pkey


def _stringhash_v1(email: str, aeskey: tuple[int, ...]) -> str:
    s32 = _str_to_a32(email.encode("utf-8"))
    h32 = [0, 0, 0, 0]
    for i, val in enumerate(s32):
        h32[i % 4] ^= val
    key_bytes = _a32_to_str(aeskey)
    for _ in range(0x4000):
        h32 = list(_str_to_a32(_aes_ecb_encrypt(_a32_to_str(h32), key_bytes)))
    return _a32_to_base64((h32[0], h32[2]))


def _enc_attr(attr: dict[str, Any], key: tuple[int, ...] | list[int]) -> bytes:
    raw = b"MEGA" + json.dumps(attr, separators=(",", ":")).encode("utf-8")
    pad = (-len(raw)) % 16
    if pad:
        raw += b"\x00" * pad
    return _aes_cbc_encrypt(raw, _a32_to_str(key[:4]))


def _dec_attr(data: bytes, key: tuple[int, ...] | list[int]) -> dict[str, Any] | None:
    if not data or len(data) % 16 != 0:
        return None
    dec = _aes_cbc_decrypt(data, _a32_to_str(key[:4])).rstrip(b"\x00")
    if dec[:6] != b'MEGA{"':
        return None
    try:
        obj = json.loads(dec[4:].decode("utf-8"))
        return obj if isinstance(obj, dict) else None
    except (ValueError, UnicodeDecodeError):
        return None


def _mpi_to_int(data: bytes) -> int:
    return int.from_bytes(data[2:], "big") if len(data) > 2 else 0


def _decode_rsa_private_key(raw: bytes) -> tuple[int, int, int, int]:
    parts: list[int] = []
    pos = 0
    for _ in range(4):
        if pos + 2 > len(raw):
            raise MegaError("Malformed MEGA RSA private key.")
        bitlen = (raw[pos] << 8) | raw[pos + 1]
        bytelen = math.ceil(bitlen / 8)
        end = pos + 2 + bytelen
        if end > len(raw):
            raise MegaError("Truncated MEGA RSA private key.")
        parts.append(_mpi_to_int(raw[pos:end]))
        pos = end
    return parts[0], parts[1], parts[2], parts[3]


def _get_chunks(size: int) -> list[tuple[int, int]]:
    if size <= 0:
        return [(0, 0)]
    chunks: list[tuple[int, int]] = []
    p = 0
    i = 1
    while i <= 8 and p < size - i * 0x20000:
        chunks.append((p, i * 0x20000))
        p += i * 0x20000
        i += 1
    while p < size:
        length = min(0x100000, size - p)
        chunks.append((p, length))
        p += length
    return chunks


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(4 * 1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def _validate_upload_path(local_path: Path, *, category: str = "model") -> None:
    if local_path.is_symlink():
        raise ValueError(f"MEGA policy blocks uploading symlink '{local_path.name}'.")
    resolved = local_path.resolve()
    ext = resolved.suffix.lower()
    lower_parts = {p.lower() for p in resolved.parts}
    if lower_parts & BLOCKED_DATASET_PARTS:
        raise ValueError(
            f"MEGA policy blocks uploading dataset path '{local_path}'. "
            "Raw training images and dataset folders are never uploaded."
        )
    if category == "graph":
        if ext not in ALLOWED_GRAPH_EXTENSIONS:
            raise ValueError(
                f"MEGA graphs/ only accepts generated PNG charts (got '{local_path.name}')."
            )
        return
    if category == "log":
        if ext not in ALLOWED_LOG_EXTENSIONS:
            raise ValueError(
                f"MEGA logs/ only accepts .log, .txt, or .json files (got '{local_path.name}')."
            )
        return
    if ext in BLOCKED_DATA_EXTENSIONS or ext not in ALLOWED_UPLOAD_EXTENSIONS:
        raise ValueError(
            f"MEGA policy blocks uploading '{local_path.name}'. "
            "Only model weights (.pt, .safetensors), specs, and calibration JSON files are allowed."
        )


def _format_bytes(n: int | None) -> str:
    if n is None or n < 0:
        return "–"
    unit = 0
    val = float(n)
    labels = ("B", "KiB", "MiB", "GiB", "TiB")
    while val >= 1024.0 and unit < len(labels) - 1:
        val /= 1024.0
        unit += 1
    return f"{val:.2f} {labels[unit]}"


# ---------------------------------------------------------------------------
# Low-level MEGA JSON-RPC client
# ---------------------------------------------------------------------------

class MegaClient:
    """Minimal thread-safe MEGA API client supporting auth, quota, folders, upload & download."""

    def __init__(self, *, http_client: httpx.Client | None = None, api_url: str = MEGA_API_URL):
        self._client = http_client
        self._persistent: httpx.Client | None = None
        self._api_url = api_url
        self._seq = secrets.randbelow(0xFFFFFFFF)
        self._lock = threading.RLock()
        self.sid: str | None = None
        self.master_key: tuple[int, ...] | None = None
        self.root_id: str | None = None
        self.user_handle: str | None = None
        self.email: str = ""

    def _http(self) -> httpx.Client:
        if self._client is not None:
            return self._client
        with self._lock:
            if self._persistent is None or self._persistent.is_closed:
                self._persistent = httpx.Client(timeout=180.0)
            return self._persistent

    def _owns_client(self) -> bool:
        return False

    def close(self) -> None:
        with self._lock:
            if self._persistent is not None:
                try:
                    self._persistent.close()
                except Exception:
                    pass
                self._persistent = None

    def _api_request(self, payload: dict[str, Any], *, require_sid: bool = True, retries: int = 5) -> Any:
        params: dict[str, str] = {"id": str(self._next_seq())}
        if require_sid:
            if not self.sid:
                raise MegaError("Not logged into MEGA.")
            params["sid"] = self.sid
        client = self._http()
        try:
            for attempt in range(retries):
                resp = client.post(self._api_url, params=params, json=[payload])
                if resp.status_code in (429, 500, 502, 503, 504) and attempt + 1 < retries:
                    time.sleep(min(8.0, 0.5 * (2 ** attempt)))
                    continue
                resp.raise_for_status()
                body = resp.json()
                result = body[0] if isinstance(body, list) and body else body
                if result == -3 and attempt + 1 < retries:  # EAGAIN
                    time.sleep(min(8.0, 0.5 * (2 ** attempt)))
                    continue
                if isinstance(result, int) and result < 0:
                    desc = MEGA_ERROR_CODES.get(result, f"MEGA API error {result}")
                    raise MegaError(f"MEGA error ({result}): {desc}")
                return result
            raise MegaError("MEGA API remained temporarily busy.")
        finally:
            if self._owns_client():
                client.close()

    def _next_seq(self) -> int:
        with self._lock:
            self._seq += 1
            return self._seq

    def login(self, email: str, password: str) -> dict[str, Any]:
        clean_email = email.strip().lower()
        if not clean_email or not password:
            raise MegaError("Missing MEGA email or password secret.")
        salt_resp = self._api_request({"a": "us0", "user": clean_email}, require_sid=False)
        if isinstance(salt_resp, dict) and salt_resp.get("s"):
            salt_bytes = _b64_url_decode(str(salt_resp["s"]))
            pbkdf2_key = hashlib.pbkdf2_hmac(
                "sha512", password.encode("utf-8"), salt_bytes, 100_000, dklen=32
            )
            password_aes = _str_to_a32(pbkdf2_key[:16])
            user_hash = _b64_url_encode(pbkdf2_key[16:])
        else:
            password_aes = _prepare_key_v1(_str_to_a32(password.encode("utf-8")))
            user_hash = _stringhash_v1(clean_email, password_aes)

        resp = self._api_request({"a": "us", "user": clean_email, "uh": user_hash}, require_sid=False)
        if not isinstance(resp, dict) or "k" not in resp:
            raise MegaError("Unexpected MEGA login response.")
        self.master_key = _decrypt_key(_base64_to_a32(resp["k"]), password_aes)
        if "tsid" in resp:
            tsid = _b64_url_decode(resp["tsid"])
            expected = _a32_to_str(_encrypt_key(_str_to_a32(tsid[:16]), self.master_key))
            if expected != tsid[-16:]:
                raise MegaError("MEGA session key verification failed.")
            self.sid = str(resp["tsid"])
        elif "csid" in resp:
            privk_raw = _a32_to_str(_decrypt_key(_base64_to_a32(resp["privk"]), self.master_key))
            p, q, d, _u = _decode_rsa_private_key(privk_raw)
            n = p * q
            enc_sid = _mpi_to_int(_b64_url_decode(resp["csid"]))
            dec_int = pow(enc_sid, d, n)
            mod_len = max(43, (n.bit_length() + 7) // 8)
            dec_bytes = dec_int.to_bytes(mod_len, "big")
            self.sid = _b64_url_encode(dec_bytes[:43])
        else:
            raise MegaError("MEGA login response missing session token.")

        self.email = clean_email
        if resp.get("u"):
            self.user_handle = str(resp["u"])
        nodes = self.fetch_nodes()
        for nid, node in nodes.items():
            if node["type"] == 2:
                self.root_id = nid
                break
        if not self.user_handle:
            try:
                ug = self._api_request({"a": "ug"})
                if isinstance(ug, dict) and ug.get("u"):
                    self.user_handle = str(ug["u"])
            except Exception:
                pass
        return self.get_storage_space()

    def get_storage_space(self) -> dict[str, Any]:
        resp = self._api_request({"a": "uq", "xfer": 1, "strg": 1})
        if not isinstance(resp, dict):
            raise MegaError("Could not read MEGA storage quota.")
        used = int(resp.get("cstrg", 0) or 0)
        total = int(resp.get("mstrg", 0) or 0)
        free = max(0, total - used)
        pct = round(100.0 * used / total, 2) if total > 0 else 0.0
        return {
            "used_bytes": used,
            "total_bytes": total,
            "free_bytes": free,
            "used_pct": pct,
            "used_label": _format_bytes(used),
            "total_label": _format_bytes(total),
            "free_label": _format_bytes(free),
        }

    def fetch_nodes(self) -> dict[str, dict[str, Any]]:
        if not self.master_key:
            raise MegaError("MEGA master key unavailable.")
        resp = self._api_request({"a": "f", "c": 1, "r": 1})
        raw_files = resp.get("f", []) if isinstance(resp, dict) else []
        nodes: dict[str, dict[str, Any]] = {}
        for item in raw_files:
            handle = str(item.get("h", ""))
            ntype = int(item.get("t", -1))
            if not handle:
                continue
            rec: dict[str, Any] = {
                "id": handle,
                "parent": str(item.get("p", "")),
                "type": ntype,
                "size": int(item.get("s", 0) or 0),
                "ts": int(item.get("ts", 0) or 0),
                "name": "",
                "key": None,
                "aes_key": None,
                "iv": None,
                "meta_mac": None,
            }
            if ntype == 2:
                self.root_id = handle
                rec["name"] = "Cloud Drive"
            elif ntype == 3:
                rec["name"] = "Inbox"
            elif ntype == 4:
                rec["name"] = "Rubbish Bin"
            key_field = str(item.get("k", ""))
            enc_key_b64 = ""
            if key_field and ":" in key_field:
                parts = key_field.split("/")
                for part in parts:
                    if ":" not in part:
                        continue
                    owner, val = part.split(":", 1)
                    if not enc_key_b64 or owner == self.user_handle or owner == item.get("u"):
                        enc_key_b64 = val
                        if owner == self.user_handle:
                            break
            if enc_key_b64 and item.get("a") and ntype in (0, 1):
                try:
                    raw_k = _decrypt_key(_base64_to_a32(enc_key_b64), self.master_key)
                    rec["key"] = raw_k
                    if ntype == 0 and len(raw_k) >= 8:
                        aes_k = (raw_k[0] ^ raw_k[4], raw_k[1] ^ raw_k[5], raw_k[2] ^ raw_k[6], raw_k[3] ^ raw_k[7])
                        rec["aes_key"] = aes_k
                        rec["iv"] = (raw_k[4], raw_k[5], 0, 0)
                        rec["meta_mac"] = (raw_k[6], raw_k[7])
                        attr = _dec_attr(_b64_url_decode(str(item["a"])), aes_k)
                    else:
                        rec["aes_key"] = raw_k[:4]
                        attr = _dec_attr(_b64_url_decode(str(item["a"])), raw_k[:4])
                    if attr and attr.get("n"):
                        rec["name"] = str(attr["n"])
                except Exception:
                    continue
            nodes[handle] = rec
        return nodes

    def find_child(self, nodes: dict[str, dict[str, Any]], parent_id: str, name: str, *, node_type: int | None = None) -> dict[str, Any] | None:
        for node in nodes.values():
            if node["parent"] == parent_id and node["name"] == name:
                if node_type is None or node["type"] == node_type:
                    return node
        return None

    def create_folder(self, name: str, parent_id: str) -> str:
        if not self.master_key:
            raise MegaError("MEGA master key unavailable.")
        folder_key = [secrets.randbelow(0x100000000) for _ in range(4)]
        enc_a = _b64_url_encode(_enc_attr({"n": name}, folder_key))
        enc_k = _a32_to_base64(_encrypt_key(folder_key, self.master_key))
        req = {
            "a": "p",
            "t": parent_id,
            "n": [{"h": "xxxxxxxx", "t": 1, "a": enc_a, "k": enc_k}],
            "i": _b64_url_encode(secrets.token_bytes(8))[:10],
        }
        resp = self._api_request(req)
        created = resp.get("f", []) if isinstance(resp, dict) else []
        if not created or not created[0].get("h"):
            raise MegaError(f"MEGA folder creation failed for '{name}'.")
        return str(created[0]["h"])

    def ensure_folder_path(self, parts: list[str], nodes: dict[str, dict[str, Any]] | None = None) -> tuple[str, dict[str, dict[str, Any]]]:
        tree = nodes if nodes is not None else self.fetch_nodes()
        if not self.root_id:
            for nid, node in tree.items():
                if node["type"] == 2:
                    self.root_id = nid
                    break
        if not self.root_id:
            raise MegaError("Could not locate MEGA Cloud Drive root folder.")
        parent = self.root_id
        for part in parts:
            clean = re.sub(r"[^A-Za-z0-9 _.-]", "", part).strip()
            if not clean:
                continue
            existing = self.find_child(tree, parent, clean, node_type=1)
            if existing is not None:
                parent = existing["id"]
                continue
            new_id = self.create_folder(clean, parent)
            tree[new_id] = {"id": new_id, "parent": parent, "type": 1, "name": clean, "size": 0, "ts": int(time.time())}
            parent = new_id
        return parent, tree

    def delete_node(self, node_id: str) -> Any:
        """Delete a single file node from MEGA (used strictly for rolling model retention)."""
        if not node_id:
            return None
        return self._api_request({"a": "d", "n": str(node_id)})

    def upload_file(self, local_path: Path, parent_id: str, remote_name: str | None = None, *, category: str = "model") -> dict[str, Any]:
        """Stream-encrypt (AES-128-CTR + CBC-MAC) and upload a single file to MEGA."""
        _validate_upload_path(local_path, category=category)
        if not local_path.is_file():
            raise FileNotFoundError(f"Missing upload file: {local_path}")
        if not self.master_key:
            raise MegaError("MEGA master key unavailable.")
        name = remote_name or local_path.name
        size = local_path.stat().st_size
        ul_key = [secrets.randbelow(0x100000000) for _ in range(6)]
        file_key_bytes = _a32_to_str(ul_key[:4])
        iv_bytes = _a32_to_str((ul_key[4], ul_key[5], 0, 0))
        mac_iv = _a32_to_str((ul_key[4], ul_key[5], ul_key[4], ul_key[5]))

        u_resp = self._api_request({"a": "u", "s": size})
        if not isinstance(u_resp, dict) or "p" not in u_resp:
            raise MegaError("MEGA upload URL allocation failed.")
        ul_url = str(u_resp["p"])

        ctr_enc = Cipher(algorithms.AES(file_key_bytes), modes.CTR(iv_bytes)).encryptor()
        outer_mac = b"\x00" * 16
        completion_handle = ""
        client = self._http()
        try:
            with local_path.open("rb") as fh:
                for offset, length in _get_chunks(size):
                    raw = fh.read(length) if length > 0 else b""
                    if raw:
                        # Per-chunk CBC-MAC starting from (iv0, iv1, iv0, iv1).
                        pad_len = (-len(raw)) % 16
                        padded = raw + (b"\x00" * pad_len) if pad_len else raw
                        chunk_cbc = Cipher(algorithms.AES(file_key_bytes), modes.CBC(mac_iv)).encryptor()
                        chunk_mac_out = chunk_cbc.update(padded) + chunk_cbc.finalize()
                        last_block = chunk_mac_out[-16:]
                        outer_mac = _aes_cbc_encrypt(last_block, file_key_bytes, outer_mac)
                        enc_chunk = ctr_enc.update(raw)
                    else:
                        enc_chunk = b""
                    for attempt in range(4):
                        post = client.post(
                            f"{ul_url}/{offset}",
                            content=enc_chunk,
                            headers={"Content-Type": "application/octet-stream"},
                        )
                        if post.status_code in (429, 500, 502, 503, 504) and attempt < 3:
                            time.sleep(min(8.0, 0.5 * (2 ** attempt)))
                            continue
                        post.raise_for_status()
                        chunk_reply = post.text.strip()
                        if chunk_reply:
                            completion_handle = chunk_reply
                        break
            ctr_enc.finalize()
        finally:
            if self._owns_client():
                client.close()

        if not completion_handle or completion_handle.startswith("-"):
            raise MegaError(f"MEGA upload did not return a valid file handle ({completion_handle[:20]}).")

        file_mac = _str_to_a32(outer_mac)
        meta_mac = (file_mac[0] ^ file_mac[1], file_mac[2] ^ file_mac[3]) if size > 0 else (0, 0)
        packed_key = (
            ul_key[0] ^ ul_key[4],
            ul_key[1] ^ ul_key[5],
            ul_key[2] ^ meta_mac[0],
            ul_key[3] ^ meta_mac[1],
            ul_key[4],
            ul_key[5],
            meta_mac[0],
            meta_mac[1],
        )
        enc_a = _b64_url_encode(_enc_attr({"n": name}, ul_key[:4]))
        enc_k = _a32_to_base64(_encrypt_key(packed_key, self.master_key))
        put_resp = self._api_request({
            "a": "p",
            "t": parent_id,
            "n": [{"h": completion_handle, "t": 0, "a": enc_a, "k": enc_k}],
            "i": _b64_url_encode(secrets.token_bytes(8))[:10],
        })
        created = put_resp.get("f", []) if isinstance(put_resp, dict) else []
        if not created or not created[0].get("h"):
            raise MegaError(f"MEGA file commit failed for '{name}'.")
        return {
            "id": str(created[0]["h"]),
            "name": name,
            "size": size,
            "meta_mac": list(meta_mac),
        }

    def download_file(self, node: dict[str, Any], dest_path: Path, *, expected_sha256: str | None = None) -> dict[str, Any]:
        """Download and AES-128-CTR decrypt a MEGA file node, verifying CBC-MAC and SHA-256."""
        if not node.get("aes_key") or not node.get("iv"):
            raise MegaError("Missing decryption key for MEGA node.")
        g_resp = self._api_request({"a": "g", "g": 1, "n": node["id"]})
        if not isinstance(g_resp, dict) or "g" not in g_resp:
            raise MegaError(f"Could not obtain download URL for '{node.get('name', node['id'])}'.")
        dl_url = str(g_resp["g"])
        size = int(g_resp.get("s", node.get("size", 0)) or 0)
        file_key_bytes = _a32_to_str(node["aes_key"])
        iv_bytes = _a32_to_str(node["iv"])
        mac_iv = _a32_to_str((node["iv"][0], node["iv"][1], node["iv"][0], node["iv"][1]))
        expected_mac = tuple(node["meta_mac"]) if node.get("meta_mac") else None

        dest_path.parent.mkdir(parents=True, exist_ok=True)
        part = dest_path.with_name(f".{dest_path.name}.{os.getpid()}.{secrets.token_hex(4)}.part")
        chunks = _get_chunks(size)
        ctr_dec = Cipher(algorithms.AES(file_key_bytes), modes.CTR(iv_bytes)).decryptor()
        outer_mac = b"\x00" * 16
        sha = hashlib.sha256()
        client = self._http()
        try:
            with part.open("wb") as out:
                if size == 0:
                    pass
                else:
                    with client.stream("GET", dl_url) as resp:
                        resp.raise_for_status()
                        buf = bytearray()
                        chunk_idx = 0
                        for net_bytes in resp.iter_bytes(256 * 1024):
                            dec = ctr_dec.update(net_bytes)
                            out.write(dec)
                            sha.update(dec)
                            buf.extend(dec)
                            while chunk_idx < len(chunks) and len(buf) >= chunks[chunk_idx][1]:
                                c_len = chunks[chunk_idx][1]
                                chunk_plain = bytes(buf[:c_len])
                                del buf[:c_len]
                                pad_len = (-len(chunk_plain)) % 16
                                padded = chunk_plain + (b"\x00" * pad_len) if pad_len else chunk_plain
                                chunk_cbc = Cipher(algorithms.AES(file_key_bytes), modes.CBC(mac_iv)).encryptor()
                                last_block = (chunk_cbc.update(padded) + chunk_cbc.finalize())[-16:]
                                outer_mac = _aes_cbc_encrypt(last_block, file_key_bytes, outer_mac)
                                chunk_idx += 1
                        if buf:
                            pad_len = (-len(buf)) % 16
                            padded = bytes(buf) + (b"\x00" * pad_len) if pad_len else bytes(buf)
                            chunk_cbc = Cipher(algorithms.AES(file_key_bytes), modes.CBC(mac_iv)).encryptor()
                            last_block = (chunk_cbc.update(padded) + chunk_cbc.finalize())[-16:]
                            outer_mac = _aes_cbc_encrypt(last_block, file_key_bytes, outer_mac)
            ctr_dec.finalize()
            written = part.stat().st_size
            if size and written != size:
                raise MegaError("MEGA download size mismatch.")
            if size > 0 and expected_mac is not None:
                fmac = _str_to_a32(outer_mac)
                actual_mac = (fmac[0] ^ fmac[1], fmac[2] ^ fmac[3])
                if actual_mac != expected_mac:
                    raise MegaError("MEGA CBC-MAC integrity check failed.")
            digest_hex = sha.hexdigest()
            if expected_sha256 and digest_hex.lower() != expected_sha256.lower():
                raise MegaError("MEGA SHA-256 checksum mismatch.")
            part.replace(dest_path)
            return {"sha256": digest_hex, "size_bytes": written}
        except BaseException:
            part.unlink(missing_ok=True)
            raise
        finally:
            if self._owns_client():
                client.close()

    def download_json(self, node: dict[str, Any]) -> dict[str, Any] | None:
        tmp_dir = Path(os.getenv("TMPDIR") or os.getenv("TEMP") or ".")
        tmp_dir.mkdir(parents=True, exist_ok=True)
        tmp = tmp_dir / f".mega-json-{secrets.token_hex(8)}.json"
        try:
            self.download_file(node, tmp)
            data = json.loads(tmp.read_text(encoding="utf-8"))
            return data if isinstance(data, dict) else None
        except Exception:
            return None
        finally:
            tmp.unlink(missing_ok=True)


# ---------------------------------------------------------------------------
# High-level append-only model / specs / calibration sync manager
# ---------------------------------------------------------------------------

class MegaSync:
    """Automatic Kaggle-Secret MEGA cloud storage for models, specs & calibration (NO raw data)."""

    def __init__(
        self,
        scratch_dir: Path,
        *,
        http_client: httpx.Client | None = None,
        use_kaggle_secrets: bool = True,
        keep_versions: int = DEFAULT_KEEP_VERSIONS,
    ):
        self.scratch = Path(scratch_dir)
        self.tmp_dir = self.scratch / ".mega_tmp"
        self._http_client = http_client
        self._use_kaggle_secrets = use_kaggle_secrets
        self._keep_versions = max(1, int(keep_versions))
        self._lock = threading.RLock()      # fast in-memory state reads/writes (never blocks UI polling!)
        self._op_lock = threading.RLock()   # serialized network transfers (always acquired outside _lock)
        self._pending_paths: set[str] = set()
        self._client: MegaClient | None = None
        self._connected = False
        self._folder_name = "ImageTrainingLab"
        self._masked_email = ""
        self._raw_email = ""
        self._raw_password = ""
        self._manual_email = ""
        self._manual_password = ""
        self._manual_folder_name = ""
        self._auth_source = ""
        self._manual_attempts: list[float] = []
        self._storage: dict[str, Any] = {}
        self._connecting = False
        self._last_error: str | None = None
        self._last_upload_at: float | None = None
        self._last_upload_label: str | None = None
        self._connected_at: float | None = None

    def _manual_active_locked(self) -> bool:
        return bool(self._auth_source == "manual" and self._manual_email and self._manual_password)

    def _set_secret_info(self, info: dict, *, source: str = "secrets") -> None:
        self._folder_name = info["folder_name"]
        self._raw_email = info["email"]
        self._raw_password = info["password"]
        self._masked_email = mask_email(info["email"])
        self._auth_source = source if info.get("configured") else ""

    def _matches(self, info):
        return (info["email"], info["password"], info["folder_name"]) == (
            self._raw_email, self._raw_password, self._folder_name)

    def _scrub(self, msg: str, extra: tuple[str, ...] = ()) -> str:
        return scrub_secrets(
            msg,
            extra=(
                self._raw_password,
                self._manual_password,
                self._raw_email,
                self._manual_email,
                self._client.sid if self._client else "",
                *extra,
            ),
        )

    def is_connected(self) -> bool:
        with self._lock:
            if not (self._connected and self._client is not None and self._client.sid):
                return False
            if self._manual_active_locked():
                return (self._raw_email, self._raw_password, self._folder_name) == (
                    self._manual_email, self._manual_password, self._manual_folder_name
                )
            return self._matches(scan_mega_secrets(_use_kaggle=False))

    def add_pending_path(self, path: Path | str) -> None:
        with self._lock:
            self._pending_paths.add(str(path))

    def remove_pending_path(self, path: Path | str) -> None:
        with self._lock:
            self._pending_paths.discard(str(path))

    def is_pending_path(self, path: Path | str) -> bool:
        with self._lock:
            return str(path) in self._pending_paths

    def _run_with_relogin(self, fn):
        """Execute a MEGA operation and auto-relogin once if session expired (-15 ESID)."""
        try:
            return fn(self._require_client())
        except MegaError as exc:
            if "(-15)" not in str(exc):
                raise
            st = self.auto_connect()
            if not st.get("connected"):
                raise
            return fn(self._require_client())

    def auto_connect(self, *, from_env=False, override_manual: bool = False) -> dict[str, Any]:
        """Scan Kaggle Secrets / env and log into MEGA automatically (preserving active manual session unless overridden)."""
        with self._op_lock:
            with self._lock:
                if self._manual_active_locked() and not override_manual:
                    info = {
                        "email": self._manual_email,
                        "password": self._manual_password,
                        "folder_name": self._manual_folder_name,
                        "configured": True,
                    }
                    auth_src = "manual"
                else:
                    info = None
                    auth_src = "secrets"
            if info is None:
                info = scan_mega_secrets(_use_kaggle=self._use_kaggle_secrets and not from_env, force_refresh=True)
            old_client = None
            with self._lock:
                if auth_src == "secrets" and override_manual:
                    self._manual_email = ""
                    self._manual_password = ""
                    self._manual_folder_name = ""
                self._set_secret_info(info, source=auth_src)
                self._connected = False
                old_client, self._client = self._client, None
                self._storage = {}
                self._connected_at = None
                self._last_error = None
                if not info["configured"]:
                    need_abort = True
                else:
                    need_abort = False
                    self._connecting = True
            if old_client is not None:
                old_client.close()
            if need_abort:
                return self.public_status()
            client = MegaClient(http_client=self._http_client)
            try:
                quota = client.login(info["email"], info["password"])
                client.ensure_folder_path([info["folder_name"]])
                with self._lock:
                    self._client = client
                    self._connected = True
                    self._storage = quota
                    self._connected_at = time.time()
                    self._last_error = None
                client = None
            except Exception as exc:
                err_txt = self._scrub(str(exc), extra=(info["email"], info["password"])) if isinstance(exc, MegaError) else "MEGA login failed. Check network access and retry."
                with self._lock:
                    self._connected = False
                    self._client = None
                    self._storage = {}
                    self._last_error = err_txt
            finally:
                if client is not None:
                    client.close()
                with self._lock:
                    self._connecting = False
            return self.public_status()

    def manual_connect(self, email: str, password: str, *, folder_name: str | None = None) -> dict[str, Any]:
        """Connect to MEGA using session-only in-memory credentials (never persisted or logged)."""
        clean_email = str(email or "").strip()
        raw_pw = "" if password is None else str(password)
        if not clean_email or "@" not in clean_email or "\x00" in clean_email or "\r" in clean_email or "\n" in clean_email or len(clean_email) > 254:
            raise ValueError("Enter a valid MEGA email address.")
        if not raw_pw or not raw_pw.strip() or "\x00" in raw_pw or len(raw_pw) > 1024:
            raise ValueError("Enter a valid MEGA password.")
        now = time.monotonic()
        with self._lock:
            self._manual_attempts = [ts for ts in self._manual_attempts if (now - ts) < 60.0]
            if len(self._manual_attempts) >= 5:
                raise MegaRateLimitError("Too many manual MEGA login attempts. Wait 60 seconds and try again.")
            self._manual_attempts.append(now)

        with self._op_lock:
            base_folder = folder_name if (folder_name is not None and str(folder_name).strip()) else (
                scan_mega_secrets(_use_kaggle=False).get("folder_name") or "ImageTrainingLab"
            )
            clean_folder = re.sub(r"[^A-Za-z0-9 _.-]", "", str(base_folder)).strip() or "ImageTrainingLab"
            with self._lock:
                self._connecting = True
            client = MegaClient(http_client=self._http_client)
            old_client = None
            try:
                quota = client.login(clean_email, raw_pw)
                client.ensure_folder_path([clean_folder])
                with self._lock:
                    self._manual_email = clean_email
                    self._manual_password = raw_pw
                    self._manual_folder_name = clean_folder
                    self._folder_name = clean_folder
                    self._raw_email = clean_email
                    self._raw_password = raw_pw
                    self._masked_email = mask_email(clean_email)
                    self._auth_source = "manual"
                    old_client, self._client = self._client, client
                    self._connected = True
                    self._storage = quota
                    self._connected_at = time.time()
                    self._last_error = None
                client = None
            except Exception as exc:
                err_txt = self._scrub(str(exc), extra=(clean_email, raw_pw)) if isinstance(exc, MegaError) else "MEGA login failed. Check credentials and network access."
                with self._lock:
                    # Never retain a failed manual password in memory.
                    if not self._connected:
                        self._last_error = err_txt
                status = self.public_status()
                status["connected"] = False
                status["error"] = err_txt
                return status
            finally:
                if client is not None:
                    client.close()
                if old_client is not None:
                    old_client.close()
                with self._lock:
                    self._connecting = False
            return self.public_status()

    def clear_manual_credentials(self) -> dict[str, Any]:
        """Drop session-only manual credentials from memory and disconnect manual MEGA client."""
        with self._op_lock:
            old_client = None
            with self._lock:
                was_manual = self._auth_source == "manual" or bool(self._manual_email or self._manual_password)
                self._manual_email = ""
                self._manual_password = ""
                self._manual_folder_name = ""
                if was_manual:
                    self._auth_source = ""
                    self._raw_email = ""
                    self._raw_password = ""
                    self._masked_email = ""
                    self._connected = False
                    old_client, self._client = self._client, None
                    self._storage = {}
                    self._connected_at = None
                    self._last_error = None
            if old_client is not None:
                old_client.close()
            return self.public_status()

    def refresh_storage(self) -> dict[str, Any]:
        with self._op_lock:
            if not self.is_connected():
                return self.public_status()
            try:
                quota = self._run_with_relogin(lambda c: c.get_storage_space())
                with self._lock:
                    self._storage = quota
                    self._last_error = None
            except Exception as exc:
                err_txt = self._scrub(str(exc))
                with self._lock:
                    self._last_error = err_txt
            return self.public_status()

    def _require_client(self) -> MegaClient:
        if not self.is_connected():
            self.auto_connect()
        if not self.is_connected() or self._client is None:
            raise MegaError(self._last_error or "MEGA is not connected. Enable MEGA_EMAIL and MEGA_PASSWORD in Kaggle Secrets.")
        return self._client

    def _project_folders(self, project_id: str) -> tuple[dict[str, str], dict[str, dict[str, Any]]]:
        client = self._require_client()
        proj_root_name = f"{PROJECT_PREFIX}{project_id}"
        proj_id, tree = client.ensure_folder_path([self._folder_name, proj_root_name])
        folders = {"root": proj_id}
        for sub in SUBFOLDERS:
            fid, tree = client.ensure_folder_path([self._folder_name, proj_root_name, sub], nodes=tree)
            folders[sub] = fid
        return folders, tree

    def _upload_json(self, client: MegaClient, folder_id: str, remote_name: str, payload: dict[str, Any]) -> dict[str, Any]:
        self.tmp_dir.mkdir(parents=True, exist_ok=True)
        tmp = self.tmp_dir / f".{secrets.token_hex(6)}-{remote_name}"
        write_json(tmp, payload)
        try:
            return client.upload_file(tmp, folder_id, remote_name=remote_name)
        finally:
            tmp.unlink(missing_ok=True)

    def set_keep_versions(self, keep_versions: int) -> int:
        with self._lock:
            self._keep_versions = max(1, int(keep_versions))
            return self._keep_versions

    def get_keep_versions(self) -> int:
        with self._lock:
            return self._keep_versions

    def _prune_old_model_versions(
        self,
        client: MegaClient,
        models_folder_id: str,
        *,
        keep_versions: int,
    ) -> list[str]:
        """Keep only the newest `keep_versions` `.pt` files inside `models/`. Never touches logs/specs/graphs/calibration/final."""
        limit = max(1, int(keep_versions))
        tree = client.fetch_nodes()
        model_nodes = []
        for node in tree.values():
            if node["parent"] != models_folder_id or node["type"] != 0:
                continue
            m = VERSION_RE.match(node["name"])
            if not m:
                continue
            model_nodes.append((int(m.group(1)), int(m.group(2)), int(node.get("ts") or 0), node))
        model_nodes.sort(key=lambda r: (r[0], r[1], r[2]), reverse=True)
        pruned: list[str] = []
        # Deduplicate by (version, step) first so duplicate uploads never evict legitimate older checkpoints.
        seen_keys: set[tuple[int, int]] = set()
        unique_keep: list[dict[str, Any]] = []
        to_delete: list[dict[str, Any]] = []
        for v, s, _ts, node in model_nodes:
            key = (v, s)
            if key in seen_keys:
                to_delete.append(node)
            else:
                seen_keys.add(key)
                unique_keep.append(node)
        to_delete.extend(unique_keep[limit:])
        for node in to_delete:
            try:
                client.delete_node(node["id"])
                pruned.append(str(node["name"]))
            except MegaError as exc:
                if "(-15)" in str(exc) or "session" in str(exc).lower():
                    raise
                continue
            except Exception:
                continue
        return pruned

    def upload_model_version(
        self,
        project_id: str,
        local_path: Path,
        *,
        version: int,
        step: int,
        sha256: str | None = None,
        specs: dict[str, Any] | None = None,
        calibration: dict[str, Any] | None = None,
        project_meta: dict[str, Any] | None = None,
        keep_versions: int | None = None,
    ) -> dict[str, Any]:
        """Upload a checkpoint (rolling last N in models/) + permanent specs & calibration JSONs (NO raw data)."""
        _validate_upload_path(local_path, category="model")
        if not local_path.is_file():
            raise FileNotFoundError(f"Checkpoint missing: {local_path}")
        if int(version) < 1:
            raise ValueError("Version number must be >= 1.")
        checksum = sha256 or _sha256_file(local_path)
        retention = max(1, int(self.get_keep_versions() if keep_versions is None else keep_versions))
        self.add_pending_path(local_path)
        with self._op_lock:
            try:
                def _do_upload(client: MegaClient):
                    folders, _tree = self._project_folders(project_id)
                    remote_name = f"v{int(version):04d}_step-{int(step):09d}.pt"
                    uploaded = client.upload_file(local_path, folders["models"], remote_name=remote_name, category="model")
                    pruned = self._prune_old_model_versions(client, folders["models"], keep_versions=retention)
                    now = time.time()
                    spec_doc = {
                        "schema": 1,
                        "kind": "checkpoint",
                        "project_id": project_id,
                        "project": project_meta or {},
                        "version": int(version),
                        "label": f"v{int(version):04d}",
                        "step": int(step),
                        "filename": remote_name,
                        "mega_file_id": uploaded["id"],
                        "mega_folder_id": folders["root"],
                        "sha256": checksum,
                        "size_bytes": local_path.stat().st_size,
                        "uploaded_at": now,
                        "specs": specs or {},
                        "has_calibration": bool(calibration),
                        "keep_versions": retention,
                        "pruned_versions": pruned,
                    }
                    spec_name = f"v{int(version):04d}_step-{int(step):09d}_specs.json"
                    self._upload_json(client, folders["specs"], spec_name, spec_doc)
                    if calibration:
                        cal_doc = {
                            "schema": 1,
                            "project_id": project_id,
                            "version": int(version),
                            "step": int(step),
                            "saved_at": now,
                            **calibration,
                        }
                        self._upload_json(client, folders["calibration"], f"v{int(version):04d}_calibration.json", cal_doc)
                    self._upload_json(client, folders["specs"], f"project_meta_v{int(version):04d}.json", {
                        "project_id": project_id,
                        "latest_version": int(version),
                        "latest_step": int(step),
                        "latest_filename": remote_name,
                        "latest_sha256": checksum,
                        "updated_at": now,
                        "keep_versions": retention,
                        "project": project_meta or {},
                        "specs": specs or {},
                    })
                    quota = None
                    try:
                        quota = client.get_storage_space()
                    except Exception:
                        pass
                    return spec_doc, now, remote_name, quota

                spec_doc, now, remote_name, quota = self._run_with_relogin(_do_upload)
                with self._lock:
                    self._last_upload_at = now
                    self._last_upload_label = f"{project_id}/{remote_name}"
                    self._last_error = None
                    if quota is not None:
                        self._storage = quota
                return spec_doc
            except Exception as exc:
                err_txt = self._scrub(str(exc))
                with self._lock:
                    self._last_error = err_txt
                raise MegaError(err_txt) from None
            finally:
                self.remove_pending_path(local_path)

    def upload_final_model(
        self,
        project_id: str,
        local_path: Path,
        *,
        model_info: dict[str, Any],
        specs: dict[str, Any] | None = None,
        calibration: dict[str, Any] | None = None,
        project_meta: dict[str, Any] | None = None,
    ) -> dict[str, Any]:
        """Upload final exported .safetensors model + specs JSON to /<root>/project-<id>/final/."""
        _validate_upload_path(local_path)
        if not local_path.is_file():
            raise FileNotFoundError(f"Final model missing: {local_path}")
        checksum = _sha256_file(local_path)
        with self._op_lock:
            try:
                def _do_final(client: MegaClient):
                    folders, _tree = self._project_folders(project_id)
                    uploaded = client.upload_file(local_path, folders["final"], remote_name=local_path.name)
                    now = time.time()
                    spec_doc = {
                        "schema": 1,
                        "kind": "final_model",
                        "project_id": project_id,
                        "project": project_meta or {},
                        "model_id": model_info.get("id"),
                        "name": local_path.name,
                        "step": int(model_info.get("step", 0)),
                        "image_size": int(model_info.get("image_size", 0)),
                        "size_bytes": local_path.stat().st_size,
                        "sha256": checksum,
                        "mega_file_id": uploaded["id"],
                        "uploaded_at": now,
                        "specs": specs or {},
                    }
                    self._upload_json(client, folders["specs"], f"{local_path.stem}_final_specs.json", spec_doc)
                    if calibration:
                        self._upload_json(client, folders["calibration"], f"final_s{int(model_info.get('step', 0))}_calibration.json", {
                            "schema": 1, "project_id": project_id, "step": int(model_info.get("step", 0)),
                            "saved_at": now, **calibration,
                        })
                    quota = None
                    try:
                        quota = client.get_storage_space()
                    except Exception:
                        pass
                    return spec_doc, now, quota

                spec_doc, now, quota = self._run_with_relogin(_do_final)
                with self._lock:
                    self._last_upload_at = now
                    self._last_upload_label = f"{project_id}/final/{local_path.name}"
                    self._last_error = None
                    if quota is not None:
                        self._storage = quota
                return spec_doc
            except Exception as exc:
                err_txt = self._scrub(str(exc))
                with self._lock:
                    self._last_error = err_txt
                raise MegaError(err_txt) from None

    def upload_training_log(self, project_id: str, local_path: Path, *, remote_name: str | None = None) -> dict[str, Any]:
        """Permanently archive a training log (.log/.txt/.json) under /<root>/project-<id>/logs/."""
        _validate_upload_path(local_path, category="log")
        if not local_path.is_file():
            raise FileNotFoundError(f"Log file missing: {local_path}")
        with self._op_lock:
            def _do_log(client: MegaClient):
                folders, _tree = self._project_folders(project_id)
                return client.upload_file(local_path, folders["logs"], remote_name=remote_name or local_path.name, category="log")
            return self._run_with_relogin(_do_log)

    def upload_graph_image(self, project_id: str, local_path: Path, *, remote_name: str | None = None) -> dict[str, Any]:
        """Permanently archive a generated graph/scorecard PNG under /<root>/project-<id>/graphs/ (blocks raw datasets)."""
        _validate_upload_path(local_path, category="graph")
        if not local_path.is_file():
            raise FileNotFoundError(f"Graph PNG missing: {local_path}")
        with self._op_lock:
            def _do_graph(client: MegaClient):
                folders, _tree = self._project_folders(project_id)
                return client.upload_file(local_path, folders["graphs"], remote_name=remote_name or local_path.name, category="graph")
            return self._run_with_relogin(_do_graph)

    def upload_metrics_bundle(
        self,
        project_id: str,
        *,
        tag: str,
        train_dir: Path,
        log_path: Path | None = None,
        graph_paths: list[Path] | None = None,
        specs: dict[str, Any] | None = None,
        max_log_bytes: int = 5 * 1024 * 1024,
    ) -> dict[str, Any]:
        """Permanently archive training logs, metrics JSON, history, results & graph PNGs (never auto-deleted)."""
        safe_tag = re.sub(r"[^A-Za-z0-9._-]", "_", tag).strip("_") or f"s{int(time.time())}"
        uploaded_files: dict[str, list[str]] = {"logs": [], "specs": [], "graphs": []}
        with self._op_lock:
            def _do_bundle(client: MegaClient):
                folders, _tree = self._project_folders(project_id)
                # Permanent metrics / history / results JSONs
                metrics_payload: dict[str, Any] = {
                    "schema": 1,
                    "kind": "metrics_bundle",
                    "tag": safe_tag,
                    "project_id": project_id,
                    "archived_at": time.time(),
                    "specs": specs or {},
                    "stats": read_json(train_dir / "stats.json", {}) or {},
                    "results": read_json(train_dir / "eval" / "results.json", {}) or {},
                    "post_test_report": read_json(train_dir / "eval" / "post_test_report.json", {}) or {},
                    "history": read_json(train_dir / "eval" / "history.json", {}) or {},
                }
                mname = f"metrics_{safe_tag}.json"
                self._upload_json(client, folders["specs"], mname, metrics_payload)
                uploaded_files["specs"].append(mname)

                # Permanent training log snapshot (capped to last max_log_bytes to protect 20 GB quota)
                if log_path is not None and log_path.is_file():
                    self.tmp_dir.mkdir(parents=True, exist_ok=True)
                    snap_log = self.tmp_dir / f".log-{secrets.token_hex(6)}.log"
                    try:
                        size = log_path.stat().st_size
                        with log_path.open("rb") as src_fh:
                            if size > max_log_bytes:
                                src_fh.seek(size - max_log_bytes)
                                # Align to next newline to avoid slicing mid-UTF-8 char or line.
                                src_fh.readline()
                            raw_text = src_fh.read().decode("utf-8", errors="replace")
                        scrubbed = "\n".join(self._scrub(ln) for ln in raw_text.splitlines())
                        snap_log.write_text(scrubbed + ("\n" if scrubbed else ""), encoding="utf-8")
                        lname = f"train_{safe_tag}.log"
                        client.upload_file(snap_log, folders["logs"], remote_name=lname, category="log")
                        uploaded_files["logs"].append(lname)
                    finally:
                        snap_log.unlink(missing_ok=True)

                # Permanent generated graph PNGs only (strictly rejects dataset folders)
                for gp in graph_paths or []:
                    gp_path = Path(gp)
                    if not gp_path.is_file():
                        continue
                    _validate_upload_path(gp_path, category="graph")
                    gname = f"{safe_tag}_{gp_path.name}"
                    client.upload_file(gp_path, folders["graphs"], remote_name=gname, category="graph")
                    uploaded_files["graphs"].append(gname)

                quota = None
                try:
                    quota = client.get_storage_space()
                except Exception:
                    pass
                return uploaded_files, quota

            res_files, quota = self._run_with_relogin(_do_bundle)
            with self._lock:
                if quota is not None:
                    self._storage = quota
            return res_files

    def upload_session_handoff(self, project_id: str | None, handoff: dict[str, Any]) -> dict[str, Any]:
        """Store Kaggle session status / handoff beacon JSON in MEGA specs/ and calibration/."""
        with self._op_lock:
            def _do_handoff(client: MegaClient):
                if project_id:
                    folders, _tree = self._project_folders(project_id)
                    target = folders["specs"]
                else:
                    target, _tree = client.ensure_folder_path([self._folder_name, "session_logs"])
                stamp = time.strftime("%Y%m%d_%H%M%S", time.gmtime())
                return self._upload_json(client, target, f"session_handoff_{stamp}.json", handoff)

            return self._run_with_relogin(_do_handoff)

    def _collect_project_versions(
        self,
        client: MegaClient,
        tree: dict[str, dict[str, Any]],
        proj_folder_id: str,
        project_id: str,
    ) -> tuple[list[dict[str, Any]], dict[str, dict[str, Any]], dict[str, dict[str, Any]]]:
        models_dir = client.find_child(tree, proj_folder_id, "models", node_type=1)
        specs_dir = client.find_child(tree, proj_folder_id, "specs", node_type=1)
        cal_dir = client.find_child(tree, proj_folder_id, "calibration", node_type=1)

        specs_by_version: dict[int, dict[str, Any]] = {}
        latest_meta: dict[str, Any] = {}
        if specs_dir:
            spec_nodes = [
                n for n in tree.values()
                if n["parent"] == specs_dir["id"] and n["type"] == 0 and n["name"].endswith(".json")
            ]
            spec_nodes.sort(key=lambda r: (r["ts"], r["name"]), reverse=True)
            idx_node = next((sn for sn in spec_nodes if sn["name"] == "index.json"), None)
            idx_doc = client.download_json(idx_node) if idx_node else None
            if isinstance(idx_doc, dict) and isinstance(idx_doc.get("versions"), dict):
                for v_str, sdoc in idx_doc["versions"].items():
                    if str(v_str).isdigit() and isinstance(sdoc, dict):
                        specs_by_version[int(v_str)] = sdoc
                latest_meta = idx_doc.get("latest_meta") or {}
            else:
                for sn in spec_nodes:
                    if sn["name"].startswith("v") and sn["name"].endswith("_specs.json"):
                        m = re.match(r"^v(\d+)_", sn["name"])
                        if m:
                            vnum = int(m.group(1))
                            if vnum not in specs_by_version:
                                doc = client.download_json(sn)
                                if doc:
                                    specs_by_version[vnum] = doc
                    elif sn["name"].startswith("project_meta_v") and not latest_meta:
                        doc = client.download_json(sn)
                        if doc:
                            latest_meta = doc

        cal_by_version: dict[int, dict[str, Any]] = {}
        if cal_dir:
            for cn in tree.values():
                if cn["parent"] == cal_dir["id"] and cn["type"] == 0:
                    m = re.match(r"^v(\d+)_calibration\.json$", cn["name"])
                    if m:
                        cal_by_version[int(m.group(1))] = cn

        versions: list[dict[str, Any]] = []
        if models_dir:
            for mn in tree.values():
                if mn["parent"] != models_dir["id"] or mn["type"] != 0:
                    continue
                m = VERSION_RE.match(mn["name"])
                if not m:
                    continue
                vnum = int(m.group(1))
                step = int(m.group(2))
                sp_doc = specs_by_version.get(vnum, {})
                versions.append({
                    "mega_file_id": mn["id"],
                    "node": mn,
                    "name": mn["name"],
                    "project_id": project_id,
                    "version": vnum,
                    "label": f"v{vnum:04d}",
                    "step": step,
                    "sha256": sp_doc.get("sha256"),
                    "size_bytes": int(mn.get("size") or sp_doc.get("size_bytes") or 0),
                    "uploaded_at": sp_doc.get("uploaded_at") or mn.get("ts"),
                    "specs": sp_doc.get("specs") or {},
                    "project_meta": sp_doc.get("project") or latest_meta.get("project") or {},
                    "calibration_node": cal_by_version.get(vnum),
                })
        versions.sort(key=lambda r: (r["version"], r["step"], r["uploaded_at"] or 0), reverse=True)
        return versions, specs_by_version, cal_by_version

    def list_versions(self, project_id: str) -> list[dict[str, Any]]:
        with self._op_lock:
            def _do_list(client: MegaClient):
                tree = client.fetch_nodes()
                root = client.find_child(tree, client.root_id or "", self._folder_name, node_type=1)
                if not root:
                    return []
                proj = client.find_child(tree, root["id"], f"{PROJECT_PREFIX}{project_id}", node_type=1)
                if not proj:
                    return []
                versions, _specs, _cals = self._collect_project_versions(client, tree, proj["id"], project_id)
                return [
                    {k: v for k, v in row.items() if k not in ("node", "calibration_node")}
                    for row in versions
                ]
            return self._run_with_relogin(_do_list)

    def scan_remote_projects(self) -> list[dict[str, Any]]:
        """Discover every saved project-* folder in MEGA root (even on a completely blank restart)."""
        with self._op_lock:
            def _do_scan(client: MegaClient):
                tree = client.fetch_nodes()
                root = client.find_child(tree, client.root_id or "", self._folder_name, node_type=1)
                if not root:
                    return []
                discovered: list[dict[str, Any]] = []
                for node in tree.values():
                    if node["parent"] != root["id"] or node["type"] != 1:
                        continue
                    if not node["name"].startswith(PROJECT_PREFIX):
                        continue
                    pid = node["name"][len(PROJECT_PREFIX):]
                    if not re.fullmatch(r"[a-z0-9-]+", pid):
                        continue
                    versions, specs_map, _cal_map = self._collect_project_versions(client, tree, node["id"], pid)
                    newest = versions[0] if versions else None
                    pmeta = dict((newest or {}).get("project_meta") or {})
                    if not pmeta and specs_map:
                        first_sp = specs_map[max(specs_map)]
                        pmeta = dict(first_sp.get("project") or {})
                    discovered.append({
                        "id": pid,
                        "name": pmeta.get("name") or pid,
                        "image_size": int(pmeta.get("image_size") or 256),
                        "arch_preset": str(pmeta.get("arch_preset") or "t4_dit_v2"),
                        "loss_type": str(pmeta.get("loss_type") or "sc_hfr_latent"),
                        "model_config": dict(pmeta.get("model_config") or {}),
                        "mega_folder_id": node["id"],
                        "latest_version": newest["version"] if newest else 0,
                        "latest_step": newest["step"] if newest else 0,
                        "latest_specs": (newest or {}).get("specs") or {},
                        "updated_at": float((newest or {}).get("uploaded_at") or node.get("ts") or time.time()),
                        "versions": [
                            {k: v for k, v in row.items() if k not in ("node", "calibration_node")}
                            for row in versions
                        ],
                    })
                discovered.sort(key=lambda r: (r["updated_at"], r["latest_step"]), reverse=True)
                return discovered
            return self._run_with_relogin(_do_scan)

    def restore_latest_version(
        self,
        project_id: str,
        dest_dir: Path,
        *,
        calibration_dest: Path | None = None,
    ) -> dict[str, Any] | None:
        """Download highest valid checkpoint from MEGA (verifying MAC + SHA-256) and its calibration JSON."""
        with self._op_lock:
            def _do_restore(client: MegaClient):
                tree = client.fetch_nodes()
                root = client.find_child(tree, client.root_id or "", self._folder_name, node_type=1)
                if not root:
                    return None
                proj = client.find_child(tree, root["id"], f"{PROJECT_PREFIX}{project_id}", node_type=1)
                if not proj:
                    return None
                versions, _specs, _cals = self._collect_project_versions(client, tree, proj["id"], project_id)
                if not versions:
                    return None
                dest_dir.mkdir(parents=True, exist_ok=True)
                for item in versions:
                    name = item["name"]
                    out = dest_dir / name
                    try:
                        dl_info = client.download_file(item["node"], out, expected_sha256=item.get("sha256"))
                        step_name = dest_dir / f"step-{item['step']:09d}.pt"
                        if step_name.exists() and _sha256_file(step_name) != dl_info["sha256"]:
                            raise FileExistsError(f"Local checkpoint {step_name.name} differs from MEGA version {name}.")
                        if not step_name.exists():
                            try:
                                os.link(out, step_name)
                            except OSError:
                                shutil.copyfile(out, step_name)
                        last_pt = dest_dir / "last.pt"
                        last_tmp = dest_dir / f".last.{secrets.token_hex(6)}.part"
                        try:
                            try:
                                os.link(out, last_tmp)
                            except OSError:
                                shutil.copyfile(out, last_tmp)
                            last_tmp.replace(last_pt)
                        finally:
                            last_tmp.unlink(missing_ok=True)
                        cal_saved = False
                        if calibration_dest is not None and item.get("calibration_node") is not None:
                            try:
                                cal_doc = client.download_json(item["calibration_node"])
                                if cal_doc:
                                    write_json(calibration_dest, cal_doc)
                                    cal_saved = True
                            except Exception:
                                pass
                        return {
                            "mega_file_id": item["mega_file_id"],
                            "name": name,
                            "version": item["version"],
                            "label": item["label"],
                            "step": item["step"],
                            "sha256": dl_info["sha256"],
                            "size_bytes": dl_info["size_bytes"],
                            "specs": item.get("specs") or {},
                            "calibration_restored": cal_saved,
                            "local_path": str(step_name),
                        }
                    except FileExistsError as exc:
                        raise MegaError(str(exc)) from exc
                    except Exception:
                        out.unlink(missing_ok=True)
                        continue
                raise MegaError("No valid MEGA checkpoint passed integrity verification.")
            return self._run_with_relogin(_do_restore)

    def public_status(self) -> dict[str, Any]:
        with self._lock:
            info = scan_mega_secrets(_use_kaggle=False)
            diag = secret_diagnostics()
            manual_active = self._manual_active_locked()
            if manual_active:
                connected = bool(
                    self._connected and self._client and self._client.sid
                    and (self._raw_email, self._raw_password, self._folder_name)
                    == (self._manual_email, self._manual_password, self._manual_folder_name)
                )
                auth_source = "manual"
                configured = True
                folder_name = self._manual_folder_name
                error = self._last_error
            else:
                current = self._matches(info)
                connected = bool(current and self._connected and self._client and self._client.sid)
                uses_manual_secret = any(
                    (info["sources"].get(k) or {}).get("source") == "manual"
                    for k in ("MEGA_EMAIL", "MEGA_PASSWORD")
                )
                auth_source = ("manual_secrets" if uses_manual_secret else "secrets") if connected else ""
                configured = info["configured"]
                folder_name = info["folder_name"]
                error = self._last_error if current else None
                if not info["configured"]:
                    missing = [k for k in ("MEGA_EMAIL", "MEGA_PASSWORD") if not info["sources"][k]["found"]]
                    if diag["kaggle_env"] and not diag["last_poll"]:
                        error = "Checking Kaggle Secrets…"
                    elif any(k in diag["failed_names"] for k in missing):
                        error = "Could not verify " + ", ".join(missing) + ". " + diag["hint"]
                    else:
                        error = "Enable " + " and ".join(missing) + " in Kaggle Secrets for this notebook."
            return {
                "provider": "mega",
                "configured": configured,
                "connected": connected,
                "connecting": self._connecting,
                "auth_source": auth_source,
                "manual_active": manual_active,
                "email": self._masked_email if connected else "",
                "folder_name": folder_name,
                "storage": dict(self._storage) if connected else {},
                "no_raw_data_policy": True,
                "keep_versions": self._keep_versions,
                "pending_uploads": len(self._pending_paths),
                "permanent_folders": list(PERMANENT_SUBFOLDERS),
                "secrets": info["sources"],
                "secret_diag": diag,
                "connected_at": self._connected_at if connected else None,
                "last_upload_at": self._last_upload_at,
                "last_upload_label": self._last_upload_label,
                "error": error,
            }
