"""Pre-labeled dataset caption & metadata ingestion helpers (sidecar .txt, JSONL/CSV, COCO, ImageFolder, HF, EXIF/PNG)."""
from __future__ import annotations

import csv
import io
import json
import os
import re
import threading
import zipfile
import zlib
from collections import OrderedDict
from pathlib import Path
from typing import Any

from PIL import Image

MAX_CAPTION_CHARS = 4096
MAX_META_BYTES = 64 * 1024 * 1024
MAX_TOTAL_META_BYTES = 128 * 1024 * 1024
MAX_SIDECAR_BYTES = 64 * 1024
_IMAGE_KEYS = ("file_name", "filename", "image", "image_path", "path", "file", "name")
_TEXT_KEYS = ("caption", "captions", "text", "prompt", "description", "label", "labels", "title")
_GENERIC_DIRS = {
    "train", "val", "valid", "validation", "test", "images", "img", "imgs",
    "data", "dataset", "datasets", "train2014", "val2014", "train2017", "val2017",
    "photos", "raw", "all", "pics", "pictures", "jpeg", "jpg", "png",
}


def clean_external_caption(raw: Any) -> str | None:
    if raw is None:
        return None
    if isinstance(raw, (list, tuple)):
        for item in raw:
            cleaned = clean_external_caption(item)
            if cleaned:
                return cleaned
        return None
    if isinstance(raw, bytes):
        try:
            raw = raw.decode("utf-8", errors="ignore")
        except Exception:
            return None
    if isinstance(raw, bool) or not isinstance(raw, (str, float, int)):
        return None
    if not isinstance(raw, str):
        raw = str(raw)
    txt = " ".join(raw.replace("\x00", " ").split()).strip()
    if not txt or len(txt) < 1:
        return None
    return txt[:MAX_CAPTION_CHARS]


def detect_hf_caption_column(columns: list[str], preferred: str | None = None, label_pref: str | None = None) -> str | None:
    col_set = set(columns)
    for cand in (preferred, label_pref):
        if cand and cand in col_set:
            return cand
    if preferred or label_pref:
        raise ValueError("Configured Hugging Face caption/label column is missing. Choose a column from " + ", ".join(columns))
    low_map = {c.lower(): c for c in columns}
    for key in _TEXT_KEYS:
        if key in low_map:
            return low_map[key]
    return None


def _norm_rel(path_str: str) -> str:
    s = path_str.replace("\\", "/").strip()
    while s.startswith("./"):
        s = s[2:]
    return s.lower()


def _parse_metadata_rows(rows: list[dict[str, Any]], *, prefix: str = "") -> dict[str, str]:
    out: dict[str, str] = {}
    exact_keys: set[str] = set()
    base_map: dict[str, str] = {}
    ambiguous: set[str] = set()
    for row in rows:
        if not isinstance(row, dict):
            continue
        low = {str(k).strip().lower(): v for k, v in row.items()}
        fname = next((low[k] for k in _IMAGE_KEYS if low.get(k) not in (None, "")), None)
        text = next((low[k] for k in _TEXT_KEYS if low.get(k) not in (None, "")), None)
        if not fname or text is None:
            continue
        cap = clean_external_caption(text)
        if not cap:
            continue
        norm = _norm_rel(str(fname))
        if prefix and not norm.startswith(prefix):
            prefixed = _norm_rel(prefix + norm)
            out[prefixed] = cap
            exact_keys.add(prefixed)
        out[norm] = cap
        exact_keys.add(norm)
        base = os.path.basename(norm)
        if base in ambiguous:
            continue
        if base in base_map and base_map[base] != norm:
            ambiguous.add(base)
            # Preserve an exact root-level entry (e.g. "1.jpg") even if "sub/1.jpg" also exists.
            if base not in exact_keys:
                out.pop(base, None)
        else:
            base_map[base] = norm
            if base not in exact_keys:
                out[base] = cap
    return out


def _parse_coco_json(obj: dict[str, Any], *, prefix: str = "") -> dict[str, str]:
    images = obj.get("images")
    annots = obj.get("annotations")
    if not isinstance(images, list) or not isinstance(annots, list):
        return {}
    id_to_name: dict[Any, str] = {}
    for im in images:
        if isinstance(im, dict) and im.get("id") is not None and im.get("file_name"):
            id_to_name[im["id"]] = _norm_rel(str(im["file_name"]))
    out: dict[str, str] = {}
    exact_keys: set[str] = set()
    base_map: dict[str, str] = {}
    ambiguous: set[str] = set()
    for ann in annots:
        if not isinstance(ann, dict):
            continue
        fname = id_to_name.get(ann.get("image_id"))
        cap = clean_external_caption(ann.get("caption") or ann.get("text"))
        if not fname or not cap:
            continue
        if prefix and not fname.startswith(prefix):
            prefixed = _norm_rel(prefix + fname)
            if prefixed not in exact_keys:
                out[prefixed] = cap
                exact_keys.add(prefixed)
        if fname not in exact_keys:
            out[fname] = cap
            exact_keys.add(fname)
        base = os.path.basename(fname)
        if base in ambiguous:
            continue
        if base in base_map and base_map[base] != fname:
            ambiguous.add(base)
            if base not in exact_keys:
                out.pop(base, None)
        elif base not in exact_keys:
            base_map[base] = fname
            out[base] = cap
    return out


def _parse_jsonl_text(text: str, *, prefix: str = "") -> dict[str, str]:
    rows: list[dict[str, Any]] = []
    for line in text.splitlines():
        line = line.strip()
        if not line:
            continue
        try:
            obj = json.loads(line)
            if isinstance(obj, dict):
                rows.append(obj)
        except ValueError:
            continue
    return _parse_metadata_rows(rows, prefix=prefix)


_CSV_LIMIT_LOCK = threading.Lock()


def _parse_csv_text(text: str, *, prefix: str = "") -> dict[str, str]:
    # csv.field_size_limit is global. Limit metadata by bytes at ingestion,
    # allow long quoted fields, and restore the caller's limit on every exit.
    with _CSV_LIMIT_LOCK:
        old = csv.field_size_limit()
        try:
            csv.field_size_limit(max(old, MAX_META_BYTES))
            reader = csv.DictReader(io.StringIO(text))
            return _parse_metadata_rows(list(reader), prefix=prefix)
        except (ValueError, csv.Error):
            return {}
        finally:
            csv.field_size_limit(old)


def index_folder_captions(root: Path) -> dict[str, str]:
    """Load metadata.jsonl, metadata.csv, captions.csv, or COCO captions JSON under root (bounded size)."""
    if not root.is_dir():
        return {}
    found: dict[str, str] = {}
    total_bytes = 0
    candidates = [
        root / "metadata.jsonl",
        root / "metadata.csv",
        root / "captions.csv",
    ]
    ann_dir = root / "annotations"
    if ann_dir.is_dir():
        candidates.extend(sorted(ann_dir.glob("captions*.json")))
    candidates.extend(sorted(root.glob("captions*.json")))
    seen_paths: set[Path] = set()
    for p in candidates:
        if p in seen_paths or not p.is_file():
            continue
        seen_paths.add(p)
        try:
            sz = p.stat().st_size
            if sz > MAX_META_BYTES or total_bytes + sz > MAX_TOTAL_META_BYTES:
                continue
            total_bytes += sz
            text = p.read_text(encoding="utf-8", errors="ignore")
        except OSError:
            continue
        low_name = p.name.lower()
        if low_name.endswith(".jsonl"):
            parsed = _parse_jsonl_text(text)
        elif low_name.endswith(".csv"):
            parsed = _parse_csv_text(text)
        elif low_name.endswith(".json"):
            try:
                obj = json.loads(text)
            except ValueError:
                parsed = {}
            else:
                if isinstance(obj, dict):
                    parsed = _parse_coco_json(obj)
                elif isinstance(obj, list):
                    parsed = _parse_metadata_rows(obj)
                else:
                    parsed = {}
        else:
            parsed = {}
        for k, v in parsed.items():
            found.setdefault(k, v)
    return found


def index_zip_captions(zf: zipfile.ZipFile) -> dict[str, str]:
    """Index .txt sidecars and metadata JSONL/CSV/COCO JSON inside a ZIP archive (bounded RAM)."""
    out: dict[str, str] = {}
    total_bytes = 0
    for info in zf.infolist():
        if info.is_dir() or (info.flag_bits & 1):
            continue
        norm = _norm_rel(info.filename)
        parts = norm.split("/")
        base = parts[-1]
        if base.startswith("._") or "__macosx" in parts:
            continue
        prefix = (norm.rsplit("/", 1)[0] + "/") if "/" in norm else ""
        try:
            if norm.endswith(".txt") and info.file_size <= MAX_SIDECAR_BYTES:
                if total_bytes + info.file_size > MAX_TOTAL_META_BYTES:
                    continue
                raw = zf.read(info)
                total_bytes += len(raw)
                cap = clean_external_caption(raw)
                if cap:
                    stem_key = norm[:-4]
                    out.setdefault(f"__txt__:{stem_key}", cap)
            elif base in ("metadata.jsonl", "metadata.csv", "captions.csv") and info.file_size <= MAX_META_BYTES:
                if total_bytes + info.file_size > MAX_TOTAL_META_BYTES:
                    continue
                raw = zf.read(info)
                total_bytes += len(raw)
                txt = raw.decode("utf-8", errors="ignore")
                parsed = _parse_jsonl_text(txt, prefix=prefix) if base.endswith(".jsonl") else _parse_csv_text(txt, prefix=prefix)
                for k, v in parsed.items():
                    out.setdefault(k, v)
            elif base.startswith("captions") and base.endswith(".json") and info.file_size <= MAX_META_BYTES:
                if total_bytes + info.file_size > MAX_TOTAL_META_BYTES:
                    continue
                raw = zf.read(info)
                total_bytes += len(raw)
                obj = json.loads(raw.decode("utf-8", errors="ignore"))
                parsed = (_parse_coco_json(obj, prefix=prefix) if isinstance(obj, dict)
                          else (_parse_metadata_rows(obj, prefix=prefix) if isinstance(obj, list) else {}))
                for k, v in parsed.items():
                    out.setdefault(k, v)
        except (OSError, ValueError, zipfile.BadZipFile, zlib.error, NotImplementedError):
            continue
    return out


class SidecarDirCache:
    """Thread-safe per-directory cache of .txt sidecars built with one os.scandir per folder.

    Eliminates per-image negative FUSE stat() calls on huge flat datasets like COCO train2014.
    """

    def __init__(self, max_dirs: int = 4096):
        self._max_dirs = max(1, int(max_dirs))
        self._lock = threading.Lock()
        self._gen = 0
        self._dirs: OrderedDict[str, dict[str, str]] = OrderedDict()
        self._inflight: dict[str, threading.Event] = {}

    def lookup(self, image_path: str) -> str | None:
        parent, name = os.path.split(os.path.normpath(image_path))
        if not parent or not name:
            return None
        stem_key = os.path.normcase(os.path.splitext(name)[0])
        while True:
            with self._lock:
                table = self._dirs.get(parent)
                if table is not None:
                    self._dirs.move_to_end(parent)
                    break
                ev = self._inflight.get(parent)
                if ev is None:
                    ev = threading.Event()
                    self._inflight[parent] = ev
                    gen = self._gen
                    owner = True
                    break
                owner = False
            ev.wait()
        if table is None and owner:
            scanned: dict[str, str] = {}
            ok = False
            try:
                try:
                    with os.scandir(parent) as entries:
                        for entry in entries:
                            try:
                                en = entry.name
                                if en.lower().endswith(".txt") and entry.is_file(follow_symlinks=False):
                                    scanned[os.path.normcase(os.path.splitext(en)[0])] = en
                            except OSError:
                                continue
                except OSError:
                    scanned = {}
                ok = True
            finally:
                with self._lock:
                    if ok and self._gen == gen:
                        self._dirs[parent] = scanned
                        self._dirs.move_to_end(parent)
                        while len(self._dirs) > self._max_dirs:
                            self._dirs.popitem(last=False)
                    if self._inflight.get(parent) is ev:
                        self._inflight.pop(parent, None)
                ev.set()
            table = scanned
        exact = table.get(stem_key)
        if not exact:
            return None
        txt = Path(parent) / exact
        try:
            if txt.is_symlink() or not txt.is_file() or txt.stat().st_size > MAX_SIDECAR_BYTES:
                return None
            return clean_external_caption(txt.read_text(encoding="utf-8", errors="ignore"))
        except OSError:
            return None

    def clear(self) -> None:
        with self._lock:
            self._gen += 1
            self._dirs.clear()
            for ev in self._inflight.values():
                ev.set()
            self._inflight.clear()


def _fast_rel(image_path: str, root: Path | None, root_resolved: str | None) -> str | None:
    """Compute path relative to root via string prefix first (0 syscalls on FUSE), falling back to resolve()."""
    if root is None:
        return None
    if root_resolved:
        prefix = root_resolved if root_resolved.endswith(os.sep) else (root_resolved + os.sep)
        if image_path.startswith(prefix):
            rel = image_path[len(prefix):]
            if ".." not in re.split(r"[\\/]", rel):
                return rel
    try:
        if not root.is_dir():
            return None
        base = Path(root_resolved) if root_resolved else root.resolve()
        return str(Path(image_path).resolve().relative_to(base))
    except (ValueError, OSError):
        return None


def read_sidecar_caption(image_path: str) -> str | None:
    p = Path(image_path)
    txt = p.with_suffix(".txt")
    try:
        if txt.is_symlink() or not txt.is_file() or txt.stat().st_size > MAX_SIDECAR_BYTES:
            return None
        return clean_external_caption(txt.read_text(encoding="utf-8", errors="ignore"))
    except OSError:
        return None


def folder_label_for(root: Path | None, image_path: str, *, root_resolved: str | None = None) -> str | None:
    """Use ImageFolder parent subdir name as a fallback short label when nested inside root."""
    rel_str = _fast_rel(image_path, root, root_resolved)
    if not rel_str:
        return None
    parts = Path(rel_str).parts
    if len(parts) < 2:
        return None
    parent = parts[-2].strip()
    if not parent or parent.lower() in _GENERIC_DIRS or re.fullmatch(r"\d+", parent):
        return None
    label = re.sub(r"[_-]+", " ", parent).strip()
    return clean_external_caption(label)


def lookup_caption(
    *,
    root: Path | None,
    image_path: str,
    member: int,
    meta_map: dict[str, str],
    member_name: str | None = None,
    use_folder_labels: bool = True,
    sidecar_cache: SidecarDirCache | None = None,
    root_resolved: str | None = None,
) -> str | None:
    """Resolve an external caption/label by priority: sidecar .txt -> metadata/COCO -> ImageFolder label."""
    if member >= 0 and member_name:
        norm = _norm_rel(member_name)
        stem = norm.rsplit(".", 1)[0] if "." in norm else norm
        if (cap := meta_map.get(f"__txt__:{stem}")) is not None:
            return cap
        if (cap := meta_map.get(norm)) is not None:
            return cap
        if (cap := meta_map.get(Path(norm).name)) is not None:
            return cap
        if use_folder_labels and "/" in norm:
            parent = norm.rsplit("/", 2)[-2] if norm.count("/") >= 1 else ""
            if parent and parent.lower() not in _GENERIC_DIRS and not re.fullmatch(r"\d+", parent):
                return clean_external_caption(re.sub(r"[_-]+", " ", parent))
        return None
    cap = sidecar_cache.lookup(image_path) if sidecar_cache is not None else read_sidecar_caption(image_path)
    if cap is not None:
        return cap
    if meta_map:
        rel_str = _fast_rel(image_path, root, root_resolved)
        if rel_str and (cap := meta_map.get(_norm_rel(rel_str))) is not None:
            return cap
        base = os.path.basename(image_path).lower()
        if (cap := meta_map.get(base)) is not None:
            return cap
    if use_folder_labels:
        return folder_label_for(root, image_path, root_resolved=root_resolved)
    return None


def extract_embedded_text(im: Image.Image) -> str | None:
    """Safely extract PNG/EXIF caption text BEFORE clearing metadata (respects MAX_TEXT_CHUNK)."""
    info = getattr(im, "info", None) or {}
    for key in ("caption", "Caption", "Description", "description", "Comment", "comment"):
        val = info.get(key)
        if isinstance(val, (str, bytes)):
            if cap := clean_external_caption(val):
                return cap
    try:
        exif = im.getexif()
        for tag in (270, 37510):  # ImageDescription, UserComment
            val = exif.get(tag)
            if isinstance(val, bytes):
                if val.startswith(b"UNICODE\x00"):
                    data = val[8:]
                    encoding = "utf-16" if data.startswith((b"\xfe\xff", b"\xff\xfe")) else (
                        "utf-16-le" if data[1::2].count(0) > data[::2].count(0) else "utf-16-be")
                    val = data.decode(encoding, errors="ignore")
                elif val.startswith(b"JIS\x00\x00\x00\x00\x00"):
                    val = val[8:].decode("shift_jis", errors="ignore")
                else:
                    val = val.removeprefix(b"ASCII\x00\x00\x00").decode("utf-8", errors="ignore")
            if isinstance(val, str):
                if cap := clean_external_caption(val):
                    return cap
    except Exception:
        pass
    return None
