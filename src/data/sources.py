import io
import os
import re
import stat
import struct
import threading
import zipfile
import zlib
from collections import OrderedDict
from concurrent.futures import ThreadPoolExecutor
from itertools import islice
from pathlib import Path
from typing import Iterator

from PIL import Image, ImageOps

from src.core import cpu_count

EXT = {".jpg", ".jpeg", ".png", ".bmp", ".webp", ".tif", ".tiff", ".gif", ".avif"}


def discover(root: Path) -> list[str]:
    result = []
    if root.is_dir():
        # Do not build a sorted list of every loose image in the input root.
        with os.scandir(root) as scan:
            mounts = sorted(Path(item.path) for item in scan
                            if item.is_dir() or item.name.lower().endswith(".zip"))
        for path in mounts:
            if path.name in ("datasets", "competitions") and path.is_dir():
                pattern = "*/*" if path.name == "datasets" else "*"
                found = sorted(p for p in path.glob(pattern) if p.is_dir())
                if found:
                    result.extend(map(str, found))
                    continue
            if path.is_dir() or path.suffix.lower() == ".zip":
                result.append(str(path))
    return result


def source(name: str, root: Path) -> Path | None:
    name = name.strip()
    if not name or "\x00" in name:
        raise ValueError(f"Choose a mounted folder or ZIP under {root}, or owner/dataset.")
    if re.fullmatch(r"[\w-]+/[\w.-]+", name) and ".." not in name:
        return None
    path = Path(name).resolve()
    if not path.is_relative_to(root.resolve()) or not (
            path.is_dir() or (path.is_file() and path.suffix.lower() == ".zip")):
        raise ValueError(f"Choose a mounted folder or ZIP under {root}, or owner/dataset.")
    return path


def hf_images(name: str, d: dict):
    from datasets import Image as HFImage, load_dataset
    ds = load_dataset(name, split=d["hf_split"])
    key = d["hf_column"]
    if key not in ds.column_names:
        raise ValueError(f"{name} needs data.hf_column set to an image column: {ds.column_names}")
    return ds.select_columns([key]).cast_column(key, HFImage(decode=False))


def image_files(path: Path) -> Iterator[Path]:
    """Bound memory to one directory at a time. Never follow nested symlinks."""
    if path.is_file():
        yield path
        return
    def fail(error):
        raise error
    for folder, dirs, files in os.walk(path, onerror=fail):
        dirs.sort()
        files.sort()
        for name in files:
            f = Path(folder) / name
            if f.suffix.lower() in EXT or f.suffix.lower() == ".zip":
                yield f


def metadata(path: Path):
    """Overlap high-latency mounted filesystem reads, preserving directory order."""
    files = image_files(path)
    workers = min(8, cpu_count())
    def inspect(block):
        return [(f, f.lstat()) for f in block]

    with ThreadPoolExecutor(workers) as pool:
        while paths := list(islice(files, workers * 64)):
            if len(paths) <= 64 or workers == 1:
                yield from inspect(paths)
                continue
            chunks = [paths[i:i+32] for i in range(0, len(paths), 32)]
            for results in pool.map(inspect, chunks):
                yield from results


def inventory(path: Path) -> Iterator[tuple[str, int, int, str]]:
    for f, info in metadata(path):
        if not stat.S_ISREG(info.st_mode):
            continue
        if f.suffix.lower() != ".zip":
            yield str(f), -1, info.st_size, str(info.st_mtime_ns)
            continue
        try:
            with zipfile.ZipFile(f) as archive:
                for i, info in enumerate(archive.infolist()):
                    parts = info.filename.replace("\\", "/").split("/")
                    if (not info.is_dir() and "__MACOSX" not in parts
                            and not parts[-1].startswith("._")
                            and Path(info.filename).suffix.lower() in EXT):
                        yield str(f), i, info.file_size, f"{info.CRC}/{info.filename}"
        except zipfile.BadZipFile as e:
            raise ValueError(f"Unreadable archive {f}. Select a valid folder or ZIP.") from e


def hf_record(value: dict, scratch: Path, i: int) -> str:
    if value.get("bytes") is not None:
        scratch.mkdir(exist_ok=True, parents=True)
        f = scratch / str(i)
        if not f.exists():
            partial = f.with_suffix(".part")
            partial.write_bytes(value["bytes"])
            partial.replace(f)
        return str(f)
    return value.get("path") or ""


def records(name: str, root: Path, scratch: Path, d: dict) -> Iterator[tuple[str, int]]:
    path = source(name, root)
    if path is None:
        for i, row in enumerate(hf_images(name, d)):
            yield hf_record(row[d["hf_column"]] or {}, scratch, i), -1
    else:
        for file, member, _, _ in inventory(path):
            yield file, member


_zip_lock = threading.Lock()
_zip_local = threading.local()
_zip_open: list[zipfile.ZipFile] = []


def _clear_zip_cache() -> None:
    with _zip_lock:
        archives = list(_zip_open)
        _zip_open.clear()
        for archive in archives:
            try:
                archive.close()
            except OSError:
                pass
        _zip_local.cache = OrderedDict()
        _zip_local.gen = getattr(_zip_local, "gen", 0) + 1
        globals()["_zip_gen"] = globals().get("_zip_gen", 0) + 1


_zip_gen = 0


def opened(file: str) -> zipfile.ZipFile:
    """Thread-local cached ZipFile handles so concurrent workers never share a file cursor."""
    gen = _zip_gen
    cache: OrderedDict[str, zipfile.ZipFile] | None = getattr(_zip_local, "cache", None)
    if cache is None or getattr(_zip_local, "gen", -1) != gen:
        cache = OrderedDict()
        _zip_local.cache = cache
        _zip_local.gen = gen
    archive = cache.get(file)
    if archive is not None and archive.fp is not None:
        cache.move_to_end(file)
        return archive
    archive = zipfile.ZipFile(file)
    cache[file] = archive
    evicted = None
    if len(cache) > 2:
        _, evicted = cache.popitem(last=False)
    with _zip_lock:
        _zip_open.append(archive)
        if evicted is not None:
            try:
                _zip_open.remove(evicted)
            except ValueError:
                pass
    if evicted is not None:
        try:
            evicted.close()
        except OSError:
            pass
    return archive


opened.cache_clear = _clear_zip_cache


def to_rgb(im: Image.Image) -> Image.Image:
    if im.mode == "RGB":
        return im
    if im.mode == "P" and "transparency" in im.info:
        return im.convert("RGBA").convert("RGB")
    return im.convert("RGB")


def clean(file: str, member: int, d: dict) -> Image.Image | str:
    limit = d["max_file_mb"] * 2**20
    try:
        if member >= 0:
            archive = opened(file)
            record = archive.infolist()[member]
            if record.file_size > limit or record.flag_bits & 1:
                return "oversize_or_locked"
            data = archive.read(record)
        else:
            path = Path(file)
            if path.stat().st_size > limit:
                return "oversize"
            data = path.read_bytes()
        with Image.open(io.BytesIO(data)) as im:
            if im.width * im.height > d["max_pixels"]:
                return "oversize"
            if min(im.size) < d["size"]:
                return "tiny"
            if max(im.size) / min(im.size) > d["max_ratio"]:
                return "aspect"
            im.load()
            try:
                ImageOps.exif_transpose(im, in_place=True)
            except (OSError, ValueError, SyntaxError, EOFError, TypeError,
                    KeyError, AttributeError, IndexError, struct.error):
                pass
            out = ImageOps.fit(to_rgb(im), (d["size"],) * 2, method=Image.Resampling.LANCZOS)
            # Strip inherited metadata (e.g. >1 MiB ICC profiles) so saved PNG crops
            # never trip PngImagePlugin.MAX_TEXT_CHUNK or write stale tRNS/APNG chunks.
            out.info.clear()
            return out
    except (OSError, ValueError, SyntaxError, EOFError, zlib.error, IndexError,
            NotImplementedError, zipfile.BadZipFile, Image.DecompressionBombError,
            struct.error, OverflowError):
        return "corrupt"


def fingerprint(im: Image.Image) -> tuple[int, bytes]:
    small = im.convert("L").resize((9, 8), Image.Resampling.LANCZOS).tobytes()
    bits = sum((small[i] > small[i+1]) << (i-i//9) for i in range(72) if i % 9 != 8)
    return bits, im.resize((4, 4), Image.Resampling.BOX).tobytes()


class Dedup:
    """Four disjoint bands guarantee a shared band at Hamming distance <= 3."""
    def __init__(self, threshold: int):
        self.threshold = threshold
        self.bands = [{} for _ in range(4)]

    def duplicate(self, bits: int, rgb: bytes, *, accepted=False) -> bool:
        buckets = [table.setdefault(bits >> (i*16) & 65535, []) for i, table in enumerate(self.bands)]
        for bucket in (() if accepted else buckets):
            for other, color in bucket:
                if (bits ^ other).bit_count() <= self.threshold and sum(
                        abs(x-y) for x, y in zip(rgb, color)) <= 6 * len(rgb):
                    return True
        record = (bits, rgb)
        for bucket in buckets:
            bucket.append(record)
        return False
