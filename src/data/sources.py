import io
import os
import re
import stat
import threading
import zipfile
import zlib
from concurrent.futures import ThreadPoolExecutor
from functools import lru_cache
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
                    if not info.is_dir() and Path(info.filename).suffix.lower() in EXT:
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


@lru_cache(maxsize=2)
def opened(file: str) -> zipfile.ZipFile:
    return zipfile.ZipFile(file)


def clean(file: str, member: int, d: dict) -> Image.Image | str:
    limit = d["max_file_mb"] * 2**20
    try:
        if member >= 0:
            # A cold ZIP cache miss can parse a million entries. Only do it once.
            with _zip_lock:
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
            ImageOps.exif_transpose(im, in_place=True)
            return ImageOps.fit(im if im.mode == "RGB" else im.convert("RGB"),
                                (d["size"],) * 2, method=Image.Resampling.LANCZOS)
    except (OSError, ValueError, SyntaxError, EOFError, zlib.error, IndexError,
            NotImplementedError, zipfile.BadZipFile, Image.DecompressionBombError):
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
