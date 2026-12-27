import gc
import hashlib
import json
import random
import sqlite3
import time
from concurrent.futures import FIRST_COMPLETED, ThreadPoolExecutor, wait
from contextlib import closing
from itertools import islice
from pathlib import Path

import torch
from safetensors.torch import load_file, save_file

from PIL import Image

from src.core import check_space, cpu_count, digest, read, workspace, write
from src.data.catalog import selected_records
from src.data.encoding import Captioner, Encoder, caption_ok, load_image, lookahead
from src.data.sources import Dedup, clean, fingerprint, opened, records


class Progress:
    def __init__(self, folder: Path, ids: list[str]):
        self.folder = folder
        self.state = dict(datasets=ids, stages={}, error=None, cpus=cpu_count())
        self.last = 0.0

    def check_stop(self) -> None:
        if (self.folder / "stop").exists():
            raise InterruptedError("Preparation stopped. Prepare again to resume.")

    def update(self, stage: str, done: int, total: int = 0, **extra) -> None:
        self.check_stop()
        now = time.monotonic()
        if self.state.get("stage") != stage:
            self.start, self.offset, self.last = now, done, 0
            self.cpu_start = time.process_time()
            self.last_log = None
        if done != total and now - self.last < 0.6:
            return
        self.last = now
        eta = round((total-done)*(now-self.start)/(done-self.offset)) if total and done > self.offset else None
        rate = round((done-self.offset) / max(now-self.start, 0.001), 2)
        cores = round((time.process_time()-self.cpu_start)/(now-self.start), 2) if now-self.start > .2 else None
        progress = dict(done=done, total=total, eta=eta, rate=rate, avg_cores=cores,
                        workers=extra.pop("workers", self.state["stages"].get(stage, {}).get("workers")))
        self.state["stages"][stage] = progress
        self.state.update(stage=stage, **progress, **extra)
        write(self.folder / "status.json", self.state)
        if self.last_log is None or done == total or now - self.last_log >= 30:
            print(stage, done, "/", total or "?", flush=True)
            self.last_log = now


def status(c: dict, ids: list[str]) -> dict:
    folder = workspace(c, ids)
    state = read(folder / "status.json", dict(stage="not_started", done=0, total=0,
                                              eta=None, error=None, datasets=ids, stages={}))
    if state["stage"] == "ready":
        m = read(folder / "manifest.json", {})
        if not (m and m["datasets"] == ids and m["encoded"] == m["captioned"] == m["kept"] > 1
                and m["kept"] > c["train"]["overfit"] and (folder / "pairs.json").exists()
                and m["shards"] and (folder / "preview.json").exists()
                and all((folder / f).is_file() and (folder / f).stat().st_size == size
                        for f, size in m["shards"].items())):
            state.update(stage="failed", error="Incomplete cache. Prepare again to repair.")
        elif "counts" in state:
            count = m["kept"]
            training = c["train"]["overfit"] or count - max(1, round(count * c["train"]["validation_fraction"]))
            state["counts"].update(train=training, validation=count-training)
    return state


def index(db: sqlite3.Connection, c: dict, p: Progress) -> int:
    d = c["data"]
    db.execute("""CREATE TABLE IF NOT EXISTS items (
        id INTEGER PRIMARY KEY, path TEXT, member INTEGER, reason TEXT, bits TEXT, rgb BLOB,
        hash TEXT, caption TEXT)""")
    db.execute("CREATE TABLE IF NOT EXISTS finished(n INTEGER)")
    row = db.execute("SELECT n FROM finished").fetchone()
    if row:
        p.update("loading", row[0], row[0])
        return row[0]
    n = 0
    p.update("loading", 0)
    subset = d.get("subset")
    target = subset["count"] if subset else d["limit"]
    if subset:
        stream = selected_records(c, p.folder)
    else:
        stream = (item for name in p.state["datasets"]
                  for item in records(name, Path(c["paths"]["input"]), p.folder / digest(name), d))
    pending = []
    for file, member in stream:
        n += 1
        pending.append((n, file, member))
        if len(pending) == 2048:
            db.executemany("INSERT OR IGNORE INTO items(id,path,member) VALUES(?,?,?)", pending)
            pending.clear()
            db.commit()
            check_space(c)
            p.update("loading", n, target)
        if n == target:
            break
    db.executemany("INSERT OR IGNORE INTO items(id,path,member) VALUES(?,?,?)", pending)
    if subset and n != target:
        raise ValueError("Selection changed. Scan and confirm again.")
    if not n:
        raise ValueError("No supported images found in the selection.")
    db.execute("INSERT INTO finished VALUES(?)", (n,))
    db.commit()
    p.update("loading", n, n)
    return n


def picture(folder: Path, i: int) -> Path:
    return folder / "images" / f"{i}.png"


def decode(row, folder, settings):
    i, file, member, bits, rgb, reason = row
    if bits and picture(folder, i).is_file():
        return None
    if not bits and reason:
        return None
    im = clean(file, member, settings)
    if isinstance(im, str):
        return im
    return im, *fingerprint(im)


def store_crop(im, path):
    im.info.clear()
    tmp = path.with_suffix(".part")
    try:
        im.save(tmp, format="PNG", compress_level=1, optimize=False)
        tmp.replace(path)
    except BaseException:
        tmp.unlink(missing_ok=True)
        raise
    return hashlib.sha256(im.tobytes()).hexdigest()


def load_or_repair_crop(i: int, orig_path: str, member: int, folder: Path, settings: dict) -> tuple[Image.Image | None, str | None, str | None]:
    """Load a cached crop PNG, or rebuild it cleanly if legacy metadata/corruption fails."""
    path = picture(folder, i)
    expected = (settings["size"], settings["size"])
    try:
        im = load_image(path)
        if im.size != expected:
            raise ValueError(f"Unexpected crop size {im.size}")
        return im, None, None
    except (OSError, ValueError, SyntaxError, EOFError, Image.DecompressionBombError):
        rebuilt = clean(orig_path, member, settings)
        if isinstance(rebuilt, str):
            return None, rebuilt, None
        digest_hex = store_crop(rebuilt, path)
        return rebuilt, None, digest_hex


def cleaning(db: sqlite3.Connection, c: dict, p: Progress, n: int) -> None:
    seen = Dedup(c["data"]["near_bits"])
    (p.folder / "images").mkdir(exist_ok=True)
    workers = min(cpu_count(), c["performance"]["clean_workers"] or 8, n)
    p.update("cleaning", 0, n, workers=workers)
    # Only the coordinator touches SQLite or decides which duplicate wins.
    # Never submit a whole dataset to an executor. At most 64 crops are live.
    with ThreadPoolExecutor(workers) as pool:
        last = 0
        while last < n:
            check_space(c)
            rows = db.execute("SELECT id,path,member,bits,rgb,reason FROM items "
                              "WHERE id>? ORDER BY id LIMIT 64", (last,)).fetchall()
            if not rows:
                raise ValueError("Incomplete image index. Rebuild the selection.")
            results = [pool.submit(decode, row, p.folder, c["data"]) for row in rows]
            saving, rejected = [], []
            for (i, _, _, bits, rgb, _), future in zip(rows, results):
                result = future.result()
                if result is None:
                    if bits:
                        seen.duplicate(int(bits), rgb, accepted=True)
                    continue
                if isinstance(result, str):
                    rejected.append((result, i))
                    continue
                im, code, color = result
                if seen.duplicate(code, color):
                    rejected.append(("duplicate", i))
                else:
                    saving.append((str(code), color, pool.submit(store_crop, im, picture(p.folder, i)), i))
            with db:
                db.executemany("UPDATE items SET bits=?,rgb=?,hash=? WHERE id=?",
                               ((code, color, job.result(), i) for code, color, job, i in saving))
                db.executemany("UPDATE items SET reason=?,bits=NULL,rgb=NULL,hash=NULL,caption=NULL WHERE id=?",
                               rejected)
            last = rows[-1][0]
            p.update("cleaning", last, n)


def gpu_count(c):
    return min(c["performance"]["prep_gpus"], torch.cuda.device_count())


def gpu_jobs(c, factory, jobs, process, check_stop=None):
    """Keep one model and at most one active task per GPU. Results carry their own IDs."""
    stream = iter(jobs)
    devices = gpu_count(c)
    initial = list(islice(stream, max(1, devices)))
    if not initial:
        return
    if not devices:  # Allows offline pipeline tests with injected CPU models.
        model = factory(c)
        try:
            yield process(model, initial[0])
            for job in stream:
                if check_stop:
                    check_stop()
                yield process(model, job)
        finally:
            del model
        return

    # Load serially. Model loaders may temporarily change the process default dtype.
    models = []
    try:
        for device in range(len(initial)):
            with torch.cuda.device(device):
                models.append(factory(c))

        def run(device, job):
            with torch.cuda.device(device):
                return process(models[device], job)

        with ThreadPoolExecutor(len(initial)) as pool:
            pending = {pool.submit(run, i, job): i for i, job in enumerate(initial)}
            while pending:
                completed, _ = wait(pending, return_when=FIRST_COMPLETED)
                for future in completed:
                    device = pending.pop(future)
                    result = future.result()
                    if check_stop:
                        check_stop()
                    job = next(stream, None)
                    if job is not None:
                        pending[pool.submit(run, device, job)] = device
                    yield result
    finally:
        models.clear()
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()


def _check_unrecoverable_spike(corrupt_count: int, processed: int, consecutive: int) -> None:
    if consecutive >= 25 or (processed >= 20 and corrupt_count / processed > 0.2):
        raise RuntimeError(
            f"Too many unreadable crops ({corrupt_count} of {processed}). "
            "Check the mounted dataset under /kaggle/input and resume."
        )


def captioning(db: sqlite3.Connection, c: dict, p: Progress) -> None:
    todo = db.execute("SELECT count(*) FROM items WHERE reason IS NULL AND caption IS NULL").fetchone()[0]
    total = db.execute("SELECT count(*) FROM items WHERE bits IS NOT NULL").fetchone()[0]
    if total < 2:
        raise ValueError("Need at least two unique usable images after cleaning.")
    done = total - todo
    batch = c["data"]["caption_batch"]
    workers = min(gpu_count(c), todo)
    if workers:
        batch = min(batch, (todo + workers - 1) // workers)
    p.update("captioning", done, total, workers=workers)
    use_preload = hasattr(Captioner, "preload")

    def groups():
        last = 0
        while True:
            p.check_stop()
            rows = db.execute(
                "SELECT id,path,member FROM items WHERE id>? AND reason IS NULL AND caption IS NULL "
                "ORDER BY id LIMIT 2048", (last,)).fetchall()
            if not rows:
                return
            last = rows[-1][0]
            for j in range(0, len(rows), batch):
                yield rows[j:j+batch]

    def load(rows):
        if not use_preload:
            return rows, [picture(p.folder, i) for i, _, _ in rows], [], []
        items, images, repaired, bad = [], [], [], []
        for i, orig_path, member in rows:
            im, reason, new_hash = load_or_repair_crop(i, orig_path, member, p.folder, c["data"])
            if reason is not None:
                bad.append((reason, i))
            else:
                if new_hash is not None:
                    repaired.append((new_hash, i))
                items.append(i)
                images.append(im)
        return [(i, "", -1) for i in items], images, repaired, bad

    def process(model, task):
        rows, images, repaired, bad = task
        if not rows:
            return [], [], 0, repaired, bad
        before = getattr(model, "recovered", 0)
        texts = model(images)
        return [i for i, _, _ in rows], texts, getattr(model, "recovered", 0) - before, repaired, bad

    recovered = repaired_total = corrupt_total = processed = consecutive_corrupt = 0
    with (closing(lookahead(groups(), load, max(1, workers))) as decoded,
          closing(gpu_jobs(c, Captioner, decoded, process, check_stop=p.check_stop)) as results):
        for group, texts, retries, repaired, bad in results:
            with db:
                if repaired:
                    db.executemany("UPDATE items SET hash=? WHERE id=?", repaired)
                if bad:
                    db.executemany(
                        "UPDATE items SET reason=?,bits=NULL,rgb=NULL,hash=NULL,caption=NULL WHERE id=?",
                        bad)
                if group:
                    db.executemany("UPDATE items SET caption=?,reason=? WHERE id=?",
                                   ((text, None if caption_ok(text) else "bad_caption", i)
                                    for i, text in zip(group, texts, strict=True)))
            repaired_total += len(repaired)
            corrupt_total += len(bad)
            processed += len(group) + len(bad)
            if group:
                consecutive_corrupt = 0
            else:
                consecutive_corrupt += len(bad)
            if bad:
                _check_unrecoverable_spike(corrupt_total, processed, consecutive_corrupt)
            recovered += retries
            done += len(group) + len(bad)
            p.update("captioning", done, total)
    remaining = db.execute("SELECT count(*) FROM items WHERE reason IS NULL AND caption IS NULL").fetchone()[0]
    if remaining:
        raise ValueError("Incomplete caption queue. Resume preparation.")
    if repaired_total:
        p.state["repaired"] = p.state.get("repaired", 0) + repaired_total
        print(f"Auto-repaired {repaired_total} crop PNG(s) with bad/legacy metadata.", flush=True)
    if corrupt_total:
        print(f"Skipped {corrupt_total} unrecoverable crop(s) during captioning.", flush=True)
    print("Captions recovered by retry:", recovered, flush=True)


def valid(file: Path, n: int, c: dict) -> bool:
    if not file.is_file():
        return False
    try:
        x = load_file(file)
        s = c["network"]["latent"]
        return (x["latent"].shape == (n, 4, s, s) and x["flip"].shape == (n,)
                and x["ids"].shape == x["short"].shape == (n, c["data"]["tokens"])
                and x["latent"].dtype == torch.float16 and x["flip"].dtype == torch.bool
                and all(x[k].dtype == torch.int32 and x[k].min() >= 0 and x[k].max() < 32128
                        for k in ("ids", "short"))
                and bool(torch.isfinite(x["latent"]).all()))
    except Exception:
        return False


def _check_crop_readable(args):
    i, folder, expected = args
    path = picture(folder, i)
    try:
        with Image.open(path) as im:
            if im.size != expected:
                return False
            im.load()
        return True
    except (OSError, ValueError, SyntaxError, EOFError, Image.DecompressionBombError):
        return False


def verify_crops_for_encoding(db: sqlite3.Connection, c: dict, p: Progress) -> None:
    """Repair legacy poisoned/missing crop PNGs before freezing pairs.json and fingerprint."""
    repaired, bad = [], []
    last = 0
    checked = corrupt_total = consecutive_corrupt = 0
    expected = (c["data"]["size"], c["data"]["size"])
    workers = min(4, cpu_count())
    with ThreadPoolExecutor(workers) as pool:
        while True:
            p.check_stop()
            rows = db.execute(
                "SELECT id,path,member FROM items WHERE id>? AND reason IS NULL ORDER BY id LIMIT 2048",
                (last,)).fetchall()
            if not rows:
                break
            last = rows[-1][0]
            ok_flags = list(pool.map(_check_crop_readable, ((i, p.folder, expected) for i, _, _ in rows)))
            for (i, orig_path, member), ok in zip(rows, ok_flags, strict=True):
                checked += 1
                if ok:
                    consecutive_corrupt = 0
                    continue
                _, reason, new_hash = load_or_repair_crop(i, orig_path, member, p.folder, c["data"])
                if reason is not None:
                    bad.append((reason, i))
                    corrupt_total += 1
                    consecutive_corrupt += 1
                    _check_unrecoverable_spike(corrupt_total, checked, consecutive_corrupt)
                elif new_hash is not None:
                    repaired.append((new_hash, i))
                    consecutive_corrupt = 0
    if repaired or bad:
        with db:
            if repaired:
                db.executemany("UPDATE items SET hash=? WHERE id=?", repaired)
                p.state["repaired"] = p.state.get("repaired", 0) + len(repaired)
                print(f"Auto-repaired {len(repaired)} crop PNG(s) before encoding.", flush=True)
            if bad:
                db.executemany(
                    "UPDATE items SET reason=?,bits=NULL,rgb=NULL,hash=NULL,caption=NULL WHERE id=?",
                    bad)
                print(f"Skipped {len(bad)} unrecoverable crop(s) before encoding.", flush=True)


def encoding(db: sqlite3.Connection, c: dict, p: Progress, n: int) -> None:
    verify_crops_for_encoding(db, c, p)
    count = db.execute("SELECT count(*) FROM items WHERE reason IS NULL").fetchone()[0]
    if count < max(2, c["train"]["overfit"] + 1):
        raise ValueError("Too few accepted captions for this profile. Add more varied images.")
    rejects = dict(db.execute("SELECT reason,count(*) FROM items WHERE reason IS NOT NULL GROUP BY reason"))
    if count + sum(rejects.values()) != n:
        raise ValueError("Incomplete preparation records.")
    sample = random.Random(42).sample(range(count), min(count, 50))
    wanted, preview = set(sample), {}
    # Match digest(rows) byte for byte so old checkpoints still resume.
    fingerprint = hashlib.sha256(b"[")
    pairs_tmp = p.folder / "pairs.part"
    offsets = []
    shards, encoded = {}, 0
    step = c["data"]["shard"]
    workers = gpu_count(c)
    p.update("encoding", 0, count, workers=workers)

    def record(file, size):
        nonlocal encoded
        shards[file.name] = file.stat().st_size
        encoded += size
        p.update("encoding", encoded, count)

    def missing():
        cursor = db.execute("SELECT id,caption,hash FROM items WHERE reason IS NULL ORDER BY id")
        for offset in range(0, count, step):
            p.check_stop()
            group = cursor.fetchmany(step)
            if not group or not all(text and h for _, text, h in group):
                raise ValueError("Incomplete preparation records.")
            for pos, (i, text, _) in enumerate(group, offset):
                if pos in wanted:
                    preview[pos] = [i, text]
            if offset:
                pairs.write(b", ")
                fingerprint.update(b", ")
            fingerprint.update(json.dumps(group).encode()[1:-1])
            data = json.dumps([[i, text] for i, text, _ in group]).encode()[1:-1]
            offsets.append((pairs.tell(), len(data)))
            pairs.write(data)
            file = p.folder / f"{offset:09}-{digest(group)}.safetensors"
            if valid(file, len(group), c):
                record(file, len(group))
                continue
            check_space(c)
            # Smoke runs can fit entirely inside one shard.
            if count <= step and workers == 2:
                mid = (count + 1) // 2
                yield file, 0, group[:mid]
                yield file, 1, group[mid:]
            else:
                yield file, 0, group

    def process(model, job):
        file, part, group = job
        x = model([picture(p.folder, i) for i, _, _ in group], [s for _, s, _ in group])
        return file, part, len(group), x

    pieces = {}
    try:
        with (pairs_tmp.open("wb") as pairs,
              closing(gpu_jobs(c, Encoder, missing(), process, check_stop=p.check_stop)) as results):
            pairs.write(b"[")
            for file, part, size, x in results:
                if count <= step and workers == 2:
                    pieces[part] = x
                    if len(pieces) < 2:
                        continue
                    x = {key: torch.cat([pieces[0][key], pieces[1][key]]) for key in x}
                    size = count
                tmp = file.with_suffix(".part")
                try:
                    save_file(x, tmp)
                    if not valid(tmp, size, c):
                        raise ValueError("Invalid shapes or non-finite VAE latents.")
                    tmp.replace(file)
                except BaseException:
                    tmp.unlink(missing_ok=True)
                    raise
                record(file, size)
            pairs.write(b"]")
    except BaseException:
        pairs_tmp.unlink(missing_ok=True)
        raise
    if encoded != count:
        raise ValueError("Incomplete encoded selection.")
    fingerprint.update(b"]")
    pairs_tmp.replace(p.folder / "pairs.json")
    write(p.folder / "preview.json", [preview[i] for i in sample])
    shards = dict(sorted(shards.items()))
    training = c["train"]["overfit"] or count - max(1, round(count * c["train"]["validation_fraction"]))
    manifest = dict(datasets=p.state["datasets"], loaded=n, kept=count, rejected=n-count,
                    train=training, validation=count-training,
                    reasons=rejects, captioned=count, encoded=encoded, shards=shards,
                    pair_offsets=offsets, fingerprint=fingerprint.hexdigest()[:20])
    if p.state.get("repaired"):
        manifest["repaired"] = p.state["repaired"]
    write(p.folder / "manifest.json", manifest)
    p.update("ready", count, count, counts={k: v for k, v in manifest.items() if k not in ("shards", "pair_offsets")})


def prepare(c: dict, ids: list[str]) -> None:
    ids = sorted(set(ids))
    folder = workspace(c, ids)
    folder.mkdir(parents=True, exist_ok=True)
    p = Progress(folder, ids)
    db = sqlite3.connect(folder / "index.sqlite")
    try:
        db.execute("PRAGMA journal_mode=WAL")
        db.execute("PRAGMA synchronous=NORMAL")
        n = index(db, c, p)
        try:
            cleaning(db, c, p, n)
        finally:
            opened.cache_clear()
        if gpu_count(c):
            torch.set_num_threads(max(1, cpu_count() // gpu_count(c)))
        captioning(db, c, p)
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
        encoding(db, c, p, n)
    except Exception as e:
        p.state.update(stage="failed", error=str(e), eta=None)
        write(folder / "status.json", p.state)
        raise
    finally:
        opened.cache_clear()
        db.close()
