import gc
import hashlib
import random
import sqlite3
import time
from pathlib import Path

import torch
from safetensors.torch import load_file, save_file

from src.core import check_space, digest, read, workspace, write
from src.data.catalog import selected_records
from src.data.encoding import Captioner, Encoder, caption_ok
from src.data.sources import Dedup, clean, fingerprint, records


class Progress:
    def __init__(self, folder: Path, ids: list[str]):
        self.folder = folder
        self.state = dict(datasets=ids, stages={}, error=None)
        self.last = 0.0

    def update(self, stage: str, done: int, total: int = 0, **extra) -> None:
        now = time.monotonic()
        if self.state.get("stage") != stage:
            self.start, self.offset, self.last = now, done, 0
        if (self.folder / "stop").exists():
            raise InterruptedError("Preparation stopped. Prepare again to resume.")
        if done != total and now - self.last < 0.6:
            return
        self.last = now
        eta = round((total-done)*(now-self.start)/(done-self.offset)) if total and done > self.offset else None
        progress = dict(done=done, total=total, eta=eta)
        self.state["stages"][stage] = progress
        self.state.update(stage=stage, **progress, **extra)
        write(self.folder / "status.json", self.state)
        print(stage, done, "/", total or "?", flush=True)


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
    for file, member in stream:
        n += 1
        db.execute("INSERT OR IGNORE INTO items(id,path,member) VALUES(?,?,?)", (n, file, member))
        if n % 256 == 0:
            db.commit()
            check_space(c)
            p.update("loading", n, target)
        if n == target:
            break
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


def cleaning(db: sqlite3.Connection, c: dict, p: Progress, n: int) -> None:
    seen = Dedup(c["data"]["near_bits"])
    (p.folder / "images").mkdir(exist_ok=True)
    p.update("cleaning", 0, n)
    for i, file, member, bits, rgb, reason in db.execute(
            "SELECT id,path,member,bits,rgb,reason FROM items ORDER BY id"):
        path = picture(p.folder, i)
        if bits and path.is_file():
            seen.duplicate(int(bits), rgb)
        elif bits or reason is None:
            if i % 64 == 1:
                check_space(c)
            im = clean(file, member, c["data"])
            if isinstance(im, str):
                db.execute("UPDATE items SET reason=? WHERE id=?", (im, i))
            else:
                code, rgb = fingerprint(im)
                if seen.duplicate(code, rgb):
                    db.execute("UPDATE items SET reason='duplicate' WHERE id=?", (i,))
                else:
                    tmp = path.with_suffix(".part")
                    im.save(tmp, format="PNG", compress_level=1)
                    tmp.replace(path)
                    h = hashlib.sha256(im.tobytes()).hexdigest()
                    db.execute("UPDATE items SET bits=?,rgb=?,hash=? WHERE id=?", (str(code), rgb, h, i))
            db.commit()
        p.update("cleaning", i, n)


def captioning(db: sqlite3.Connection, c: dict, p: Progress) -> None:
    todo = [i for i, in db.execute("SELECT id FROM items WHERE reason IS NULL AND caption IS NULL ORDER BY id")]
    total = db.execute("SELECT count(*) FROM items WHERE bits IS NOT NULL").fetchone()[0]
    if total < 2:
        raise ValueError("Need at least two unique usable images after cleaning.")
    done = total-len(todo)
    p.update("captioning", done, total)
    if not todo:
        return
    model = Captioner(c)
    batch = c["data"]["caption_batch"]
    for j in range(0, len(todo), batch):
        group = todo[j:j+batch]
        texts = model([picture(p.folder, i) for i in group])
        for i, text in zip(group, texts, strict=True):
            db.execute("UPDATE items SET caption=?,reason=? WHERE id=?",
                       (text, None if caption_ok(text) else "bad_caption", i))
        db.commit()
        done += len(group)
        p.update("captioning", done, total)
    print("Captions recovered by retry:", getattr(model, "recovered", 0), flush=True)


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


def encoding(db: sqlite3.Connection, c: dict, p: Progress, n: int) -> None:
    rows = db.execute("SELECT id,caption,hash FROM items WHERE reason IS NULL ORDER BY id").fetchall()
    count = len(rows)
    if count < max(2, c["train"]["overfit"] + 1):
        raise ValueError("Too few accepted captions for this profile. Add more varied images.")
    rejects = dict(db.execute("SELECT reason,count(*) FROM items WHERE reason IS NOT NULL GROUP BY reason"))
    if count + sum(rejects.values()) != n or not all(text and h for _, text, h in rows):
        raise ValueError("Incomplete preparation records.")
    preview = random.Random(42).sample(rows, min(count, 50))
    write(p.folder / "preview.json", [[i, text] for i, text, _ in preview])
    model, shards, encoded = None, {}, 0
    step = c["data"]["shard"]
    p.update("encoding", 0, count)
    for offset in range(0, count, step):
        group = rows[offset:offset+step]
        file = p.folder / f"{offset:09}-{digest(group)}.safetensors"
        if not valid(file, len(group), c):
            check_space(c)
            if model is None:
                model = Encoder(c)
            x = model([picture(p.folder, i) for i, _, _ in group], [s for _, s, _ in group])
            tmp = file.with_suffix(".part")
            save_file(x, tmp)
            if not valid(tmp, len(group), c):
                raise ValueError("Invalid shapes or non-finite VAE latents.")
            tmp.replace(file)
        shards[file.name] = file.stat().st_size
        encoded += len(group)
        p.update("encoding", encoded, count)
    training = c["train"]["overfit"] or count - max(1, round(count * c["train"]["validation_fraction"]))
    manifest = dict(datasets=p.state["datasets"], loaded=n, kept=count, rejected=n-count,
                    train=training, validation=count-training,
                    reasons=rejects, captioned=count, encoded=encoded, shards=shards,
                    fingerprint=digest(rows))
    write(p.folder / "manifest.json", manifest)
    write(p.folder / "pairs.json", [[i, s] for i, s, _ in rows])
    p.update("ready", count, count, counts={k: v for k, v in manifest.items() if k != "shards"})


def prepare(c: dict, ids: list[str]) -> None:
    ids = sorted(set(ids))
    folder = workspace(c, ids)
    folder.mkdir(parents=True, exist_ok=True)
    p = Progress(folder, ids)
    db = sqlite3.connect(folder / "index.sqlite")
    try:
        n = index(db, c, p)
        cleaning(db, c, p, n)
        captioning(db, c, p)
        gc.collect()
        torch.cuda.empty_cache()
        encoding(db, c, p, n)
    except Exception as e:
        p.state.update(stage="failed", error=str(e), done=0, total=0, eta=None)
        write(folder / "status.json", p.state)
        raise
    finally:
        db.close()
