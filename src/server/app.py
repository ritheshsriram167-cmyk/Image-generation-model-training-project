import asyncio
import copy
import hmac
import secrets
import shutil
import subprocess
import time
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Literal

from fastapi import FastAPI, HTTPException, Request
from fastapi.responses import FileResponse, JSONResponse, RedirectResponse
from filelock import FileLock, Timeout
from pydantic import BaseModel, Field

from src.core import ROOT, read, run_dir, temp, workspace, write
from src.data.prepare import picture, status
from src.data.catalog import Catalog, make_plan
from src.data.sources import discover, source
from src.server.jobs import start_job
from src.train.kaggle_sync import credentials_available
from src.train.storage import checkpoints


class Sources(BaseModel):
    datasets: list[str] = Field(min_length=1, max_length=100)


class Selection(Sources):
    selection: str = ""


class Confirmation(Sources):
    mode: Literal["count", "percent", "all"]
    value: int = Field(ge=1, strict=True)
    versions: dict[str, str]


class Dataset(BaseModel):
    id: str = Field(min_length=1, max_length=1024)


class Prompt(BaseModel):
    prompt: str = Field(min_length=1, max_length=1000)
    seed: int = Field(ge=0, le=2**53-1)
    steps: int = Field(ge=1, le=100)
    cfg: float = Field(ge=0, le=20)


class Jobs:
    def __init__(self, c: dict):
        self.c, self.root = c, temp(c)
        self.confirmation = self.root / f"confirmed-{c['profile']}.json"
        self.plan = read(self.confirmation)
        self.ids = read(self.root / "selection.json", [])
        inputs = c["server"].get("inputs", [])
        if (self.plan and self.plan["seed"] == c["data"]["sample_seed"]
                and (not inputs or set(r["id"] for r in self.plan["sources"]).issubset(inputs))):
            self.ids = [row["id"] for row in self.plan["sources"]]
            self.c["data"]["subset"] = self.plan
        else:
            self.plan = None
            if inputs:
                self.ids = inputs
        self.confirming = False
        self.resuming = False
        self.updating = False
        self.intent = self.root / ("interrupted-" + c["profile"] + ".json")
        self.child, self.kind, self.error = None, None, None
        self.last_gpu, self.gpu = 0., None
        self.gpu_task = None
        self.ready_tag, self.ready_until = None, 0.
        self.backup_cfg, self.backup_cfg_until = None, 0.
        self.generating = False
        if self.ids:
            for path in self.run.glob("request-*.json"):
                path.unlink()

    @property
    def run(self) -> Path:
        return run_dir(self.c, self.ids)

    def invalidate_ready(self) -> None:
        self.ready_tag, self.ready_until = None, 0.

    def backup_info(self, run: Path) -> dict:
        if not self.c["backup"].get("active"):
            backup = dict(state="off")
        else:
            backup = read(run / "backup.json", {})
            if not backup or backup.get("state") == "unconfigured":
                if self.backup_cfg is None or time.monotonic() >= self.backup_cfg_until:
                    self.backup_cfg = credentials_available()
                    self.backup_cfg_until = time.monotonic() + 30
                backup["configured"] = self.backup_cfg
                if not backup.get("state"):
                    backup["state"] = "configured" if self.backup_cfg else "unconfigured"
        backup["pending"] = (run / "pending-backup.json").exists()
        return backup

    def refresh(self) -> None:
        if self.child is not None and self.child.poll() is not None:
            if self.child.returncode:
                self.error = f"{self.kind} exited with code {self.child.returncode}. See logs."
                # Clear auto-resume intent on terminal failure to prevent crash loops on restart.
                if self.kind in ("train", "prepare"):
                    self.intent.unlink(missing_ok=True)
            elif self.kind in ("train", "prepare"):
                self.intent.unlink(missing_ok=True)
            self.invalidate_ready()
            self.child, self.kind = None, None

    def stop(self, deliberate=False) -> None:
        if self.kind in ("train", "prepare"):
            if deliberate:
                self.intent.unlink(missing_ok=True)
            folder = workspace(self.c, self.ids) if self.kind == "prepare" else self.run
            (folder / "stop").touch()

    def require_idle(self, *, allow_resuming: bool = False) -> None:
        self.refresh()
        if (self.kind or self.generating or self.confirming or self.updating
                or (self.resuming and not allow_resuming)):
            raise HTTPException(409, "Another job is active.")

    def begin(self, kind: str, ids: list[str], selection: str, catalog: Catalog,
              *, allow_resuming: bool = False) -> None:
        self.require_idle(allow_resuming=allow_resuming)
        if not self.plan or ids != self.ids or selection != self.plan["id"]:
            raise HTTPException(409, "Confirm this exact dataset selection first.")
        try:
            if self.plan["sources"] != catalog.selected(ids):
                raise ValueError("Input metadata changed. Confirm the selection again.")
        except ValueError as error:
            raise HTTPException(409, str(error)) from error
        if kind == "train" and status(self.c, ids)["stage"] != "ready":
            raise HTTPException(409, "Prepare the selected datasets first.")
        write(self.intent, dict(run=self.run.name, kind=kind, selection=selection, steps=self.c["train"]["steps"]))
        self.invalidate_ready()
        self.child = start_job(self.c, ids, kind)
        self.ids, self.kind, self.error = ids, kind, None

    def retry_backup(self, *, allow_resuming: bool = False):
        self.require_idle(allow_resuming=allow_resuming)
        if not self.c["backup"].get("active") or not (self.run / "pending-backup.json").exists():
            raise HTTPException(409, "No pending Kaggle backup for this run.")
        self.backup_cfg = None
        self.backup_cfg_until = 0.
        self.child = start_job(self.c, self.ids, "backup")
        self.kind, self.error = "backup", None

    async def resume(self, catalog):
        try:
            # A detached worker may still be finishing the previous controller's job.
            while True:
                try:
                    with FileLock(str(self.root / "worker.lock"), timeout=0):
                        break
                except Timeout:
                    await asyncio.sleep(2)
            intent = read(self.intent, {})
            if (self.plan and intent.get("run") == self.run.name
                    and intent.get("selection") == self.plan["id"]
                    and intent.get("steps") == self.c["train"]["steps"]
                    and intent.get("kind") in ("train", "prepare")):
                while any(row["state"] == "scanning" for row in catalog.schedule(self.ids)):
                    await asyncio.sleep(.5)
                self.begin(intent["kind"], self.ids, self.plan["id"], catalog, allow_resuming=True)
            elif self.c["backup"].get("active") and (self.run / "pending-backup.json").exists():
                self.retry_backup(allow_resuming=True)
        except (ValueError, OSError, HTTPException):
            self.error = "Automatic recovery paused. Check the mounted inputs and reconfirm the selection."
        finally:
            self.resuming = False

    def preparation(self):
        folder = workspace(self.c, self.ids)
        file = folder / "status.json"
        tag = (folder, file.stat().st_mtime_ns if file.exists() else None)
        if tag == self.ready_tag and time.monotonic() < self.ready_until:
            return self.ready_state
        state = status(self.c, self.ids)
        if state["stage"] == "ready":
            self.ready_tag, self.ready_until = tag, time.monotonic() + 30
            self.ready_state = state
        return state

    def usage(self):
        if time.monotonic() - self.last_gpu > 5:
            self.last_gpu = time.monotonic()
            self.gpu_task = asyncio.create_task(asyncio.to_thread(self.sample_gpu))
        return self.gpu

    def sample_gpu(self):
        try:
            raw = subprocess.check_output(["nvidia-smi", "--query-gpu=utilization.gpu",
                                           "--format=csv,noheader,nounits"], timeout=2)
            self.gpu = [int(n) for n in raw.splitlines()]
        except (OSError, ValueError, subprocess.SubprocessError):
            self.gpu = None

    def logs(self, cursor: int) -> tuple:
        file = self.root / "lab.log"
        if not file.exists():
            return [], 0
        with file.open("rb") as f:
            f.seek(0, 2)
            size = f.tell()
            f.seek(cursor if 0 < cursor <= size else max(0, size - 32000))
            start = f.tell()
            raw = f.read(64000)
            if raw and not raw.endswith(b"\n") and self.kind and len(raw) < 64000:
                raw = raw[:raw.rfind(b"\n")+1]
            return raw.decode(errors="replace").splitlines(), start + len(raw)


def create_app(c: dict, token: str, secure: bool = False) -> FastAPI:
    c = copy.deepcopy(c)
    jobs = Jobs(c)
    root = jobs.root
    inputs = Path(c["paths"]["input"])
    catalog = Catalog(c)
    presets = c["server"].get("inputs", [])
    mounted = None
    additions = [] if presets else read(root / "added.json", [])

    def names(refresh=False):
        nonlocal mounted
        if mounted is None or refresh:
            mounted = list(presets)
            if refresh or not presets:
                mounted.extend(discover(inputs))
        return list(dict.fromkeys(mounted + additions + jobs.ids))

    @asynccontextmanager
    async def lifespan(app):
        task = None
        if jobs.intent.exists() or (jobs.run / "pending-backup.json").exists() or (root / "worker.lock").exists():
            jobs.resuming = True
            task = asyncio.create_task(jobs.resume(catalog))
        yield
        if task:
            task.cancel()
            await asyncio.gather(task, return_exceptions=True)
        jobs.stop()
        if jobs.child:
            await asyncio.to_thread(jobs.child.wait)

    app = FastAPI(lifespan=lifespan, docs_url=None, redoc_url=None, openapi_url=None)

    @app.middleware("http")
    async def auth(request: Request, call_next):
        key = request.query_params.get("token", "")
        if request.url.path == "/" and hmac.compare_digest(key.encode(), token.encode()):
            response = RedirectResponse("/", status_code=303)
            response.set_cookie("lab", token, httponly=True, secure=secure, samesite="lax")
        elif not hmac.compare_digest(request.cookies.get("lab", "").encode(), token.encode()):
            return JSONResponse({"detail": "Use the private notebook link."}, 401)
        elif request.method == "POST" and not request.headers.get("content-type", "").startswith("application/json"):
            return JSONResponse({"detail": "JSON required."}, 415)
        else:
            response = await call_next(request)
        response.headers["Referrer-Policy"] = "no-referrer"
        response.headers["Cache-Control"] = "no-store"
        response.headers["X-Frame-Options"] = "DENY"
        return response

    @app.get("/")
    async def home():
        return FileResponse(ROOT / "web/index.html")

    def checked(ids):
        try:
            for item in ids:
                source(item, inputs)
        except (ValueError, OSError) as exc:
            raise HTTPException(400, str(exc)) from exc
        return sorted(set(ids))

    @app.get("/api/datasets")
    async def datasets():
        return catalog.schedule(names())

    @app.post("/api/datasets/refresh")
    async def refresh():
        jobs.require_idle()
        return catalog.schedule(names(refresh=True), refresh=True)

    @app.post("/api/datasets")
    async def add(body: Dataset):
        jobs.require_idle()
        cleaned = body.id.strip()
        if cleaned != "/":
            cleaned = cleaned.rstrip("/")
        ids = checked([cleaned])
        file = root / "added.json"
        write(file, sorted(set(read(file, []) + ids)))
        additions.extend(i for i in ids if i not in additions)
        catalog.schedule(ids)
        return {"ok": True}

    @app.post("/api/datasets/confirm")
    async def confirm(body: Confirmation):
        jobs.require_idle()
        ids = checked(body.datasets)
        jobs.confirming = True
        try:
            rows = catalog.selected(ids)
            if body.versions != {r["id"]: r["version"] for r in rows}:
                raise HTTPException(409, "The scan changed. Check the totals and confirm again.")
            plan = await asyncio.to_thread(make_plan, c, rows, body.mode, body.value)
            jobs.intent.unlink(missing_ok=True)
            write(jobs.confirmation, plan)
            jobs.ids, jobs.plan, jobs.error = ids, plan, None
            c["data"]["subset"] = plan
            return plan
        except ValueError as error:
            raise HTTPException(400, str(error)) from error
        finally:
            jobs.confirming = False

    @app.post("/api/prepare/start")
    async def prepare(body: Selection):
        jobs.begin("prepare", checked(body.datasets), body.selection, catalog)
        return {"ok": True}

    @app.post("/api/train/start")
    async def train(body: Selection):
        jobs.begin("train", checked(body.datasets), body.selection, catalog)
        return {"ok": True}

    @app.post("/api/prepare/stop")
    @app.post("/api/train/stop")
    async def stop(request: Request):
        jobs.refresh()
        if jobs.kind == request.url.path.split("/")[2]:
            jobs.stop(deliberate=True)
        return {"ok": True}

    @app.post("/api/backup/retry")
    async def retry_backup():
        jobs.retry_backup()
        return {"ok": True}

    @app.post("/api/update/claim")
    async def claim(request: Request):
        if not hmac.compare_digest(request.headers.get("x-lab-update", "").encode(), token.encode()):
            raise HTTPException(403, "Launcher only.")
        jobs.require_idle()
        if any(row["state"] == "scanning" for row in catalog.schedule(names())):
            raise HTTPException(409, "Scan in progress.")
        jobs.updating = True
        return {"ok": True}

    @app.get("/api/status")
    async def current(cursor: int = 0, seen: str = "", compact: bool = False, charts: str = ""):
        jobs.refresh()
        run = jobs.run
        backup = jobs.backup_info(run)
        busy = jobs.confirming or jobs.generating or jobs.resuming or jobs.updating
        if compact:
            # Notebook polling shouldn't read sample images, logs, shard metadata or history.
            prep_state = read(workspace(c, jobs.ids) / "status.json", {})
            stats = read(run / "stats.json", {})
            prep_stage = prep_state.get("stage", "not_started")
            prep_error = prep_state.get("error")
            if jobs.kind != "prepare" and prep_stage not in ("ready", "failed", "not_started"):
                prep_stage = "failed"
                prep_error = prep_error or "Interrupted. Prepare again to resume."
            return dict(job=jobs.kind, busy=busy, backup=backup, resuming=jobs.resuming,
                        error=jobs.error, step=stats.get("step", 0), total=c["train"]["steps"],
                        prep=dict(stage=prep_stage, error=prep_error,
                                  done=prep_state.get("done", 0), total=prep_state.get("total", 0)))
        prep = jobs.preparation()
        if jobs.kind != "prepare" and prep["stage"] not in ("ready", "failed", "not_started"):
            prep.update(stage="failed", error="Interrupted. Prepare again to resume.")
        stats = read(run / "stats.json", {})
        log, offset = jobs.logs(cursor)
        files = checkpoints(run)
        sample_file = run / "samples.json"
        tag = f"{run.name}-{sample_file.stat().st_mtime_ns}" if sample_file.exists() else ""
        sample = read(sample_file, {}) if tag and tag != seen else {}
        history_file = run / "history.json"
        version = f"{run.name}-{history_file.stat().st_mtime_ns if history_file.exists() else 0}"
        history = None
        if charts != version:
            history = read(history_file, [])[-1000:]
            if charts:
                history = [{k: row.get(k) for k in ("step", "loss", "clip", "score_step")} for row in history]
        return dict(running=jobs.kind == "train", job=jobs.kind, error=jobs.error, prep=prep,
                    backup=backup, busy=busy, resuming=jobs.resuming,
                    plan=jobs.plan, presets=presets, limit=c["data"]["limit"], overfit=c["train"]["overfit"],
                    validation_fraction=c["train"]["validation_fraction"], seed=c["data"]["sample_seed"],
                    memory=stats.get("memory"), throughput=stats.get("throughput"),
                    total=c["train"]["steps"], step=stats.get("step", 0), loss=stats.get("loss"),
                    clip=stats.get("clip"), val=stats.get("val"), kid=stats.get("kid"),
                    eta=stats.get("eta") if jobs.kind == "train" else None, gpu=jobs.usage(),
                    logs=log, cursor=offset, checkpoint=files[0].stem if files else None,
                    history=history, charts=version, seen=tag, samples=sample.get("samples"),
                    prompts=sample.get("prompts"), profile=c["profile"],
                    free=round(shutil.disk_usage(root).free/2**30, 1))

    @app.get("/api/preview")
    async def preview():
        return read(workspace(c, jobs.ids) / "preview.json", [])

    @app.get("/api/preview/{i}")
    async def image(i: int):
        folder = workspace(c, jobs.ids)
        if i not in {row[0] for row in read(folder / "preview.json", [])}:
            raise HTTPException(404)
        return FileResponse(picture(folder, i))

    @app.post("/api/generate")
    async def generate(body: Prompt):
        jobs.refresh()
        run = jobs.run
        if (jobs.confirming or jobs.generating or jobs.resuming or jobs.updating
                or jobs.kind in ("prepare", "generate", "backup") or not checkpoints(run)):
            raise HTTPException(409, "Wait for an available checkpoint.")
        jobs.generating = True
        key = secrets.token_hex(12)
        request, reply = run / f"request-{key}.json", run / f"reply-{key}.json"
        started = False
        try:
            write(request, body.model_dump())
            until = time.monotonic() + c["server"]["request_timeout"]
            while time.monotonic() < until:
                jobs.refresh()
                if reply.exists():
                    data = read(reply)
                    if "error" in data:
                        raise HTTPException(500, data["error"])
                    return data
                if not jobs.kind:
                    if started:
                        raise HTTPException(500, "Generation failed. Check logs.")
                    jobs.child = start_job(c, jobs.ids, "generate")
                    jobs.kind, started = "generate", True
                await asyncio.sleep(.3)
            raise HTTPException(504, "Generation timed out.")
        finally:
            jobs.generating = False
            request.unlink(missing_ok=True)
            reply.unlink(missing_ok=True)

    return app
