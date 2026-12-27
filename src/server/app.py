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
from pydantic import BaseModel, Field

from src.core import ROOT, read, run_dir, temp, workspace, write
from src.data.prepare import picture, status
from src.data.catalog import Catalog, make_plan
from src.data.sources import discover, source
from src.server.jobs import start_job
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
                and (not inputs or inputs == [r["id"] for r in self.plan["sources"]])):
            self.ids = [row["id"] for row in self.plan["sources"]]
            self.c["data"]["subset"] = self.plan
        else:
            self.plan = None
            if inputs:
                self.ids = inputs
        self.confirming = False
        self.child, self.kind, self.error = None, None, None
        self.last_gpu, self.gpu = 0., None
        self.generating = False
        if self.ids:
            for path in self.run.glob("request-*.json"):
                path.unlink()

    @property
    def run(self) -> Path:
        return run_dir(self.c, self.ids)

    def refresh(self) -> None:
        if self.child is not None and self.child.poll() is not None:
            if self.child.returncode:
                self.error = f"{self.kind} exited with code {self.child.returncode}. See logs."
            self.child, self.kind = None, None

    def stop(self) -> None:
        if self.kind in ("train", "prepare"):
            folder = workspace(self.c, self.ids) if self.kind == "prepare" else self.run
            (folder / "stop").touch()

    def require_idle(self) -> None:
        self.refresh()
        if self.kind or self.generating or self.confirming:
            raise HTTPException(409, "Another job is active.")

    def begin(self, kind: str, ids: list[str], selection: str, catalog: Catalog) -> None:
        self.require_idle()
        if not self.plan or ids != self.ids or selection != self.plan["id"]:
            raise HTTPException(409, "Confirm this exact dataset selection first.")
        try:
            if self.plan["sources"] != catalog.selected(ids):
                raise ValueError("Input metadata changed. Confirm the selection again.")
        except ValueError as error:
            raise HTTPException(409, str(error)) from error
        if kind == "train" and status(self.c, ids)["stage"] != "ready":
            raise HTTPException(409, "Prepare the selected datasets first.")
        self.child = start_job(self.c, ids, kind)
        self.ids, self.kind, self.error = ids, kind, None

    def usage(self):
        if time.monotonic() - self.last_gpu > 5:
            self.last_gpu = time.monotonic()
            try:
                raw = subprocess.check_output(["nvidia-smi", "--query-gpu=utilization.gpu",
                                               "--format=csv,noheader,nounits"], timeout=2)
                self.gpu = [int(n) for n in raw.splitlines()]
            except (OSError, ValueError, subprocess.SubprocessError):
                self.gpu = None
        return self.gpu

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

    def names():
        return sorted(set(discover(inputs) + presets + read(root / "added.json", []) + jobs.ids))

    @asynccontextmanager
    async def lifespan(app):
        catalog.schedule(names())
        yield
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
        return catalog.schedule(names(), refresh=True)

    @app.post("/api/datasets")
    async def add(body: Dataset):
        jobs.require_idle()
        ids = checked([body.id])
        file = root / "added.json"
        write(file, sorted(set(read(file, []) + ids)))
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
            jobs.stop()
        return {"ok": True}

    @app.get("/api/status")
    async def current(cursor: int = 0, seen: str = ""):
        jobs.refresh()
        run = jobs.run
        prep = status(c, jobs.ids)
        if jobs.kind != "prepare" and prep["stage"] not in ("ready", "failed", "not_started"):
            prep.update(stage="failed", error="Interrupted. Prepare again to resume.")
        stats = read(run / "stats.json", {})
        log, offset = jobs.logs(cursor)
        files = checkpoints(run)
        sample_file = run / "samples.json"
        tag = f"{run.name}-{sample_file.stat().st_mtime_ns}" if sample_file.exists() else ""
        sample = read(sample_file, {}) if tag and tag != seen else {}
        return dict(running=jobs.kind == "train", job=jobs.kind, error=jobs.error, prep=prep,
                    plan=jobs.plan, presets=presets, limit=c["data"]["limit"], overfit=c["train"]["overfit"],
                    validation_fraction=c["train"]["validation_fraction"], seed=c["data"]["sample_seed"],
                    memory=stats.get("memory"), throughput=stats.get("throughput"),
                    total=c["train"]["steps"], step=stats.get("step", 0), loss=stats.get("loss"),
                    clip=stats.get("clip"), val=stats.get("val"), kid=stats.get("kid"),
                    eta=stats.get("eta") if jobs.kind == "train" else None, gpu=jobs.usage(),
                    logs=log, cursor=offset, checkpoint=files[0].stem if files else None,
                    history=read(run / "history.json", [])[-1000:], seen=tag, samples=sample.get("samples"),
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
        if jobs.confirming or jobs.generating or jobs.kind in ("prepare", "generate") or not checkpoints(run):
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
