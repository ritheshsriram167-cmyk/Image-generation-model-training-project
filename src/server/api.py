"""JSON-only FastAPI backend implementing MASTER_PROMPT (2).md §10 plus seeded subset confirmation."""
import asyncio
import copy
from contextlib import asynccontextmanager
from html import escape
from typing import Literal

from fastapi import FastAPI, HTTPException, Request
from fastapi.exceptions import RequestValidationError
from fastapi.responses import FileResponse, HTMLResponse, JSONResponse, RedirectResponse
from pydantic import BaseModel, Field
from safetensors import SafetensorError

from src.config import ROOT, read_json, resolve_input_root
from src.control.backup import scrub
from src.control.controller import Controller
from src.control.models import list_exported_models
from src.data.catalog import discover_inputs
from src.server.auth import SESSION_COOKIE, install_auth_middleware


class CreateProjectBody(BaseModel):
    name: str = Field(min_length=1, max_length=80)
    image_size: int = Field(default=256, gt=0, strict=True)
    arch_preset: str = Field(default="t4_dit_v2", max_length=40)
    loss_type: Literal["mse", "l3_dual_space", "l6_norm_adaptive"] = "l3_dual_space"


class DriveConfigBody(BaseModel):
    client_id: str = Field(min_length=1, max_length=256)
    client_secret: str | None = Field(default=None, max_length=256)
    redirect_uri: str | None = Field(default=None, max_length=512)
    folder_name: str | None = Field(default=None, max_length=100)
    auto_sync: bool = True


class DriveExchangeBody(BaseModel):
    code: str = Field(min_length=1, max_length=2048)
    state: str | None = Field(default=None, max_length=256)


class AddDatasetBody(BaseModel):
    id: str = Field(min_length=1, max_length=1024)


class ConfirmBody(BaseModel):
    datasets: list[str] = Field(min_length=1, max_length=100)
    mode: Literal["count", "percent", "all"]
    value: int = Field(ge=1, strict=True)
    versions: dict[str, str]


class TrainingOptions(BaseModel):
    loss_type: Literal["mse", "l3_dual_space", "l6_norm_adaptive"] | None = None
    lr_schedule: Literal["wsd", "hold_cosine", "cosine"] | None = None
    ema_update_every: int | None = Field(default=None, ge=1, le=64)


class PrepareStartBody(TrainingOptions):
    datasets: list[str] = Field(min_length=1, max_length=100)
    image_size: int | None = Field(default=None, gt=0, strict=True)
    train_when_ready: bool = False
    selection: str | None = None


class TrainStartBody(TrainingOptions):
    datasets: list[str] = Field(min_length=1, max_length=100)
    image_size: int | None = Field(default=None, gt=0, strict=True)
    force: bool = False
    selection: str | None = None
    cycles: int | Literal["max"] | None = None
    add_cycles: int | None = Field(default=None, ge=1)


class GenerateBody(BaseModel):
    request_id: str | None = Field(default=None,pattern=r"^[A-Za-z0-9_-]{1,64}$")
    prompt: str = Field(min_length=1, max_length=1000)
    steps: int = Field(default=16, ge=1, le=100)
    cfg: float = Field(default=4.0, ge=0.0, le=20.0, allow_inf_nan=False)
    seed: int = Field(default=42, ge=0, le=2**53 - 1)
    sampler: Literal["euler", "heun", "ab2"] | None = None
    guidance_interval: list[float] | None = None
    rescale_cfg: float | None = Field(default=None, ge=0.0, le=1.0, allow_inf_nan=False)
    preview_decoder: Literal["sd", "taesd"] | None = None
    autoguidance_weight: float | None = Field(default=None, ge=0.0, le=10.0, allow_inf_nan=False)
    best_of: int = Field(default=1, ge=1, le=8)


def create_app(c: dict, token: str, *, secure: bool = False) -> FastAPI:
    cfg = copy.deepcopy(c)
    ctrl = Controller(cfg)
    starting = False
    startup_error = None

    async def resume():
        nonlocal starting, startup_error
        try:
            await asyncio.to_thread(ctrl.start_background_services)
        except Exception as exc:
            startup_error = scrub(f"Recovery failed: {exc}")
            ctrl.log(startup_error)
        finally:
            starting = False

    @asynccontextmanager
    async def lifespan(_app):
        nonlocal starting, startup_error
        task = None
        startup_error = None
        try:
            await asyncio.to_thread(ctrl._claim)
            saved = ctrl.state.get()
            if saved.get("data_run_id") or cfg["storage"].get("restore_run_id"):
                starting = True
                task = asyncio.create_task(resume())
            else:
                await asyncio.to_thread(ctrl.start_background_services)
            yield
        finally:
            if task is not None:
                await task
            await asyncio.to_thread(ctrl.shutdown)

    app = FastAPI(lifespan=lifespan, docs_url=None, redoc_url=None, openapi_url=None)

    @app.middleware("http")
    async def guard_recovery(request: Request, call_next):
        if (starting or startup_error) and request.method == "POST":
            msg = startup_error or "Checking saved work. Please wait for recovery to finish."
            return JSONResponse({"error": msg, "detail": msg}, status_code=503)
        return await call_next(request)

    install_auth_middleware(app, token, secure=secure)

    # Guarantee every error response carries both "error" (v2) and "detail" (v1 UI) with secrets scrubbed.
    @app.exception_handler(HTTPException)
    async def _http_err(_req: Request, exc: HTTPException):
        msg = scrub(str(exc.detail))
        return JSONResponse({"error": msg, "detail": msg}, status_code=exc.status_code)

    @app.exception_handler(RequestValidationError)
    async def _val_err(_req: Request, exc: RequestValidationError):
        msg = f"Invalid request: {scrub(str(exc.errors()[0].get('msg', 'bad input')))}"
        return JSONResponse({"error": msg, "detail": msg}, status_code=422)

    @app.exception_handler(Exception)
    async def _unhandled(_req: Request, exc: Exception):
        msg = f"{type(exc).__name__}: {scrub(str(exc))}"
        return JSONResponse({"error": msg, "detail": msg}, status_code=500)

    def _sid(req: Request) -> str:
        return req.cookies.get(SESSION_COOKIE, "default")

    import threading
    discovery_lock = threading.Lock()
    discovered = None

    def _discover(refresh=False):
        nonlocal discovered
        with discovery_lock:
            if refresh or discovered is None:
                discovered = discover_inputs(resolve_input_root(cfg))
            return discovered

    @app.get("/")
    async def home(request: Request):
        request.state.remember_lab = (await asyncio.to_thread(ctrl.gdrive.public_status))["renewable"]
        return FileResponse(ROOT / "web/index.html")

    @app.get("/api/status")
    async def status(req: Request, cursor: int | None = None, seen: str | None = None, charts: str | None = None):
        recovering = starting
        result = await asyncio.to_thread(ctrl.status, _sid(req), cursor=cursor, seen=seen, charts=charts)
        if startup_error:
            result.update(error=startup_error, busy=True, recovery_failed=True)
        elif recovering:
            result.update(resuming=True, busy=True)
            if not result.get("input_check"):
                result["input_check"] = {"phase": "Checking saved work", "done": 0}
        return result

    @app.get("/api/history")
    async def history(after: int = -1):
        st = ctrl.state.get()
        tdir = ctrl._train_dir(st)
        if not tdir:
            return {"step": [], "loss": [], "clip": [], "val": [], "kid": []}
        path = tdir / "eval" / "history.json"
        data = await asyncio.to_thread(ctrl._cached,path)
        if not data:
            return {"step":[],"loss":[],"clip":[],"val":[],"kid":[]}
        start = next((i for i,s in enumerate(data["step"]) if s>after),len(data["step"]))
        return {k:v[start:] for k,v in data.items()}

    @app.get("/api/datasets")
    async def datasets():
        return await asyncio.to_thread(lambda: ctrl.catalog.schedule(ctrl.dataset_names(discover_fn=_discover)))

    @app.post("/api/datasets/refresh")
    async def refresh_datasets():
        if ctrl.is_busy():
            raise HTTPException(409, "Stop the active job before rescanning inputs.")
        return await asyncio.to_thread(lambda: ctrl.catalog.schedule(
            ctrl.dataset_names(discover_fn=lambda: _discover(True)), refresh=True))

    @app.post("/api/datasets")
    async def add_dataset(body: AddDatasetBody):
        if ctrl.is_busy():
            raise HTTPException(409, "Stop the active job before adding datasets.")
        try:
            return await asyncio.to_thread(ctrl.add_dataset,body.id)
        except ValueError as exc:
            raise HTTPException(400, str(exc)) from exc

    @app.post("/api/datasets/confirm")
    async def confirm_dataset(body: ConfirmBody):
        try:
            return await asyncio.to_thread(ctrl.confirm_selection, body.datasets, body.mode, body.value, body.versions)
        except (ValueError, RuntimeError, InterruptedError) as exc:
            raise HTTPException(409, str(exc)) from exc

    @app.get("/api/pairs")
    @app.get("/api/preview")
    async def pairs():
        data_dir = ctrl._data_dir()
        if not data_dir:
            return []
        return await asyncio.to_thread(read_json,data_dir / "pairs" / "pairs.json", [])

    @app.get("/api/pairs/{image_id}")
    @app.get("/api/preview/{image_id}")
    async def pair_image(image_id: str):
        # Reject null bytes, traversal segments, and invalid IDs before touching filesystem state.
        if not image_id or "\x00" in image_id or "/" in image_id or "\\" in image_id or ".." in image_id:
            raise HTTPException(400, "Invalid image ID.")
        data_dir = ctrl._data_dir()
        if not data_dir:
            raise HTTPException(404, "No prepared dataset yet.")
        pairs_root = (data_dir / "pairs").resolve()
        path = (pairs_root / f"{image_id}.png").resolve()
        if not path.is_relative_to(pairs_root):
            raise HTTPException(400, "Invalid image ID.")
        if not path.is_file():
            raise HTTPException(404, "Review image not found.")
        return FileResponse(path)

    @app.post("/api/prepare/start")
    async def prepare_start(body: PrepareStartBody):
        if any(not d or not d.strip() or "\x00" in d for d in body.datasets):
            raise HTTPException(400, "Invalid dataset identifier.")
        try:
            return await asyncio.to_thread(ctrl.start_prepare, body.datasets, train_when_ready=body.train_when_ready,
                                           selection=body.selection, image_size=body.image_size,
                                           loss_type=body.loss_type, lr_schedule=body.lr_schedule,
                                           ema_update_every=body.ema_update_every)
        except (ValueError, RuntimeError, InterruptedError) as exc:
            raise HTTPException(409, str(exc)) from exc

    @app.post("/api/prepare/stop")
    async def prepare_stop(attempt: str | None = None):
        await asyncio.to_thread(ctrl.stop,"prepare",attempt)
        return {}

    @app.get("/api/results")
    async def results():
        st = ctrl.state.get()
        tdir = ctrl._train_dir(st)
        if not tdir:
            return {}
        return await asyncio.to_thread(ctrl._cached, tdir / "eval" / "results.json")

    @app.post("/api/train/start")
    async def train_start(body: TrainStartBody):
        if any(not d or not d.strip() or "\x00" in d for d in body.datasets):
            raise HTTPException(400, "Invalid dataset identifier.")
        try:
            return await asyncio.to_thread(
                ctrl.start_train, body.datasets, force=body.force, selection=body.selection,
                cycles=body.cycles, add_cycles=body.add_cycles, image_size=body.image_size,
                loss_type=body.loss_type, lr_schedule=body.lr_schedule, ema_update_every=body.ema_update_every,
            )
        except (ValueError, RuntimeError, InterruptedError) as exc:
            raise HTTPException(409, str(exc)) from exc

    @app.post("/api/train/stop")
    async def train_stop(attempt: str | None = None):
        await asyncio.to_thread(ctrl.stop,"train",attempt)
        return {}

    @app.post("/api/generate")
    async def generate(body: GenerateBody):
        try:
            if body.guidance_interval is not None and (
                len(body.guidance_interval) != 2 or not (0.0 <= body.guidance_interval[0] <= body.guidance_interval[1] <= 1.0)
            ):
                raise HTTPException(422, "guidance_interval must be [low, high] within [0, 1].")
            image = await asyncio.to_thread(
                ctrl.generate, body.prompt, body.steps, body.cfg, body.seed, body.request_id,
                sampler=body.sampler, guidance_interval=body.guidance_interval,
                rescale_cfg=body.rescale_cfg, preview_decoder=body.preview_decoder,
                autoguidance_weight=body.autoguidance_weight, best_of=body.best_of,
            )
            return {"image": image}
        except (RuntimeError, ValueError, FileNotFoundError) as exc:
            raise HTTPException(409, scrub(str(exc))) from exc

    @app.post("/api/generate/{token}/cancel")
    async def cancel(token: str):
        return {"cancelled":ctrl.cancel_generation(token)}

    @app.get("/api/models")
    async def list_models():
        active = ctrl.projects.get_active()
        exported = await asyncio.to_thread(list_exported_models, ctrl.c)
        versions = await asyncio.to_thread(ctrl.projects.list_versions, active["id"]) if active else []
        return {"models": exported, "project": active, "versions": versions}

    @app.get("/api/models/{model_id}/download")
    async def download_model(model_id: str):
        try:
            path = await asyncio.to_thread(ctrl.model_download, model_id)
        except (OSError, ValueError, KeyError, RuntimeError, SafetensorError) as exc:
            raise HTTPException(404, "This completed model is unavailable.") from exc
        return FileResponse(path, media_type="application/octet-stream", filename=path.name,
                            headers={"X-Content-Type-Options": "nosniff"})

    @app.post("/api/models/export")
    async def export_model():
        try:
            await asyncio.to_thread(ctrl.retry_export)
        except (ValueError, RuntimeError) as exc:
            raise HTTPException(409, str(exc)) from exc
        return {}

    @app.get("/api/projects")
    async def get_projects():
        return await asyncio.to_thread(ctrl.projects.list_projects)

    @app.post("/api/projects")
    async def create_project(body: CreateProjectBody):
        try:
            return await asyncio.to_thread(
                ctrl.create_project, body.name,
                image_size=body.image_size, arch_preset=body.arch_preset, loss_type=body.loss_type,
            )
        except (ValueError, RuntimeError) as exc:
            raise HTTPException(409, str(exc)) from exc

    @app.post("/api/projects/{project_id}/select")
    async def select_project(project_id: str):
        try:
            return await asyncio.to_thread(ctrl.select_project, project_id)
        except (ValueError, RuntimeError) as exc:
            raise HTTPException(409, str(exc)) from exc

    @app.get("/api/projects/{project_id}/checkpoints/{filename}/download")
    async def download_project_checkpoint(project_id: str, filename: str):
        try:
            path = await asyncio.to_thread(ctrl.checkpoint_download, project_id, filename)
        except (OSError, ValueError, FileNotFoundError) as exc:
            raise HTTPException(404, "Checkpoint unavailable.") from exc
        return FileResponse(path, media_type="application/octet-stream", filename=path.name,
                            headers={"X-Content-Type-Options": "nosniff"})

    @app.get("/api/gdrive/status")
    async def gdrive_status():
        info = await asyncio.to_thread(ctrl.gdrive.public_status)
        active = ctrl.projects.get_active()
        versions = await asyncio.to_thread(ctrl.projects.list_versions, active["id"]) if active else []
        info["version_count"] = len(versions)
        info["latest_version"] = versions[0]["label"] if versions else None
        return info

    @app.post("/api/gdrive/config")
    async def gdrive_config(body: DriveConfigBody, request: Request):
        try:
            info = await asyncio.to_thread(
                ctrl.gdrive.save_config,
                client_id=body.client_id,
                client_secret=body.client_secret,
                redirect_uri=body.redirect_uri,
                folder_name=body.folder_name,
                auto_sync=body.auto_sync,
            )
            request.state.remember_lab = info["renewable"]
            return info
        except ValueError as exc:
            raise HTTPException(400, str(exc)) from exc

    @app.post("/api/gdrive/resume")
    async def gdrive_resume(request: Request):
        info = await asyncio.to_thread(ctrl.gdrive.resume)
        request.state.remember_lab = info["renewable"]
        return info

    @app.post("/api/gdrive/auth-url")
    async def gdrive_auth_url():
        try:
            return await asyncio.to_thread(ctrl.gdrive.build_auth_url)
        except ValueError as exc:
            raise HTTPException(400, str(exc)) from exc

    @app.post("/api/gdrive/exchange")
    async def gdrive_exchange(body: DriveExchangeBody, request: Request):
        try:
            info = await asyncio.to_thread(ctrl.gdrive.exchange_code, body.code, state=body.state)
            request.state.remember_lab = info["renewable"]
            return info
        except (ValueError, RuntimeError) as exc:
            raise HTTPException(400, scrub(str(exc))) from exc

    @app.get("/api/gdrive/callback")
    async def gdrive_callback(request: Request, code: str = "", state: str = "", error: str = ""):
        if error:
            return HTMLResponse("<h3>Google sign-in cancelled</h3><a href='/'>Return to lab</a>", status_code=400)
        try:
            if not state:
                raise ValueError("Missing OAuth state. Open Google Sign-In again.")
            info = await asyncio.to_thread(ctrl.gdrive.exchange_code, code, state=state)
            request.state.remember_lab = info["renewable"]
            return RedirectResponse(url="/#projects", status_code=302)
        except Exception as exc:
            return HTMLResponse(f"<h3>Google Drive connection failed: {escape(scrub(str(exc)))}</h3><a href='/'>Return to lab</a>", status_code=400)

    @app.post("/api/gdrive/disconnect")
    async def gdrive_disconnect(request: Request):
        info = await asyncio.to_thread(ctrl.gdrive.disconnect)
        request.state.remember_lab = False
        return info

    @app.post("/api/gdrive/sync")
    async def gdrive_sync(project_id: str | None = None):
        try:
            return await asyncio.to_thread(ctrl.sync_project_drive, project_id)
        except (ValueError, FileNotFoundError, RuntimeError) as exc:
            raise HTTPException(409, scrub(str(exc))) from exc

    @app.post("/api/gdrive/restore")
    async def gdrive_restore(project_id: str | None = None):
        try:
            res = await asyncio.to_thread(ctrl.restore_project_drive, project_id)
            return {"restored": res}
        except (ValueError, RuntimeError) as exc:
            raise HTTPException(409, scrub(str(exc))) from exc

    @app.post("/api/backup/retry")
    async def retry_backup():
        retried = 0
        for bk in (ctrl._data_backup, ctrl._train_backup):
            if bk is not None:
                retried += await asyncio.to_thread(bk.retry_pending)
        return {"retried": retried}

    app.state.controller = ctrl
    return app
