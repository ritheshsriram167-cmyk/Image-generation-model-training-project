"""JSON-only FastAPI backend implementing MASTER_PROMPT (2).md §10 plus seeded subset confirmation."""
import asyncio
import copy
import os
import time
from contextlib import asynccontextmanager
from typing import Literal

from fastapi import FastAPI, HTTPException, Request
from fastapi.exceptions import RequestValidationError
from fastapi.middleware.gzip import GZipMiddleware
from fastapi.responses import FileResponse, JSONResponse
from pydantic import BaseModel, Field
from safetensors import SafetensorError

from src.config import ROOT, core_plan, read_json, resolve_input_root
from src.control.secrets_scanner import scrub_secrets as scrub
from src.control.controller import Controller
from src.control.models import list_exported_models
from src.data.catalog import discover_inputs
from src.server.auth import SESSION_COOKIE, install_auth_middleware


class CreateProjectBody(BaseModel):
    name: str = Field(min_length=1, max_length=80)
    image_size: int = Field(default=360, gt=0, strict=True)
    arch_preset: Literal["nn4_umem", "t4_dit_v2"] = "nn4_umem"
    loss_type: Literal["sc_hfr_latent"] = "sc_hfr_latent"


class AddDatasetBody(BaseModel):
    id: str = Field(min_length=1, max_length=1024)


class ConfirmBody(BaseModel):
    datasets: list[str] = Field(min_length=1, max_length=100)
    mode: Literal["count", "percent", "all"]
    value: int = Field(ge=1, strict=True)
    versions: dict[str, str]
    random_seed: bool = True


class TrainingOptions(BaseModel):
    loss_type: Literal["sc_hfr_latent"] | None = None
    lr_schedule: Literal["wsd", "hold_cosine", "cosine"] | None = None
    ema_update_every: int | None = Field(default=None, ge=1, le=64)
    ema_decay: float | None = Field(default=None, ge=0.0, le=1.0, allow_inf_nan=False)
    dual_ema: bool | None = None
    lr: float | None = Field(default=None, gt=0.0, allow_inf_nan=False)
    final_lr: float | None = Field(default=None, gt=0.0, allow_inf_nan=False)
    warmup_steps: int | None = Field(default=None, ge=0)
    weight_decay: float | None = Field(default=None, ge=0.0, allow_inf_nan=False)
    grad_clip: float | None = Field(default=None, ge=0.0, allow_inf_nan=False)
    optimizer: Literal["adamw", "muon"] | None = None
    batch_per_gpu: int | Literal["auto"] | None = None
    grad_accum: int | None = Field(default=None, ge=1, le=64)
    cycles: int | Literal["max"] | None = None
    eval_every_cycles: int | None = Field(default=None, ge=1)
    patience: int | None = Field(default=None, ge=1)
    time_shift: float | None = Field(default=None, ge=0.0, allow_inf_nan=False)
    min_snr_gamma: float | None = Field(default=None, ge=0.0, allow_inf_nan=False)
    direction_loss_weight: float | None = Field(default=None, ge=0.0, allow_inf_nan=False)
    repa_weight: float | None = Field(default=None, ge=0.0, allow_inf_nan=False)
    caption_dropout: float | None = Field(default=None, ge=0.0, le=1.0, allow_inf_nan=False)
    checkpoint_minutes: float | None = Field(default=None, gt=0.0, allow_inf_nan=False)
    show_results_after_training: bool | None = None
    results_every_cycles: int | None = Field(default=None, ge=0)


class SettingsBody(BaseModel):
    train: TrainingOptions | None = None
    sample: dict | None = None
    score: dict | None = None
    storage: dict | None = None
    reset_defaults: bool = False


class EvalRunBody(BaseModel):
    sample_steps: int | None = Field(default=None, ge=1, le=100)
    guidance: float | None = Field(default=None, ge=0.0, le=20.0, allow_inf_nan=False)
    val_images: int | None = Field(default=None, ge=1, le=500)
    prompt_images: int | None = Field(default=None, ge=1, le=500)
    kid_images: int | None = Field(default=None, ge=0, le=500)


class EndFidelityStageBody(BaseModel):
    run_id: str = Field(min_length=1, max_length=64)
    stage_id: str = Field(min_length=1, max_length=32)


class DiagnosticsStartBody(BaseModel):
    preset: Literal["all", "gpu_pipeline", "research", "generation", "quick", "fidelity", "arch_arena", "backward_test"] = "all"
    fidelity_minutes: Literal[0, 5, 10, 20, 60] = 60
    fidelity_every: Literal[1, 10, 20, 25, 50, 100, 200] = 100
    fidelity_160: bool = True
    fidelity_continue: bool = True
    arena_scale: Literal["screen", "medium", "large", "max_5gb"] = "screen"
    arena_minutes: Literal[0, 1, 2, 4, 6, 10, 20, 60] = 0
    arena_every: Literal[1, 10, 25, 50, 100, 200] = 100
    arena_steps: Literal[4, 8, 16] = 8
    arena_photos: Literal[2, 4, 10] = 10
    arena_continue: bool = True
    arena_until_plateau: bool = True
    arena_archs: list[Literal["nn1_dit", "nn2_ddt", "nn3_sana", "nn4_umem"]] = Field(
        default_factory=lambda: ["nn1_dit", "nn2_ddt", "nn3_sana", "nn4_umem"],
        min_length=1, max_length=4,
    )
    bw_arch: Literal["nn1_dit", "nn2_ddt", "nn3_sana", "nn4_umem"] = "nn1_dit"
    bw_scale: Literal["screen", "medium", "large", "max_5gb"] = "screen"
    bw_passes: int = Field(default=10, ge=2, le=32, strict=True)
    bw_mode: Literal["repeat_graph", "accum_fresh_noise", "inner_steps", "repeat_same_noise"] = "repeat_graph"
    bw_photos: int = Field(default=10, ge=1, le=20, strict=True)
    bw_target_cqi: float = Field(default=70.0, ge=40.0, le=95.0, allow_inf_nan=False)
    bw_every: Literal[1, 10, 25, 50, 100, 200] = 50
    bw_max_cycles: int = Field(default=5000, ge=100, le=20000, strict=True)
    bw_minutes: Literal[0, 5, 10, 20, 60] = 0
    trial_source: str | None = Field(default=None, max_length=1024)
    trial_seed: int = Field(default=42, ge=0, le=2147483647, strict=True)
    mode: Literal["quick", "full"] | None = None
    include_ddp: bool | None = None
    include_gpu_bench: bool | None = None
    include_pipeline: bool | None = None
    include_compile: bool | None = None
    include_research: bool | None = None
    include_generation: bool | None = None
    auto_resume: bool = False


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
    resume_only: bool = False


class ManualHfConnectBody(BaseModel):
    token: str = Field(min_length=8, max_length=512)
    repo_id: str | None = Field(default=None, max_length=192)


class ManualSecretBody(BaseModel):
    name: str = Field(min_length=1, max_length=64)
    value: str = Field(min_length=1, max_length=4096)


class DeleteManualSecretBody(BaseModel):
    name: str = Field(min_length=1, max_length=64)


class GenerateBody(BaseModel):
    request_id: str | None = Field(default=None,pattern=r"^[A-Za-z0-9_-]{1,64}$")
    prompt: str = Field(min_length=1, max_length=1000)
    steps: int = Field(default=4, ge=1, le=100)
    cfg: float = Field(default=4.0, ge=0.0, le=20.0, allow_inf_nan=False)
    seed: int = Field(default=42, ge=0, le=2**53 - 1)
    sampler: Literal["euler", "heun", "ab2", "am2_pc"] | None = None
    guidance_interval: list[float] | None = None
    rescale_cfg: float | None = Field(default=None, ge=0.0, le=1.0, allow_inf_nan=False)
    preview_decoder: Literal["sd", "taesd"] | None = None
    autoguidance_weight: float | None = Field(default=None, ge=0.0, le=10.0, allow_inf_nan=False)
    best_of: int = Field(default=1, ge=1, le=8)


class _SelectiveGZipMiddleware(GZipMiddleware):
    """Skip gzip for binary/file download routes so Content-Length and HTTP Range stay exact."""

    async def __call__(self, scope, receive, send):
        if scope.get("type") == "http" and str(scope.get("path", "")).rstrip("/").endswith("/download"):
            await self.app(scope, receive, send)
            return
        await super().__call__(scope, receive, send)


def create_app(c: dict, token: str, *, secure: bool = False) -> FastAPI:
    cfg = copy.deepcopy(c)
    ctrl = Controller(cfg)
    starting = False
    startup_error = None
    hf_scan_pending = False

    async def discover_connected_projects():
        nonlocal hf_scan_pending
        if starting:
            hf_scan_pending = True
            ctrl.log("HF Hub project discovery queued until startup recovery finishes.")
            return
        try:
            await asyncio.to_thread(ctrl.scan_and_import_hf_projects)
        except Exception as exc:
            ctrl.log(f"HF Hub project discovery failed: {scrub(str(exc))}")

    async def resume():
        nonlocal starting, startup_error, hf_scan_pending
        try:
            await asyncio.to_thread(ctrl.start_background_services)
        except Exception as exc:
            startup_error = scrub(f"Recovery failed: {exc}")
            ctrl.log(startup_error)
        finally:
            starting = False
        if hf_scan_pending and not startup_error and ctrl.hf.is_connected():
            hf_scan_pending = False
            await discover_connected_projects()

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
                await asyncio.to_thread(ctrl.start_network_bootstrap)
            # Kick off one-time initial catalog discovery at startup so GET /api/datasets stays side-effect free.
            try:
                await asyncio.to_thread(lambda: ctrl.catalog.schedule(ctrl.dataset_names(discover_fn=_discover)))
            except Exception:
                pass
            yield
        finally:
            if task is not None:
                await task
            await asyncio.to_thread(ctrl.shutdown)

    app = FastAPI(lifespan=lifespan, docs_url=None, redoc_url=None, openapi_url=None)
    app.add_middleware(_SelectiveGZipMiddleware, minimum_size=1024)
    server_started_at = time.monotonic()

    @app.middleware("http")
    async def guard_recovery(request: Request, call_next):
        if request.method not in ("GET", "HEAD", "OPTIONS"):
            try:
                _check_same_origin(request)
            except HTTPException as exc:
                return JSONResponse({"detail": exc.detail, "error": exc.detail}, status_code=exc.status_code)
        exempt_paths = (
            "/api/prepare/stop", "/api/train/stop",
            "/api/diagnostics/stop", "/api/diagnostics/end-stage",
            "/api/hf/manual-connect", "/api/hf/manual-clear",
            "/api/secrets/manual", "/api/secrets/manual/delete", "/api/secrets/manual/clear",
        )
        allow_on_error = ("/api/diagnostics/start",)
        if (
            request.method == "POST"
            and request.url.path not in exempt_paths
            and (starting or (startup_error and request.url.path not in allow_on_error))
        ):
            msg = startup_error or "Checking saved work. Please wait for recovery to finish."
            return JSONResponse({"error": msg, "detail": msg}, status_code=503)
        resp = await call_next(request)
        resp.headers["X-Lab-Server"] = "v2-stable"
        return resp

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
                try:
                    discovered = discover_inputs(resolve_input_root(cfg))
                except OSError:
                    discovered = discovered or []
            return discovered

    @app.get("/")
    async def home(request: Request):
        request.state.remember_lab = (await asyncio.to_thread(ctrl.hf.is_connected))
        return FileResponse(ROOT / "web/index.html")

    @app.get("/api/ping")
    async def ping():
        """Zero-lock, zero-RPC async event-loop heartbeat for instant connectivity checks."""
        return {
            "ok": True,
            "pid": os.getpid(),
            "uptime_s": round(time.monotonic() - server_started_at, 1),
            "ts": time.time(),
            "resuming": bool(starting),
            "server": "v2-stable",
            "cpu_isolation": core_plan(),
        }

    @app.get("/api/health")
    async def health():
        busy = await asyncio.to_thread(ctrl.is_busy)
        return {
            "ok": not bool(startup_error),
            "uptime_s": round(time.monotonic() - server_started_at, 1),
            "busy": busy,
            "hf_connected": ctrl.hf.is_connected(),
            "stage": ctrl.state.get().get("stage", "not_started"),
            "error": startup_error,
            "server": "v2-stable",
            "cpu_isolation": core_plan(),
        }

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
        empty = {
            "step": [], "loss": [], "clip": [], "val": [], "kid": [],
            "lr": [], "images_per_sec": [], "grad_norm": [], "data_wait_pct": [], "cycle": [],
        }
        if not tdir:
            return empty
        path = tdir / "eval" / "history.json"
        data = await asyncio.to_thread(ctrl._cached,path)
        if not data:
            return empty
        steps = data.get("step") or []
        start = next((i for i, s in enumerate(steps) if s > after), len(steps))
        return {k: (v[start:] if isinstance(v, list) else v) for k, v in data.items()}

    @app.get("/api/datasets")
    async def datasets():
        def _read_only_catalog():
            names = ctrl.dataset_names(discover_fn=_discover)
            with ctrl.catalog.lock:
                return [
                    dict(ctrl.catalog.rows[n], info=("Local/Mounted" if os.path.isabs(n) else "Hugging Face"))
                    for n in names if n in ctrl.catalog.rows
                ]
        return await asyncio.to_thread(_read_only_catalog)

    @app.post("/api/datasets/refresh")
    async def refresh_datasets():
        if await asyncio.to_thread(ctrl.is_busy):
            raise HTTPException(409, "Stop the active job before rescanning inputs.")
        return await asyncio.to_thread(lambda: ctrl.catalog.schedule(
            ctrl.dataset_names(discover_fn=lambda: _discover(True)), refresh=True))

    @app.post("/api/datasets")
    async def add_dataset(body: AddDatasetBody):
        if await asyncio.to_thread(ctrl.is_busy):
            raise HTTPException(409, "Stop the active job before adding datasets.")
        try:
            return await asyncio.to_thread(ctrl.add_dataset,body.id)
        except ValueError as exc:
            raise HTTPException(400, str(exc)) from exc

    @app.post("/api/datasets/confirm")
    async def confirm_dataset(body: ConfirmBody):
        try:
            return await asyncio.to_thread(
                ctrl.confirm_selection, body.datasets, body.mode, body.value, body.versions,
                random_seed=body.random_seed,
            )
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
        extra = body.model_dump(exclude={"datasets", "image_size", "train_when_ready", "selection", "loss_type", "lr_schedule", "ema_update_every"}, exclude_none=True)
        try:
            return await asyncio.to_thread(ctrl.start_prepare, body.datasets, train_when_ready=body.train_when_ready,
                                           selection=body.selection, image_size=body.image_size,
                                           loss_type=body.loss_type, lr_schedule=body.lr_schedule,
                                           ema_update_every=body.ema_update_every, extra_train_options=extra or None)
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
        extra = body.model_dump(exclude={"datasets", "image_size", "force", "selection", "cycles", "add_cycles", "resume_only", "loss_type", "lr_schedule", "ema_update_every"}, exclude_none=True)
        try:
            return await asyncio.to_thread(
                ctrl.start_train, body.datasets, force=body.force, selection=body.selection,
                cycles=body.cycles, add_cycles=body.add_cycles, image_size=body.image_size, resume_only=body.resume_only,
                loss_type=body.loss_type, lr_schedule=body.lr_schedule, ema_update_every=body.ema_update_every,
                extra_train_options=extra or None,
            )
        except (ValueError, RuntimeError, InterruptedError) as exc:
            raise HTTPException(409, str(exc)) from exc

    @app.get("/api/settings")
    async def get_settings():
        return await asyncio.to_thread(ctrl.get_settings)

    @app.post("/api/settings")
    async def save_settings(body: SettingsBody):
        try:
            train_dict = body.train.model_dump(exclude_unset=True) if body.train else None
            return await asyncio.to_thread(
                ctrl.update_settings,
                train=train_dict,
                sample=body.sample,
                score=body.score,
                storage=body.storage,
                reset_defaults=body.reset_defaults,
            )
        except (ValueError, RuntimeError) as exc:
            raise HTTPException(409, scrub(str(exc))) from exc

    @app.post("/api/eval/run")
    async def eval_run(body: EvalRunBody):
        try:
            return await asyncio.to_thread(
                ctrl.run_post_training_tests,
                sample_steps=body.sample_steps,
                guidance=body.guidance,
                val_images=body.val_images,
                prompt_images=body.prompt_images,
                kid_images=body.kid_images,
            )
        except (ValueError, RuntimeError, FileNotFoundError) as exc:
            raise HTTPException(409, scrub(str(exc))) from exc

    @app.get("/api/graphs")
    async def list_graphs():
        return {"graphs": await asyncio.to_thread(ctrl.list_graphs)}

    @app.get("/api/graphs/{filename}")
    async def get_graph(filename: str):
        try:
            fp = await asyncio.to_thread(ctrl.graph_path, filename)
        except (ValueError, FileNotFoundError) as exc:
            raise HTTPException(404, "Graph image unavailable.") from exc
        return FileResponse(fp, media_type="image/png", headers={"Cache-Control": "no-store"})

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
            default_sample = ctrl.c["sample"]
            steps = body.steps if "steps" in body.model_fields_set else int(default_sample["steps"])
            guidance = body.cfg if "cfg" in body.model_fields_set else float(default_sample["guidance"])
            image = await asyncio.to_thread(
                ctrl.generate, body.prompt, steps, guidance, body.seed, body.request_id,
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

    @app.post("/api/projects/{project_id}/inspect")
    async def inspect_project(project_id: str):
        try:
            return await asyncio.to_thread(ctrl.inspect_project, project_id)
        except (ValueError, RuntimeError) as exc:
            raise HTTPException(409, scrub(str(exc))) from exc

    @app.get("/api/projects/{project_id}/checkpoints/{filename}/download")
    async def download_project_checkpoint(project_id: str, filename: str):
        try:
            path = await asyncio.to_thread(ctrl.checkpoint_download, project_id, filename)
        except (OSError, ValueError, FileNotFoundError) as exc:
            raise HTTPException(404, "Checkpoint unavailable.") from exc
        return FileResponse(path, media_type="application/octet-stream", filename=path.name,
                            headers={"X-Content-Type-Options": "nosniff"})

    @app.get("/api/hf/status")
    async def hf_status():
        info = await asyncio.to_thread(ctrl.hf.public_status)
        active = ctrl.projects.get_active()
        versions = await asyncio.to_thread(ctrl.projects.list_versions, active["id"]) if active else []
        info["version_count"] = len(versions)
        info["latest_version"] = versions[0]["label"] if versions else None
        return info

    @app.post("/api/hf/connect")
    async def hf_connect(request: Request):
        # Strictly one-time Kaggle secret scan: never re-scans HF_TOKEN after startup check.
        info = await asyncio.to_thread(ctrl.hf.auto_connect, from_env=False, force=True)
        if info.get("connected"):
            await discover_connected_projects()
        if info.get("connected") or ctrl.hf.is_connected():
            request.state.remember_lab = True
        return info

    def _check_same_origin(req: Request) -> None:
        from urllib.parse import urlparse
        origin = req.headers.get("origin", "").strip()
        # Notebook clients use cookie authentication and JSON without browser headers.
        # Browser writes must match the full origin, including the effective port.
        if not origin and "origin" not in req.headers and not req.headers.get("sec-fetch-site"):
            return
        try:
            expected_scheme = "https" if secure else req.url.scheme
            expected = urlparse(f"{expected_scheme}://{req.headers.get('host', '')}")
            sent = urlparse(origin)
            default = 443 if expected_scheme == "https" else 80
            valid = (sent.scheme == expected_scheme and sent.hostname and sent.hostname == expected.hostname
                     and (sent.port or default) == (expected.port or default)
                     and sent.username is None and sent.password is None
                     and not (sent.path or sent.params or sent.query or sent.fragment))
        except ValueError:
            valid = False
        if not valid:
            raise HTTPException(403, "Cross-origin submission rejected.")

    @app.post("/api/hf/manual-connect")
    async def hf_manual_connect(body: ManualHfConnectBody, request: Request):
        from src.control.hf_sync import HfRateLimitError
        try:
            info = await asyncio.to_thread(ctrl.hf.manual_connect, body.token, repo_id=body.repo_id)
        except HfRateLimitError as exc:
            ctrl.log(f"HF Hub manual connect rate-limited: {scrub(str(exc))}")
            raise HTTPException(429, str(exc)) from exc
        except ValueError as exc:
            ctrl.log(f"HF Hub manual connect validation failed: {scrub(str(exc))}")
            raise HTTPException(400, str(exc)) from exc
        if info.get("connected"):
            saved = "token saved in the private vault" if info.get("has_saved_token") else "token available for this session only"
            ctrl.log(f"HF Hub connected to {info.get('repo_id') or 'private repo'}, {saved}.")
            await discover_connected_projects()
        else:
            step = info.get("failed_step") or info.get("manual_last_step") or "connect"
            kind = info.get("manual_last_kind") or ""
            tag = f"step={step}" + (f", kind={kind}" if kind else "")
            ctrl.log(f"HF Hub manual connect failed ({tag}): {scrub(str(info.get('error') or 'Unknown failure'))}")
        if info.get("connected") or ctrl.hf.is_connected():
            request.state.remember_lab = True
        return info

    @app.post("/api/hf/manual-clear")
    async def hf_manual_clear(request: Request):
        info = await asyncio.to_thread(ctrl.hf.clear_manual_credentials, delete_vault=True)
        ctrl.log("Manual HF Hub token cleared from session memory and private vault.")
        return info

    @app.get("/api/secrets/manual")
    async def secrets_manual_list():
        from src.control.secrets_scanner import list_manual_secrets, secret_diagnostics
        return {
            "manual_secrets": list_manual_secrets(),
            "secret_diag": secret_diagnostics(),
        }

    @app.post("/api/secrets/manual")
    async def secrets_manual_set(body: ManualSecretBody, request: Request):
        from src.control.secrets_scanner import (
            ManualSecretRateLimitError,
            list_manual_secrets,
            scan_hf_secrets,
            scan_kaggle_secrets,
            set_manual_secret,
        )
        try:
            meta = set_manual_secret(body.name, body.value)
        except ManualSecretRateLimitError as exc:
            raise HTTPException(429, str(exc)) from exc
        except ValueError as exc:
            raise HTTPException(400, str(exc)) from exc
        ctrl.log("Manual secret saved in session memory (value masked).")
        canon = meta.get("canonical_key")
        hf_info = ctrl.hf.public_status()
        if canon in ("HF_TOKEN", "HF_REPO_ID") and not hf_info.get("manual_active"):
            if scan_hf_secrets(_use_kaggle=False)["configured"]:
                hf_info = await asyncio.to_thread(ctrl.hf.auto_connect, from_env=True)
                if hf_info.get("connected"):
                    await discover_connected_projects()
        kaggle_info = ctrl.kaggle_guard.public_status()
        if canon in ("KAGGLE_USERNAME", "KAGGLE_KEY", "KAGGLE_API_TOKEN"):
            if scan_kaggle_secrets(_use_kaggle=False)["configured"]:
                kaggle_info = await asyncio.to_thread(ctrl.kaggle_guard.scan_and_verify_api, from_env=True)
        return {
            "ok": True,
            "saved_name": meta["name"],
            "canonical_key": canon,
            "is_known": meta["is_known"],
            "manual_secrets": list_manual_secrets(),
            "hf": hf_info,
            "kaggle_guard": kaggle_info,
        }

    @app.post("/api/secrets/manual/delete")
    async def secrets_manual_delete(body: DeleteManualSecretBody, request: Request):
        from src.control.secrets_scanner import delete_manual_secret, list_manual_secrets
        try:
            res = delete_manual_secret(body.name)
        except ValueError as exc:
            raise HTTPException(400, str(exc)) from exc
        ctrl.log("Manual secret removed from session memory.")
        canon = res.get("canonical_key")
        hf_info = ctrl.hf.public_status()
        if res["removed"] and canon in ("HF_TOKEN", "HF_REPO_ID") and not hf_info.get("manual_active"):
            hf_info = await asyncio.to_thread(ctrl.hf.auto_connect, from_env=True)
        kaggle_info = ctrl.kaggle_guard.public_status()
        if res["removed"] and canon in ("KAGGLE_USERNAME", "KAGGLE_KEY", "KAGGLE_API_TOKEN"):
            kaggle_info = await asyncio.to_thread(ctrl.kaggle_guard.scan_and_verify_api, from_env=True)
        return {
            "ok": True,
            "removed": res["removed"],
            "name": res["name"],
            "manual_secrets": list_manual_secrets(),
            "hf": hf_info,
            "kaggle_guard": kaggle_info,
        }

    @app.post("/api/secrets/manual/clear")
    async def secrets_manual_clear(request: Request):
        from src.control.secrets_scanner import clear_manual_secrets, list_manual_secrets
        before_entries = list_manual_secrets()
        had_hf = any(e.get("canonical_key") in ("HF_TOKEN", "HF_REPO_ID") for e in before_entries)
        had_kaggle = any(e.get("canonical_key") in ("KAGGLE_USERNAME", "KAGGLE_KEY", "KAGGLE_API_TOKEN") for e in before_entries)
        cleared = clear_manual_secrets()
        hf_info = ctrl.hf.public_status()
        if hf_info.get("has_saved_token"):
            ctrl.log("All manual secrets cleared from session memory (saved HF Hub vault remains stored until cleared via HF Hub Disconnect/Clear).")
        else:
            ctrl.log("All manual secrets cleared from session memory.")
        if had_hf and not hf_info.get("manual_active"):
            hf_info = await asyncio.to_thread(ctrl.hf.auto_connect, from_env=True)
        kaggle_info = (
            await asyncio.to_thread(ctrl.kaggle_guard.scan_and_verify_api, from_env=True)
            if had_kaggle else ctrl.kaggle_guard.public_status()
        )
        return {
            "ok": True,
            "cleared": cleared,
            "manual_secrets": list_manual_secrets(),
            "hf": hf_info,
            "kaggle_guard": kaggle_info,
        }

    @app.post("/api/hf/scan")
    async def hf_scan():
        try:
            projects = await asyncio.to_thread(ctrl.scan_and_import_hf_projects)
            return {"projects": projects, "count": len(projects)}
        except Exception as exc:
            raise HTTPException(409, scrub(str(exc))) from exc

    @app.post("/api/hf/enforce-retention")
    async def hf_enforce_retention():
        try:
            return await asyncio.to_thread(ctrl.enforce_retention)
        except Exception as exc:
            raise HTTPException(409, scrub(str(exc))) from exc

    @app.post("/api/hf/reclaim-storage")
    async def hf_reclaim_storage():
        try:
            return await asyncio.to_thread(ctrl.enforce_retention, mode="remote")
        except Exception as exc:
            raise HTTPException(409, scrub(str(exc))) from exc

    @app.post("/api/hf/sync")
    async def hf_sync(project_id: str | None = None):
        try:
            return await asyncio.to_thread(ctrl.sync_project_hf, project_id)
        except (ValueError, FileNotFoundError, RuntimeError) as exc:
            raise HTTPException(409, scrub(str(exc))) from exc

    @app.post("/api/hf/restore")
    async def hf_restore(project_id: str | None = None):
        try:
            res = await asyncio.to_thread(ctrl.restore_project_hf, project_id)
            return {"restored": res}
        except (ValueError, RuntimeError) as exc:
            raise HTTPException(409, scrub(str(exc))) from exc

    @app.get("/api/kaggle/status")
    async def kaggle_status():
        return await asyncio.to_thread(ctrl.kaggle_guard.public_status)

    @app.post("/api/kaggle/handoff")
    async def kaggle_handoff():
        try:
            return await asyncio.to_thread(ctrl._emit_kaggle_beacon, "manual_status", note="Triggered from UI", notify_remote=True)
        except Exception as exc:
            raise HTTPException(409, scrub(str(exc))) from exc

    @app.post("/api/backup/retry")
    async def retry_backup():
        retried = 0
        for bk in (ctrl._data_backup, ctrl._train_backup):
            if bk is not None:
                retried += await asyncio.to_thread(bk.retry_pending)
        return {"retried": retried}

    @app.get("/api/diagnostics")
    async def diagnostics_get(run_id: str | None = None):
        try:
            return await asyncio.to_thread(ctrl.get_diagnostics, run_id)
        except ValueError as exc:
            raise HTTPException(400, str(exc)) from exc
        except FileNotFoundError as exc:
            raise HTTPException(404, str(exc)) from exc

    @app.post("/api/diagnostics/start")
    async def diagnostics_start(body: DiagnosticsStartBody):
        try:
            return await asyncio.to_thread(ctrl.start_diagnostics, body.model_dump())
        except (ValueError, RuntimeError) as exc:
            raise HTTPException(409, scrub(str(exc))) from exc

    @app.post("/api/diagnostics/stop")
    async def diagnostics_stop():
        return await asyncio.to_thread(ctrl.stop_diagnostics)

    @app.post("/api/diagnostics/end-stage")
    async def diagnostics_end_stage(body: EndFidelityStageBody):
        try:
            return await asyncio.to_thread(ctrl.end_fidelity_stage, body.run_id, body.stage_id)
        except (ValueError, RuntimeError) as exc:
            raise HTTPException(409, scrub(str(exc))) from exc

    @app.post("/api/diagnostics/resume")
    async def diagnostics_resume():
        try:
            return await asyncio.to_thread(ctrl.resume_after_diagnostics)
        except (ValueError, RuntimeError, InterruptedError) as exc:
            raise HTTPException(409, scrub(str(exc))) from exc

    @app.post("/api/diagnostics/dismiss")
    async def diagnostics_dismiss():
        return await asyncio.to_thread(ctrl.dismiss_diag_paused)

    @app.get("/api/diagnostics/download")
    async def diagnostics_download(format: str = "zip", run_id: str | None = None):
        try:
            fp, filename, media = await asyncio.to_thread(ctrl.diagnostics_download_path, format, run_id)
        except ValueError as exc:
            raise HTTPException(400, str(exc)) from exc
        except FileNotFoundError as exc:
            raise HTTPException(404, str(exc)) from exc
        if not fp.is_file():
            raise HTTPException(404, "Diagnostic file is not ready yet.")
        return FileResponse(
            fp,
            media_type=media,
            filename=filename,
            headers={
                "X-Content-Type-Options": "nosniff",
                "Cache-Control": "no-store",
            },
        )

    @app.get("/api/diagnostics/chart/{filename}")
    async def diagnostics_chart(filename: str, run_id: str | None = None):
        try:
            fp = await asyncio.to_thread(ctrl.diagnostics_chart_path, filename, run_id)
        except ValueError as exc:
            raise HTTPException(400, str(exc)) from exc
        except FileNotFoundError as exc:
            raise HTTPException(404, "Chart not found.") from exc
        return FileResponse(fp, media_type="image/png", headers={"Cache-Control": "no-store", "X-Content-Type-Options": "nosniff"})

    app.state.controller = ctrl
    return app
