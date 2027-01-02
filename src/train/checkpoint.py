"""Full training checkpoints (keep 3), atomic async saving, weights_only=True RNG serialization."""
import copy
import gc
import math
import time
import zipfile
import os
import random
import threading
from pathlib import Path
from typing import Any, Callable

import numpy as np
import torch

from src.config import check_disk, digest, read_json


def _safe_unlink(path: Path) -> None:
    """Unlink with gc.collect() + retry to handle transient Windows mmap locks."""
    for attempt in range(8):
        try:
            path.unlink(missing_ok=True)
            return
        except PermissionError:
            if os.name != "nt" or attempt == 7:
                raise
            gc.collect()
            time.sleep(0.02 * (attempt + 1))


def _safe_replace(src: Path, dst: Path) -> None:
    """Replace with gc.collect() + retry to handle transient Windows mmap locks."""
    for attempt in range(8):
        try:
            src.replace(dst)
            return
        except PermissionError:
            if os.name != "nt" or attempt == 7:
                raise
            gc.collect()
            time.sleep(0.02 * (attempt + 1))


def checkpoints_dir(train_dir: Path) -> Path:
    d = train_dir / "checkpoints"
    d.mkdir(parents=True, exist_ok=True)
    return d


def list_checkpoints(train_dir: Path) -> list[Path]:
    return sorted((p for p in checkpoints_dir(train_dir).glob("step-*.pt")
                   if not p.is_symlink() and p.is_file() and p.stem[5:].isdigit()), reverse=True)


def unwrap_model(net):
    """Unwrap torch.compile (_orig_mod) or DDP (.module) so state_dict keys are always canonical."""
    cur = net
    for _ in range(3):
        if hasattr(cur, "_orig_mod"):
            cur = cur._orig_mod
        elif hasattr(cur, "module"):
            cur = cur.module
        else:
            break
    return cur


def _canonical_state_dict(state_dict: dict[str, Any]) -> dict[str, Any]:
    out = {}
    for k, v in state_dict.items():
        clean_k = k.removeprefix("_orig_mod.").removeprefix("module.").removeprefix("_orig_mod.")
        out[clean_k] = v.detach().to("cpu", copy=True) if torch.is_tensor(v) else v
    return out


def _cpu_clone(obj: Any) -> Any:
    if torch.is_tensor(obj):
        return obj.detach().to("cpu", copy=True)
    if isinstance(obj, dict):
        return {k: _cpu_clone(v) for k, v in obj.items()}
    if isinstance(obj, list):
        return [_cpu_clone(v) for v in obj]
    if isinstance(obj, tuple):
        return tuple(_cpu_clone(v) for v in obj)
    return obj


def _serialize_py_rng(state: tuple) -> dict[str, Any]:
    # random.getstate() returns (version, internal_tuple, gauss_next)
    version, internal, gauss = state
    return {"version": int(version), "internal": [int(x) for x in internal], "gauss": None if gauss is None else float(gauss)}


def _deserialize_py_rng(data: dict[str, Any]) -> tuple:
    return (int(data["version"]), tuple(int(x) for x in data["internal"]), data.get("gauss"))


def _serialize_np_rng(state: tuple) -> dict[str, Any]:
    # np.random.get_state() returns (algo, uint32_ndarray, pos, has_gauss, cached_gaussian)
    algo, keys, pos, has_gauss, cached = state
    return {
        "algo": str(algo),
        "keys": torch.from_numpy(np.array(keys, dtype=np.uint32, copy=True)),
        "pos": int(pos),
        "has_gauss": int(has_gauss),
        "cached": float(cached),
    }


def _deserialize_np_rng(data: dict[str, Any]) -> tuple:
    keys = data["keys"].cpu().numpy().astype(np.uint32, copy=True)
    return (str(data["algo"]), keys, int(data["pos"]), int(data["has_gauss"]), float(data["cached"]))


def capture_rng_states(gen: torch.Generator | None = None) -> dict[str, Any]:
    """Capture RNG states using pure tensors and JSON primitives for weights_only=True safety."""
    state: dict[str, Any] = {
        "python": _serialize_py_rng(random.getstate()),
        "numpy": _serialize_np_rng(np.random.get_state()),
        "torch": torch.get_rng_state().cpu().clone(),
    }
    if torch.cuda.is_available():
        state["cuda"] = [s.cpu().clone() for s in torch.cuda.get_rng_state_all()]
    if gen is not None:
        state["gen"] = gen.get_state().cpu().clone()
    return state


def restore_rng_states(state: dict[str, Any] | None, gen: torch.Generator | None = None) -> None:
    if not state:
        return
    try:
        if "python" in state and isinstance(state["python"], dict):
            random.setstate(_deserialize_py_rng(state["python"]))
        elif "python" in state and isinstance(state["python"], tuple):
            random.setstate(state["python"])
        if "numpy" in state and isinstance(state["numpy"], dict):
            np.random.set_state(_deserialize_np_rng(state["numpy"]))
        elif "numpy" in state and isinstance(state["numpy"], tuple):
            np.random.set_state(state["numpy"])
        if "torch" in state:
            torch.set_rng_state(state["torch"].cpu())
        if "cuda" in state and torch.cuda.is_available():
            cuda_states = state["cuda"]
            if len(cuda_states) == torch.cuda.device_count():
                torch.cuda.set_rng_state_all([s.cpu() for s in cuda_states])
        if gen is not None and "gen" in state and torch.is_tensor(state["gen"]):
            gen.set_state(state["gen"].cpu())
    except Exception as exc:
        raise ValueError("Invalid RNG state") from exc


def snapshot_checkpoint(
    c: dict,
    net,
    ema,
    optimizer,
    scaler,
    scheduler_state: dict,
    *,
    step: int,
    data_pos: int,
    manifest_hash: str,
    lr_factor: float = 1.0,
    gen: torch.Generator | None = None,
    ema_fast=None,
) -> dict:
    base_net = unwrap_model(net)
    base_ema = unwrap_model(ema)
    snap = {
        "model": _canonical_state_dict(base_net.state_dict()),
        "ema": _canonical_state_dict(base_ema.state_dict()),
        "optimizer": _cpu_clone(optimizer.state_dict()),
        "scaler": _cpu_clone(scaler.state_dict()),
        "schema": 2, "attempts": scheduler_state.get("attempts", step),
        "scheduler": dict(scheduler_state),
        "step": int(step),
        "data_pos": int(data_pos),
        "rng": capture_rng_states(gen),
        "model_config_hash": digest(c["model"], 20),
        "manifest_hash": manifest_hash,
        "flow_convention": "noise_t1_data_t0",
        "time_shift": float(c["train"].get("time_shift", 0.0)),
        "loss_type": str(c["train"].get("loss_type", "sc_hfr_latent")),
        "image_size": int(c["data"]["image_size"]),
        "project_id": c.get("project_id"),
        "lr_factor": float(lr_factor),
    }
    if ema_fast is not None:
        snap["ema_fast"] = _canonical_state_dict(unwrap_model(ema_fast).state_dict())
    return snap


def write_named_checkpoint(train_dir: Path, name: str, src_path_or_state: Path | dict, *, c: dict | None = None) -> Path:
    """Atomically publish last.pt, best.pt, or autoguidance.pt (exempt from step-*.pt pruning)."""
    import shutil
    if name not in ("last", "best", "autoguidance"):
        raise ValueError(f"Unsupported named checkpoint: {name}")
    ckpt_dir = checkpoints_dir(train_dir)
    if c is not None:
        if isinstance(src_path_or_state, Path):
            est_bytes = src_path_or_state.stat().st_size
        else:
            est_mult = 6 if "ema_fast" in src_path_or_state else 5
            est_bytes = sum(t.numel() * t.element_size() for t in src_path_or_state["model"].values()) * est_mult
        check_disk(c, ckpt_dir, extra_gb=est_bytes / 2**30)
    dest = ckpt_dir / f"{name}.pt"
    tmp = dest.with_suffix(f".{os.getpid()}.{threading.get_ident()}.part")
    try:
        if isinstance(src_path_or_state, Path):
            shutil.copyfile(src_path_or_state, tmp)
        else:
            torch.save(src_path_or_state, tmp)
        with zipfile.ZipFile(tmp) as archive:
            if archive.testzip() is not None:
                raise ValueError(f"Corrupted {name}.pt write")
        loaded = torch.load(tmp, weights_only=True, map_location="cpu", mmap=True)
        try:
            if not isinstance(loaded, dict) or "step" not in loaded or "model" not in loaded:
                raise ValueError(f"Invalid {name}.pt readback")
            if isinstance(src_path_or_state, dict):
                if loaded.get("step") != src_path_or_state.get("step") or loaded.get("manifest_hash") != src_path_or_state.get("manifest_hash"):
                    raise ValueError(f"{name}.pt readback mismatch")
        finally:
            del loaded
        with tmp.open("r+b") as stream:
            os.fsync(stream.fileno())
        _safe_replace(tmp, dest)
    except BaseException:
        _safe_unlink(tmp)
        raise
    return dest


def publish_verified_checkpoint(train_dir: Path, name: str, source: Path, *, c: dict | None = None) -> None:
    """Publish an already verified immutable numbered checkpoint under a second name."""
    if name not in ("last", "best"):
        raise ValueError("Unsupported checkpoint alias")
    dest = checkpoints_dir(train_dir) / f"{name}.pt"
    link = dest.with_suffix(f".{os.getpid()}.{threading.get_ident()}.link")
    try:
        os.link(source, link)
        link.replace(dest)
    except OSError:
        write_named_checkpoint(train_dir, name, source, c=c)
    finally:
        link.unlink(missing_ok=True)


def write_checkpoint(
    c: dict,
    train_dir: Path,
    state: dict,
    backup_cb=None,
    is_pending_upload: Callable[[Path], bool] | None = None,
) -> Path:
    step = int(state["step"])
    ckpt_dir = checkpoints_dir(train_dir)
    est_mult = 6 if "ema_fast" in state else 5
    est_bytes = sum(t.numel() * t.element_size() for t in state["model"].values()) * est_mult
    check_disk(c, ckpt_dir, extra_gb=est_bytes / 2**30)
    dest = ckpt_dir / f"step-{step:09d}.pt"
    tmp = dest.with_suffix(f".{os.getpid()}.{threading.get_ident()}.part")
    try:
        torch.save(state, tmp)
        with zipfile.ZipFile(tmp) as archive:
            if archive.testzip() is not None:
                raise ValueError("Corrupted checkpoint write")
        # Prove the file can be read by the restricted loader before publish/prune.
        loaded = torch.load(tmp, weights_only=True, map_location="cpu", mmap=True)
        try:
            if loaded["step"] != step or loaded["manifest_hash"] != state["manifest_hash"]:
                raise ValueError("Checkpoint readback mismatch")
        finally:
            del loaded
        with tmp.open("r+b") as stream:
            os.fsync(stream.fileno())
        _safe_replace(tmp, dest)
    except BaseException:
        _safe_unlink(tmp)
        raise
    if backup_cb:
        backup_cb(dest, step)
    keep = max(1, int(c["train"]["keep_checkpoints"]))
    def stable_topology(snapshot):
        topology = snapshot.get("scheduler", {}).get("topology")
        if not isinstance(topology, dict):
            return topology
        # An automatic memory reduction changes batch size within the same run.
        return {k: v for k, v in topology.items() if k not in ("oom", "batch", "effective")}

    current = []
    for candidate in list_checkpoints(train_dir):
        if candidate == dest:
            current.append(candidate)
            continue
        prior = None
        try:
            prior = torch.load(candidate, weights_only=True, map_location="cpu", mmap=True)
            if (prior.get("manifest_hash") == state["manifest_hash"]
                    and prior.get("model_config_hash") == state["model_config_hash"]
                    and stable_topology(prior) == stable_topology(state)
                    and 0 <= prior["step"] < step and candidate.stem == f"step-{prior['step']:09d}"):
                current.append(candidate)
        except Exception as exc:
            print(f"Preserving unrecognized checkpoint {candidate.name}: {exc}",flush=True)
        finally:
            del prior
    pending_doc = read_json(train_dir / "hf_pending.json", {}) or {}
    held_paths = {str(Path(p).resolve()) for p in (pending_doc.get("paths") or ()) if p}
    for old in current[keep:]:
        if is_pending_upload is not None and is_pending_upload(old):
            continue
        if str(old.resolve()) in held_paths:
            continue
        _safe_unlink(old)
    # The numbered checkpoint has already been verified and is only ever replaced atomically.
    publish_verified_checkpoint(train_dir, "last", dest, c=c)
    print(f"Checkpoint saved: {dest.name}", flush=True)
    return dest


def _validate_adamw_opt(opt: dict, params: list, state: dict, optimizer=None) -> None:
    ids = [i for g in opt["param_groups"] for i in g["params"]]
    if len(ids) != len(params) or len(set(ids)) != len(ids) or not set(opt["state"]).issubset(ids):
        raise ValueError("Invalid optimizer layout")
    if state["step"] and state["scheduler"].get("topology") and set(ids) != set(opt["state"]):
        raise ValueError("Missing optimizer moments")
    if optimizer is not None and [len(g["params"]) for g in opt["param_groups"]] != [len(g["params"]) for g in optimizer.param_groups]:
        raise ValueError("Optimizer groups changed")
    for g in opt["param_groups"]:
        if not (0 < g["lr"] < math.inf and 0 < g["eps"] < math.inf and len(g["betas"]) == 2
                and all(0 <= b < 1 for b in g["betas"]) and 0 <= g["weight_decay"] < math.inf):
            raise ValueError("Invalid optimizer hyperparameters")
    check_shapes = optimizer is not None or len(opt["param_groups"]) == 1
    for idx, p in zip(ids, params):
        if idx in opt["state"]:
            moments = opt["state"][idx]
            for name in ("exp_avg", "exp_avg_sq"):
                if (check_shapes and moments[name].shape != p.shape) or not torch.isfinite(moments[name]).all():
                    raise ValueError("Invalid optimizer moments")
            if not 0 <= float(moments["step"]) < math.inf or (moments["exp_avg_sq"] < 0).any():
                raise ValueError("Invalid optimizer step")


def _restore_decay_groups(opt, net, optimizer):
    """Map a legacy flat AdamW group to the same parameters in decay/no-decay order."""
    if optimizer is None or len(opt.get("param_groups", [])) != 1 or len(optimizer.param_groups) <= 1:
        return
    old = opt["param_groups"][0]
    live = {id(p) for g in optimizer.param_groups for p in g["params"]}
    original = [p for p in net.parameters() if id(p) in live]
    if len(original) != len(old["params"]):
        raise ValueError("Cannot map legacy AdamW parameter IDs")
    original_ids = {id(p): key for p, key in zip(original, old["params"], strict=True)}
    opt["param_groups"] = [
        dict(old, params=[original_ids[id(p)] for p in g["params"]], weight_decay=g["weight_decay"])
        for g in optimizer.param_groups
    ]


def _validate_state(state, net, optimizer, scaler):
    if not isinstance(state, dict) or state.get("schema",1) not in (1,2):
        raise ValueError("Unknown checkpoint schema")
    if not {"model","ema","optimizer","scaler","step","data_pos","rng","manifest_hash","model_config_hash","scheduler"} <= state.keys():
        raise ValueError("Missing checkpoint fields")
    for k in ("step","data_pos","attempts"):
        v = state.get(k,state["step"])
        if type(v) is not int or v < 0:
            raise ValueError("Invalid progress")
    if state.get("attempts",state["step"]) < state["step"] or not isinstance(state["scheduler"],dict):
        raise ValueError("Invalid schedule")
    if not 0 < float(state.get("lr_factor",1)) < math.inf:
        raise ValueError("Invalid learning rate")
    scheduler = state["scheduler"]
    if "schedule_batch" in scheduler and (type(scheduler["schedule_batch"]) is not int or scheduler["schedule_batch"] < 1):
        raise ValueError("Invalid initial effective batch")
    if "schfr_state" in scheduler:
        sh = scheduler["schfr_state"]
        if isinstance(sh, torch.Tensor):
            valid_17 = sh.shape == (17,) and sh.dtype == torch.float32 and torch.isfinite(sh).all() and (sh > 0).all()
            valid_19 = (
                sh.shape == (19,) and sh.dtype == torch.float32 and torch.isfinite(sh).all()
                and (sh[:17] > 0).all() and 0.0 <= float(sh[17].item()) <= 1.0 and float(sh[18].item()) >= 0.0
            )
            valid_20 = (
                sh.shape == (20,) and sh.dtype == torch.float32 and torch.isfinite(sh).all()
                and (sh[:17] > 0).all() and 0.0 <= float(sh[17].item()) <= 1.0
                and float(sh[18].item()) >= 0.0 and float(sh[19].item()) > 0.0
            )
            if not (valid_17 or valid_19 or valid_20):
                raise ValueError("Invalid SC-HFR calibration tensor")
        elif not isinstance(sh, dict):
            raise ValueError("Invalid SC-HFR calibration state")
    origin = scheduler.get("dataset_start_step", 0)
    if type(origin) is not int or not 0 <= origin <= state["step"]:
        raise ValueError("Invalid dataset start step")
    if "trained_images" in scheduler:
        count = scheduler["trained_images"]
        if type(count) is not int or not state["step"] - origin <= count <= state["data_pos"]:
            raise ValueError("Invalid number of trained images")
    if scheduler.get("topology") is not None:
        topo = scheduler["topology"]
        if (not isinstance(topo, dict) or scheduler.get("noise_schema") != 1 or state.get("attempts") != scheduler.get("attempts")
                or type(scheduler.get("horizon")) is not int or scheduler["horizon"] < state["step"]
                or any(type(topo.get(k)) is not int or topo[k] < 1 for k in ("world","batch","accum"))
                or topo.get("effective") != topo["world"] * topo["batch"] * topo["accum"]):
            raise ValueError("Inconsistent resume metadata")
    expected = net.state_dict()
    for part in ("model", "ema") + (("ema_fast",) if "ema_fast" in state else ()):
        weights = _canonical_state_dict(state[part])
        if weights.keys() != expected.keys() or len(weights) != len(state[part]):
            raise ValueError("State keys mismatch")
        for k,v in weights.items():
            if v.shape != expected[k].shape or v.dtype != expected[k].dtype or not torch.isfinite(v).all():
                raise ValueError(f"Invalid tensor {part}.{k}")
        state[part] = weights
    opt = state["optimizer"]
    if isinstance(opt, dict) and opt.get("kind") == "combined_muon_adamw":
        if optimizer is not None and not hasattr(optimizer, "muon"):
            raise ValueError("Checkpoint uses Muon+AdamW; switch train.optimizer to muon.")
        if not {"adamw", "muon"} <= opt.keys():
            raise ValueError("Incomplete Muon+AdamW optimizer state")
        for part_name in ("adamw", "muon"):
            if not isinstance(opt[part_name], dict) or not {"param_groups", "state"} <= opt[part_name].keys():
                raise ValueError(f"Invalid {part_name} optimizer state")
        if optimizer is not None:
            adam_params = [p for g in optimizer.adamw.param_groups for p in g["params"]]
            _restore_decay_groups(opt["adamw"], net, optimizer.adamw)
            _validate_adamw_opt(opt["adamw"], adam_params, state, optimizer.adamw)
            muon_opt = opt["muon"]
            muon_params = [p for g in optimizer.muon.param_groups for p in g["params"]]
            ids = [i for g in muon_opt["param_groups"] for i in g["params"]]
            if len(ids) != len(muon_params) or len(set(ids)) != len(ids) or not set(muon_opt["state"]).issubset(ids):
                raise ValueError("Invalid Muon optimizer layout")
            if state["step"] and state["scheduler"].get("topology") and set(ids) != set(muon_opt["state"]):
                raise ValueError("Missing Muon optimizer state")
            if [len(g["params"]) for g in muon_opt["param_groups"]] != [len(g["params"]) for g in optimizer.muon.param_groups]:
                raise ValueError("Muon optimizer groups changed")
            for g in muon_opt["param_groups"]:
                if not (0 < g["lr"] < math.inf and 0 <= g["weight_decay"] < math.inf and 0 <= g["momentum"] < 1):
                    raise ValueError("Invalid Muon hyperparameters")
            for idx, p in zip(ids, muon_params):
                if idx in muon_opt["state"] and "momentum_buffer" in muon_opt["state"][idx]:
                    buf = muon_opt["state"][idx]["momentum_buffer"]
                    if buf.shape != p.shape or buf.dtype != p.dtype or not torch.isfinite(buf).all():
                        raise ValueError("Invalid Muon momentum buffer")
        else:
            muon_opt = opt["muon"]
            ids = [i for g in muon_opt["param_groups"] for i in g["params"]]
            if len(set(ids)) != len(ids) or not set(muon_opt["state"]).issubset(ids):
                raise ValueError("Invalid Muon optimizer layout")
            if state["step"] and state["scheduler"].get("topology") and set(ids) != set(muon_opt["state"]):
                raise ValueError("Missing Muon optimizer state")
            adam_ids = [i for g in opt["adamw"]["param_groups"] for i in g["params"]]
            if len(set(adam_ids)) != len(adam_ids) or not set(opt["adamw"]["state"]).issubset(adam_ids):
                raise ValueError("Invalid AdamW optimizer layout")
            if state["step"] and state["scheduler"].get("topology") and set(adam_ids) != set(opt["adamw"]["state"]):
                raise ValueError("Missing AdamW optimizer state")
            for g in opt["adamw"]["param_groups"]:
                if not (0 < g["lr"] < math.inf and 0 < g["eps"] < math.inf and len(g["betas"]) == 2
                        and all(0 <= b < 1 for b in g["betas"]) and 0 <= g["weight_decay"] < math.inf):
                    raise ValueError("Invalid AdamW optimizer hyperparameters")
            for st_entry in opt["adamw"]["state"].values():
                step_val = st_entry.get("step")
                if step_val is not None and not (0 <= float(step_val) < math.inf):
                    raise ValueError("Invalid AdamW step counter")
                for name in ("exp_avg", "exp_avg_sq"):
                    if name not in st_entry or not torch.isfinite(st_entry[name]).all():
                        raise ValueError("Invalid optimizer moments")
                if (st_entry["exp_avg_sq"] < 0).any():
                    raise ValueError("Negative AdamW second moment")
            for g in muon_opt["param_groups"]:
                if not (0 < g["lr"] < math.inf and 0 <= g["weight_decay"] < math.inf and 0 <= g["momentum"] < 1):
                    raise ValueError("Invalid Muon hyperparameters")
            for st_entry in muon_opt["state"].values():
                if "momentum_buffer" in st_entry and not torch.isfinite(st_entry["momentum_buffer"]).all():
                    raise ValueError("Invalid Muon momentum buffer")
    else:
        if optimizer is not None and hasattr(optimizer, "muon"):
            raise ValueError("Checkpoint uses AdamW; switch train.optimizer to adamw.")
        adam_params = [p for g in optimizer.param_groups for p in g["params"]] if optimizer is not None else list(net.parameters())
        _restore_decay_groups(opt, net, optimizer)
        _validate_adamw_opt(opt, adam_params, state, optimizer)
    if scaler is not None:
        copy.deepcopy(scaler).load_state_dict(state["scaler"])
    rng = state["rng"]
    random.Random().setstate(_deserialize_py_rng(rng["python"]))
    np.random.RandomState().set_state(_deserialize_np_rng(rng["numpy"]))
    torch.Generator().set_state(rng["torch"])
    if "gen" in rng and not state["scheduler"].get("noise_schema"):
        torch.Generator(device=next(net.parameters()).device).set_state(rng["gen"])


def load_checkpoint(
    c: dict,
    train_dir: Path,
    net,
    ema,
    optimizer,
    scaler,
    manifest_hash: str,
    *,
    force: bool = False,
    path: Path | None = None,
    gen: torch.Generator | None = None,
    topology: dict | None = None,
    ema_fast=None,
    allow_extend_horizon: bool = False,
    verify_zip: bool = True,
    legacy_recipe: str | None = None,
) -> dict:
    failures = []
    candidates = [path] if path is not None else list_checkpoints(train_dir)
    if path is None and not candidates:
        last_pt = checkpoints_dir(train_dir) / "last.pt"
        if last_pt.is_file():
            candidates = [last_pt]
    expected_model_hash = digest(c["model"], 20)
    base_net = unwrap_model(net)
    base_ema = unwrap_model(ema) if ema is not None else None
    base_ema_fast = unwrap_model(ema_fast) if ema_fast is not None else None
    for file in candidates:
        if file is None or file.is_symlink() or not file.is_file():
            failures.append("Checkpoint missing or unsafe")
            continue
        try:
            if verify_zip:
                with zipfile.ZipFile(file) as archive:
                    if archive.testzip() is not None:
                        raise ValueError("Checkpoint checksum error")
            state = torch.load(file, weights_only=True, map_location="cpu")
            if file.name.startswith("step-") and file.stem != f"step-{state['step']:09d}":
                raise ValueError("Checkpoint filename and saved step disagree")
            if state.get("flow_convention") and state["flow_convention"] != "noise_t1_data_t0":
                raise ValueError(f"Incompatible flow convention in checkpoint: {state['flow_convention']}")
            if "time_shift" in state and state["time_shift"] != float(c["train"].get("time_shift", 0.0)):
                raise ValueError(f"Checkpoint requires train.time_shift={state['time_shift']}")
            if c.get("project_id") and state.get("project_id") and c["project_id"] != state["project_id"]:
                raise ValueError("Checkpoint belongs to a different project")
            if state["model_config_hash"] != expected_model_hash:
                raise ValueError("Model config changed since the last checkpoint")
            if not force and state["manifest_hash"] != manifest_hash:
                raise ValueError("Dataset manifest changed since the last checkpoint")
            new_dataset = bool(topology and c.get("project_id") and state["manifest_hash"] != manifest_hash)
            _validate_state(state,base_net,optimizer,scaler)
            if topology:
                old = state["scheduler"].get("topology")
                if state.get("loss_type", "sc_hfr_latent") != "sc_hfr_latent":
                    raise ValueError("This checkpoint used a different training method. Keep it for inference and start a new Fixed SC-HFR project.")
                allowed_recipes = {topology["recipe"]}
                if legacy_recipe:
                    allowed_recipes.add(legacy_recipe)
                if old and (old.get("recipe") not in allowed_recipes
                            or any(old.get(k) != topology[k] for k in ("world", "accum"))):
                    raise ValueError("Training topology or recipe changed. Start a new run.")
                # A new split starts its own schedule. A small pilot may have capped
                # the auto batch below the best usable size for the full dataset.
                resize = (new_dataset and c["train"]["batch_per_gpu"] == "auto")
                if old and old["batch"] != topology["batch"] and not resize and not (
                        topology.get("oom") and topology["batch"] < old["batch"]):
                    raise ValueError("Effective batch changed. Restore the original batch.")
                if not old and topology["world"] > 1:
                    raise ValueError("Cannot exactly resume legacy distributed RNG")
                origin = state["step"] if new_dataset else state["scheduler"].get("dataset_start_step", 0)
                horizon = origin + c["train"]["total_steps"]
                if not new_dataset and not allow_extend_horizon and old and state["scheduler"].get("horizon",state["step"]) > horizon:
                    raise ValueError("Refusing to shorten the saved training horizon")
                if not allow_extend_horizon and state["step"] > horizon:
                    raise ValueError("Checkpoint beyond requested horizon")
        except Exception as exc:
            failures.append(f"{file.name}: {exc}")
            print(f"Skipping invalid checkpoint {failures[-1]}", flush=True)
            continue
        base_net.load_state_dict(state["model"])
        if base_ema is not None:
            use_fast = (base_net is base_ema and optimizer is None and "ema_fast" in state
                        and str(state["scheduler"].get("best_ema")) == str(c["train"].get("ema_decay_fast", .999)))
            base_ema.load_state_dict(state["ema_fast" if use_fast else "ema"])
        if base_ema_fast is not None and "ema_fast" in state:
            base_ema_fast.load_state_dict(state["ema_fast"])
        if optimizer is not None:
            optimizer.load_state_dict(state["optimizer"])
        if scaler is not None:
            scaler.load_state_dict(state["scaler"])
        if optimizer is not None or gen is not None:
            restore_rng_states(state.get("rng"), gen=None if state["scheduler"].get("noise_schema") else gen)
        scheduler = state["scheduler"]
        if new_dataset:
            scheduler = dict(dataset_start_step=state["step"], trained_images=0, autoguidance_saved=False)
        return {
            "new_dataset": new_dataset,
            "attempts": state.get("attempts",state["step"]),
            "step": int(state.get("step", 0)),
            "data_pos": 0 if new_dataset else int(state.get("data_pos", 0)),
            "lr_factor": float(state.get("lr_factor", 1.0)),
            "scheduler": scheduler,
            "path": file,
        }
    if candidates:
        raise ValueError("No valid compatible checkpoint. " + " | ".join(failures))
    return {"attempts": 0, "step": 0, "data_pos": 0, "lr_factor": 1.0, "scheduler": {}, "path": None}
