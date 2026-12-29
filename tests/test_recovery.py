"""Offline invariants for the recovery audit. Never use real runs or services."""
import copy
import os
import subprocess
import sys
import time
from datetime import timedelta
from pathlib import Path
from unittest.mock import patch

import numpy as np
import pytest
import torch
import torch.distributed as dist
import torch.multiprocessing as mp
from PIL import Image

from src.config import ROOT, load_config, read_json, validate_config, write_json, train_run_id
from src.control.controller import Controller
from src.control.backup import BackupManager
from src.data.coordinator import coordinate
from src.data.worker import run_worker
from src.data.verify import verify_run
from src.train.checkpoint import list_checkpoints, load_checkpoint
from src.train.train import train_loop, _StepShardDataset


@pytest.fixture
def prepared(tmp_path):
    inputs = tmp_path / "inputs" / "photos"
    inputs.mkdir(parents=True)
    rng = np.random.default_rng(77)
    for i in range(12):
        Image.fromarray(rng.integers(0, 256, (32, 32, 3), dtype=np.uint8)).save(inputs / f"{i}.png")
    c = load_config(tiny=True, overrides={"storage": {"scratch_dir": str(tmp_path), "backup": "none"}})
    c["data"]["work_unit_images"] = 6
    c["train"].update(total_steps=12, checkpoint_every=10, eval_every=5, score_every=10, kid_every=0)
    ids = [str(inputs)]
    data = tmp_path / "runs" / "data"
    coordinate(c, ids, data)
    run_worker(c, data)
    return c, ids, data, verify_run(c, data)


def test_entry_point_cpu(tmp_path):
    env = dict(os.environ, CUDA_VISIBLE_DEVICES="", PYTHONPATH="")
    p = subprocess.run([sys.executable, str(ROOT / "tests/gpu_check.py")], cwd=tmp_path,
                       env=env, capture_output=True, text=True, timeout=60)
    assert p.returncode and "CUDA is not available" in p.stderr and "ModuleNotFoundError" not in p.stderr


@pytest.mark.parametrize("key", ["checkpoint_every", "log_every", "score_every", "eval_every",
                                  "batch_per_gpu", "checkpoint_minutes"])
def test_zero_rejected(key):
    c = load_config()
    c["train"][key] = 0
    with pytest.raises(ValueError):
        validate_config(c)


@pytest.mark.parametrize("damage", ["missing", "extra", "pending", "truncate", "bit", "empty", "validation", "scale"])
def test_corrupt_data_fails_closed(prepared, damage):
    c, _, data, m = prepared
    file = data / "shards" / next(iter(m["shards"]))
    done = next((data / "units/done").glob("*.done"))
    if damage == "missing":
        done.unlink()
    if damage == "extra":
        (done.parent / "extra.done").write_bytes(done.read_bytes())
    if damage == "pending":
        write_json(data / "units/pending/unit-999999.json", {})
    if damage == "bit":
        raw = file.read_bytes()
        file.write_bytes(raw[:-1] + bytes([raw[-1] ^ 1]))
    if damage == "truncate":
        file.write_bytes(b"bad")
    if damage == "empty":
        (data / "empty_text.safetensors").write_bytes(b"bad")
    if damage == "validation":
        next((data / "val_images").glob("*.png")).unlink()
    if damage == "scale":
        write_json(data / "scaling_factor.json", {"scaling_factor": -1})
    with pytest.raises(ValueError):
        verify_run(c, data, force=(damage == "missing"))


def test_binding(prepared):
    c, ids, data, m = prepared
    Image.new("RGB", (32,32), "blue").save(Path(ids[0]) / "new.png")
    with pytest.raises(ValueError, match="changed"):
        coordinate(c, ids, data)
    ds = _StepShardDataset(data, dict(m, train_items=m["train_items"][:1]), c, 0, 1, 0)
    assert len(ds) > 10_000_000


def test_all_corrupt_refused(tmp_path):
    (tmp_path / "checkpoints").mkdir()
    (tmp_path / "checkpoints/step-000000010.pt").write_bytes(b"bad")
    with pytest.raises(ValueError):
        load_checkpoint(load_config(tiny=True), tmp_path, torch.nn.Linear(1,1), None, None, None, "hash")


@pytest.mark.parametrize("value", [float("nan"), float("inf")])
def test_nonfinite_does_not_update(prepared, tmp_path, value):
    c, _, data, m = prepared
    seen = []
    def inject(step, net, opt, loss):
        if not seen:
            seen.append(copy.deepcopy(net.state_dict()))
            next(p for p in net.parameters() if p.grad is not None).grad.fill_(value)
        elif len(seen) == 1:
            assert step == 0 and not opt.state
            assert all(torch.equal(v, seen[0][k]) for k, v in net.state_dict().items())
            seen.append(True)
    train_loop(c, data, tmp_path / "finite", _step_hook=inject)
    assert len(seen) == 2


def _same(a,b):
    if torch.is_tensor(a):
        assert torch.equal(a,b)
    elif isinstance(a,dict):
        assert a.keys() == b.keys()
        for k in a:
            _same(a[k],b[k])
    elif isinstance(a,(tuple,list)):
        for u,v in zip(a,b,strict=True):
            _same(u,v)
    else:
        assert a == b


def _compare(rank, world, c, data, root):
    torch.set_num_threads(1)
    if world > 1:
        dist.init_process_group("gloo", init_method=(root / "rdv").as_uri(), rank=rank, world_size=world,
                                timeout=timedelta(seconds=45))
    try:
        for name in ("full","part","part"):
            folder = root / name
            resume = bool(list_checkpoints(folder)) if name == "part" and rank == 0 else False
            if rank == 0 and name == "part":
                if resume:
                    (folder / "stop").unlink(missing_ok=True)
            if world > 1:
                dist.barrier()
            seen = []
            def inject(step, net, opt, loss):
                if not seen and step == 1 and rank == world - 1:
                    seen.append(1)
                    loss.fill_(float("inf"))
                if rank == 0 and name == "part" and not resume and step == 9:
                    (folder / "stop").touch()
            res = train_loop(c,data,folder,rank=rank,world=world,device=torch.device("cpu"),_step_hook=inject)
            if rank == 0 and name == "part" and not resume:
                assert res["step"] == 10
            if world > 1:
                dist.barrier()
        if rank == 0:
            a,b = [torch.load(list_checkpoints(root / p)[0], weights_only=True) for p in ("full","part")]
            for k in ("step","data_pos","model","ema","optimizer","scaler","attempts"):
                _same(a[k],b[k])
            assert a["attempts"] == 13
            assert a["data_pos"] == 13 * 4 * world * c["train"]["grad_accum"]
            assert read_json(root / "part/eval/history.json")["step"] == sorted(set(read_json(root / "part/eval/history.json")["step"]))
    finally:
        if world > 1:
            dist.destroy_process_group()


@pytest.mark.parametrize("world", [1,2])
def test_resume_parity(prepared,tmp_path,world):
    c,_,data,_ = prepared
    c["train"]["grad_accum"] = 2
    if world == 1:
        _compare(0,world,c,data,tmp_path)
    else:
        mp.spawn(_compare,args=(world,c,data,tmp_path),nprocs=world)


def test_restart_and_lease(prepared,tmp_path):
    c,ids,data,_ = prepared
    ctrl = Controller(c)
    ctrl.state.update(stage="training",datasets=ids,data_run_id=data.name,train_run_id=train_run_id(c,data.name))
    try:
        ctrl.start_background_services()
        assert ctrl.is_busy()
        second = Controller(c)
        with pytest.raises(RuntimeError):
            second.start_background_services()
        with pytest.raises(RuntimeError):
            ctrl.start_train(ids)
        end = time.monotonic()+35
        while ctrl.is_busy() and time.monotonic()<end:
            time.sleep(.05)
        assert ctrl.state.get()["stage"] == "finished"
    finally:
        ctrl.shutdown()


def test_stale_with_idle(prepared):
    c,ids,data,_ = prepared
    ctrl = Controller(c)
    ctrl.state.update(stage="processing", datasets=ids, data_run_id=data.name, last_heartbeat=time.time()-3600)
    ctrl._active_kind = "prepare"
    write_json(data / "heartbeats/cpu0.json", {"unit_id":"x","stage":"processing","ts":time.time()-3600})
    write_json(data / "heartbeats/gpu1.json", {"stage":"waiting_for_unit","ts":time.time()})
    with patch.object(ctrl._watchdog_stop,"wait",side_effect=[False,True]):
        ctrl._watchdog()
    assert ctrl.state.get()["restarts"] == 1


def test_backup_restart(tmp_path):
    c = load_config(tiny=True,overrides={"storage":{"backup":"working","output_dir":str(tmp_path / "out")}})
    f = tmp_path / "test.bin"
    f.write_bytes(b"old")
    status = tmp_path / "status.json"
    b = BackupManager(c,"run",status)
    with patch.object(b,"_upload_batch",return_value=None):
        b.queue_file(f,"test.bin")
        b.close()
    f.write_bytes(b"changed")
    new = BackupManager(c,"run",status)
    new.retry_pending()
    new.close()
    assert (tmp_path / "out/backup/run/test.bin").read_bytes() == b"old"


def test_synthetic_unique(tmp_path):
    from benchmark import _generate_synthetic_images
    _generate_synthetic_images(tmp_path, 300, 64)
    assert len({f.read_bytes() for f in tmp_path.glob("*.jpg")}) == 300


def test_cli_changed_intent(prepared,tmp_path,monkeypatch):
    import run
    c,ids,data,m = prepared
    ctrl = Controller(c)
    ctrl.state.update(stage="finished",datasets=ids,data_run_id=data.name,train_run_id="old")
    new = tmp_path/"inputs"/"other"
    new.mkdir()
    for path in Path(ids[0]).glob("*.png"):
        (new/path.name).write_bytes(path.read_bytes())
    monkeypatch.setattr(run,"load_config",lambda *a,**kw:c)
    monkeypatch.setattr(sys,"argv",["run.py","--tiny","--headless","--dataset",str(new)])
    with pytest.raises(SystemExit) as exc:
        run.main()
    assert exc.value.code == 0
    state = read_json(tmp_path/"state.json")
    assert state["datasets"] == [str(new)] and state["stage"]=="finished"
    assert state["data_run_id"] != data.name


def test_retry_actual_replacement(prepared,tmp_path,monkeypatch):
    c,ids,data,m = prepared
    ctrl = Controller(c)
    ctrl.state.update(stage="ready",datasets=ids,data_run_id=data.name)
    from src.train import train
    real = train.train_loop
    calls = []
    def simulate(cfg, source, target, **kwargs):
        calls.append(1)
        if len(calls)==1:
            write_json(target/"oom_batch.json", {"pending_restart":True,"batch_per_gpu":2})
            raise RuntimeError("simulated OOM exit")
        return real(cfg,source,target,**kwargs)
    monkeypatch.setattr(train,"train_loop",simulate)
    try:
        ctrl.start_train(ids)
        end=time.monotonic()+30
        while ctrl.is_busy() and time.monotonic()<end:
            time.sleep(.03)
        assert len(calls)==2
        assert read_json(ctrl._train_dir()/"stats.json")["batch_per_gpu"]==2
        assert ctrl.state.get()["stage"]=="finished"
    finally:
        ctrl.shutdown()


def test_backend_per_kind(tmp_path,monkeypatch):
    monkeypatch.setattr("src.control.backup._read_secret",lambda key:"fake" if key in ("HF_TOKEN","KAGGLE_API_TOKEN") else "")
    c=load_config()
    c["storage"]["hf_data_repo"]="demo/data"
    b=BackupManager(c,"x",tmp_path/"backup_train_status.json",kind="model")
    assert b.backend_name=="kaggle"
    b.close()


def test_bounded_log(tmp_path):
    c=load_config(tiny=True,overrides={"storage":{"scratch_dir":str(tmp_path)}})
    ctrl=Controller(c)
    ctrl.log_file.write_text("hello\n"*10000)
    assert len(ctrl.read_logs("s"))==100
    with ctrl.log_file.open("a") as fh:
        fh.write("more\n"*3000)
    assert 0<len(ctrl.read_logs("s"))<=200
    ctrl.log_file.write_text("rotated\n")
    assert ctrl.read_logs("s")==["rotated"]


def test_events():
    from src.train.schedule import events, Event
    t=load_config()["train"]
    t.update(cycles=None,first_save=50,preview_every=2500)
    assert events(t,50,1,0) & Event.SAVE
    assert events(t,73,1200,0) == Event.SAVE
    assert events(t,74,1200,0,pending=True)==0
    assert events(t,25000,1200,0,request=True)==(Event.SAVE|Event.LOG|Event.VALIDATE|Event.PREVIEW|Event.SCORE|Event.KID)
    assert events(t,25000,1200,0,deadline=1200,request=True)==(Event.STOP|Event.SAVE|Event.LOG)


def test_backup_commit_fallback_and_disk_full(tmp_path):
    c=load_config(tiny=True,overrides={"storage":{"backup":"working","output_dir":str(tmp_path/"out")}})
    status=tmp_path/"bk.json"
    p=tmp_path/"payload.bin"
    for content in [b"one",b"two"]:
        p.write_bytes(content)
        b=BackupManager(c,"history",status,kind="model")
        b.queue_files_batch([(p,"payload.bin")],kind="model",publish=True)
        b.close()
        assert b.info()["state"]=="verified"
    base=tmp_path/"out/backup/history"
    recent=sorted((base/"commits").glob("*.json"))[-1]
    key=read_json(recent)["objects"]["payload.bin"]
    (base/"objects"/key).write_bytes(b"bad")
    assert b.restore(tmp_path/"dest",kind="model")==1
    assert (tmp_path/"dest/payload.bin").read_bytes()==b"one"
    b=BackupManager(c,"history",status,kind="model")
    with patch("src.control.backup.shutil.copyfile",side_effect=OSError("disk full")):
        with pytest.raises(OSError):
            b.queue_file(p,"payload.bin",kind="model")
    b.close()
    assert not list(b.spool_dir.glob("job-*.bin"))


def test_controlled_stop_during_verification(prepared,tmp_path,monkeypatch):
    import threading
    import src.control.controller as module
    c,ids,data,_=prepared
    ctrl=Controller(c)
    reached,release=threading.Event(),threading.Event()
    def verify(*a,**kw):
        reached.set()
        assert release.wait(15)
        return {}
    monkeypatch.setattr(module,"verify_run",verify)
    with patch.object(ctrl,"start_train") as train:
        try:
            ctrl.start_prepare(ids,train_when_ready=True)
            assert reached.wait(40)
            ctrl.stop("train")
            assert not ctrl._stop_event.is_set()
            ctrl.stop("prepare")
            release.set()
            th=ctrl._active_thread
            if th:
                th.join(15)
            assert ctrl.state.get()["stage"]=="stopped"
            train.assert_not_called()
        finally:
            release.set()
            ctrl.shutdown()


def test_partial_spawn_cleanup(prepared,tmp_path):
    c,ids,data,_=prepared
    ctrl=Controller(c)
    with patch("src.control.controller.subprocess.Popen",side_effect=[object(),OSError("spawn failed")]),patch("src.control.controller._terminate_proc") as kill:
        with pytest.raises(OSError):
            ctrl._spawn_prep_workers(data,2)
        kill.assert_called_once()


def test_retries_bounded_and_stop_wins(prepared,tmp_path):
    c,ids,data,_=prepared
    c["server"]["max_worker_restarts"]=2
    for cancel in (False,True):
        ctrl=Controller(c)
        ctrl.state.update(stage="ready",datasets=ids,data_run_id=data.name)
        def fail(d,t,f,b):
            write_json(t/"oom_batch.json",{"pending_restart":True,"batch_per_gpu":2})
            if cancel:
                ctrl.stop()
            raise RuntimeError("test crash")
        try:
            with patch.object(ctrl,"_run_attempt",side_effect=fail) as fn:
                ctrl.start_train(ids)
                th=ctrl._active_thread
                if th:
                    th.join(10)
                assert fn.call_count==(1 if cancel else 3)
                assert ctrl.state.get()["stage"]=="failed"
        finally:
            ctrl.shutdown()


def test_single_confirmation(prepared,tmp_path,monkeypatch):
    import threading
    from src.data.catalog import scan_source,make_plan
    import src.control.controller as module
    c,ids,*_=prepared
    ctrl=Controller(c)
    row=scan_source(c,ids[0])
    ctrl.catalog.rows[ids[0]]=row
    entered,release=threading.Event(),threading.Event()
    def wait(*args):
        entered.set()
        assert release.wait(5)
        return make_plan(*args)
    monkeypatch.setattr(module,"make_plan",wait)
    args=(ids,"count",5,{ids[0]:row["version"]})
    t=threading.Thread(target=ctrl.confirm_selection,args=args)
    t.start()
    try:
        assert entered.wait(3)
        with pytest.raises(RuntimeError):
            ctrl.confirm_selection(*args)
        with pytest.raises(RuntimeError):
            ctrl.start_prepare(ids)
    finally:
        release.set()
        t.join(10)
        ctrl.shutdown()
    assert ctrl.plan["count"]==5


def test_restore_subset(prepared,tmp_path):
    from src.data.catalog import scan_source,make_plan
    from src.config import run_id
    c,ids,_,_=prepared
    row=scan_source(c,ids[0])
    plan=make_plan(c,[row],"count",8)
    c["inventory"]={ids[0]:row["version"]}
    run=run_id(c,ids,plan)
    data=tmp_path/"runs"/run
    coordinate(c,ids,data,subset=plan)
    run_worker(c,data)
    m=verify_run(c,data)
    c["storage"].update(backup="working",output_dir=str(tmp_path/"out"))
    owner=Controller(c)
    owner.state.update(stage="ready",data_run_id=run,subset_id=plan["id"],datasets=ids)
    write_json(owner.confirmation_file,plan)
    b=owner._ensure_backup(run)
    owner._backup_data_tree(b,data)
    owner.shutdown()
    assert b.info()["state"]=="verified"
    c["storage"].update(scratch_dir=str(tmp_path/"clean"),restore_run_id=run)
    new=Controller(c)
    try:
        new.start_background_services()
        assert new.plan==plan and new._data_dir().name==run
        assert verify_run(c,new._data_dir())["manifest_hash"]==m["manifest_hash"]
    finally:
        new.shutdown()


def test_repair_single_unit(prepared):
    c,ids,data,m=prepared
    unit=next((data/"units/done").glob("*.done"))
    unit.unlink()
    coordinate(c,ids,data)
    assert run_worker(c,data)["units"]==1
    assert verify_run(c,data)["manifest_hash"]==m["manifest_hash"]


def test_expired_session(prepared):
    from src.config import session_budget
    c,ids,*_=prepared
    c["session"]["remaining_seconds"]=1
    assert session_budget(c)["stop"]<=time.monotonic()
    ctrl=Controller(c)
    try:
        with pytest.raises(InterruptedError):
            ctrl.start_prepare(ids)
        assert not ctrl.is_busy()
    finally:
        ctrl.shutdown()


def test_grouped_reads_exact(prepared):
    c,_,data,m=prepared
    ds=_StepShardDataset(data,m,c,1,2,7)
    positions=[3,1,0,1,6,15,19,10001]
    direct=[ds[i] for i in positions]
    c["train"]["group_shard_reads"]=True
    _same(ds.__getitems__(positions),direct)


def test_measured_reserve(tmp_path):
    from src.config import session_budget
    c=load_config(overrides={"storage":{"scratch_dir":str(tmp_path)}})
    c["session"].update(max_hours=1,stop_margin_minutes=0)
    write_json(tmp_path/"save_times.json",[10]*20)
    write_json(tmp_path/"upload_times.json",[20]*20)
    b=session_budget(c)
    assert b["end"]-b["stop"] >= 30
    assert session_budget(c)==b


def test_quiet_tunnel_stop():
    import threading
    from src.server.auth import _read_lines_with_deadline
    code = ("import time; print('https://local-test.trycloudflare.com',flush=True); "
            "print('Registered tunnel connection',flush=True); time.sleep(12)")
    p=subprocess.Popen([sys.executable,"-u","-c",code],stdout=subprocess.PIPE,text=True)
    stop=threading.Event()
    timer=threading.Timer(1.0,stop.set)
    timer.start()
    start=time.monotonic()
    try:
        assert _read_lines_with_deadline(p,stop,"test-only")
        assert p.poll() is not None and time.monotonic()-start<8
    finally:
        timer.cancel()
        if p.poll() is None:
            p.kill()
        p.wait(timeout=5)


def test_damage_optimizer_fallback(prepared,tmp_path):
    c,_,data,m=prepared
    from src.model.dit import build_dit
    train=tmp_path/"checkpoint-fallback"
    train_loop(c,data,train)
    newest,old=list_checkpoints(train)[:2]
    state=torch.load(newest,weights_only=True,map_location="cpu")
    state["optimizer"]["state"].clear()
    torch.save(state,newest)
    mod=c["model"]
    net=build_dit(mod)
    assert load_checkpoint(c,train,net,None,None,None,m["manifest_hash"])["path"]==old


def test_inventory_content_binding(prepared):
    from src.data.catalog import inventory_versions
    c,ids,data,m=prepared
    p=next(Path(ids[0]).glob("*.png"))
    before=inventory_versions(c,ids)
    stat=p.stat()
    contents=bytearray(p.read_bytes())
    contents[-20] ^= 1
    p.write_bytes(contents)
    os.utime(p,ns=(stat.st_atime_ns,stat.st_mtime_ns))
    assert inventory_versions(c,ids)!=before


def test_deferred_kid(prepared,tmp_path):
    c,_,data,_=prepared
    c["train"].update(kid_every=12,kid_reserve_seconds=300)
    train=tmp_path/"optional"
    with patch("src.train.evaluate.Evaluator.kid_score", side_effect=AssertionError("no budget")):
        train_loop(c,data,train,session_deadline=time.monotonic()+120)
    assert read_json(train/"stats.json")["kid_skip"]=="budget"
    assert read_json(train/"events.json")["deferred"]
    old=torch.load(list_checkpoints(train)[0],weights_only=True)
    train_loop(c,data,train)
    assert read_json(train/"events.json")["deferred"]==0
    new=torch.load(list_checkpoints(train)[0],weights_only=True)
    for key in ["model","ema","optimizer","step","data_pos"]:
        _same(old[key],new[key])


def test_model_and_data_roundtrip(prepared,tmp_path):
    from src.config import run_id
    c,ids,data,m=prepared
    dr=read_json(data/"binding.json")["id"]
    tr=train_run_id(c,dr)
    c["storage"].update(backup="working",output_dir=str(tmp_path/"out"))
    owner=Controller(c)
    owner.state.update(stage="ready",data_run_id=dr,train_run_id=tr,datasets=ids)
    try:
        owner._backup_data_tree(owner._ensure_backup(dr),data)
        train=tmp_path/"runs"/tr
        train_loop(c,data,train)
        owner._queue_model(owner._ensure_backup(tr,kind="model"),train,list_checkpoints(train)[0],True)
    finally:
        owner.shutdown()
    c["storage"].update(scratch_dir=str(tmp_path/"restored"),restore_run_id=dr)
    ctrl=Controller(c)
    try:
        ctrl.start_background_services()
        assert verify_run(c,ctrl._data_dir())["manifest_hash"]==m["manifest_hash"]
        assert list_checkpoints(ctrl._train_dir())[0].read_bytes()==list_checkpoints(train)[0].read_bytes()
        assert read_json(ctrl._train_dir()/"stats.json")["step"]==12
    finally:
        ctrl.shutdown()


def test_generation_queue_stop(prepared,tmp_path):
    from concurrent.futures import ThreadPoolExecutor
    c,ids,data,_=prepared
    c["server"]["queue_limit"]=1
    ctrl=Controller(c)
    ctrl.state.update(stage="training",datasets=ids,data_run_id=data.name,train_run_id="train")
    train=ctrl._train_dir()
    (train/"checkpoints").mkdir(parents=True)
    (train/"checkpoints/step-000000001.pt").write_bytes(b"invalid")
    with pytest.raises(ValueError,match="No valid"):
        ctrl.generate("one",2,1.,22)
    ctrl._active_kind="train"
    with ThreadPoolExecutor(1) as pool:
        f=pool.submit(ctrl.generate,"one",2,1.,22,"abc")
        end=time.monotonic()+5
        while not ctrl._pending_requests and time.monotonic()<end:
            time.sleep(.01)
        with pytest.raises(RuntimeError,match="queue is full"):
            ctrl.generate("two",2,1.,22)
        ctrl.stop("prepare")
        assert not ctrl._stop_event.is_set()
        assert ctrl.cancel_generation("abc")
        with pytest.raises(RuntimeError,match="cancelled"):
            f.result(timeout=3)
    assert not list((train/"requests").glob("*"))
    ctrl._active_kind=None
    ctrl.shutdown()
