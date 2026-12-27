"""Offline repeatable scale checks. Run from v2 with python tests/measure_local.py."""
import sys
import tempfile
import time
import statistics
import json
from pathlib import Path
from unittest.mock import patch

sys.path.insert(0,str(Path.cwd()))
from src.control.controller import Controller
from src.config import load_config,write_json
from src.data.coordinator import coordinate
from benchmark import _generate_synthetic_images


def status():
    with tempfile.TemporaryDirectory() as tmp:
        root=Path(tmp)
        ctrl=Controller(load_config(tiny=True,overrides={"storage":{"scratch_dir":tmp}}))
        ctrl.state.update(stage="ready",data_run_id="abc")
        ctrl.state.update_prep(stage="ready")
        hw=dict(gpu=None,gpu_mem=[],cpu_pct=0,free_gb=100,session_elapsed_s=1,session_remaining_s=200,session_ending=False)
        p=root/"runs/abc/manifest.json"
        write_json(p,dict(counts={"train":100000},train_items=[
            dict(id=f"{i:029d}",row=i%1000,shard=f"unit-{i//1000:06d}.safetensors",flip_ok=False) for i in range(100000)]))
        ctrl.log_file.write_text(("x"*100+"\n")*100000)
        with patch.object(ctrl.monitor,"snapshot",return_value=hw):
            ctrl.status("client")
            samples=[]
            for _ in range(20):
                start=time.perf_counter()
                ctrl.status("client")
                samples.append(1000*(time.perf_counter()-start))
            print(json.dumps({"p50_ms":statistics.median(samples),"p95_ms":sorted(samples)[18]}),flush=True)


def units():
    with tempfile.TemporaryDirectory() as tmp:
        root=Path(tmp)
        c=load_config(tiny=True,overrides={"storage":{"scratch_dir":tmp}})
        source=root/"inputs"/"test"
        _generate_synthetic_images(source,1000,64)
        for trial in range(3):
            for size in (128,256,512,1000):
                c["data"]["work_unit_images"]=size
                start=time.perf_counter()
                res=coordinate(c,[str(source)],root/f"job-{trial}-{size}",gpu_count=2)
                assert res["accepted"]==1000
                print(json.dumps(dict(trial=trial,unit=size,units=res["units"],seconds=time.perf_counter()-start)),flush=True)


if __name__=="__main__":
    status()
    if "--units" in sys.argv:
        units()
