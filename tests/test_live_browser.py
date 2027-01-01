"""Loopback-only Chrome test. The test harness reports real-time DOM transitions."""
import shutil
import socket
import subprocess
import threading
import time
from pathlib import Path

import pytest
import uvicorn
from PIL import Image
from src.config import ROOT, load_config
from src.server.api import create_app


def test_authenticated_lifecycle(tmp_path,monkeypatch):
    chrome = shutil.which("google-chrome") or shutil.which("chromium") or "C:/Program Files/Google/Chrome/Application/chrome.exe"
    if not Path(chrome).exists():
        pytest.skip("Chrome unavailable")
    folder = tmp_path/"inputs"/"photos"
    folder.mkdir(parents=True)
    for n in range(20):
        Image.new("RGB",(40,40),(n*10, 50,n*12)).save(folder/f"{n}.png")
    c=load_config(tiny=True,overrides={"storage":{"scratch_dir":str(tmp_path),"backup":"none"}})
    c["train"].update(total_steps=80,checkpoint_every=20)
    app=create_app(c,"local-fixture")
    results=[]
    @app.post("/fixture")
    def report(body:dict):
        results.append(body)
        return {}
    script = """
    <script>
    (async()=>{
      let phase="scan";
      const wait=async ok=>{
        const end=Date.now()+35000;
        while(!ok()){
          if(Date.now()>end)throw Error("timed out");
          await new Promise(resolve=>setTimeout(resolve,120));
          if(!polling)await poll();
        }
      };
      try{
        await wait(()=>connected&&!polling&&datasets[0]?.state==="ready");
        if(!sessionStorage.getItem("refresh")){
          $("selectionMode").value="count";$("selectionMode").onchange();
          $("amount").value=12;$("amount").oninput();
          await $("confirm").onclick();
          if(s.plan?.count!==12)throw Error("confirmation failed");
          sessionStorage.setItem("refresh","yes");location.reload();return;
        }
        phase="restore controls";
        await wait(()=>selection().same&&!$("prepare").disabled);
        phase="prepare";await $("prepare").onclick();
        await wait(()=>!$("start").disabled);
        phase="stop";await $("start").onclick();await wait(()=>s.running&&s.step>0);await $("stop").onclick();
        await wait(()=>!s.running&&s.step>0);
        phase="resume";await $("start").onclick();
        await wait(()=>!s.running&&!s.busy&&s.step>=s.total&&!$("gen").disabled);
        phase="generate";$("prompt").value="blue lake";await $("gen").onclick();
        if($("save").disabled)throw Error($("msg").textContent);
        phase="reject invalid";
        $("newds").value="/invalid-local-fixture";await $("add").onclick();
        if(!$("error").textContent)throw Error("missing error");
        phase="manual stop on the live fidelity card and table row";
        const original=s.diagnostics;
        const first={id:"m1_1x360",arm:1,count:1,height:360};
        const second={...first,id:"m1_1x480",height:480};
        const run={running:true,run_id:"live-fixture"};
        const trial={cases:[first,second],rows:[],live:{...first,best:{minimum:89.45,cqi:[89.45]}}};
        const view={...run,telemetry:{fidelity:trial}};
        s.diagnostics=run;
        $("sysTest").classList.add("on");
        renderFidelity(view,true);
        const card=document.querySelector("#fidelityPlan [aria-current=step] button");
        const buttons=[card,$("fidelityRowStop")];
        if(buttons.some(b=>!b?.getClientRects().length||!b.disabled||b.textContent!=="Manually Stop"))
          throw Error("older worker must show disabled stage controls");
        run.preset="fidelity";run.fidelity_stage=first;trial.protocol=fidelityProtocol;
        renderFidelity(view,true);
        if(buttons.some(b=>!b.getClientRects().length||b.disabled||b.dataset.stageId!==first.id||b.onclick!==forceStopStage))
          throw Error("missing or disconnected manual stop");
        run.fidelity_stage=second;
        renderFidelity(view,true);
        if(buttons.some(b=>!b.disabled))throw Error("stale stage still actionable");
        trial.rows.push({...first,manual_end:true,best:trial.live.best,milestones:{},sweep:[]});
        trial.live={...second,phase:"Loading and warming up"};
        renderFidelity(view,true);
        const next=document.querySelector("#fidelityPlan [aria-current=step] button");
        if(!card.hidden||next.disabled||next.dataset.stageId!==second.id||$("fidelityRowStop").disabled||$("fidelityRowStop").dataset.stageId!==second.id)
          throw Error("manual stop did not follow the next stage");
        s.diagnostics=original;
        $("sysTest").classList.remove("on");
        await api("/fixture",{ok:true});
      }catch(e){await api("/fixture",{phase,error:e.message,stage:s.prep?.stage,detail:s.error,logs:$("logs").textContent.slice(-500)})}
    })();
    </script>"""
    web=tmp_path/"web"
    web.mkdir()
    html=(ROOT/"web/index.html").read_text(encoding="utf8")
    (web/"index.html").write_text(html.replace("</body>",script+"</body>"),encoding="utf8")
    monkeypatch.setattr("src.server.api.ROOT",tmp_path)
    with socket.socket() as sock:
        sock.bind(("127.0.0.1",0))
        port=sock.getsockname()[1]
        server=uvicorn.Server(uvicorn.Config(app,access_log=False,ws="none",log_level="error"))
        thread=threading.Thread(target=server.run,kwargs={"sockets":[sock]},daemon=True)
        thread.start()
        for _ in range(250):
            if server.started:
                break
            time.sleep(.02)
        assert server.started
        proc=subprocess.Popen([chrome,"--headless","--disable-background-networking","--no-first-run",
                               "--disable-sync","--disable-gpu","--user-data-dir="+str(tmp_path/"chrome"),
                               f"http://127.0.0.1:{port}/?token=local-fixture"],
                              stdout=subprocess.DEVNULL,stderr=subprocess.DEVNULL)
        try:
            end=time.monotonic()+95
            while not results and proc.poll() is None and time.monotonic()<end:
                time.sleep(.1)
            assert results==[{"ok":True}], (results,app.state.controller.state.get())
        finally:
            if proc.poll() is None:
                proc.terminate()
                proc.wait(timeout=10)
            server.should_exit=True
            thread.join(timeout=20)
