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
