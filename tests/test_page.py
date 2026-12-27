"""Run the actual page script against deterministic API responses in offline Chrome."""
import os
import shutil
import subprocess
from pathlib import Path

import pytest

from src.core import ROOT


def test_page(tmp_path):
    chrome = shutil.which("google-chrome") or shutil.which("chromium") or (
        "C:/Program Files/Google/Chrome/Application/chrome.exe" if os.name == "nt" else "")
    if not chrome or not Path(chrome).exists():
        pytest.skip("Chrome is optional")
    page = (ROOT / "web/index.html").read_text(encoding="utf8")
    fixture = """
    <script>
    const rows=[{id:"one",images:100000,bytes:1048576,state:"ready",version:"v1"},
                {id:"two",images:100,bytes:1024,state:"ready",version:"v2"}];
    let response={prep:{stage:"not_started",done:0,total:0,datasets:[]},presets:["one"],
      step:0,total:10,logs:[],history:[],profile:"full",seed:42};
    window.fetch=async (url,opts)=>{
      if(url.includes("confirm")){
        const b=JSON.parse(opts.body);
        response.plan={...b,id:"sample",sources:[rows[0]],count:10000,bytes:105000};
        response.prep.datasets=b.datasets;
      }
      return {ok:true,json:async()=>url.includes("status")?response:url.includes("datasets")?rows:[]};
    };
    </script>
    """
    checks = """
    <script>
    setTimeout(async()=>{
      function check(b){if(!b)throw Error("page assertion failed")}
      check(document.querySelectorAll(".ds").length===2);
      check($("totalImages").textContent==="100,000" && $("totalBytes").textContent==="1 MiB");
      check($("prepare").disabled && !$("confirm").disabled);
      document.querySelector('[data-percent="20"]').click();
      check($("subsetImages").textContent==="20,000");
      document.querySelector('[data-percent="10"]').click();
      check($("subsetImages").textContent==="10,000");
      await $("confirm").onclick();
      check(!$("prepare").disabled && $("start").disabled);
      response.prep={stage:"captioning",done:2,total:5,datasets:["one"]};await poll();
      check($("start").disabled && testNav.disabled);
      check($("reason").textContent.includes("2 of 5"));
      response.prep.stage="ready";await poll();
      check(!$("start").disabled && testNav.disabled);
      $("selectionMode").value="count";$("selectionMode").onchange();
      $("amount").value="10000";$("amount").oninput();
      check($("start").disabled && $("prepare").disabled && !$("confirm").disabled);
      await $("confirm").onclick();
      check(!$("start").disabled);
      document.querySelectorAll(".ds")[1].click();
      check($("start").disabled);
      response.checkpoint="step-1";await poll();
      check(!testNav.disabled);
      document.body.dataset.passed="yes";
    },100);
    </script>
    """
    path = tmp_path / "page.html"
    path.write_text(page.replace("<script>", fixture+"<script>", 1).replace("</body>", checks+"</body>"),
                    encoding="utf8")
    result = subprocess.run([chrome, "--headless", "--disable-background-networking", "--disable-sync",
                             "--no-first-run", "--disable-gpu", "--virtual-time-budget=1200",
                             "--user-data-dir="+str(tmp_path/"profile"), "--dump-dom", path.as_uri()],
                            capture_output=True, timeout=35)
    assert b'data-passed="yes"' in result.stdout, result.stderr[-1200:]
