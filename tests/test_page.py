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
    let response={prep:{stage:"captioning",done:2,total:5,datasets:["one"]},
      step:0,total:10,logs:[],history:[],profile:"smoke"};
    window.fetch=async url=>({ok:true,json:async()=>url.includes("status")?response:
        url.includes("datasets")?[{id:"one"},{id:"two"}]:[]});
    </script>
    """
    checks = """
    <script>
    setTimeout(async()=>{
      function check(b){if(!b)throw Error("page assertion failed")}
      check(document.querySelectorAll(".ds").length===2);
      check($("start").disabled && testNav.disabled);
      check($("reason").textContent.includes("2 of 5"));
      response.prep.stage="ready";await poll();
      check(!$("start").disabled && testNav.disabled);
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
