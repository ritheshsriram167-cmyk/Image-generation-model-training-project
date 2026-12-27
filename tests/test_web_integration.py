"""Real loopback HTTP + headless Chrome. No tunnel, dependency install or model calls."""
import os
import shutil
import socket
import subprocess
import threading
import time
from pathlib import Path

import pytest
import uvicorn

from src.core import ROOT, temp
from src.server.app import create_app


def test_browser_to_catalog(lab, tmp_path, monkeypatch):
    chrome = shutil.which("google-chrome") or shutil.which("chromium") or (
        "C:/Program Files/Google/Chrome/Application/chrome.exe" if os.name == "nt" else "")
    if not chrome or not Path(chrome).exists():
        pytest.skip("Chrome is optional")
    c, ids = lab
    c["server"]["inputs"] = ids
    temp(c).mkdir()
    monkeypatch.setattr("src.server.app.Jobs.usage", lambda self: None)
    monkeypatch.setattr("src.server.app.ROOT", tmp_path)
    web = tmp_path / "web"
    web.mkdir()
    html = (ROOT / "web/index.html").read_text(encoding="utf8")
    checks = """
    <script>
    const ready = setInterval(async ()=>{
      if(!connected||polling||$("totalImages").textContent!=="9")return;
      clearInterval(ready);
      if(!$("prepare").disabled||!$("start").disabled)return;
      $("amount").value=7;$("amount").oninput();
      await $("confirm").onclick();
      if($("prepare").disabled||!$("start").disabled||s.plan?.count!==7)return;
      $("amount").value=8;$("amount").oninput();
      if($("prepare").disabled)document.body.dataset.integrated="yes";
    },50);
    </script>
    """
    (web / "index.html").write_text(html.replace("</body>", checks + "</body>"), encoding="utf8")
    with socket.socket() as sock:
        sock.bind(("127.0.0.1", 0))
        port = sock.getsockname()[1]
        server = uvicorn.Server(uvicorn.Config(create_app(c, "local-test"), access_log=False,
                                                ws="none", log_level="error"))
        thread = threading.Thread(target=server.run, kwargs={"sockets": [sock]}, daemon=True)
        thread.start()
        try:
            for _ in range(200):
                if server.started:
                    break
                time.sleep(.02)
            assert server.started
            cmd = [chrome, "--headless", "--disable-background-networking", "--disable-sync",
                   "--no-first-run", "--disable-gpu", "--virtual-time-budget=5500",
                   "--user-data-dir="+str(tmp_path/"chrome"), "--dump-dom",
                   f"http://127.0.0.1:{port}/?token=local-test"]
            result = subprocess.run(cmd, capture_output=True, timeout=35)
            assert b'data-integrated="yes"' in result.stdout, result.stderr[-1000:]
            assert not (temp(c) / "worker-selection.json").exists()
        finally:
            server.should_exit = True
            thread.join(timeout=5)
