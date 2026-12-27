import hashlib
import json
import re
import secrets
import subprocess
import threading
from pathlib import Path
from urllib.request import urlopen

import uvicorn

from src.core import temp
from src.server.app import create_app


def tunnel(folder: Path, url: str) -> subprocess.Popen:
    binary = folder / "cloudflared"
    with urlopen("https://api.github.com/repos/cloudflare/cloudflared/releases/latest", timeout=25) as r:
        asset = next(a for a in json.load(r)["assets"] if a["name"] == "cloudflared-linux-amd64")
    if not binary.exists() or "sha256:" + hashlib.sha256(binary.read_bytes()).hexdigest() != asset["digest"]:
        with urlopen(asset["browser_download_url"], timeout=90) as r:
            raw = r.read()
        if "sha256:" + hashlib.sha256(raw).hexdigest() != asset["digest"]:
            raise RuntimeError("Could not verify cloudflared. Run headless instead.")
        binary.write_bytes(raw)
        binary.chmod(0o700)
    return subprocess.Popen([str(binary), "tunnel", "--no-autoupdate", "--url", url],
                            stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)


def serve(c: dict, public: bool) -> None:
    port = c["server"]["port"]
    url, token = f"http://127.0.0.1:{port}", secrets.token_urlsafe(32)
    process = tunnel(temp(c), url) if public else None

    def announce():
        found = False
        for line in process.stdout:
            match = re.search(r"https://[a-z0-9-]+\.trycloudflare\.com", line)
            if match and not found:
                print("Private lab link (do not share):", match[0] + "/?token=" + token, flush=True)
                found = True
            elif "ERR" in line:
                print(line.strip(), flush=True)
        print("Tunnel closed.", flush=True)

    if public:
        threading.Thread(target=announce, daemon=True).start()
    else:
        print("Local lab link:", url + "/?token=" + token, flush=True)
    try:
        uvicorn.run(create_app(c, token, public), host="127.0.0.1", port=port, access_log=False)
    finally:
        if process:
            process.terminate()
            process.wait()
