"""Start the zero-Cloudflare local UI bridge on your PC (http://127.0.0.1:8080/bridge)."""
import argparse
import socket
import threading
import time
import webbrowser

import uvicorn

from src.server.bridge import create_bridge_app


def _port_in_use(port: int) -> bool:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as sock:
        sock.settimeout(0.5)
        return sock.connect_ex(("127.0.0.1", port)) == 0


def main() -> None:
    p = argparse.ArgumentParser(description="Local Kaggle Jupyter Server bridge for Image Training Lab")
    p.add_argument("--port", type=int, default=8080, help="Local browser port (default: 8080)")
    p.add_argument("--url", default=None, help="Optional Kaggle Jupyter Server URL (or paste at /bridge)")
    p.add_argument("--no-open", action="store_true", help="Do not auto-open browser tab")
    args = p.parse_args()

    local_url = f"http://127.0.0.1:{args.port}/bridge"
    if _port_in_use(args.port):
        print(f"[INFO] Local bridge is already running at {local_url} (or port {args.port} is busy).", flush=True)
        if not args.no_open:
            webbrowser.open(local_url)
        return

    print("=" * 68, flush=True)
    print("  Image Training Lab — Local Kaggle Jupyter Bridge (ZERO Cloudflare)", flush=True)
    print(f"  Open in browser: {local_url}", flush=True)
    print("  Auto-reconnect : ON (persistent WebSocket over Kaggle official proxy)", flush=True)
    print("  Heartbeat      : ON (auto-recovers stale kernels & lab restarts)", flush=True)
    print("=" * 68, flush=True)

    if not args.no_open:
        def _open():
            time.sleep(1.0)
            webbrowser.open(local_url)
        threading.Thread(target=_open, daemon=True).start()

    app = create_bridge_app(initial_url=args.url)
    uvicorn.run(
        app,
        host="127.0.0.1",
        port=args.port,
        access_log=False,
        timeout_keep_alive=65,
        limit_concurrency=128,
    )


if __name__ == "__main__":
    main()
