"""Localhost server for one GPU tool. Started by tools/local_gpu.py, not by hand.

It runs the request handler from docker/modal-<tool>/app.py unchanged, so local and
cloud results match and upstream fixes to a handler apply here too. Only model
loading differs (loaders.py), because those apps assume a 24GB card.
"""
import hmac
import importlib.util
import json
import os
import sys
import tempfile
import threading
import time
import traceback
from concurrent.futures import ThreadPoolExecutor
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import loaders  # noqa: E402
import modal_stub  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]


def load_app(tool: str):
    """Import the Modal app file with `modal` replaced by a stub that does nothing."""
    sys.modules["modal"] = modal_stub.module()
    app_dir, class_name = loaders.APPS[tool]
    spec = importlib.util.spec_from_file_location(f"{tool}_app", ROOT / "docker" / app_dir / "app.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module, getattr(module, class_name)


class Worker:
    def __init__(self, tool: str, run=None):
        self.tool = tool
        self.run = run or loaders.make_runner(tool, *load_app(tool))
        self.lock = threading.Lock()
        # All model work stays on one thread. With a new thread per request, as the HTTP
        # server makes, torch 2.6 on Windows crashes in the third image's CPU offload.
        self.thread = ThreadPoolExecutor(max_workers=1)
        self.last_used = time.monotonic()

    def generate(self, payload: dict) -> dict:
        with self.lock:
            try:
                return self.thread.submit(self._run_in_temp, payload).result()
            except Exception as e:
                traceback.print_exc()
                return {"error": f"{type(e).__name__}: {e}"}
            finally:
                self.last_used = time.monotonic()

    def _run_in_temp(self, payload: dict) -> dict:
        """Cloud containers are thrown away, so some handlers leave files behind. Clean up here."""
        base = Path(os.environ["LOCAL_GPU_HOME"]) / "tmp"
        base.mkdir(parents=True, exist_ok=True)
        with tempfile.TemporaryDirectory(dir=base, ignore_cleanup_errors=True) as folder:
            tempfile.tempdir = folder
            try:
                return self.run(payload)
            finally:
                tempfile.tempdir = None


def make_handler(worker: Worker, token: str):
    class Handler(BaseHTTPRequestHandler):
        def _reply(self, status: int, body: dict):
            data = json.dumps(body).encode()
            self.send_response(status)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(data)))
            self.end_headers()
            self.wfile.write(data)

        def _allowed(self) -> bool:
            # Any web page can send requests to localhost; only our client knows the token.
            if hmac.compare_digest(self.headers.get("X-Local-Token", "").encode(), token.encode()):
                return True
            self._reply(403, {"error": "forbidden"})
            return False

        def do_GET(self):
            if not self._allowed():
                return
            if self.path != "/health":
                return self._reply(404, {"error": "not found"})
            self._reply(200, {"tool": worker.tool, "pid": os.getpid(), "busy": worker.lock.locked()})

        def do_POST(self):
            if not self._allowed():
                return
            if self.path == "/shutdown":
                with worker.lock:  # let a running job finish
                    self._reply(200, {"stopping": True})
                    threading.Thread(target=self.server.shutdown, daemon=True).start()
                return
            if self.path != "/generate":
                return self._reply(404, {"error": "not found"})
            try:
                payload = json.loads(self.rfile.read(int(self.headers.get("Content-Length", 0))))
                if not isinstance(payload, dict):
                    raise ValueError("payload must be an object")
            except ValueError as e:
                return self._reply(400, {"error": f"bad request: {e}"})
            self._reply(200, worker.generate(payload))

        def log_message(self, fmt, *args):
            if "/health" not in self.path:
                super().log_message(fmt, *args)

    return Handler


def main():
    tool, state_path = sys.argv[1], Path(sys.argv[2])
    token = os.environ.pop("LOCAL_GPU_TOKEN")
    idle_seconds = float(os.environ.get("LOCAL_GPU_IDLE_MINUTES", "10")) * 60
    worker = Worker(tool)
    server = ThreadingHTTPServer(("127.0.0.1", 0), make_handler(worker, token))

    def watch_idle():
        while True:
            time.sleep(5)
            if not worker.lock.locked() and time.monotonic() - worker.last_used > idle_seconds:
                print("Idle, exiting", flush=True)
                return server.shutdown()

    threading.Thread(target=watch_idle, daemon=True).start()
    state = {"tool": tool, "pid": os.getpid(), "port": server.server_address[1], "token": token}
    partial = state_path.with_suffix(".tmp")
    partial.write_text(json.dumps(state), encoding="utf-8")
    partial.replace(state_path)
    print(f"{tool} listening on 127.0.0.1:{state['port']}", flush=True)
    server.serve_forever()
    state_path.unlink(missing_ok=True)


if __name__ == "__main__":
    main()
