#!/usr/bin/env python3
"""Run the toolkit's GPU models on this PC's NVIDIA card instead of a cloud GPU.

    uv run tools/local_gpu.py setup                 # install every local tool
    uv run tools/local_gpu.py setup qwen3_tts       # or just one
    uv run tools/local_gpu.py status
    uv run tools/local_gpu.py stop                  # free the VRAM now

After setup, pass --cloud local to voiceover.py, qwen3_tts.py, flux2.py, upscale.py,
music_gen.py, ltx2.py, ltx_extend.py, soulx.py or image_edit.py, or set TOOLKIT_GPU=local in .env to make it
their default.

Each tool has its own Python environment, because the models need conflicting
packages. The first call starts a small server on 127.0.0.1 that keeps the model
loaded; it exits after LOCAL_GPU_IDLE_MINUTES (default 10) without work. Only one
tool's server runs at a time, so two models never compete for VRAM.

Environments, uv's cache and logs live in LOCAL_GPU_HOME (default .local-gpu/ in
this repo). Weights go to LOCAL_GPU_HF_HOME, else HF_HOME, else LOCAL_GPU_HOME/huggingface.
Those of LTX and the Qwen image editor go to LOCAL_GPU_HOME/weights, which should be an SSD.
See docs/local-gpu.md.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import secrets
import shutil
import subprocess
import sys
import time
from contextlib import contextmanager
from pathlib import Path

import requests
from dotenv import load_dotenv

load_dotenv()

ROOT = Path(__file__).resolve().parents[1]
SERVER = ROOT / "local" / "server.py"
PYTHON_VERSION = "3.11"
START_TIMEOUT = 120
# A first call also reads gigabytes of weights from disk, so callers' cloud-sized
# timeouts are too short here.
MIN_TIMEOUT = 1800

# repos:     Hugging Face repo -> snapshot_download arguments
#            ({hf} is hf_home(), {weights} is weights_dir(tool))
# files:     path under weights_dir(tool) -> (URL, sha256), for weights hosted elsewhere
# build:     a requirements file to install before the main one
# pip_args:  extra arguments for both
# no_deps:   packages whose own dependency lists are too broad for us
# source:    (git URL, commit) of model code that is not a package, checked out to source_dir(tool)
TOOLS = {
    "qwen3_tts": {
        "size_gb": 14,
        "repos": {
            "Qwen/Qwen3-TTS-12Hz-1.7B-CustomVoice": {},
            "Qwen/Qwen3-TTS-12Hz-1.7B-Base": {},
            "Qwen/Qwen3-TTS-12Hz-1.7B-VoiceDesign": {},
        },
    },
    "flux2": {
        "size_gb": 17,
        "repos": {
            "black-forest-labs/FLUX.2-klein-4B": {
                "ignore_patterns": ["flux-2-klein-4b.safetensors", "*.jpg"]},
            "black-forest-labs/FLUX.2-small-decoder": {
                "allow_patterns": ["config.json", "diffusion_pytorch_model.safetensors"]},
        },
    },
    "upscale": {
        "size_gb": 1,
        "build": "requirements-upscale-build.txt",
        # PyTorch's index only has newer setuptools than basicsr builds with; PyPI has both.
        "pip_args": ["--no-build-isolation-package", "basicsr", "--index-strategy", "unsafe-best-match"],
        "files": {
            "general.pth": (
                "https://github.com/xinntao/Real-ESRGAN/releases/download/v0.1.0/RealESRGAN_x4plus.pth",
                "4fa0d38905f75ac06eb49a7951b426670021be3018265fd191d2125df9d682f1"),
            "anime.pth": (
                "https://github.com/xinntao/Real-ESRGAN/releases/download/v0.2.2.4/RealESRGAN_x4plus_anime_6B.pth",
                "f872d837d3c90ed2e05227bed711af5671a6fd1c9f7d7e91c911a61f155e99da"),
            "photo.pth": (
                "https://github.com/xinntao/Real-ESRGAN/releases/download/v0.2.5.0/realesr-general-x4v3.pth",
                "8dc7edb9ac80ccdc30c3a5dca6616509367f05fbc184ad95b731f05bece96292"),
            # --face-enhance. gfpgan looks for the last two in ./gfpgan/weights
            "GFPGANv1.3.pth": (
                "https://github.com/TencentARC/GFPGAN/releases/download/v1.3.0/GFPGANv1.3.pth",
                "c953a88f2727c85c3d9ae72e2bd4846bbaf59fe6972ad94130e23e7017524a70"),
            "gfpgan/weights/detection_Resnet50_Final.pth": (
                "https://github.com/xinntao/facexlib/releases/download/v0.1.0/detection_Resnet50_Final.pth",
                "6d1de9c2944f2ccddca5f5e010ea5ae64a39845a86311af6fdf30841b0a5a16d"),
            "gfpgan/weights/parsing_parsenet.pth": (
                "https://github.com/xinntao/facexlib/releases/download/v0.2.2/parsing_parsenet.pth",
                "3d558d8d0e42c20224f13cf5a29c79eba2d59913419f945545d8cf7b72920de2"),
        },
    },
    # Pins as in docker/modal-music-gen/app.py. Its 5Hz LM and 2B DiT (8.5GB) are never
    # loaded, so they are skipped here.
    "music_gen": {
        "size_gb": 22,
        "no_deps": ["ace-step @ git+https://github.com/ACE-Step/ACE-Step-1.5.git"
                    "@dce621408bee8c31b4fcf4811682eb9359e1bc94"],
        "repos": {
            "ACE-Step/Ace-Step1.5": {
                "revision": "19671f406d603126926c1b7e2adc169acbcade22",
                "allow_patterns": ["vae/*", "Qwen3-Embedding-0.6B/*"],
                "local_dir": "{hf}/ace-step/checkpoints"},
            "ACE-Step/acestep-v15-xl-turbo": {
                "revision": "d4a0b288b83ebb7e25a8c0b32c573c22e134e8ee",
                "local_dir": "{hf}/ace-step/checkpoints/acestep-v15-xl-turbo"},
        },
    },
    # LTX-2.3, in the 8-bit distilled file: the endpoint's full model needs a far bigger card.
    # LTX-2 v1.6.3 rather than the endpoint's pin, for streaming that suits Windows and 8-bit.
    "ltx2": {
        "size_gb": 56,
        "no_deps": [f"{package} @ git+https://github.com/Lightricks/LTX-2.git"
                    f"@c3a7efb18256cba2d76cc32f5b47811d7c9ad642#subdirectory=packages/{package}"
                    for package in ("ltx-core", "ltx-pipelines")],
        "repos": {
            "Lightricks/LTX-2.3-fp8": {
                "revision": "91eda216f820e5ecb3d17dc9fe3b7cdaf56b587d",
                "allow_patterns": ["ltx-2.3-22b-distilled-fp8.safetensors"], "local_dir": "{weights}"},
            "Lightricks/LTX-2.3": {
                "revision": "c1521179de480464f366a98a9d9b2acc4cc097b9",
                "allow_patterns": ["ltx-2.3-spatial-upscaler-x2-1.1.safetensors"], "local_dir": "{weights}"},
            # The endpoint's text encoder. Google's own repo needs an approved account; the
            # weights in this copy have the same checksums.
            "unsloth/gemma-3-12b-it-qat": {
                "revision": "59b580ffd53365e29fb3c670c54ca3d8c9a92a7a",
                "allow_patterns": ["*.json", "*.jinja", "*.safetensors", "tokenizer.model"],
                "local_dir": "{weights}/gemma3"},
            "lovis93/crt-animation-terminal-ltx-2.3-lora": {
                "revision": "dae2a78b6bbda5b2bf69191df7093ac2583493c2",
                "allow_patterns": ["crtanim_10000.safetensors"], "local_dir": "{weights}/loras/crt-terminal"},
        },
    },
    # Pins as in docker/modal-soulx/app.py.
    "soulx": {
        "size_gb": 15,
        "source": ("https://github.com/Soul-AILab/SoulX-FlashHead.git",
                   "9bc03de06bb0de82cd6bc477804512ae06144bf2"),
        "repos": {
            "Soul-AILab/SoulX-FlashHead-1_3B": {
                "revision": "59119b6c681230c3eeee157e224ae1941746711e",
                "ignore_patterns": ["assets/*"],
                "local_dir": "{hf}/soulx/SoulX-FlashHead-1_3B"},
            "facebook/wav2vec2-base-960h": {
                "revision": "22aad52d435eb6dbaf354bdad9b0da84ce7d6156",
                "allow_patterns": ["*.json", "*.txt", "model.safetensors"],
                "local_dir": "{hf}/soulx/wav2vec2-base-960h"},
        },
    },
    # Qwen-Image-Edit-2511 as the endpoint runs it, but in 8-bit files: the transformer with its
    # 8-step Lightning distillation merged in, and the text encoder.
    "image_edit": {
        "size_gb": 31,
        "repos": {
            "Qwen/Qwen-Image-Edit-2511": {
                "revision": "6f3ccc0b56e431dc6a0c2b2039706d7d26f22cb9",
                "allow_patterns": ["*.json", "*.txt", "*.jinja", "vae/*"], "local_dir": "{weights}/base"},
            "lightx2v/Qwen-Image-Edit-2511-Lightning": {
                "revision": "107d238d68b8387e32843d0b4a2e24ceb0d3ad86",
                "allow_patterns": ["qwen_image_edit_2511_fp8_e4m3fn_scaled_lightning_8steps_v1.0.safetensors"],
                "local_dir": "{weights}"},
            "Comfy-Org/Qwen-Image": {
                "revision": "1f12b17be14c89b026c51a91d67c32f84bb047bc",
                "allow_patterns": ["split_files/text_encoders/qwen_2.5_vl_7b_fp8_scaled.safetensors"],
                "local_dir": "{weights}"},
        },
    },
}


class LocalGpuError(RuntimeError):
    pass


# --- Paths -----------------------------------------------------------------

def home() -> Path:
    return Path(os.getenv("LOCAL_GPU_HOME") or ROOT / ".local-gpu").resolve()


def hf_home() -> Path:
    """The toolkit's own setting comes first: HF_HOME is often set for every program on the PC."""
    return Path(os.getenv("LOCAL_GPU_HF_HOME") or os.getenv("HF_HOME") or home() / "huggingface")


def weights_dir(tool: str) -> Path:
    """Weights kept out of the Hugging Face folder."""
    return home() / "weights" / tool


def source_dir(tool: str) -> Path:
    return home() / "src" / tool


def env_python(tool: str) -> Path:
    env = home() / "envs" / tool
    return env / ("Scripts/python.exe" if os.name == "nt" else "bin/python")


def _ready_marker(tool: str) -> Path:
    return home() / "envs" / tool / ".toolkit-ready"


def is_installed(tool: str) -> bool:
    return env_python(tool).exists() and _ready_marker(tool).exists()


def _state_path() -> Path:
    return home() / "server.json"


# --- One caller at a time --------------------------------------------------

@contextmanager
def _gpu_lock():
    """Held for a whole call. The OS releases it if the holder dies."""
    home().mkdir(parents=True, exist_ok=True)
    with (home() / "gpu.lock").open("a+b") as handle:
        waiting = False
        while True:
            try:
                handle.seek(0)
                if os.name == "nt":
                    import msvcrt
                    msvcrt.locking(handle.fileno(), msvcrt.LK_NBLCK, 1)
                else:
                    import fcntl
                    fcntl.flock(handle, fcntl.LOCK_EX | fcntl.LOCK_NB)
                break
            except OSError:
                if not waiting:
                    print("Waiting for another local GPU job to finish...", file=sys.stderr)
                    waiting = True
                time.sleep(0.5)
        try:
            yield
        finally:
            if os.name == "nt":
                handle.seek(0)
                msvcrt.locking(handle.fileno(), msvcrt.LK_UNLCK, 1)


# --- Server lifecycle ------------------------------------------------------

def _request(state: dict, method: str, path: str, **kwargs) -> requests.Response:
    # trust_env=False: a system proxy must never see a localhost call.
    with requests.Session() as session:
        session.trust_env = False
        return session.request(method, f"http://127.0.0.1:{state['port']}{path}",
                               headers={"X-Local-Token": state["token"]}, **kwargs)


def running_server() -> dict | None:
    """The live server's state, or None. A stale state file is not an error."""
    try:
        state = json.loads(_state_path().read_text(encoding="utf-8"))
        health = _request(state, "GET", "/health", timeout=5)
        if health.status_code == 200:
            return {**state, **health.json()}
    except (OSError, ValueError, KeyError, requests.RequestException):
        pass
    return None


def stop_server(timeout: float = 60) -> bool:
    """Ask the server to exit once its current job is done. True if one was running."""
    state = running_server()
    if not state:
        return False
    try:
        _request(state, "POST", "/shutdown", timeout=timeout)
    except requests.RequestException:
        pass  # it may exit before the reply is read
    deadline = time.time() + timeout
    while time.time() < deadline:
        if not running_server():
            return True
        time.sleep(0.3)
    raise LocalGpuError(f"The local {state['tool']} server is still busy; try again when its job is done.")


def _start_server(tool: str) -> dict:
    logs = home() / "logs"
    logs.mkdir(parents=True, exist_ok=True)
    log_path = logs / f"{tool}.log"
    if log_path.exists():  # a crash is often only noticed after the next start
        log_path.replace(log_path.with_suffix(".previous.log"))
    _state_path().unlink(missing_ok=True)
    env = {
        **os.environ,
        "LOCAL_GPU_TOKEN": secrets.token_urlsafe(32),
        "HF_HOME": str(hf_home()),
        "LOCAL_GPU_HOME": str(home()),
        # Weights come from setup. Generation itself never touches the network.
        "HF_HUB_OFFLINE": "1",
        "PYTHONUTF8": "1",
        "PYTHONUNBUFFERED": "1",
        "PYTHONFAULTHANDLER": "1",  # a native crash leaves a stack in the log
        # The installed ones, whatever .env deploys to Modal.
        "LTX2_VERSION": "2.3",
        "IMAGE_EDIT_MODEL": "qwen-image-edit-2511",
    }
    # Outlives this command, so the next call finds the model still loaded.
    detach = ({"creationflags": subprocess.CREATE_NO_WINDOW | subprocess.CREATE_NEW_PROCESS_GROUP}
              if os.name == "nt" else {"start_new_session": True})
    with log_path.open("w", encoding="utf-8") as log:
        process = subprocess.Popen(
            [str(env_python(tool)), str(SERVER), tool, str(_state_path())],
            stdin=subprocess.DEVNULL, stdout=log, stderr=log, cwd=str(ROOT), env=env, **detach)
    deadline = time.time() + START_TIMEOUT
    while time.time() < deadline:
        state = running_server()
        if state and state.get("tool") == tool:
            return state
        if process.poll() is not None:
            tail = log_path.read_text(encoding="utf-8", errors="replace")[-1500:]
            raise LocalGpuError(f"The local {tool} server failed to start. {log_path}:\n{tail}")
        time.sleep(0.3)
    process.terminate()
    raise LocalGpuError(f"The local {tool} server did not start in {START_TIMEOUT}s. See {log_path}")


def call(tool: str, payload: dict, timeout: int) -> dict:
    """Run one job. Same payload and result as the tool's Modal endpoint."""
    if tool not in TOOLS:
        return {"error": f"{tool} has no local version yet. Local tools: {', '.join(TOOLS)}."}
    if not is_installed(tool):
        return {"error": f"Local {tool} is not installed. Run: uv run tools/local_gpu.py setup {tool}"}
    # Never hand storage credentials over: with "r2" set the endpoint uploads its result.
    payload = {k: v for k, v in payload.items() if k != "r2"}
    try:
        with _gpu_lock():
            state = running_server()
            if state and state["tool"] != tool:
                stop_server(timeout=MIN_TIMEOUT)
                state = None
            state = state or _start_server(tool)
            response = _request(state, "POST", "/generate", json=payload,
                                timeout=(10, max(timeout, MIN_TIMEOUT)))
            if response.status_code != 200:
                return {"error": f"Local {tool} HTTP {response.status_code}: {response.text[:500]}"}
            return response.json()
    except LocalGpuError as e:
        return {"error": str(e)}
    except (requests.RequestException, ValueError) as e:
        return {"error": f"Local {tool} call failed: {e}. See {home() / 'logs' / (tool + '.log')}"}


# --- Setup -----------------------------------------------------------------

def _gpu_summary() -> str | None:
    try:
        out = subprocess.run(
            ["nvidia-smi", "--query-gpu=name,memory.used,memory.total", "--format=csv,noheader"],
            capture_output=True, text=True, timeout=20, check=True)
        return out.stdout.strip() or None
    except (OSError, subprocess.SubprocessError):
        return None


def _free_gb(path: Path) -> float:
    path = path.resolve()
    while not path.exists():
        path = path.parent
    return shutil.disk_usage(path).free / 1e9


def _sha256(path: Path) -> str:
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest() if hasattr(hashlib, "file_digest") \
            else hashlib.sha256(f.read()).hexdigest()


def _download(url: str, sha256: str, target: Path) -> None:
    """Fetch one weights file. They are pickles, so one that fails its checksum is never kept."""
    if target.exists() and _sha256(target) == sha256:
        return
    print(f"  {target.name}", flush=True)
    target.parent.mkdir(parents=True, exist_ok=True)
    partial = target.with_name(target.name + ".part")
    try:
        with requests.get(url, stream=True, timeout=60) as response, partial.open("wb") as f:
            response.raise_for_status()
            for chunk in response.iter_content(1 << 20):
                f.write(chunk)
    except (requests.RequestException, OSError) as e:
        raise LocalGpuError(f"Could not download {url}: {e}") from e
    if _sha256(partial) != sha256:
        partial.unlink()
        raise LocalGpuError(f"{url} does not match its expected checksum; it was not kept.")
    partial.replace(target)


def _checkout(url: str, commit: str, target: Path, env: dict) -> None:
    """Fetch one commit. Its hash also vouches for the content."""
    git = ["git", "-C", str(target)]
    target.mkdir(parents=True, exist_ok=True)
    subprocess.run(["git", "init", "-q", str(target)], env=env, check=True)
    subprocess.run([*git, "fetch", "-q", "--depth", "1", url, commit], env=env, check=True)
    subprocess.run([*git, "checkout", "-q", "--force", commit], env=env, check=True)


def setup(tool: str) -> None:
    """Create the tool's environment and download its weights. Safe to re-run."""
    if not shutil.which("uv"):
        raise LocalGpuError("uv is required: https://docs.astral.sh/uv/")
    spec = TOOLS[tool]
    fill = {"hf": hf_home().as_posix(), "weights": weights_dir(tool).as_posix()}
    repos = {repo: {k: v.format(**fill) if k == "local_dir" else v for k, v in kw.items()}
             for repo, kw in spec.get("repos", {}).items()}
    in_home = "files" in spec or any(kw.get("local_dir", "").startswith(fill["weights"]) for kw in repos.values())
    if not is_installed(tool):
        needs = [(home(), 12 + spec["size_gb"])] if in_home else [(home(), 12), (hf_home(), spec["size_gb"] + 2)]
        for path, need in needs:
            if _free_gb(path) < need:
                raise LocalGpuError(f"{path} needs about {need}GB free, it has {_free_gb(path):.0f}GB. "
                                    "Set LOCAL_GPU_HOME or LOCAL_GPU_HF_HOME to a folder on another drive.")
    # uv's cache sits beside the environments, which also lets it hardlink into them.
    env = {**os.environ, "UV_CACHE_DIR": str(home() / "uv-cache"),
           "UV_PYTHON_INSTALL_DIR": str(home() / "python"),
           "HF_HOME": str(hf_home()), "PYTHONUTF8": "1"}
    env.pop("VIRTUAL_ENV", None)
    env.pop("HF_HUB_OFFLINE", None)
    python = env_python(tool)
    _ready_marker(tool).unlink(missing_ok=True)
    try:
        if not python.exists():
            print(f"[{tool}] creating environment", flush=True)
            subprocess.run(["uv", "venv", "--managed-python", "--python", PYTHON_VERSION,
                            str(home() / "envs" / tool)], env=env, check=True)
        print(f"[{tool}] installing packages", flush=True)
        install = ["uv", "pip", "install", "--python", str(python), *spec.get("pip_args", [])]
        if "build" in spec:
            subprocess.run([*install, "-r", str(ROOT / "local" / spec["build"])], env=env, check=True)
        subprocess.run([*install, "-r", str(ROOT / "local" / f"requirements-{tool}.txt")], env=env, check=True)
        if "no_deps" in spec:
            subprocess.run([*install, "--no-deps", *spec["no_deps"]], env=env, check=True)
        if "source" in spec:
            _checkout(*spec["source"], source_dir(tool), env)
        print(f"[{tool}] downloading weights (~{spec['size_gb']}GB) to "
              f"{weights_dir(tool) if in_home else hf_home()}", flush=True)
        for name, (url, sha256) in spec.get("files", {}).items():
            _download(url, sha256, weights_dir(tool) / name)
        script = ("import json,sys\nfrom huggingface_hub import snapshot_download\n"
                  "for repo, kw in json.loads(sys.argv[1]).items(): print(snapshot_download(repo, **kw), flush=True)")
        if repos:
            subprocess.run([str(python), "-c", script, json.dumps(repos)], env=env, check=True)
        subprocess.run([str(python), "-c",
                        "import torch,sys; ok=torch.cuda.is_available(); "
                        "print('CUDA:', torch.cuda.get_device_name(0) if ok else 'NOT AVAILABLE'); sys.exit(not ok)"],
                       env=env, check=True)
    except subprocess.CalledProcessError as e:
        raise LocalGpuError(f"Setup of {tool} failed (exit {e.returncode}); the output above says why. "
                            "Re-running continues where it stopped.") from e
    _ready_marker(tool).write_text("ok\n", encoding="utf-8")
    print(f"[{tool}] ready", flush=True)


def status() -> dict:
    server = running_server()
    return {
        "gpu": _gpu_summary(),
        "home": str(home()),
        "weights": str(hf_home()),
        "tools": {tool: is_installed(tool) for tool in TOOLS},
        "server": {k: server[k] for k in ("tool", "pid", "port", "busy")} if server else None,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Run GPU models on this PC (see docs/local-gpu.md)")
    sub = parser.add_subparsers(dest="command", required=True)
    install = sub.add_parser("setup", help="Install environments and weights")
    install.add_argument("tools", nargs="*", metavar="tool", help=f"{', '.join(TOOLS)} (default: all)")
    sub.add_parser("status", help="GPU, installed tools and the running server")
    sub.add_parser("stop", help="Stop the server and free its VRAM")
    args = parser.parse_args()
    try:
        if args.command == "setup":
            if unknown := [t for t in args.tools if t not in TOOLS]:
                parser.error(f"unknown tool {', '.join(unknown)}; choose from {', '.join(TOOLS)}")
            if not _gpu_summary():
                raise LocalGpuError("No NVIDIA GPU found (nvidia-smi failed).")
            stop_server()  # a running server locks its environment's files on Windows
            for tool in args.tools or TOOLS:
                setup(tool)
        elif args.command == "stop":
            print("Stopped." if stop_server() else "No local server is running.")
        else:
            print(json.dumps(status(), indent=2))
    except LocalGpuError as e:
        print(f"Error: {e}", file=sys.stderr)
        sys.exit(1)


if __name__ == "__main__":
    main()
