#!/usr/bin/env python3
"""Open WebUI + Hugging Face Uncensored Image Generation worker for Colab Playground.

Runs detached on the Colab VM:
  1. detect   - verify CUDA GPU & VRAM
  2. install  - install open-webui in an isolated venv + diffusers/fastapi in system python
  3. download - start local FastAPI diffusion server (downloads & loads HF model)
  4. start    - start Open WebUI pre-wired to the local diffusion server, report ready, monitor
"""

import json
import os
import shlex
import shutil
import signal
import socket
import subprocess
import sys
import time
import urllib.error
import urllib.request

E = os.environ.get
RUN_DIR = E("PLUGIN_RUN_DIR", "/root/.colab-playground/runs/manual")
STATUS_FILE = E("PLUGIN_STATUS_FILE", os.path.join(RUN_DIR, "status.json"))
HEARTBEAT = E("PLUGIN_HEARTBEAT", "")

MODEL_REPO = E("PLUGIN_INPUT_MODEL_REPO", "SG161222/RealVisXL_V5.0").strip()
NEGATIVE_PROMPT = E("PLUGIN_INPUT_NEGATIVE_PROMPT", "").strip()
STEPS = int(float(E("PLUGIN_INPUT_STEPS", "28") or 28))
GUIDANCE_SCALE = float(E("PLUGIN_INPUT_GUIDANCE_SCALE", "6.5") or 6.5)
WIDTH = int(float(E("PLUGIN_INPUT_WIDTH", "1024") or 1024))
HEIGHT = int(float(E("PLUGIN_INPUT_HEIGHT", "1024") or 1024))
PORT = int(float(E("PLUGIN_INPUT_PORT", "3000") or 3000))
HF_TOKEN = E("PLUGIN_HF_TOKEN", "")
SECRETS = [s for s in (HF_TOKEN,) if s]

OPENWEBUI_VERSION = "0.6.5"
VENV_DIR = "/content/openwebui-venv"
OPENWEBUI_DATA = "/content/openwebui-data"
PIP_LOG = os.path.join(RUN_DIR, "pip.log")
SERVER_SCRIPT = os.path.join(RUN_DIR, "server.py")
SERVER_LOG = os.path.join(RUN_DIR, "diffusion_server.log")
WEBUI_LOG = os.path.join(RUN_DIR, "openwebui.log")

_procs = []
_stopping = False


def redact(text):
    for s in SECRETS:
        if s:
            text = text.replace(s, "***")
    return text


def touch_heartbeat():
    if not HEARTBEAT:
        return
    try:
        parent = os.path.dirname(HEARTBEAT)
        if parent:
            os.makedirs(parent, exist_ok=True)
        with open(HEARTBEAT, "a", encoding="utf-8"):
            pass
        os.utime(HEARTBEAT, None)
    except OSError:
        pass


def status(state, stage, message, progress=None, outputs=None):
    payload = {
        "state": state,
        "stage": stage,
        "message": redact(message),
    }
    if progress is not None:
        payload["progress"] = round(max(0.0, min(1.0, float(progress))), 4)
    if outputs is not None:
        payload["outputs"] = outputs

    os.makedirs(os.path.dirname(STATUS_FILE) or ".", exist_ok=True)
    tmp = STATUS_FILE + ".tmp"
    with open(tmp, "w", encoding="utf-8") as f:
        json.dump(payload, f)
    os.replace(tmp, STATUS_FILE)


def stop_children():
    for proc in reversed(_procs):
        if proc is None or proc.poll() is not None:
            continue
        try:
            os.killpg(os.getpgid(proc.pid), signal.SIGTERM)
        except OSError:
            try:
                proc.terminate()
            except OSError:
                pass
    deadline = time.monotonic() + 6.0
    for proc in reversed(_procs):
        if proc is None:
            continue
        while proc.poll() is None and time.monotonic() < deadline:
            time.sleep(0.1)
        if proc.poll() is None:
            try:
                os.killpg(os.getpgid(proc.pid), signal.SIGKILL)
            except OSError:
                try:
                    proc.kill()
                except OSError:
                    pass


def fail(message, stage="start"):
    msg = redact(message)
    print(f"ERROR [{stage}]: {msg}", file=sys.stderr, flush=True)
    try:
        status("failed", stage, msg)
    except OSError:
        pass
    stop_children()
    sys.exit(1)


def handle_signal(signum, _frame):
    global _stopping
    _stopping = True
    print(f"Received signal {signum}, stopping services...", flush=True)
    stop_children()
    sys.exit(0)


def port_open(port, host="127.0.0.1", timeout=0.5):
    try:
        with socket.create_connection((host, port), timeout=timeout):
            return True
    except OSError:
        return False


def pick_backend_port(avoid_port):
    for p in range(8000, 8050):
        if p != 8080 and p != avoid_port and not port_open(p):
            return p
    return 8010


def run_logged(cmd, log_path, stage, env=None):
    touch_heartbeat()
    with open(log_path, "a", encoding="utf-8") as logf:
        logf.write(f"+ {' '.join(cmd)}\n")
        logf.flush()
        proc = subprocess.Popen(cmd, stdout=logf, stderr=subprocess.STDOUT, env=env)
        last_hb = time.monotonic()
        while proc.poll() is None:
            time.sleep(0.5)
            now = time.monotonic()
            if now - last_hb >= 20.0:
                touch_heartbeat()
                last_hb = now
        if proc.returncode != 0:
            tail = ""
            try:
                with open(log_path, "r", encoding="utf-8", errors="replace") as rf:
                    tail = redact(rf.read()[-1000:].strip())
            except OSError:
                pass
            raise RuntimeError(f"command exited with {proc.returncode}: {tail}")


def detect_gpu():
    status("running", "detect", "checking GPU", progress=0.2)
    try:
        out = subprocess.check_output(
            ["nvidia-smi", "--query-gpu=name,memory.total", "--format=csv,noheader,nounits"],
            text=True,
            stderr=subprocess.STDOUT,
        ).strip()
    except Exception as exc:  # noqa: BLE001
        fail(f"no NVIDIA GPU detected (image generation requires a GPU runtime): {exc}", stage="detect")

    first = out.splitlines()[0].split(",")
    name = first[0].strip()
    vram_mib = int(float(first[1].strip()))
    status("running", "detect", f"{name}, {vram_mib} MiB VRAM", progress=1.0)
    return name, vram_mib


def install_dependencies():
    status("running", "install", "installing diffusers & API server dependencies", progress=0.15)
    try:
        run_logged(
            [
                sys.executable,
                "-m",
                "pip",
                "install",
                "--quiet",
                "--upgrade",
                "diffusers>=0.30.0",
                "transformers>=4.44.0",
                "accelerate>=0.33.0",
                "safetensors",
                "fastapi",
                "uvicorn",
                "pillow",
            ],
            PIP_LOG,
            "install",
        )
    except Exception as exc:  # noqa: BLE001
        fail(f"failed to install diffusion dependencies: {exc}", stage="install")

    webui_bin = os.path.join(VENV_DIR, "bin", "open-webui")
    if not os.path.isfile(webui_bin):
        status("running", "install", f"installing open-webui=={OPENWEBUI_VERSION}", progress=0.5)
        try:
            run_logged([sys.executable, "-m", "venv", VENV_DIR], PIP_LOG, "install")
            venv_pip = os.path.join(VENV_DIR, "bin", "pip")
            run_logged([venv_pip, "install", "--quiet", "--upgrade", "pip"], PIP_LOG, "install")
            run_logged(
                [venv_pip, "install", "--quiet", "--no-cache-dir", f"open-webui=={OPENWEBUI_VERSION}"],
                PIP_LOG,
                "install",
            )
        except Exception as exc:  # noqa: BLE001
            fail(f"failed to install open-webui: {exc}", stage="install")

    if not os.path.isfile(webui_bin):
        fail("open-webui binary not found after installation", stage="install")
    status("running", "install", "dependencies ready", progress=1.0)


SERVER_CODE = r'''#!/usr/bin/env python3
import base64
import io
import json
import os
import re
import secrets
import threading
import time
import torch
from diffusers import DiffusionPipeline
from fastapi import FastAPI, HTTPException
from fastapi.responses import JSONResponse, StreamingResponse
import uvicorn

MODEL_REPO = os.environ["DIFF_MODEL_REPO"]
DEFAULT_NEG = os.environ.get("DIFF_NEGATIVE_PROMPT", "")
DEFAULT_STEPS = int(os.environ.get("DIFF_STEPS", "28"))
DEFAULT_CFG = float(os.environ.get("DIFF_CFG", "6.5"))
DEFAULT_WIDTH = int(os.environ.get("DIFF_WIDTH", "1024"))
DEFAULT_HEIGHT = int(os.environ.get("DIFF_HEIGHT", "1024"))
HEARTBEAT = os.environ.get("PLUGIN_HEARTBEAT", "")
HF_TOKEN = os.environ.get("PLUGIN_HF_TOKEN", "") or None
BACKEND_PORT = int(os.environ.get("DIFF_BACKEND_PORT", "8000"))

app = FastAPI(title="Colab Chat-to-Image")
_lock = threading.Lock()
_pipe = None
_device_info = ""


def touch_heartbeat():
    if not HEARTBEAT:
        return
    try:
        with open(HEARTBEAT, "a", encoding="utf-8"):
            pass
        os.utime(HEARTBEAT, None)
    except OSError:
        pass


def load_pipeline():
    global _pipe, _device_info
    major, _ = torch.cuda.get_device_capability(0)
    dtype = torch.bfloat16 if major >= 8 else torch.float16
    vram_gb = torch.cuda.get_device_properties(0).total_memory / (1024 ** 3)

    kwargs = {"torch_dtype": dtype, "use_safetensors": True}
    if HF_TOKEN:
        kwargs["token"] = HF_TOKEN
    try:
        pipe = DiffusionPipeline.from_pretrained(MODEL_REPO, **kwargs)
    except Exception:
        kwargs.pop("use_safetensors", None)
        try:
            pipe = DiffusionPipeline.from_pretrained(MODEL_REPO, **kwargs)
        except Exception:
            kwargs["torch_dtype"] = torch.float16
            pipe = DiffusionPipeline.from_pretrained(MODEL_REPO, **kwargs)

    # Disable safety checker for uncensored generation
    if hasattr(pipe, "safety_checker"):
        pipe.safety_checker = None
    if hasattr(pipe, "requires_safety_checker"):
        pipe.requires_safety_checker = False

    if vram_gb < 12.5:
        pipe.enable_model_cpu_offload()
    else:
        try:
            pipe.to("cuda")
        except torch.cuda.OutOfMemoryError:
            torch.cuda.empty_cache()
            pipe.enable_model_cpu_offload()

    if hasattr(pipe, "enable_vae_slicing"):
        pipe.enable_vae_slicing()
    if vram_gb <= 16.5 and hasattr(pipe, "enable_attention_slicing"):
        pipe.enable_attention_slicing()

    _pipe = pipe
    _device_info = f"{torch.cuda.get_device_name(0)} ({vram_gb:.1f} GB, {dtype})"


def is_openwebui_task_prompt(text):
    lowered = text.lower()
    markers = (
        "### task:",
        "generate a concise, 3-5 word title",
        "generate 1-3 broad tags",
        "suggest 3-5 relevant follow-up",
        "generate a search query",
    )
    return any(m in lowered for m in markers)


def extract_user_text(messages):
    for msg in reversed(messages or []):
        if msg.get("role") != "user":
            continue
        content = msg.get("content", "")
        if isinstance(content, str):
            return content.strip()
        if isinstance(content, list):
            parts = [p.get("text", "") for p in content if isinstance(p, dict) and p.get("type") == "text"]
            return "\n".join(parts).strip()
    return ""


def parse_prompt_flags(raw):
    steps = DEFAULT_STEPS
    cfg = DEFAULT_CFG
    width = DEFAULT_WIDTH
    height = DEFAULT_HEIGHT
    seed = None
    neg = DEFAULT_NEG

    m = re.search(r"--steps\s+(\d+)", raw)
    if m:
        steps = max(1, min(100, int(m.group(1))))
        raw = raw[:m.start()] + raw[m.end():]

    m = re.search(r"--cfg\s+([0-9]+(?:\.[0-9]+)?)", raw)
    if m:
        cfg = max(0.0, min(30.0, float(m.group(1))))
        raw = raw[:m.start()] + raw[m.end():]

    m = re.search(r"--seed\s+(-?\d+)", raw)
    if m:
        seed = int(m.group(1))
        raw = raw[:m.start()] + raw[m.end():]

    m = re.search(r"--size\s+(\d+)x(\d+)", raw, flags=re.IGNORECASE)
    if m:
        width = max(256, min(2048, (int(m.group(1)) // 8) * 8))
        height = max(256, min(2048, (int(m.group(2)) // 8) * 8))
        raw = raw[:m.start()] + raw[m.end():]

    m = re.search(r"--neg\s+(.+)$", raw, flags=re.DOTALL)
    if m:
        neg = m.group(1).strip()
        raw = raw[:m.start()]

    prompt = re.sub(r"\s+", " ", raw).strip()
    return {
        "prompt": prompt,
        "negative_prompt": neg,
        "steps": steps,
        "cfg": cfg,
        "width": width,
        "height": height,
        "seed": seed,
    }


def run_generation(prompt, negative_prompt="", steps=DEFAULT_STEPS, cfg=DEFAULT_CFG, width=DEFAULT_WIDTH, height=DEFAULT_HEIGHT, seed=None):
    if seed is None or seed < 0:
        seed = secrets.randbelow(2**31 - 1)
    generator = torch.Generator(device="cuda").manual_seed(seed)

    call_kwargs = {
        "prompt": prompt,
        "num_inference_steps": steps,
        "guidance_scale": cfg,
        "width": width,
        "height": height,
        "generator": generator,
    }
    if negative_prompt:
        call_kwargs["negative_prompt"] = negative_prompt

    t0 = time.monotonic()
    with _lock:
        touch_heartbeat()
        try:
            result = _pipe(**call_kwargs)
        except TypeError:
            # Some pipelines (e.g. Flux) do not accept negative_prompt
            call_kwargs.pop("negative_prompt", None)
            result = _pipe(**call_kwargs)
        finally:
            touch_heartbeat()
    elapsed = time.monotonic() - t0
    img = result.images[0]
    buf = io.BytesIO()
    img.save(buf, format="PNG")
    b64 = base64.b64encode(buf.getvalue()).decode("ascii")
    return b64, seed, elapsed


@app.get("/health")
def health():
    return {"status": "ok" if _pipe is not None else "loading", "model": MODEL_REPO, "device": _device_info}


@app.get("/v1/models")
def list_models():
    return {
        "object": "list",
        "data": [
            {
                "id": MODEL_REPO,
                "object": "model",
                "created": int(time.time()),
                "owned_by": "huggingface",
            }
        ],
    }


@app.post("/v1/images/generations")
def images_generations(body: dict):
    if _pipe is None:
        raise HTTPException(status_code=503, detail="Model is still loading")
    prompt = (body.get("prompt") or "").strip()
    if not prompt:
        raise HTTPException(status_code=400, detail="Prompt is required")
    size_str = str(body.get("size") or f"{DEFAULT_WIDTH}x{DEFAULT_HEIGHT}")
    m = re.match(r"^(\d+)x(\d+)$", size_str)
    w = (int(m.group(1)) // 8) * 8 if m else DEFAULT_WIDTH
    h = (int(m.group(2)) // 8) * 8 if m else DEFAULT_HEIGHT
    b64, _, _ = run_generation(prompt, negative_prompt=DEFAULT_NEG, width=w, height=h)
    return {"created": int(time.time()), "data": [{"b64_json": b64}]}


@app.post("/v1/chat/completions")
def chat_completions(body: dict):
    if _pipe is None:
        raise HTTPException(status_code=503, detail="Model is still loading")
    messages = body.get("messages") or []
    user_text = extract_user_text(messages)
    stream = bool(body.get("stream", False))
    cid = f"chatcmpl-{secrets.token_hex(8)}"
    created = int(time.time())

    if is_openwebui_task_prompt(user_text):
        reply_text = "Image Generation"
    elif not user_text:
        reply_text = "Please enter an image prompt."
    else:
        opts = parse_prompt_flags(user_text)
        b64, seed, elapsed = run_generation(
            opts["prompt"],
            negative_prompt=opts["negative_prompt"],
            steps=opts["steps"],
            cfg=opts["cfg"],
            width=opts["width"],
            height=opts["height"],
            seed=opts["seed"],
        )
        reply_text = (
            f"![generated](data:image/png;base64,{b64})\n\n"
            f"*Model: `{MODEL_REPO}` | Seed: `{seed}` | Steps: `{opts['steps']}` | "
            f"CFG: `{opts['cfg']}` | Size: `{opts['width']}x{opts['height']}` | Time: `{elapsed:.1f}s`*"
        )

    if not stream:
        return JSONResponse(
            {
                "id": cid,
                "object": "chat.completion",
                "created": created,
                "model": MODEL_REPO,
                "choices": [
                    {
                        "index": 0,
                        "message": {"role": "assistant", "content": reply_text},
                        "finish_reason": "stop",
                    }
                ],
            }
        )

    def sse_gen():
        first = {
            "id": cid,
            "object": "chat.completion.chunk",
            "created": created,
            "model": MODEL_REPO,
            "choices": [{"index": 0, "delta": {"role": "assistant", "content": reply_text}, "finish_reason": None}],
        }
        last = {
            "id": cid,
            "object": "chat.completion.chunk",
            "created": created,
            "model": MODEL_REPO,
            "choices": [{"index": 0, "delta": {}, "finish_reason": "stop"}],
        }
        yield f"data: {json.dumps(first)}\n\n"
        yield f"data: {json.dumps(last)}\n\n"
        yield "data: [DONE]\n\n"

    return StreamingResponse(sse_gen(), media_type="text/event-stream")


if __name__ == "__main__":
    load_pipeline()
    uvicorn.run(app, host="127.0.0.1", port=BACKEND_PORT, log_level="warning")
'''


def http_ok(url, timeout=2.0):
    try:
        with urllib.request.urlopen(url, timeout=timeout) as resp:
            return 200 <= resp.status < 300
    except Exception:  # noqa: BLE001
        return False


def start_diffusion_server(backend_port):
    status("running", "download", f"downloading & loading {MODEL_REPO}", progress=0.1)
    os.makedirs(RUN_DIR, exist_ok=True)
    with open(SERVER_SCRIPT, "w", encoding="utf-8") as f:
        f.write(SERVER_CODE)

    env = os.environ.copy()
    env["DIFF_MODEL_REPO"] = MODEL_REPO
    env["DIFF_NEGATIVE_PROMPT"] = NEGATIVE_PROMPT
    env["DIFF_STEPS"] = str(STEPS)
    env["DIFF_CFG"] = str(GUIDANCE_SCALE)
    env["DIFF_WIDTH"] = str(WIDTH)
    env["DIFF_HEIGHT"] = str(HEIGHT)
    env["DIFF_BACKEND_PORT"] = str(backend_port)

    logf = open(SERVER_LOG, "a", encoding="utf-8")
    proc = subprocess.Popen(
        [sys.executable, "-u", SERVER_SCRIPT],
        stdout=logf,
        stderr=subprocess.STDOUT,
        env=env,
        start_new_session=True,
    )
    _procs.append(proc)

    health_url = f"http://127.0.0.1:{backend_port}/health"
    deadline = time.monotonic() + 1800.0  # allow up to 30 min for large HF model downloads
    last_hb = time.monotonic()
    while time.monotonic() < deadline:
        if proc.poll() is not None:
            tail = ""
            try:
                with open(SERVER_LOG, "r", encoding="utf-8", errors="replace") as rf:
                    tail = redact(rf.read()[-1000:].strip())
            except OSError:
                pass
            fail(f"diffusion server exited ({proc.returncode}): {tail}", stage="download")
        if http_ok(health_url):
            status("running", "download", f"{MODEL_REPO} loaded on GPU", progress=1.0)
            return proc
        now = time.monotonic()
        if now - last_hb >= 15.0:
            touch_heartbeat()
            last_hb = now
        time.sleep(1.0)

    fail("timed out waiting for diffusion model to download and load", stage="download")


def start_openwebui(backend_port):
    status("running", "start", f"starting Open WebUI on 127.0.0.1:{PORT}", progress=0.2)
    if port_open(PORT):
        fail(f"port {PORT} is already in use on the VM; choose another port", stage="start")

    os.makedirs(OPENWEBUI_DATA, exist_ok=True)
    webui_bin = os.path.join(VENV_DIR, "bin", "open-webui")
    env = os.environ.copy()
    env.update(
        {
            "HOST": "127.0.0.1",
            "PORT": str(PORT),
            "DATA_DIR": OPENWEBUI_DATA,
            "WEBUI_AUTH": "false",
            "ENABLE_PERSISTENT_CONFIG": "false",
            "ENABLE_OLLAMA_API": "false",
            "ENABLE_OPENAI_API": "true",
            "OPENAI_API_BASE_URL": f"http://127.0.0.1:{backend_port}/v1",
            "OPENAI_API_KEY": "local",
            "DEFAULT_MODELS": MODEL_REPO,
            "ENABLE_IMAGE_GENERATION": "true",
            "IMAGE_GENERATION_ENGINE": "openai",
            "IMAGES_OPENAI_API_BASE_URL": f"http://127.0.0.1:{backend_port}/v1",
            "IMAGES_OPENAI_API_KEY": "local",
            "IMAGE_GENERATION_MODEL": MODEL_REPO,
            "ENABLE_TITLE_GENERATION": "false",
            "ENABLE_TAGS_GENERATION": "false",
            "ENABLE_FOLLOW_UP_GENERATION": "false",
        }
    )

    logf = open(WEBUI_LOG, "a", encoding="utf-8")
    proc = subprocess.Popen(
        [webui_bin, "serve", "--host", "127.0.0.1", "--port", str(PORT)],
        stdout=logf,
        stderr=subprocess.STDOUT,
        env=env,
        start_new_session=True,
    )
    _procs.append(proc)

    health_url = f"http://127.0.0.1:{PORT}/health"
    deadline = time.monotonic() + 120.0
    last_hb = time.monotonic()
    while time.monotonic() < deadline:
        if proc.poll() is not None:
            tail = ""
            try:
                with open(WEBUI_LOG, "r", encoding="utf-8", errors="replace") as rf:
                    tail = redact(rf.read()[-1000:].strip())
            except OSError:
                pass
            fail(f"Open WebUI exited ({proc.returncode}): {tail}", stage="start")
        if http_ok(health_url):
            return proc
        now = time.monotonic()
        if now - last_hb >= 15.0:
            touch_heartbeat()
            last_hb = now
        time.sleep(1.0)

    fail(f"Open WebUI did not become healthy on port {PORT} within 120s", stage="start")


def monitor(diff_proc, webui_proc):
    while not _stopping:
        time.sleep(5.0)
        if _stopping:
            break
        if diff_proc.poll() is not None:
            fail(f"diffusion server stopped unexpectedly ({diff_proc.returncode})", stage="start")
        if webui_proc.poll() is not None:
            fail(f"Open WebUI stopped unexpectedly ({webui_proc.returncode})", stage="start")


def main():
    signal.signal(signal.SIGTERM, handle_signal)
    signal.signal(signal.SIGINT, handle_signal)

    if PORT == 8080:
        fail("VM port 8080 belongs to Colab; choose another port", stage="detect")
    if PORT < 1024 or PORT > 65535:
        fail("port must be between 1024 and 65535", stage="detect")
    if not MODEL_REPO or "/" not in MODEL_REPO:
        fail("model_repo must be a Hugging Face repo id like owner/name", stage="detect")

    touch_heartbeat()
    gpu_name, vram_mib = detect_gpu()
    install_dependencies()
    backend_port = pick_backend_port(PORT)
    diff_proc = start_diffusion_server(backend_port)
    webui_proc = start_openwebui(backend_port)

    outputs = {
        "model": MODEL_REPO,
        "gpu": gpu_name,
        "vram_mib": vram_mib,
        "webui_port": PORT,
        "backend_port": backend_port,
        "steps": STEPS,
        "cfg": GUIDANCE_SCALE,
        "size": f"{WIDTH}x{HEIGHT}",
    }
    status(
        "ready",
        "start",
        f"Open WebUI ready with {MODEL_REPO} on {gpu_name}. Enable Forward and open in browser to chat & generate images.",
        progress=1.0,
        outputs=outputs,
    )
    print(f"Open WebUI ready on 127.0.0.1:{PORT} -> diffusion backend 127.0.0.1:{backend_port}", flush=True)
    monitor(diff_proc, webui_proc)


if __name__ == "__main__":
    try:
        main()
    except SystemExit:
        raise
    except Exception as exc:  # noqa: BLE001
        fail(f"worker error: {type(exc).__name__}: {exc}")
