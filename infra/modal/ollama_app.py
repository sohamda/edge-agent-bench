"""Serve Ollama on a Modal GPU for the bench.

Replaces the long-lived GPU VM: the container exists only while experiments run,
weights persist in a Modal Volume, and the GPU type is picked at deploy time.

Usage (after `modal setup` once):

    # 1. Deploy the server (prints the public URL)
    modal deploy infra/modal/ollama_app.py

    # 2. Pull models into the volume (CPU container, no GPU cost)
    modal run infra/modal/ollama_app.py --models "qwen3:8b"

    # 3. Point the bench at it
    OLLAMA_BASE_URL=https://<workspace>--edge-bench-ollama-serve.modal.run \
        uv run python -m site_ops.smoke --model "ollama:qwen3:8b"

Deploy-time knobs (environment variables read when `modal deploy` runs):
    MODAL_GPU   GPU type (default A100-80GB — matches the customer's bench platform;
                use L4 for cheap debugging of <=14B 4-bit models)
    MODAL_WARM  min containers kept running (default 0). Set to 1 and redeploy for a
                sweep so time-to-first-token numbers do not include container boot
                and model load; redeploy with 0 afterwards.

The deployed URL is public. Anyone who finds it can run inference on your GPU
(cost, not data: the volume only holds open-weight models). For a short-lived
bench that scales to zero this is acceptable; to lock it down, set
MODAL_PROXY_AUTH=1 at deploy time and create a proxy-auth token in the Modal
dashboard, then run the bench with
OLLAMA_CLIENT_HEADERS='{"Modal-Key":"wk-...","Modal-Secret":"ws-..."}'.
"""

from __future__ import annotations

import os
import socket
import subprocess
import time

import modal

GPU = os.environ.get("MODAL_GPU", "A100-80GB")
WARM = int(os.environ.get("MODAL_WARM", "0"))
PROXY_AUTH = os.environ.get("MODAL_PROXY_AUTH", "1") == "1"
PORT = 11434

app = modal.App("edge-bench-ollama")

image = (
    modal.Image.debian_slim()
    .apt_install("curl", "zstd")
    .run_commands("curl -fsSL https://ollama.com/install.sh | sh")
    .env({
        "OLLAMA_HOST": f"0.0.0.0:{PORT}",
        # Keep loaded models in VRAM between requests; Ollama evicts on memory
        # pressure, and container scaledown bounds the cost.
        "OLLAMA_KEEP_ALIVE": "-1",
    })
)

models_volume = modal.Volume.from_name("edge-bench-ollama-models", create_if_missing=True)


def _start_ollama_and_wait(timeout: float = 120.0) -> subprocess.Popen:
    proc = subprocess.Popen(["ollama", "serve"])
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        try:
            with socket.create_connection(("127.0.0.1", PORT), timeout=1):
                return proc
        except OSError:
            if proc.poll() is not None:
                raise RuntimeError(f"ollama serve exited with {proc.returncode}")
            time.sleep(0.5)
    raise TimeoutError("ollama serve did not open its port in time")


@app.function(
    image=image,
    gpu=GPU,
    volumes={"/root/.ollama": models_volume},
    min_containers=WARM,
    max_containers=1,
    scaledown_window=600,
    timeout=1800,
)
@modal.concurrent(max_inputs=16)
@modal.web_server(port=PORT, startup_timeout=180, requires_proxy_auth=PROXY_AUTH)
def serve() -> None:
    subprocess.Popen(["ollama", "serve"])


@app.function(image=image, volumes={"/root/.ollama": models_volume}, timeout=3600)
def pull(model: str) -> str:
    """Download a model into the shared volume. Runs on CPU: pulling needs no GPU."""
    _start_ollama_and_wait()
    subprocess.run(["ollama", "pull", model], check=True)
    models_volume.commit()
    return model


@app.local_entrypoint()
def main(models: str = "qwen3:8b") -> None:
    """`modal run infra/modal/ollama_app.py --models "qwen3:8b,qwen3:32b-q8_0"`"""
    for name in [m.strip() for m in models.split(",") if m.strip()]:
        print(f"pulling {name} ...")
        pull.remote(name)
        print(f"pulled {name}")
