#!/usr/bin/env bash
# Run on the VM from the repo root: bash infra/vm/setup.sh
set -euo pipefail
cd "$(dirname "$0")/../.."
export PATH="$HOME/.local/bin:$PATH"

echo "Waiting for cloud-init to finish ..."
cloud-init status --wait >/dev/null 2>&1 || true

if ! nvidia-smi >/dev/null 2>&1; then
  echo "NVIDIA driver not ready. The AWS Deep Learning base AMI ships it; try: sudo reboot"
  exit 1
fi
nvidia-smi --query-gpu=name,memory.total --format=csv,noheader
sudo systemctl restart ollama   # make sure Ollama starts with the GPU visible

if [ ! -f .env ]; then
  cp .env.example .env
  echo "Created .env from .env.example. Fill in MODEL, FRONTIER_MODEL and LangSmith keys, then rerun."
  exit 1
fi
set -a; source .env; set +a
[ -n "${MODEL:-}" ] || { echo "Set MODEL in .env"; exit 1; }

uv sync --extra frontier
uv run python tests/test_offline.py

if [[ "$MODEL" == ollama:* ]]; then
  echo "Pulling ${MODEL#ollama:} ..."
  ollama pull "${MODEL#ollama:}"
fi

uv run python -m site_ops.smoke
echo "Setup done. Next: uv run python -m site_ops.evals.create_dataset"
