#!/usr/bin/env bash
# Mirror-suite sweep against the Modal-served Ollama endpoint.
# Pull the models into the Modal volume first:
#   uv run --with modal modal run -e <env> infra/modal/ollama_app.py --models "<m1>,<m2>,..."
# Then:
#   bash scripts/run_mirror_sweep.sh
# Override the list: MODELS="qwen4:35b-a3b" bash scripts/run_mirror_sweep.sh
# The endpoint, keys and JUDGE_MODEL come from .env (OLLAMA_BASE_URL, MODAL_KEY/SECRET).
cd "$(dirname "$0")/.."
export PATH="$HOME/.local/bin:$PATH"
MODELS="${MODELS:-nemotron-3.5-lightning:30b-a3b-q8_0 qwen4:35b-a3b nemotron-3.5-bolt:74b-a9b qwen3.8:27b-q8_0}"
ARCH="${ARCH:-subagents}"
REPS="${REPS:-4}"
CONCURRENCY="${CONCURRENCY:-4}"
for m in $MODELS; do
  echo "=== $(date -u +%H:%M:%S) starting: $m mirror/$ARCH reps=$REPS conc=$CONCURRENCY ==="
  uv run python -m site_ops.evals.run_experiment --model "ollama:$m" --toolset mirror --variant slm \
    --architecture "$ARCH" --dataset edge-site-ops-mirror-v1 --reps "$REPS" --concurrency "$CONCURRENCY"
  echo "=== $(date -u +%H:%M:%S) finished: $m (exit $?) ==="
done
echo "=== mirror sweep done ==="
