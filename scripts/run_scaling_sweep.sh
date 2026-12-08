#!/usr/bin/env bash
# Model-size scaling sweep: pull each Ollama model, run the experiment, unload, next.
# Run from anywhere; it works from the repo root. Override the models:
#   MODELS="qwen3:8b llama4:17b" bash scripts/run_scaling_sweep.sh
# Default pulls are 4-bit; record the quantization if you compare others.
# On one GPU set OLLAMA_NUM_PARALLEL=1 first: 8 parallel slots at 32k context
# eat the whole KV budget of a 48 GB card with a 30B-class model.
cd "$(dirname "$0")/.."
export PATH="$HOME/.local/bin:$PATH"
MODELS="${MODELS:-qwen3:8b qwen3:14b qwen3:32b nemotron-3-nano:30b}"
for m in $MODELS; do
  echo "=== $(date -u +%H:%M:%S) pulling $m ==="
  if ! ollama pull "$m"; then
    echo "=== pull FAILED for $m, skipping ==="
    continue
  fi
  echo "=== $(date -u +%H:%M:%S) starting: $m compact slm ==="
  uv run python -m site_ops.evals.run_experiment --model "ollama:$m" --toolset compact --variant slm --reps 4
  echo "=== $(date -u +%H:%M:%S) finished: $m (exit $?) ==="
  ollama stop "$m" 2>/dev/null  # free VRAM before the next model (keep_alive outlives the run)
done
echo "=== sweep done ==="
