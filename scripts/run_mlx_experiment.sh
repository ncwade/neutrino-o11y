#!/usr/bin/env bash
set -euo pipefail

# End-to-end clean synthetic MLX LoRA experiment runner for Qwen3 (0.6B / 1.7B / 4B).
# LICENSE NOTICE (Fermion Community License 1.1 §4.1):
# Uses ONLY 100% clean synthetic/procedural Grafana MCP trajectories.
# Never uses Neutrino-2 outputs.
# NOTE: Pure-attention Qwen3 models are used instead of Qwen3.5 because
# mlx_lm 0.32.2 falls back to a sequential Python loop for GatedDeltaNet backward,
# causing Metal OOM on Qwen3.5 LoRA training.

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$REPO_ROOT"

PYTHON="${PYTHON:-$REPO_ROOT/.venv/bin/python}"
NUM_EXAMPLES="${NUM_EXAMPLES:-720}"
SEED="${SEED:-42}"
MODELS="${MODELS:-0.6b 1.7b}"
SYNTH_DIR="data/synth_o11y"
SYNTH_JSONL="$SYNTH_DIR/trajectories.jsonl"
ARTIFACTS_DIR="artifacts"

mkdir -p "$SYNTH_DIR" "$ARTIFACTS_DIR/adapters" "$ARTIFACTS_DIR/models" "$ARTIFACTS_DIR/logs"

echo "[1/3] Generating $NUM_EXAMPLES verified synthetic Grafana MCP trajectories..."
"$PYTHON" -m neutrino_o11y.training.synth_data \
  --output "$SYNTH_JSONL" \
  --count "$NUM_EXAMPLES" \
  --seed "$SEED"

for SIZE in $MODELS; do
  case "$SIZE" in
    0.6b)
      MODEL_ID="mlx-community/Qwen3-0.6B-4bit"
      CONFIG="src/neutrino_o11y/training/configs/qwen3_0.6b_lora.yaml"
      DATA_OUT="$SYNTH_DIR/mlx_qwen3_0.6b"
      ADAPTER_OUT="$ARTIFACTS_DIR/adapters/qwen3-0.6b-o11y"
      FUSED_OUT="$ARTIFACTS_DIR/models/qwen3-0.6b-o11y-4bit"
      SUMMARY_OUT="$ARTIFACTS_DIR/logs/qwen3-0.6b-o11y-summary.json"
      ;;
    1.7b)
      MODEL_ID="mlx-community/Qwen3-1.7B-4bit"
      CONFIG="src/neutrino_o11y/training/configs/qwen3_1.7b_lora.yaml"
      DATA_OUT="$SYNTH_DIR/mlx_qwen3_1.7b"
      ADAPTER_OUT="$ARTIFACTS_DIR/adapters/qwen3-1.7b-o11y"
      FUSED_OUT="$ARTIFACTS_DIR/models/qwen3-1.7b-o11y-4bit"
      SUMMARY_OUT="$ARTIFACTS_DIR/logs/qwen3-1.7b-o11y-summary.json"
      ;;
    4b)
      MODEL_ID="mlx-community/Qwen3-4B-Instruct-2507-4bit"
      CONFIG="src/neutrino_o11y/training/configs/qwen3_4b_lora.yaml"
      DATA_OUT="$SYNTH_DIR/mlx_qwen3_4b"
      ADAPTER_OUT="$ARTIFACTS_DIR/adapters/qwen3-4b-o11y"
      FUSED_OUT="$ARTIFACTS_DIR/models/qwen3-4b-o11y-4bit"
      SUMMARY_OUT="$ARTIFACTS_DIR/logs/qwen3-4b-o11y-summary.json"
      ;;
    *)
      echo "Unknown model size: $SIZE (expected 0.6b, 1.7b, or 4b)" >&2
      exit 1
      ;;
  esac

  echo "[2/3][$SIZE] Preparing MLX chat dataset for $MODEL_ID -> $DATA_OUT"
  "$PYTHON" -m neutrino_o11y.training.dataset_prep \
    --input "$SYNTH_JSONL" \
    --output-dir "$DATA_OUT" \
    --tokenizer "$MODEL_ID" \
    --seed "$SEED"

  echo "[3/3][$SIZE] Training LoRA and fusing $MODEL_ID -> $FUSED_OUT"
  "$PYTHON" -m neutrino_o11y.training.mlx_lora \
    --config "$CONFIG" \
    --data-dir "$DATA_OUT" \
    --adapter-path "$ADAPTER_OUT" \
    --fuse-output "$FUSED_OUT" \
    --summary-json "$SUMMARY_OUT"
done

echo "All requested MLX LoRA experiments completed."
