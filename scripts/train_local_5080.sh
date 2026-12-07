#!/usr/bin/env bash
# Fallback local training launcher for Windows RTX 5080 (16GB, Blackwell sm_120) inside WSL2 Ubuntu.
# Usage:
#   bash scripts/train_local_5080.sh [Qwen/Qwen3.5-2B-Base] [lora|full]
set -euo pipefail

MODEL_ID="${1:-Qwen/Qwen3.5-2B-Base}"
MODE="${2:-lora}"
TAG="$(echo "${MODEL_ID##*/}" | tr '[:upper:].' '[:lower:]_')-${MODE}"
OUT_DIR="outputs/${TAG}"

export TORCH_CUDA_ARCH_LIST="12.0"
export PYTORCH_CUDA_ALLOC_CONF="expandable_segments:True"

echo "=== Checking GPU ==="
nvidia-smi --query-gpu=name,memory.total,compute_cap --format=csv,noheader

if [[ ! -f "data/processed/train_clean.jsonl" ]]; then
  echo "=== Preparing wb14123/couplet splits ==="
  uv run couplet-prepare --output-dir data/processed
fi

if [[ "${MODE}" == "full" ]]; then
  # 16GB VRAM full SFT requires gradient checkpointing + 8-bit AdamW
  EXTRA_ARGS=(--batch-size 16 --grad-accum 16 --grad-checkpointing --optim adamw_bnb_8bit)
else
  # 16GB VRAM BF16 LoRA fits comfortably (~6-8GB)
  EXTRA_ARGS=(--batch-size 64 --grad-accum 4 --grad-checkpointing)
fi

echo "=== Stage 1: SFT (${MODEL_ID}, mode=${MODE}) ==="
uv run couplet-sft \
  --model-id "${MODEL_ID}" \
  --mode "${MODE}" \
  --output-dir "${OUT_DIR}/sft" \
  --epochs 2.0 \
  --eval-fraction 0.25 \
  "${EXTRA_ARGS[@]}"

echo "=== Stage 2: Verifiable-Reward GRPO ==="
uv run couplet-grpo \
  --model-path "${OUT_DIR}/sft/final" \
  --output-dir "${OUT_DIR}/grpo" \
  --max-samples 10000 \
  --max-steps 1000 \
  --batch-size 16 \
  --grad-accum 4 \
  --num-generations 8

echo "=== Done! Final text-only checkpoint: ${OUT_DIR}/grpo/final ==="
