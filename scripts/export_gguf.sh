#!/usr/bin/env bash
# Convert a text-only Qwen3_5ForCausalLM checkpoint to imatrix-calibrated Q4_K_M & Q8_0 GGUF,
# and benchmark CPU throughput at 2 and 4 threads (matching HF Spaces / cheap CPU containers).
#
# Usage:
#   bash scripts/export_gguf.sh <hf_model_dir> <output_dir> [imatrix_calib_txt] [llama_cpp_dir]
set -euo pipefail

MODEL_DIR="${1:?Usage: export_gguf.sh <hf_model_dir> <output_dir> [imatrix_txt] [llama_cpp_dir]}"
OUT_DIR="${2:?Usage: export_gguf.sh <hf_model_dir> <output_dir> [imatrix_txt] [llama_cpp_dir]}"
CALIB_TXT="${3:-data/processed/val_imatrix.txt}"
LLAMA_DIR="${4:-/tmp/llama.cpp}"

mkdir -p "${OUT_DIR}"

if [[ ! -d "${LLAMA_DIR}" ]]; then
  echo "=== Cloning llama.cpp into ${LLAMA_DIR} ==="
  git clone --depth 1 https://github.com/ggml-org/llama.cpp "${LLAMA_DIR}"
fi

if [[ ! -x "${LLAMA_DIR}/build/bin/llama-quantize" ]]; then
  echo "=== Building llama.cpp (CPU + CUDA if available) ==="
  CMAKE_FLAGS=(-DGGML_NATIVE=OFF)
  if command -v nvcc >/dev/null 2>&1; then
    CMAKE_FLAGS+=(-DGGML_CUDA=ON)
  fi
  cmake -S "${LLAMA_DIR}" -B "${LLAMA_DIR}/build" "${CMAKE_FLAGS[@]}"
  cmake --build "${LLAMA_DIR}/build" --config Release -j "$(nproc)" \
    --target llama-quantize llama-imatrix llama-bench
fi

echo "=== Installing convert_hf_to_gguf Python deps ==="
python3 -m pip install -q -r "${LLAMA_DIR}/requirements/requirements-convert_hf_to_gguf.txt" || true

BF16_GGUF="${OUT_DIR}/model-bf16.gguf"
IMATRIX_DAT="${OUT_DIR}/imatrix.dat"
Q4_GGUF="${OUT_DIR}/model-q4_k_m.gguf"
Q8_GGUF="${OUT_DIR}/model-q8_0.gguf"

echo "=== Converting text-only Qwen3.5 HF checkpoint -> BF16 GGUF ==="
python3 "${LLAMA_DIR}/convert_hf_to_gguf.py" "${MODEL_DIR}" \
  --outfile "${BF16_GGUF}" \
  --outtype bf16

if [[ -f "${CALIB_TXT}" ]]; then
  echo "=== Computing imatrix from ${CALIB_TXT} ==="
  "${LLAMA_DIR}/build/bin/llama-imatrix" \
    -m "${BF16_GGUF}" \
    -f "${CALIB_TXT}" \
    -o "${IMATRIX_DAT}" \
    --chunks 64 \
    -c 256
  IMATRIX_ARG=(--imatrix "${IMATRIX_DAT}")
else
  echo "[WARN] Calibration file ${CALIB_TXT} not found; quantizing without imatrix."
  IMATRIX_ARG=()
fi

echo "=== Quantizing Q4_K_M and Q8_0 ==="
"${LLAMA_DIR}/build/bin/llama-quantize" "${IMATRIX_ARG[@]}" "${BF16_GGUF}" "${Q4_GGUF}" Q4_K_M
"${LLAMA_DIR}/build/bin/llama-quantize" "${BF16_GGUF}" "${Q8_GGUF}" Q8_0

ls -lh "${Q4_GGUF}" "${Q8_GGUF}"

echo "=== CPU Benchmark (simulating 2 vCPU HF Space, short prompt=16, gen=12) ==="
"${LLAMA_DIR}/build/bin/llama-bench" \
  -m "${Q4_GGUF}" \
  -ngl 0 -t 2,4 -p 16 -n 12 -r 5 \
  | tee "${OUT_DIR}/bench_cpu.txt"

echo "=== Done! Artifacts in ${OUT_DIR} ==="
