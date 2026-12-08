#!/usr/bin/env bash
set -euo pipefail

MODEL_PATH="${MODEL_PATH:-/data/model.gguf}"
THREADS="${LLAMA_THREADS:-2}"
PARALLEL="${LLAMA_PARALLEL:-2}"
CTX_SIZE="${LLAMA_CTX_SIZE:-512}"
PORT="${PORT:-7860}"

if [[ ! -f "${MODEL_PATH}" ]]; then
  if [[ -n "${MODEL_HF_REPO:-}" && -n "${MODEL_HF_FILE:-}" ]]; then
    echo "[entrypoint] Downloading ${MODEL_HF_REPO}/${MODEL_HF_FILE} -> ${MODEL_PATH}"
    mkdir -p "$(dirname "${MODEL_PATH}")"
    python3 -c "
import os
from huggingface_hub import hf_hub_download
p = hf_hub_download(
    repo_id=os.environ['MODEL_HF_REPO'],
    filename=os.environ['MODEL_HF_FILE'],
    local_dir=os.path.dirname('${MODEL_PATH}'),
    token=os.environ.get('HF_TOKEN') or None,
)
if p != '${MODEL_PATH}':
    os.replace(p, '${MODEL_PATH}')
print('[entrypoint] Model ready:', '${MODEL_PATH}')
"
  else
    echo "[entrypoint] ERROR: MODEL_PATH (${MODEL_PATH}) missing and MODEL_HF_REPO/MODEL_HF_FILE unset."
    exit 1
  fi
fi

echo "[entrypoint] Starting llama-server (threads=${THREADS}, parallel=${PARALLEL}, ctx=${CTX_SIZE})"
/usr/local/bin/llama-server \
  --model "${MODEL_PATH}" \
  --host 127.0.0.1 \
  --port 8080 \
  --threads "${THREADS}" \
  --parallel "${PARALLEL}" \
  --ctx-size "${CTX_SIZE}" \
  --no-webui &
LLAMA_PID=$!

cleanup() {
  echo "[entrypoint] Shutting down..."
  kill "${LLAMA_PID}" 2>/dev/null || true
}
trap cleanup EXIT INT TERM

echo "[entrypoint] Starting FastAPI gateway on 0.0.0.0:${PORT}"
exec uvicorn server.app:app --host 0.0.0.0 --port "${PORT}" --workers 1
