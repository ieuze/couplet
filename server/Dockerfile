# Multi-stage CPU-optimized inference container for HF Spaces (port 7860) / Cloudflare Containers.
# Builds portable AVX2 llama-server + lightweight FastAPI rule-checking gateway.

FROM debian:bookworm-slim AS llama-builder

RUN apt-get update && apt-get install -y --no-install-recommends \
      build-essential cmake git ca-certificates libcurl4-openssl-dev \
    && rm -rf /var/lib/apt/lists/*

WORKDIR /build
RUN git clone --depth 1 https://github.com/ggml-org/llama.cpp . \
    && cmake -B build \
         -DCMAKE_BUILD_TYPE=Release \
         -DGGML_NATIVE=OFF \
         -DGGML_AVX2=ON \
         -DGGML_FMA=ON \
         -DGGML_F16C=ON \
         -DLLAMA_BUILD_TESTS=OFF \
         -DLLAMA_BUILD_EXAMPLES=OFF \
         -DLLAMA_BUILD_SERVER=ON \
    && cmake --build build --config Release -j"$(nproc)" --target llama-server

FROM python:3.12-slim-bookworm AS runtime

RUN apt-get update && apt-get install -y --no-install-recommends \
      libgomp1 libcurl4 ca-certificates \
    && rm -rf /var/lib/apt/lists/*

# HF Spaces runs containers as non-root UID 1000
RUN useradd -m -u 1000 user

COPY --from=llama-builder /build/build/bin/llama-server /usr/local/bin/llama-server
COPY --from=llama-builder /build/build/bin/*.so* /usr/local/lib/
RUN ldconfig

WORKDIR /app
COPY pyproject.toml README.md LICENSE ./
COPY src ./src
COPY server ./server
COPY web/public ./web/public

RUN pip install --no-cache-dir --upgrade pip \
    && pip install --no-cache-dir ".[serve]" huggingface-hub \
    && chmod +x /app/server/entrypoint.sh \
    && mkdir -p /data && chown -R user:user /app /data

USER user
ENV HOME=/home/user \
    PATH="/home/user/.local/bin:${PATH}" \
    PORT=7860 \
    LLAMA_THREADS=2 \
    LLAMA_PARALLEL=2 \
    LLAMA_CTX_SIZE=512 \
    MODEL_PATH=/data/model.gguf

EXPOSE 7860
ENTRYPOINT ["/app/server/entrypoint.sh"]
