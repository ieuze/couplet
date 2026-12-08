---
title: AI 给您对对联 · Qwen3.5
emoji: 🏮
colorFrom: red
colorTo: yellow
sdk: docker
app_port: 7860
license: agpl-3.0
pinned: false
short_description: Qwen3.5 + GRPO modern Chinese couplet generator on 2 vCPU
---

# AI 给您对对联 · Qwen3.5 现代版

基于 `Qwen3.5-2B-Base` 纯文本主干与王斌 [`wb14123/couplet`](https://huggingface.co/datasets/wb14123/couplet) 两阶段后训练（SFT + 可验证格律规则 GRPO）的免费 CPU 中文对联演示站，致敬经典 [`ai.binwang.me`](https://ai.binwang.me)。

- 运行栈：`llama.cpp` AVX2（`couplet-qwen3.5-2b-q4_k_m.gguf`，1.19 GiB）+ FastAPI 单次规则兜底网关 + 极简宣纸风静态前端。
- API 端点：`GET /health`、`POST /api/couplet`（`{"upper": "春风又绿江南岸", "reroll": false}`）。
- 开源协议：**GNU AGPL-3.0**。
