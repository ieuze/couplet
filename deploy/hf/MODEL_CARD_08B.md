---
license: agpl-3.0
language:
  - zh
base_model: Qwen/Qwen3.5-0.8B-Base
datasets:
  - wb14123/couplet
tags:
  - couplet
  - chinese
  - qwen3.5
  - grpo
  - gguf
  - llama.cpp
pipeline_tag: text-generation
---

# couplet-qwen3.5-0.8b-gguf

基于 `Qwen/Qwen3.5-0.8B-Base` 纯文本主干（`Qwen3_5ForCausalLM`，0.75B 参数，已剥离视觉编码器）在 [`wb14123/couplet`](https://huggingface.co/datasets/wb14123/couplet) 上完成 **Stage 1 原生 BF16 全参 SFT + Stage 2 可验证格律规则 GRPO** 后训练并导出的超轻量 `imatrix` 校准 GGUF 权重。

## 文件清单

| 文件 | 精度 | 体积 | 2-vCPU 吞吐 (`pp16 / tg12`) | 古风 Strict (FastAPI) | 现代 Strict (FastAPI) |
| :--- | :---: | :---: | :---: | :---: | :---: |
| `couplet-qwen3.5-0.8b-q4_k_m.gguf` | imatrix Q4_K_M | **499 MiB** | `132.8 / 36.4 t/s` | **94.0%** (P50 369 ms) | **55.0%** (P50 545 ms) |
| `couplet-qwen3.5-0.8b-q8_0.gguf` | Q8_0 | 764 MiB | — | — | — |

## 提示词格式

```text
上联：{upper}
下联：
```

推理建议：`temperature=0.0`，`repeat_penalty=1.0`，停止符 `["\n", "<|endoftext|>"]`。

## 许可证

遵循训练语料 [`wb14123/couplet`](https://huggingface.co/datasets/wb14123/couplet) 的 **GNU AGPL-3.0** 协议，基座模型为 Apache-2.0 的 `Qwen/Qwen3.5-0.8B-Base`。
