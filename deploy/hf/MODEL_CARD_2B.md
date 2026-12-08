---
license: agpl-3.0
language:
  - zh
base_model: Qwen/Qwen3.5-2B-Base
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

# couplet-qwen3.5-2b-gguf

基于 `Qwen/Qwen3.5-2B-Base` 纯文本主干（`Qwen3_5ForCausalLM`，1.88B 参数，已剥离视觉编码器）在 [`wb14123/couplet`](https://huggingface.co/datasets/wb14123/couplet) 上完成 **v2 三阶段后训练（Stage 1 LoRA SFT → Stage 1.5 持续 SFT 含平仄翻转与 BPE-dropout → Stage 2 可验证格律规则 GRPO v2）** 并导出的 `imatrix` 校准 GGUF 权重。

## 文件清单（v2）

| 文件 | 精度 | 体积 | 2-vCPU 吞吐 (`pp16 / tg12`) | 古风 Strict (FastAPI) | 现代 Strict (FastAPI) | 含「的」BPE 留出 Strict (FastAPI) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| `couplet-qwen3.5-2b-q4_k_m.gguf` | imatrix Q4_K_M | **1.19 GiB** | `55.9 / 17.0 t/s` | **97.0%** (P50 810 ms) | **86.0%** (P50 916 ms) | **92.0%** (字数 100%, P50 662 ms) |
| `couplet-qwen3.5-2b-q8_0.gguf` | Q8_0 | 1.90 GiB | — | — | — | — |

裸贪心 2-vCPU（无兜底）：古风 Strict **94.0%**（Meter `0.953`）、现代 Strict **66.0%**（较 v1 +20.0%）、含「的」三字合并 BPE 留出集字数对齐 **96.0%** / Strict **82.0%**（v1 仅 34.0% / 14.0%）。

## 提示词格式

```text
上联：{upper}
下联：
```

推理建议：`temperature=0.0`（确定性 Top-1），`repeat_penalty=1.0`（避免惩罚回文/复字对联），停止符 `["\n", "<|endoftext|>"]`。

## 许可证

遵循训练语料 [`wb14123/couplet`](https://huggingface.co/datasets/wb14123/couplet) 的 **GNU AGPL-3.0** 协议，基座模型为 Apache-2.0 的 `Qwen/Qwen3.5-2B-Base`。
