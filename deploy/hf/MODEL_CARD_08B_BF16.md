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
  - bf16
pipeline_tag: text-generation
---

# couplet-qwen3.5-0.8b

基于 `Qwen/Qwen3.5-0.8B-Base` 纯文本主干（`Qwen3_5ForCausalLM`，0.75B 参数，已剥离视觉编码器）在零泄漏清洗的 [`wb14123/couplet`](https://huggingface.co/datasets/wb14123/couplet)（761,951 条训练集）上完成 **Stage 1 原生 BF16 全参 SFT + Stage 2 可验证格律规则 GRPO** 后训练得到的超轻量 BF16 权重。

## 评测摘要

- **古典留出集（N=2,000）**：Strict Pass **91.0%**（单次规则兜底达 **94.0%**），偶位平仄 **0.943**。
- **现代 5 类测试集（N=100）**：Strict Pass **38.0%**（单次规则兜底达 **55.0%**）。
- **三裁判匿名盲评多数决**：对 `t5-2022` 古风 **65.0%** / 现代 **71.0%**。

## 许可证

遵循训练语料 [`wb14123/couplet`](https://huggingface.co/datasets/wb14123/couplet) 的 **GNU AGPL-3.0** 协议，预训练基座为 Apache-2.0 的 `Qwen/Qwen3.5-0.8B-Base`。
