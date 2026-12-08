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
  - bf16
pipeline_tag: text-generation
---

# couplet-qwen3.5-2b

基于 `Qwen/Qwen3.5-2B-Base` 纯文本主干（`Qwen3_5ForCausalLM`，1.88B 参数，已剥离视觉编码器）在严格清洗防泄漏的 [`wb14123/couplet`](https://huggingface.co/datasets/wb14123/couplet) 上完成 **v2 三阶段后训练（Stage 1 全 12 投影 `r=64` LoRA SFT → Stage 1.5 持续 SFT：经典回放 + 35k 真实翻转平→仄对联 + Token-Split 自蒸馏 + 15% BPE-dropout → Stage 2 可验证格律规则 GRPO v2，1,000 步）** 得到的 BF16 权重。

## 评测摘要（v2 vs v1，裸贪心 BF16）

- **古典留出集（N=2,000）**：Strict Pass **93.55%**（v1 为 92.80%；`Q4_K_M` + 单次规则兜底达 **97.0%**），字数对齐 **99.7%**，复字镜像 **81.3%**（+2.6%），同位不重字 **98.3%**，偶位平仄 **0.940**。
- **现代 5 类测试集（N=100）**：Strict Pass **68.0%**（v1 为 47.0%，**+21.0%**；`Q4_K_M` + 单次规则兜底达 **86.0%**），联脚平仄对立 **83.0%**（v1 为 59.0%，**+24.0%**），长联 Strict **85.0%**（+65%）、二次元 **80.0%**（+25%）。
- **含「的」BPE 合并留出集（N=50，23 个未见三字「的」token 严格隔离）**：裸贪心字数对齐 **100.0%（50/50）**，同位不重字 **100.0%**，Strict Pass **90.0%（45/50）**（`Q4_K_M` 裸贪心由 v1 的 34%/14% 跃升至 96%/82%，加 FastAPI 达 **100%/92%**）。
- **v1 基线 2,400 次三裁判匿名盲评多数决**：对 `binwang-2017` 古风 **68.5%** / 现代 **86.0%**；对 `t5-2022` 古风 **70.5%** / 现代 **80.5%**。

## 推理用法

```python
import torch
from transformers import AutoTokenizer, Qwen3_5ForCausalLM

model_id = "ieuze/couplet-qwen3.5-2b"
tok = AutoTokenizer.from_pretrained(model_id)
model = Qwen3_5ForCausalLM.from_pretrained(model_id, dtype=torch.bfloat16).to("cuda")

prompt = "上联：模型微调梯度爆炸\n下联："
inputs = tok(prompt, return_tensors="pt").to("cuda")
out = model.generate(**inputs, max_new_tokens=32, do_sample=False)
print(tok.decode(out[0][inputs["input_ids"].shape[1]:], skip_special_tokens=True))
# 算法优化误差消除
```

## 许可证

遵循训练语料 [`wb14123/couplet`](https://huggingface.co/datasets/wb14123/couplet) 的 **GNU AGPL-3.0** 协议，预训练基座为 Apache-2.0 的 `Qwen/Qwen3.5-2B-Base`。
