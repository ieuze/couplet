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

基于 `Qwen/Qwen3.5-2B-Base` 纯文本主干（`Qwen3_5ForCausalLM`，1.88B 参数，已剥离视觉编码器）在严格清洗防泄漏的 [`wb14123/couplet`](https://huggingface.co/datasets/wb14123/couplet)（761,951 条训练集）上完成 **Stage 1 全 12 投影 `r=64` LoRA SFT + Stage 2 可验证格律规则 GRPO** 后训练得到的 BF16 权重。

## 评测摘要

- **古典留出集（N=2,000）**：Strict Pass **92.8%**（单次规则兜底达 **96.5%**），字数对齐 **99.8%**，复字镜像 **78.8%**，偶位平仄 **0.940**。
- **现代 5 类测试集（N=100）**：Strict Pass **47.0%**（单次规则兜底达 **56.0%**），现代复字/回文镜像 **65.4%**。
- **2,400 次三裁判匿名盲评多数决**：对 `binwang-2017` 古风 **68.5%** / 现代 **86.0%**；对 `t5-2022` 古风 **70.5%** / 现代 **80.5%**。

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
