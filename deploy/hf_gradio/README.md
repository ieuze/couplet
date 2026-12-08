---
title: AI 给您对对联 · Qwen3.5
emoji: 🏮
colorFrom: red
colorTo: yellow
sdk: gradio
sdk_version: 5.23.3
python_version: 3.12
app_file: app.py
license: agpl-3.0
pinned: false
short_description: Qwen3.5-2B + GRPO Chinese couplet generator on ZeroGPU
---

# AI 给您对对联 · Qwen3.5 现代版

致敬九年前的 [`ai.binwang.me`](https://ai.binwang.me)，基于 `Qwen/Qwen3.5-2B-Base` 纯文本主干与王斌 [`wb14123/couplet`](https://huggingface.co/datasets/wb14123/couplet) 完成 **v2 三阶段后训练（SFT → 持续 SFT 含平仄翻转与 BPE-dropout → 可验证格律规则 GRPO v2）**，由 HuggingFace ZeroGPU 免费驱动（配额耗尽自动回退 CPU `llama.cpp` Q4_K_M）。

- **模型**：BF16 纯文本 `Qwen3_5ForCausalLM`（1.88B 参数），支持默认确定性 Top-1、单次硬规则兜底与「换一条」多样性重抽。
- **实时格律体检**：字数对齐、标点位置对齐、重字/回文镜像、同位不重字、联脚平仄对立（含 300+ 平水古入声字表修正）与偶位平仄得分。
- **开源协议**：**GNU AGPL-3.0**（源码：[`ieuze/couplet`](https://github.com/ieuze/couplet)）。
