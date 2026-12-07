# couplet-qwen

基于 `Qwen3.5-2B-Base`（及 `Qwen3.5-0.8B-Base` 对照版）与经典 [`wb14123/couplet`](https://huggingface.co/datasets/wb14123/couplet) 数据集后训练的现代中文对联生成模型与零月费公网演示站。

## 项目特性

- **纯文本主干微调**：通过 `Qwen3_5ForCausalLM` 剥离视觉编码器，保留紧凑语言主干（2B → ~1.88B，0.8B → ~0.7B）。
- **两阶段后训练**：全量 BF16 SFT / 高秩 LoRA 对照选优 + 基于可验证格律规则的 **GRPO**（字数、标点、重字镜像、同位不重字、含古入声字修正的平仄对立）。
- **双层评测体系**：2,000 条防泄漏古典留出集 + 100 条现代/科技/二次元/梗测试集，提供硬规则自动指标与匿名成对盲评工具链。
- **廉价长寿部署**：导出 `imatrix` 校准的纯文本 `Q4_K_M` GGUF，部署于 **HuggingFace Spaces 免费 CPU Docker**（`llama.cpp`）+ **Cloudflare Pages/Worker**（边缘 KV 缓存 + 限流 + 冷启兜底）。

## 快速开始

```bash
# 1. 安装依赖并清洗切分数据
uv sync --extra data --extra eval --extra dev
uv run couplet-prepare --output-dir data/processed

# 2. 运行单元测试
uv run pytest tests/ -v
```

训练与部署细节见：
- Colab 训练 Notebook：`notebooks/train_colab.ipynb`
- Colab CLI 自动调度脚本：`scripts/run_on_colab.py`
- GGUF 导出与压测脚本：`scripts/export_gguf.sh`
- 推理服务容器：`server/Dockerfile`
- Cloudflare Pages + Worker 前端边缘层：`web/`

## 致谢与许可证

- 训练语料来源：[`wb14123/couplet`](https://huggingface.co/datasets/wb14123/couplet)（王斌，AGPL-3.0）
- 预训练基座：[Qwen3.5](https://huggingface.co/Qwen)（Apache-2.0）
- 本项目代码、演示站前后端与衍生说明统一遵循 **GNU Affero General Public License v3.0 (AGPL-3.0)**，详见 [LICENSE](LICENSE)。
