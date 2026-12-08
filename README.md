# couplet-qwen

基于 **`Qwen3.5-2B-Base`**（及超轻量 **`Qwen3.5-0.8B-Base`** 对照版）与王斌经典数据集 [`wb14123/couplet`](https://huggingface.co/datasets/wb14123/couplet) 两阶段后训练（SFT + 可验证格律规则 GRPO）打造的现代中文对联生成模型与零月费公网演示站，致敬九年前的 [`ai.binwang.me`](https://ai.binwang.me)。

- **在线体验**：[`https://duilian.ieuze.com`](https://duilian.ieuze.com) · [HuggingFace Space](https://huggingface.co/spaces/ieuze/couplet)
- **开源权重（AGPL-3.0）**：
  - 2B 主模型：[BF16 (`ieuze/couplet-qwen3.5-2b`)](https://huggingface.co/ieuze/couplet-qwen3.5-2b) · [GGUF `Q4_K_M`/`Q8_0` (`ieuze/couplet-qwen3.5-2b-gguf`)](https://huggingface.co/ieuze/couplet-qwen3.5-2b-gguf)
  - 0.8B 轻量版：[BF16 (`ieuze/couplet-qwen3.5-0.8b`)](https://huggingface.co/ieuze/couplet-qwen3.5-0.8b) · [GGUF `Q4_K_M`/`Q8_0` (`ieuze/couplet-qwen3.5-0.8b-gguf`)](https://huggingface.co/ieuze/couplet-qwen3.5-0.8b-gguf)

## 核心亮点

- **纯文本紧凑主干**：通过 `Qwen3_5ForCausalLM` 剥离视觉编码器，保留高效 Gated DeltaNet + GQA 混合主干（2B → **1.88B / Q4_K_M 1.19 GiB**；0.8B → **0.75B / Q4_K_M 499 MiB**）。
- **三阶段 v2 后训练（SFT → 持续 SFT → GRPO v2）**：在零泄漏清洗的 76.2 万条 `wb14123/couplet` 上完成 Stage 1 SFT 后，2B 主模型进一步经历 Stage 1.5 持续 SFT（含 35,000 条真实翻转「平→仄」对联、Token-Split 自蒸馏及 15% BPE-dropout）与 1,000 步可验证格律奖励 GRPO v2，显著提升现代联脚平仄对立（59%→83% 裸贪心 / 91% FastAPI）并从权重层面根治三字含「的」BPE 合并漏字问题（留出集裸贪心字数对齐 **100%**）。
- **全面超越两代历史基线**：800 条严格匿名成对盲评（`gemini-4-hydrogen-low`）与自动化硬规则双双大幅领先 2017 年 `ai.binwang.me`（seq2seq）与 2022 年 `hululuzhu/chinese-couplet-t5-mengzi-finetune`（T5）。
- **零月费长寿部署**：`llama.cpp` AVX2 容器在 **2 vCPU / 4 GB RAM** 下冷启仅 **2.0s**、整机内存 **1.1 GB**、端到端 P50 **793 ms**（`0.8B` 仅 **369 ms**），支持 **HuggingFace Spaces 免费 CPU Docker** 直出网页或搭配 **Cloudflare Pages/Worker** 边缘 KV 缓存与限流。

## 评测摘要

完整数据、子类别统计与四模型真实样例详见 **[EVAL_REPORT.md](EVAL_REPORT.md)**。

### 1. 硬规则自动化评测（2-vCPU 实测含单次规则兜底）

| 模型 | 参数 / 体积 | 古风 Strict% | 古风 Meter | 现代 Strict% | 现代 Meter | 2-vCPU P50 |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| `binwang-2017`（线上 API） | Seq2Seq | 87.0% | 0.862 | 44.0% | 0.641 | 459 ms |
| `t5-2022`（Mengzi T5） | ~250M | 79.5% | 0.921 | 29.0% | 0.564 | 266 ms |
| **`Qwen3.5-0.8B-GRPO` `Q4_K_M`（FastAPI）** | 0.75B / 499 MiB | **94.0%** | **0.952** | **55.0%** | 0.697 | **369 ms** |
| **`Qwen3.5-2B-GRPO v2` `Q4_K_M`（FastAPI）** | 1.88B / 1.19 GiB | **97.0%** | **0.959** | **86.0%** | **0.768** | **810 ms** |

### 2. 三裁判匿名成对盲评胜率（2,400 次判别，Fleiss' κ = 0.665）

由 `gemini-4-hydrogen (low)`、`gemini-4-neon (low)`、`gemini-4-carbon (low)` 独立盲评全部 800 条（三票全一致 74.6%，两两一致 80.3%–84.8%），下表展示三票多数决胜率及三裁判区间：

| 盲评对阵（左 vs 右） | 古风多数决（三裁判区间） | 现代多数决（三裁判区间） | 合计多数决胜率 |
| :--- | :---: | :---: | :---: |
| **`2B-GRPO` vs `binwang-2017`** | **68.5%** (63.5%–77.5%) | **86.0%** (79.0%–89.0%) | **77.3%** |
| **`2B-GRPO` vs `t5-2022`** | **70.5%** (66.5%–69.5%) | **80.5%** (78.0%–79.0%) | **75.5%** |
| **`0.8B-GRPO` vs `t5-2022`** | **65.0%** (63.0%–65.0%) | **71.0%** (70.0%–71.0%) | **68.0%** |
| **`2B-GRPO` vs `0.8B-GRPO`** | **65.0%** (63.0%–65.0%) | **58.0%** (57.0%–62.0%) | **61.5%** |

### 3. 精选生成样例（`Qwen3.5-2B-GRPO`）

| 上联 | 下联 |
| :--- | :--- |
| 模型微调梯度爆炸 | **算法优化误差消除** |
| 开源社区众志成城 | **网络论坛群策群力** |
| 高并发低延迟高可用 | **大内存小硬盘大能行** |
| 开源模型型模源开 | **大智若愚愚若智大** |
| 猫主子踩乱键盘 | **狗主人敲开电脑** |
| 隘巷羊腓周后稷 | **高门燕翼鲁公输** |
| 孤灯共我一窗雨 | **冷月同谁几树秋** |

## 快速开始

### 本地开发与测试

```bash
# 安装全量开发/评测/服务依赖
uv sync --extra data --extra eval --extra serve --extra dev

# 清洗并按上联分组防泄漏切分 wb14123/couplet
uv run couplet-prepare --output-dir data/processed

# 运行单元测试与代码检查
uv run pytest tests/ -v
uv run ruff check src server tests scripts
```

### 一键容器运行（自带前端 UI + FastAPI + llama.cpp）

```bash
docker build -t couplet-qwen-server -f server/Dockerfile .

# 挂载本地导出的 GGUF（或传入 MODEL_HF_REPO + MODEL_HF_FILE 启动时自动下载）
docker run --rm -p 127.0.0.1:7860:7860 \
  --cpus="2.0" --memory="4g" \
  -v "$(pwd)/artifacts/gguf/qwen35_2b_grpo/couplet-qwen3.5-2b-q4_k_m.gguf:/data/model.gguf:ro" \
  couplet-qwen-server
# 打开 http://127.0.0.1:7860 即可体验完整对联网页
```

### 免费公网部署（HF Spaces + Cloudflare Pages）

1. **上传模型权重至 HuggingFace Hub**：将 `couplet-qwen3.5-2b-q4_k_m.gguf`（及可选 `q8_0.gguf`、`0.8b` GGUF）上传至公开 HF Model Repo（如 `ieuze/couplet-qwen3.5-2b-gguf`，声明 `license: agpl-3.0`）。
2. **创建免费 Docker Space**（2 vCPU / 16 GB RAM）：推送 `server/Dockerfile` 及源码，配置环境变量：
   - `MODEL_HF_REPO=ieuze/couplet-qwen3.5-2b-gguf`
   - `MODEL_HF_FILE=couplet-qwen3.5-2b-q4_k_m.gguf`
   - `COUPLET_MODEL_NAME=couplet-qwen3.5-2b-q4_k_m`
3. **部署 Cloudflare Pages 边缘前端**（`web/`）：绑定 KV Namespace `COUPLET_CACHE` 与环境变量 `BACKEND_URL=https://<your-space>.hf.space`，即可享受全球边缘缓存（热门上联 <50ms 零唤醒）、单 IP 限流与冷启动自动重试。

## 项目结构

```text
couplet-qwen/
├── src/couplet_qwen/
│   ├── prompts.py          # 固定极简提示模板与下联抽取
│   ├── rules.py            # 平仄（含古入声字表）、重字拓扑、标点与 GRPO 奖励函数
│   ├── data/prepare.py     # 防泄漏清洗切分 + imatrix 校准语料生成
│   ├── train/              # SFT（masked-only lm_head 加速）与可验证规则 GRPO
│   └── eval/               # 自动化评测与匿名盲评调度/汇总工具
├── server/                 # 多阶段 AVX2 llama-server + FastAPI 兜底网关 Dockerfile
├── web/                    # 经典极简红宣风格静态页 + Cloudflare Pages Functions
├── scripts/                # Colab 容错监控调度、本地训练、GGUF 导出脚本
├── notebooks/              # Colab 一键复现 Notebook
├── data/test_modern.jsonl  # 100 条现代/科技/二次元/梗/回文/长联测试集
├── EVAL_REPORT.md          # 完整评测报告
└── LICENSE                 # GNU AGPL-3.0
```

## 致谢与许可证

- 训练语料来源：[`wb14123/couplet`](https://huggingface.co/datasets/wb14123/couplet)（王斌，AGPL-3.0）
- 预训练基座：[Qwen3.5](https://huggingface.co/Qwen)（Apache-2.0）
- 本项目代码、评测脚本、演示站前后端与说明文件统一遵循 **GNU Affero General Public License v3.0 (AGPL-3.0)**，详见 [LICENSE](LICENSE)。
