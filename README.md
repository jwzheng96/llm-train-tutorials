# 大模型训练框架导览 · LLM Training Framework Hub

15 个主流开源 LLM 训练 / 微调 / RLHF 框架的中文 tutorial 入门书（每本 13 章，源码锚定 `file:line`），配套**源码以 git submodule 形式按 commit 钉住**，保证书里的每个行号都能精确对回去。

📖 **在线阅读**：https://jwzheng96.github.io/llm-train-tutorials/

## 仓库结构

```
.
├── index.html              # 总目录（GitHub Pages 入口）
├── assets/                 # 共用样式
├── VERSIONS.md             # 15 个 submodule 的 commit 基线
├── tutorials/
│   ├── 01-megatron-lm/
│   │   ├── ch01.html ... ch13.html  # 中文 tutorial
│   │   ├── index.html
│   │   └── megatron-lm/             # ← submodule（NVIDIA/Megatron-LM）
│   ├── 02-deepspeed/
│   │   ├── ch01.html ... ch13.html
│   │   ├── index.html
│   │   └── deepspeed/               # ← submodule（deepspeedai/DeepSpeed）
│   ...
│   └── 15-peft/
│       ├── ch01.html ... ch13.html
│       ├── index.html
│       └── peft/                    # ← submodule（huggingface/peft）
└── .github/workflows/deploy-pages.yml
```

## 克隆方式

```bash
# 只看书（不需要源码）
git clone https://github.com/jwzheng96/llm-train-tutorials.git

# 同时拉源码（每本书对应的上游仓库都按 commit 钉住）
git clone --recurse-submodules https://github.com/jwzheng96/llm-train-tutorials.git

# 已克隆过想补 submodule
git submodule update --init --recursive
```

> ⚠️ 15 个 submodule 加起来约 1 GB，按需 `git submodule update --init tutorials/02-deepspeed/deepspeed` 单独拉一个也行。

## 15 本书清单

| # | 项目 | 上游仓库 | Tutorial 目录 |
|---|---|---|---|
| 01 | Megatron-LM   | NVIDIA/Megatron-LM        | [`tutorials/01-megatron-lm/`](tutorials/01-megatron-lm/) |
| 02 | DeepSpeed     | deepspeedai/DeepSpeed     | [`tutorials/02-deepspeed/`](tutorials/02-deepspeed/) |
| 03 | ColossalAI    | hpcaitech/ColossalAI      | [`tutorials/03-colossalai/`](tutorials/03-colossalai/) |
| 04 | TorchTitan    | pytorch/torchtitan        | [`tutorials/04-torchtitan/`](tutorials/04-torchtitan/) |
| 05 | nanotron      | huggingface/nanotron      | [`tutorials/05-nanotron/`](tutorials/05-nanotron/) |
| 06 | NeMo          | NVIDIA/NeMo               | [`tutorials/06-nemo/`](tutorials/06-nemo/) |
| 07 | LLaMA-Factory | hiyouga/LLaMA-Factory     | [`tutorials/07-llama-factory/`](tutorials/07-llama-factory/) |
| 08 | ms-swift      | modelscope/ms-swift       | [`tutorials/08-ms-swift/`](tutorials/08-ms-swift/) |
| 09 | Axolotl       | axolotl-ai-cloud/axolotl  | [`tutorials/09-axolotl/`](tutorials/09-axolotl/) |
| 10 | Unsloth       | unslothai/unsloth         | [`tutorials/10-unsloth/`](tutorials/10-unsloth/) |
| 11 | XTuner        | InternLM/xtuner           | [`tutorials/11-xtuner/`](tutorials/11-xtuner/) |
| 12 | TRL           | huggingface/trl           | [`tutorials/12-trl/`](tutorials/12-trl/) |
| 13 | OpenRLHF      | OpenRLHF/OpenRLHF         | [`tutorials/13-openrlhf/`](tutorials/13-openrlhf/) |
| 14 | verl          | volcengine/verl           | [`tutorials/14-verl/`](tutorials/14-verl/) |
| 15 | PEFT          | huggingface/peft          | [`tutorials/15-peft/`](tutorials/15-peft/) |

完整 commit 基线见 [VERSIONS.md](VERSIONS.md)。

## 部署 / CI

- 静态站点，由 `.github/workflows/deploy-pages.yml` 自动推送到 GitHub Pages。
- CI 不拉 submodule（书是纯静态 HTML，运行时不依赖源码文件）。
- 想本地预览：`python3 -m http.server 8000` 然后访问 `http://localhost:8000/`。

## 许可

中文 tutorial 内容：CC BY 4.0。
各 submodule 沿用其上游 LICENSE。
