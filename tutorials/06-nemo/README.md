# NeMo 中文 tutorial 入门书

> 📌 **版本基线**：本书内容基于
> `NVIDIA/NeMo` · `main` · commit `2ea3e0f05b24` (2026-05-26)
> 验证。详见 [../../VERSIONS.md](../../VERSIONS.md)。

> 面向：企业 / 实验室，要在 NVIDIA 集群上跑端到端的"大模型 + ASR + TTS"全流程的用户。
> 前置：熟悉 PyTorch Lightning；了解 Megatron 基本概念。

## 本书的目标

NeMo 是 NVIDIA 端到端的多模态训练框架，体量巨大。本书目标是帮你：

- 从浩瀚的 NeMo 仓库里挑出"LLM 训练"那条主线；
- 看懂 YAML 配置 + Hydra 是怎么驱动整套训练的；
- 能用 NeMo Megatron 训一个 Llama-3 8B 风格的模型，并把 checkpoint 输出成 HF 格式。

## 目录

| 章节 | 标题 | 状态 |
|---|---|---|
| 序 | NeMo 是什么、什么不是 | ✅ |
| 第 1 章 | 项目背景与定位 | ✅ |
| 第 2 章 | 安装：Docker 是首选 | ⏳ Phase 2 |
| 第 3 章 | 快速上手：跑一个 NeMo Megatron 预训练 | ⏳ Phase 2 |
| 第 4 章 | 核心概念：NeMo Megatron 与 Megatron-Core | ⏳ Phase 2 |
| 第 5 章 | Hydra 配置系统：YAML / override / interpolation | ⏳ Phase 3 |
| 第 6 章 | 数据准备：NeMo data preprocessing 流程 | ⏳ Phase 3 |
| 第 7 章 | PEFT in NeMo：LoRA / Adapter / IA3 | ⏳ Phase 3 |
| 第 8 章 | NeMo Aligner：SFT / DPO / SteerLM | ⏳ Phase 3 |
| 第 9 章 | 多模态：NeVA / SpeechLLM 视觉与语音 | ⏳ Phase 3 |
| 第 10 章 | TensorRT-LLM 集成：训完直接出推理 engine | ⏳ Phase 4 |
| 第 11 章 | 常见错误与调优 | ⏳ Phase 4 |
| 第 12 章 | Checkpoint 转换：NeMo ↔ HF | ⏳ Phase 4 |
| 第 13 章 | 源码导读：Megatron-Core / NeMo 边界 | ⏳ Phase 4 |

📁 配套源码：`../repos/nemo/`
🔗 上一级：[../../index.html](../../index.html)
