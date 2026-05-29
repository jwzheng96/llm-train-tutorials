# ms-swift 中文 tutorial 入门书

> 📌 **版本基线**：本书内容基于
> `modelscope/ms-swift` · `main` · commit `b58b1bd117e2` (2026-05-26)
> 验证。详见 [../../VERSIONS.md](../../VERSIONS.md)。

> 面向：用过魔搭 / Qwen 系列，希望深度对接 ModelScope 模型与数据集 hub 的开发者。
> 前置：会 Python；理解 LoRA、SFT 基本概念。

## 本书的目标

ms-swift 是阿里魔搭社区官方推出的微调框架，覆盖 200+ 模型。读完本书你应该能：

- 用 `swift sft` / `swift rlhf` 命令完成 Qwen / DeepSeek / Yi 等模型的训练；
- 看懂魔搭对模型与数据集的统一抽象，理解和 HF Hub 的差异；
- 在阿里云生态（DSW、PAI）里部署 ms-swift 训练任务。

## 目录

| 章节 | 标题 | 状态 |
|---|---|---|
| 序 | 魔搭社区的训练实践 | ✅ |
| 第 1 章 | 项目背景与定位 | ✅ |
| 第 2 章 | 安装与依赖 | ⏳ Phase 2 |
| 第 3 章 | 快速上手：swift sft 训 Qwen | ⏳ Phase 2 |
| 第 4 章 | 核心概念：ModelType / Template / Dataset | ⏳ Phase 2 |
| 第 5 章 | 配置：argparse + 命令行 best practice | ⏳ Phase 3 |
| 第 6 章 | 训练算法：SFT / DPO / KTO / GRPO | ⏳ Phase 3 |
| 第 7 章 | PEFT 全谱：LoRA / GaLore / LISA / DoRA | ⏳ Phase 3 |
| 第 8 章 | 多模态：Qwen2-VL / InternVL / MiniCPM-V | ⏳ Phase 3 |
| 第 9 章 | Megatron 集成与多机训练 | ⏳ Phase 3 |
| 第 10 章 | 推理与量化：swift infer / swift export | ⏳ Phase 4 |
| 第 11 章 | 常见错误 | ⏳ Phase 4 |
| 第 12 章 | 阿里云 DSW / PAI 部署 | ⏳ Phase 4 |
| 第 13 章 | 源码导读：swift CLI 调度链 | ⏳ Phase 4 |

📁 配套源码：`../repos/ms-swift/`
🔗 上一级：[../../index.html](../../index.html)
