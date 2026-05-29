# XTuner 中文 tutorial 入门书

> 📌 **版本基线**：本书内容基于
> `InternLM/xtuner` · `main` · commit `964f70e2da61` (2026-05-26)
> 验证。详见 [../../VERSIONS.md](../../VERSIONS.md)。

> 面向：在消费级 / 单卡环境想微调 7B-70B 模型的开发者；InternLM 系列模型用户。
> 前置：会 Python；熟悉 MMEngine 风格的配置文件最佳。

## 本书的目标

XTuner 是上海 AI Lab（InternLM 团队）出品的高效微调框架。读完本书你应该能：

- 用 XTuner 配置文件微调 Llama / Qwen / InternLM 等模型；
- 理解 MMEngine 风格 config 是怎么驱动训练的；
- 在 8GB 显存上跑通 7B QLoRA、在 24GB 显存上跑 70B LoRA。

## 目录

| 章节 | 标题 | 状态 |
|---|---|---|
| 序 | 上海 AI Lab 的训练栈 | ✅ |
| 第 1 章 | 项目背景与定位 | ✅ |
| 第 2 章 | 安装与依赖 | ⏳ Phase 2 |
| 第 3 章 | 快速上手：XTuner CLI 三件套 | ⏳ Phase 2 |
| 第 4 章 | 核心概念：MMEngine config 与 Runner | ⏳ Phase 2 |
| 第 5 章 | 配置文件结构 | ⏳ Phase 3 |
| 第 6 章 | 数据集与 alpaca / open_orca 等内置格式 | ⏳ Phase 3 |
| 第 7 章 | 训练算法：SFT / DPO / 增量预训练 | ⏳ Phase 3 |
| 第 8 章 | LoRA / QLoRA / 全参微调切换 | ⏳ Phase 3 |
| 第 9 章 | DeepSpeed 与 sequence parallel 集成 | ⏳ Phase 3 |
| 第 10 章 | 多模态：InternVL 微调 | ⏳ Phase 4 |
| 第 11 章 | 常见错误 | ⏳ Phase 4 |
| 第 12 章 | 模型导出与 LMDeploy 部署 | ⏳ Phase 4 |
| 第 13 章 | 源码导读：XTuner + MMEngine | ⏳ Phase 4 |

📁 配套源码：`../repos/xtuner/`
🔗 上一级：[../../index.html](../../index.html)
