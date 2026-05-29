# nanotron 中文 tutorial 入门书

> 📌 **版本基线**：本书内容基于
> `huggingface/nanotron` · `main` · commit `2411b022a75f` (2026-04-07)
> 验证。详见 [../../VERSIONS.md](../../VERSIONS.md)。

> 面向：想读完一个完整的、能训千亿模型的代码库的人；学生 / 研究者 / 想"看一个干净分布式范本"的工程师。
> 前置：PyTorch 熟练；至少听过 ZeRO 和 TP/PP。

## 本书的目标

nanotron 的卖点是"小到能读完的预训练框架"。读完本书你应该可以：

- 把整个 nanotron 仓库的 ~5k 行核心代码看个通透；
- 理解 HF 在 SmolLM、Idefics、Cosmopedia 这些项目里的底层训练流是什么样；
- 拿它做你自己的研究 fork，实现新并行算法或新优化器。

## 目录

| 章节 | 标题 | 状态 |
|---|---|---|
| 序 | 为什么"小框架"有教育意义 | ✅ |
| 第 1 章 | 项目背景与定位 | ✅ |
| 第 2 章 | 安装与最小依赖 | ⏳ Phase 2 |
| 第 3 章 | 快速上手：训一个 tiny GPT | ⏳ Phase 2 |
| 第 4 章 | 核心概念：ParallelContext 与 Process Group | ⏳ Phase 2 |
| 第 5 章 | 3D 并行的实现：TP/PP/DP 各占几行 | ⏳ Phase 3 |
| 第 6 章 | ZeRO-1 风格的 Distributed Optimizer | ⏳ Phase 3 |
| 第 7 章 | 配置：dataclass 驱动 + YAML | ⏳ Phase 3 |
| 第 8 章 | 数据流水线：Nanoset 与 token packing | ⏳ Phase 3 |
| 第 9 章 | 模型层：从 Embedding 到 Loss 的实现 | ⏳ Phase 3 |
| 第 10 章 | 训练循环与 checkpoint | ⏳ Phase 3 |
| 第 11 章 | 调试与常见错误 | ⏳ Phase 4 |
| 第 12 章 | 把 nanotron checkpoint 转 HF | ⏳ Phase 4 |
| 第 13 章 | 源码导读：5000 行通读路线 | ⏳ Phase 4 |

📁 配套源码：`../repos/nanotron/`
🔗 上一级：[../../index.html](../../index.html)
