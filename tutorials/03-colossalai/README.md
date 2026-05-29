# ColossalAI 中文 tutorial 入门书

> 📌 **版本基线**：本书内容基于
> `hpcaitech/ColossalAI` · `main` · commit `4f9953be335e` (2026-04-09)
> 验证。详见 [../../VERSIONS.md](../../VERSIONS.md)。

> 面向：希望用国产框架完成大模型训练、对"低成本大模型"路线感兴趣的工程师。
> 前置：会写 PyTorch；理解 ZeRO / TP / PP 的基本概念（不熟可以读完 DeepSpeed 第 5 章再回来）。

## 本书的目标

把 ColossalAI 的"插件式并行"思想讲清楚。读完后你应该可以：

- 自己写一份 `colossalai.launch` + `Booster` 的训练脚本；
- 在不同硬件预算下选择合适的 `Plugin`（Torch DDP / GeminiPlugin / HybridParallelPlugin）；
- 看懂 ColossalChat、Open-Sora、Colossal-LLaMA 这些"上层产品"是怎么搭出来的。

## 目录

| 章节 | 标题 | 状态 |
|---|---|---|
| 序 | 国产框架的成长 | ✅ |
| 第 1 章 | 项目背景与定位 | ✅ |
| 第 2 章 | 安装与依赖（含 CUDA extension 编译） | ⏳ Phase 2 |
| 第 3 章 | 快速上手：从单卡到 8 卡的最小例子 | ⏳ Phase 2 |
| 第 4 章 | 核心概念：Booster、Plugin、ShardFormer | ⏳ Phase 2 |
| 第 5 章 | Gemini：异构显存 + CPU 卸载 | ⏳ Phase 3 |
| 第 6 章 | HybridParallelPlugin：一份配置开多种并行 | ⏳ Phase 3 |
| 第 7 章 | ShardFormer：自动按 layer 切模型 | ⏳ Phase 3 |
| 第 8 章 | 实战：用 Colossal-LLaMA 训中文增强模型 | ⏳ Phase 3 |
| 第 9 章 | 实战：ColossalChat 的 SFT → RM → PPO 流水线 | ⏳ Phase 3 |
| 第 10 章 | 性能优化：fused kernel / chunked communication | ⏳ Phase 4 |
| 第 11 章 | 调试与常见错误 | ⏳ Phase 4 |
| 第 12 章 | Checkpoint 与 HF 互转 | ⏳ Phase 4 |
| 第 13 章 | 源码导读与社区生态 | ⏳ Phase 4 |

📁 配套源码：`../repos/colossalai/`
🔗 上一级：[../../index.html](../../index.html)
