# Unsloth 中文 tutorial 入门书

> 📌 **版本基线**：本书内容基于
> `unslothai/unsloth` · `main` · commit `1cf145c070ea` (2026-05-26)
> 验证。详见 [../../VERSIONS.md](../../VERSIONS.md)。

> 面向：单卡（4090/3090/A100）想微调 7B-70B 模型的开发者；好奇"为什么 LoRA 还能再快两倍"的人。
> 前置：PyTorch；最好理解 LoRA 的低秩矩阵原理。

## 本书的目标

Unsloth 用手写 Triton kernel 把 LoRA / QLoRA 训练做到了惊人的速度。读完本书你应该能：

- 在 24GB 显存的 4090 上跑通 Llama-3 8B QLoRA 微调；
- 看懂 Unsloth 怎么用 Triton kernel 实现 fused LoRA 前向 / 反向；
- 把 Unsloth 集成进 HF Trainer / TRL / LLaMA-Factory。

## 目录

| 章节 | 标题 | 状态 |
|---|---|---|
| 序 | 单卡微调的春天 | ✅ |
| 第 1 章 | 项目背景与定位 | ✅ |
| 第 2 章 | 安装与硬件支持矩阵 | ⏳ Phase 2 |
| 第 3 章 | 快速上手：Colab 跑通 Llama-3 8B | ⏳ Phase 2 |
| 第 4 章 | 核心概念：FastLanguageModel 与 patcher | ⏳ Phase 2 |
| 第 5 章 | 加速原理：Triton kernel 与 fused LoRA | ⏳ Phase 3 |
| 第 6 章 | 显存优化：4bit / gradient checkpointing 增强版 | ⏳ Phase 3 |
| 第 7 章 | 长上下文：RoPE scaling + Unsloth 的长序列优化 | ⏳ Phase 3 |
| 第 8 章 | 与 TRL / LLaMA-Factory 集成 | ⏳ Phase 3 |
| 第 9 章 | 多 GPU：Unsloth Pro / 社区方案 | ⏳ Phase 3 |
| 第 10 章 | 实战：4090 上训 Llama-3 8B 中文对话模型 | ⏳ Phase 4 |
| 第 11 章 | 常见错误（动态编译失败、kernel 兼容性） | ⏳ Phase 4 |
| 第 12 章 | 模型导出与量化 GGUF | ⏳ Phase 4 |
| 第 13 章 | 源码导读：Triton kernel 文件结构 | ⏳ Phase 4 |

📁 配套源码：`../repos/unsloth/`
🔗 上一级：[../../index.html](../../index.html)
