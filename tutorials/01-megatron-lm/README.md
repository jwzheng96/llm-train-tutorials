# Megatron-LM 中文 tutorial 入门书

> 📌 **版本基线**：本书所有命令、配置字段、文件路径与行号均基于
> `NVIDIA/Megatron-LM` · `main` · commit `432d76b2b8bf` (2026-05-26)
> 验证。其他版本可能已有变动，详见 [../../VERSIONS.md](../../VERSIONS.md)。

> 面向：第一次接触大规模分布式训练、想知道千亿参数模型到底是怎么训出来的工程师 / 研究者。
> 前置：会用 PyTorch 写过单卡训练脚本；理解 batch / loss / optimizer 基本概念；用过一两次 DDP。

## 本书的目标

把 NVIDIA Megatron-LM 这套"千亿参数预训练事实标准"的内部结构剥开给你看。读完后你应该可以：

- 看着 GPT-3 / Llama / Mixtral 论文中的并行策略图，对应到 Megatron-LM 的具体代码位置；
- 自己改一份 `pretrain_gpt.sh` 跑通最小规模的预训练；
- 在 OOM、NCCL hang、loss spike 时知道从哪里开始排查。

## 目录

| 章节 | 标题 | 状态 |
|---|---|---|
| 序 | 为什么读这本书 | ✅ |
| 第 1 章 | 项目背景与定位 | ✅ |
| 第 2 章 | [环境准备与安装（NGC / pip / 源码 三条路径）](ch02-setup.md) | ✅ |
| 第 3 章 | [快速上手：跑通最小可见的训练循环](ch03-quickstart.md) | ✅ |
| 第 4 章 | [核心概念：rank / parallel state / micro-batch](ch04-core-concepts.md) | ✅ |
| 第 5 章 | 配置系统：`arguments.py` 全字段拆解 | ⏳ Phase 3 |
| 第 6 章 | 数据流水线：indexed dataset 与 mmap | ⏳ Phase 3 |
| 第 7 章 | 张量并行 TP 与列并行 / 行并行的实现 | ⏳ Phase 3 |
| 第 8 章 | 流水线并行 PP 与 interleaved schedule | ⏳ Phase 3 |
| 第 9 章 | 序列并行 SP / 上下文并行 CP | ⏳ Phase 3 |
| 第 10 章 | 性能优化：fused kernel / flash-attn / recompute | ⏳ Phase 3 |
| 第 11 章 | OOM、NCCL hang、loss spike 排查指南 | ⏳ Phase 4 |
| 第 12 章 | Checkpoint：Megatron ↔ HuggingFace 互转 | ⏳ Phase 4 |
| 第 13 章 | 源码导读：从 `pretrain_gpt.py` 顺藤摸瓜 | ⏳ Phase 4 |
| 附录 A | 论文与延伸阅读 | ⏳ Phase 4 |

## 怎么读这本书

- 第一次读：序 → 第 1-4 章 → 第 13 章的"调用栈鸟瞰图"，建立整体印象后再回头啃 5-10 章。
- 实战派：直接看第 2-3 章把环境搭起来，遇到不理解的概念再回查第 4 章。
- 想懂原理：第 7-9 章是核心，但建议读完前先把"张量切分"与"流水线 bubble"两个概念在纸上画一遍。

📁 配套源码：`../repos/megatron-lm/`
🔗 上一级：[../../index.html](../../index.html)
