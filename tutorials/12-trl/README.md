# TRL 中文 tutorial 入门书

> 📌 **版本基线**：本书内容基于
> `huggingface/trl` · `main` · commit `8221a9fcb791` (2026-05-26)
> 验证。详见 [../../VERSIONS.md](../../VERSIONS.md)。

> 面向：用过 HF Trainer，想做 DPO / GRPO / PPO 的研究者；想读"官方 RLHF 实现"的开发者。
> 前置：transformers / Trainer 用过；理解 SFT 与 RLHF 流程。

## 本书的目标

TRL（Transformer Reinforcement Learning）是 HuggingFace 官方的 RLHF/对齐训练库。读完本书你应该能：

- 熟练使用 `SFTTrainer`、`DPOTrainer`、`GRPOTrainer`、`PPOTrainer` 完成对应训练；
- 看懂 TRL 内部实现，特别是 reference model / reward model 的处理；
- 把 TRL 嵌进 accelerate / DeepSpeed 多卡环境跑大规模 RLHF。

## 目录

| 章节 | 标题 | 状态 |
|---|---|---|
| 序 | 从 SFT 到 GRPO：对齐方法的演化 | ✅ |
| 第 1 章 | 项目背景与定位 | ✅ |
| 第 2 章 | 安装与依赖（transformers/accelerate/peft 版本） | ⏳ Phase 2 |
| 第 3 章 | 快速上手：用 SFTTrainer 跑 LoRA SFT | ⏳ Phase 2 |
| 第 4 章 | 核心概念：reference / reward / policy 三模型 | ⏳ Phase 2 |
| 第 5 章 | SFTTrainer 全字段 | ⏳ Phase 3 |
| 第 6 章 | DPOTrainer 与变体（IPO / KTO / SimPO / ORPO） | ⏳ Phase 3 |
| 第 7 章 | GRPOTrainer：DeepSeek-R1 同款算法 | ⏳ Phase 3 |
| 第 8 章 | PPOTrainer：经典 RLHF | ⏳ Phase 3 |
| 第 9 章 | Reward Model 训练（RewardTrainer） | ⏳ Phase 3 |
| 第 10 章 | 与 vLLM 集成：online sampling 加速 | ⏳ Phase 4 |
| 第 11 章 | 常见错误：reference 不冻、KL 爆炸 | ⏳ Phase 4 |
| 第 12 章 | 实战：从基座模型到对齐模型完整链路 | ⏳ Phase 4 |
| 第 13 章 | 源码导读：Trainer 继承关系图 | ⏳ Phase 4 |

📁 配套源码：`../repos/trl/`
🔗 上一级：[../../index.html](../../index.html)
