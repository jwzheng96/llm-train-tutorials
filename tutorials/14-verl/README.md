# verl 中文 tutorial 入门书

> 📌 **版本基线**：本书内容基于
> `volcengine/verl` · `main` · commit `9c38b8bb1876` (2026-05-26)
> 验证。详见 [../../VERSIONS.md](../../VERSIONS.md)。

> 面向：想用国产框架做"千亿模型 RLHF"的工程师；研究混合 actor-learner 架构（HybridFlow 论文）的同学。
> 前置：理解 PPO/GRPO；用过 Ray；最好读过 verl 的 HybridFlow 论文。

## 本书的目标

verl 是字节火山引擎开源的"高性能、易扩展"的 RL 训练框架。读完本书你应该能：

- 看懂 HybridFlow 论文里"controller + worker"的实现到底是怎么落到代码里的；
- 在多机多卡上训 Qwen / Llama 大模型的 GRPO / PPO；
- 自定义新的训练算法 / reward / 采样后端。

## 目录

| 章节 | 标题 | 状态 |
|---|---|---|
| 序 | HybridFlow 究竟解决了什么 | ✅ |
| 第 1 章 | 项目背景与定位 | ✅ |
| 第 2 章 | 安装与依赖 | ⏳ Phase 2 |
| 第 3 章 | 快速上手：单机 GRPO 例子 | ⏳ Phase 2 |
| 第 4 章 | 核心概念：Controller / WorkerGroup / ResourcePool | ⏳ Phase 2 |
| 第 5 章 | HybridFlow 架构详解 | ⏳ Phase 3 |
| 第 6 章 | 训练后端：FSDP / Megatron 两条路 | ⏳ Phase 3 |
| 第 7 章 | 采样后端：vLLM / SGLang | ⏳ Phase 3 |
| 第 8 章 | 配置系统：Hydra YAML | ⏳ Phase 3 |
| 第 9 章 | 算法：PPO / GRPO / DAPO / 等 | ⏳ Phase 3 |
| 第 10 章 | 自定义算法与 reward | ⏳ Phase 4 |
| 第 11 章 | 常见错误与性能调优 | ⏳ Phase 4 |
| 第 12 章 | 案例：长思考链 GRPO | ⏳ Phase 4 |
| 第 13 章 | 源码导读 | ⏳ Phase 4 |

📁 配套源码：`../repos/verl/`
🔗 上一级：[../../index.html](../../index.html)
