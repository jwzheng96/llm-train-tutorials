# OpenRLHF 中文 tutorial 入门书

> 📌 **版本基线**：本书内容基于
> `OpenRLHF/OpenRLHF` · `main` · commit `6c6056daa522` (2026-05-26)
> 验证。详见 [../../VERSIONS.md](../../VERSIONS.md)。

> 面向：想做"千亿模型 PPO/GRPO 工业级 RLHF"的工程师；对 Ray + vLLM 异构架构感兴趣的研究者。
> 前置：理解 RLHF 基本三阶段（SFT/RM/PPO）；用过 Ray 或愿意学。

## 本书的目标

OpenRLHF 是当前最高性能的开源分布式 RLHF 框架之一。读完本书你应该能：

- 看懂 OpenRLHF 用 Ray + DeepSpeed + vLLM 拼出的"训练 + 采样异构架构"；
- 在多机多卡上跑 70B PPO；
- 改一个 reward 函数 / 一个 KL 计算方式，扩展到自己的研究方向。

## 目录

| 章节 | 标题 | 状态 |
|---|---|---|
| 序 | 千亿模型 PPO 怎么训得动 | ✅ |
| 第 1 章 | 项目背景与定位 | ✅ |
| 第 2 章 | 安装与依赖（Ray / DeepSpeed / vLLM 三件套） | ⏳ Phase 2 |
| 第 3 章 | 快速上手：单机 PPO demo | ⏳ Phase 2 |
| 第 4 章 | 核心概念：Actor / Critic / Reference / Reward 四个角色 | ⏳ Phase 2 |
| 第 5 章 | Ray 在 OpenRLHF 里做什么 | ⏳ Phase 3 |
| 第 6 章 | vLLM rollout：采样为什么放在 vLLM | ⏳ Phase 3 |
| 第 7 章 | DeepSpeed 训练后端配置 | ⏳ Phase 3 |
| 第 8 章 | 三种部署模式：colocated / hybrid / fully distributed | ⏳ Phase 3 |
| 第 9 章 | 算法：PPO / GRPO / RLOO / REINFORCE++ | ⏳ Phase 3 |
| 第 10 章 | 自定义 Reward 函数与数据 | ⏳ Phase 4 |
| 第 11 章 | 常见错误：Ray 死锁、显存爆、KL 失控 | ⏳ Phase 4 |
| 第 12 章 | 案例：从 SFT 模型到 70B PPO | ⏳ Phase 4 |
| 第 13 章 | 源码导读：Trainer / Strategy / Engine | ⏳ Phase 4 |

📁 配套源码：`../repos/openrlhf/`
🔗 上一级：[../../index.html](../../index.html)
