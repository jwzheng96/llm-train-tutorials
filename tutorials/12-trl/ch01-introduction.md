# 第 1 章 项目背景与定位

## 1.1 一句话定位

TRL（**T**ransformer **R**einforcement **L**earning）是 HuggingFace 官方维护的、**专注于"语言模型对齐训练"**的代码库。它的口号是"Train transformer language models with reinforcement learning"，但实际涵盖范围远超 RL：SFT、Reward Modeling、DPO、IPO、KTO、ORPO、SimPO、GRPO、PPO、RLOO……几乎当前所有主流的"调教对齐"方法，在 TRL 都能找到官方实现。

很多业界开源对齐项目（Zephyr、Orca、Tulu、StarChat）都是用 TRL 训出来的。它是 HuggingFace 生态里"对齐训练"的标准入口，相当于 Trainer 系列在 RLHF 方向的延伸。

## 1.2 为什么会有 TRL

故事要从 2022 年 InstructGPT / ChatGPT 说起。当时业界突然意识到：

- **基座模型 + SFT** 不够，要想模型听话、安全、风格化，得加上**人类偏好对齐**这一步；
- OpenAI 的方案是 PPO，但 PPO 复杂、超参敏感、reference model 同时在线导致显存翻倍；
- 后续涌现 DPO（2023.5）、IPO、KTO、ORPO、SimPO，每个算法都有自己的论文 + 实现，**社区急需统一接口**。

TRL 的出现就是为了让"对齐算法的工业实现"统一收口到 HuggingFace 生态：用户只需要把 `Trainer` 换成 `DPOTrainer` / `GRPOTrainer`，剩下的写法和普通微调几乎一样。这种"以 Trainer 为基础抽象"的做法让 TRL 享受了 HF Trainer 的全部生态——accelerate、DeepSpeed、PEFT、bitsandbytes 等都直接复用。

## 1.3 它的"算法谱系"

TRL 里支持的对齐方法可以这样分组：

| 类别 | 算法 | TRL Trainer |
|---|---|---|
| 监督微调 | SFT | `SFTTrainer` |
| 奖励建模 | Reward Model | `RewardTrainer` |
| 偏好优化 (offline) | DPO / IPO / KTO / SimPO / ORPO / CPO | `DPOTrainer` 系 |
| 在线 RL | PPO / GRPO / RLOO / Online DPO | `PPOTrainer` / `GRPOTrainer` |
| 蒸馏 | GKD（Generalized Knowledge Distillation） | `GKDTrainer` |

理解这个谱系比记住每个算法都重要：**SFT 是教，Reward Model 是训打分器，DPO 系是用 offline 偏好直接调，PPO/GRPO 是用 RL online 调。** 本书后面所有的算法讨论都基于这个分类。

## 1.4 它和 OpenRLHF / verl 的对比

| 维度 | TRL | OpenRLHF | verl |
|---|---|---|---|
| 维护方 | HuggingFace | 社区 | 字节火山 |
| 算法覆盖 | 最广（DPO 系全有） | PPO/GRPO 为主 | PPO/GRPO 为主 |
| 多机扩展 | 通过 accelerate | Ray 原生 + vLLM rollout | Ray + 自家 HybridFlow |
| 规模 | 中小（10B 内最常见） | 大（百亿千亿） | 大（百亿千亿） |
| 入门难度 | 低 | 中 | 高 |

**经验法则**：研究 / 中小规模对齐 → TRL；千亿模型工业 RLHF → OpenRLHF / verl。

## 1.5 设计哲学：Trainer 抽象 + 算法工厂

TRL 几个特征：

- **完全继承 HF Trainer**：DPOTrainer 等都是 `class DPOTrainer(Trainer)`，所有 HF Trainer 的能力（callback、logging、save、resume）直接复用；
- **以"模型对"为单位**：很多算法需要 `policy_model` + `reference_model`，TRL 把这种"双模型"抽象做得很自然；
- **PEFT 一等公民**：可以无缝把 LoRA 接进 DPO/GRPO，研究做实验非常方便；
- **快速跟进论文**：每出一个新对齐论文，TRL 通常几周内就会有官方实现。这种"持续追踪 SOTA"是它最有价值的部分。

代价：**API 变化较快**，0.x → 1.x 升级时不少接口改名；**大规模训练（千亿 PPO）不是它的强项**——单进程模型 + accelerate 模式在千亿级别显存压力大。

## 1.6 它适合用来做什么、不适合做什么

**适合**：

- 7B-70B 模型做 SFT / DPO / GRPO / KTO / ORPO 等对齐研究；
- 论文复现，特别是新对齐算法；
- 想"对齐做到 HF 标准做法，未来好维护"的项目；
- 配合 PEFT 做 LoRA-based 对齐（显存友好）。

**不太适合**：

- 千亿模型的工业级 PPO/GRPO —— OpenRLHF / verl 更合适；
- 想完全自己控制 RL rollout 流程的研究者；
- 想从零写新算法（TRL 抽象层会成为枷锁）。

## 1.7 本书将怎么带你走完这趟旅程

- **第 2-3 章**装好环境、跑通 `SFTTrainer` 的最小例子；
- **第 4 章**讲透 RLHF 里最容易混乱的三种模型角色（reference / reward / policy）；
- **第 5 章**逐字段拆解 SFTTrainer 配置；
- **第 6 章**是 DPO 系大杂烩：DPO / IPO / KTO / SimPO / ORPO / CPO 的数学差异 + TRL 实现位置；
- **第 7 章**专章讲 GRPOTrainer（DeepSeek-R1 / Qwen3-RL 的同款算法）；
- **第 8-9 章**PPOTrainer + RewardTrainer，把传统三阶段 RLHF 走通；
- **第 10 章**新趋势：TRL 怎么和 vLLM 集成做在线采样加速；
- **第 11-12 章**踩坑 + 完整对齐链路实战；
- **第 13 章**Trainer 继承关系图，让你知道写新算法该从哪个类继承。

读完之后你应该能：拿到任意一篇对齐论文，知道用 TRL 的哪个 Trainer 实现 / 怎么扩展实现；并且能在 7B-30B 模型上跑通完整 SFT → RM → DPO（或 PPO/GRPO）链路。

---

下一章：第 2 章 安装与依赖 → [ch02-setup.md](ch02-setup.md)（Phase 2 完成）

返回目录：[README.md](README.md)
