# 第 1 章 项目背景与定位

## 1.1 一句话定位

OpenRLHF 是开源社区维护的、**主打"千亿模型 PPO/GRPO 工业级 RLHF"的高性能分布式框架**。它的最大特色是把 **Ray（资源调度）+ DeepSpeed（训练后端）+ vLLM（采样推理）** 三件套拼成一个统一架构，让 RLHF 中最慢的 rollout 步骤跑在专门的 vLLM 进程上，达到比"全部用 PyTorch 训练 + sample"快几倍的吞吐。

它是 OpenLLMAI 团队（也就是 ZeroGPT 早期作者群体）和广大社区贡献者共同维护的开源项目。在 GitHub 上常年是"RLHF 分布式"方向最活跃的仓库之一，被多家公司用于内部对齐训练。

## 1.2 为什么会有 OpenRLHF

RLHF 这件事的难处不在算法，而在系统：

- PPO 每个训练 step 要走 **rollout（生成回复）→ 评估（reward）→ 更新（gradient）** 三阶段；
- 其中 rollout 阶段，**模型在做自回归推理，不是训练**——但传统实现会拿训练框架（HF transformers + DeepSpeed）来跑 generate()，**慢、显存占用还高**；
- 同时 actor / reference / critic / reward 四个模型可能加起来超过一台机器的显存；
- 单机解决不了，必须多机；多机调度需要 Ray。

OpenRLHF 的核心洞察是：**rollout 不要用训练框架做，丢给 vLLM 这种专门的高性能推理引擎；训练用 DeepSpeed ZeRO-3；Ray 负责把这些"长得不一样的进程"编排在一起。** 这就是它"异构架构"的来源。

实际部署起来大致是这样的拓扑：

```
┌──────── Ray Cluster ────────┐
│                              │
│  vLLM rollout workers        │←─ 拿 actor weights 做采样
│                              │
│  DeepSpeed actor + ref +     │←─ 训练 + 推 reference
│  critic + reward             │
│                              │
└──────────────────────────────┘
```

这种设计带来 2-10× 的端到端 RLHF 速度提升，**这正是它在工业界被快速采纳的核心原因**。

## 1.3 它和 TRL / verl 的对比

| 维度 | OpenRLHF | TRL | verl |
|---|---|---|---|
| 主战场 | 千亿模型 PPO/GRPO | 算法覆盖最广（DPO 系全有） | 千亿模型 PPO/GRPO |
| 调度 | Ray | accelerate | Ray + 自家 HybridFlow |
| Rollout | vLLM | transformers generate | vLLM / SGLang |
| 训练后端 | DeepSpeed | accelerate | FSDP / Megatron |
| 入门难度 | 中-高 | 低 | 高 |
| 配置 | argparse + bash 脚本 | Python API | YAML + Hydra |

**经验法则**：
- 想做 DPO/KTO/SimPO 等 offline 方法 → TRL；
- 想跑大规模 PPO/GRPO，没用过 Megatron → OpenRLHF；
- 想跑大规模 PPO/GRPO，想用 Megatron + 自家调度 → verl。

## 1.4 设计哲学：异构架构 + 模块化

OpenRLHF 几个明显特征：

- **Ray 是骨架**：每个 actor / critic / reward / rollout 进程都是一个 Ray Actor，OpenRLHF 用 Ray 把它们调度起来，可以"actor 在 GPU 0-3，rollout 在 GPU 4-7"也可以"colocated 在一组 GPU 上"。
- **bash 启动脚本即配置**：仓库里大量 `examples/scripts/train_ppo_llama_ray.sh` 这样的脚本，参数 100+ 行，每行一个开关。比起 YAML，bash 更适合工程师手动调；
- **算法实现紧贴论文**：PPO、GRPO、RLOO、REINFORCE++ 各有清晰的 `*Trainer` 类；
- **Strategy 抽象**：训练后端被抽象成 `Strategy`（默认是 `DeepspeedStrategy`），未来可以替换成 FSDP / Megatron。

代价：**Ray + DeepSpeed + vLLM 任何一个出问题都会 cascade**，调试比 TRL 难；**最低硬件门槛较高**——单卡跑不出它的全部价值，至少需要 8 卡 A100/H100 才合适。

## 1.5 它适合用来做什么、不适合做什么

**适合**：

- 7B-70B 甚至更大模型的 PPO / GRPO 工业级 RLHF；
- 多机多卡环境，有 Ray 集群运维能力；
- 想用 vLLM 加速 RLHF 的 rollout 阶段；
- 做"reward 函数自定义"的研究（reward model / rule-based reward 都好接）。

**不太适合**：

- 单机单卡 / 几张消费级卡；
- 想做 DPO 等 offline 对齐（用 TRL 就够）；
- 想要 GUI / 极简 YAML 配置（OpenRLHF 是 bash 脚本派）。

## 1.6 本书将怎么带你走完这趟旅程

OpenRLHF 的复杂度集中在系统层而非算法层，本书的节奏会重点讲架构：

- **第 2-3 章**装好 Ray + DeepSpeed + vLLM，跑通单机 PPO；
- **第 4 章**讲透 RLHF 里 Actor / Critic / Reference / Reward 四种模型的角色，初学者最容易在这里搞混；
- **第 5-7 章**Ray、vLLM、DeepSpeed 三者在 OpenRLHF 中扮演的角色与配置；
- **第 8 章**三种典型部署模式（colocated 共置 / hybrid 混合 / fully distributed 全分布）的选择与权衡；
- **第 9 章**算法对比：PPO / GRPO / RLOO / REINFORCE++ 的数学差异 + OpenRLHF 实现；
- **第 10 章**怎么自定义 reward；
- **第 11-12 章**踩坑 + 70B 完整 PPO 案例；
- **第 13 章**源码导读，重点是 Trainer / Strategy / Engine 三层抽象。

读完之后你应该能：用 OpenRLHF 在多机多卡上跑出 70B PPO 训练，并理解每个组件出问题该去哪查。

---

下一章：第 2 章 安装与依赖 → [ch02-setup.md](ch02-setup.md)（Phase 2 完成）

返回目录：[README.md](README.md)
