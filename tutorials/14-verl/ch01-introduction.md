# 第 1 章 项目背景与定位

## 1.1 一句话定位

verl（**V**olcano **E**ngine **R**einforcement **L**earning）是字节跳动火山引擎团队 2024 年开源的、**面向大模型的高性能、灵活、可扩展的强化学习训练框架**。它的核心理论支撑是字节同时发布的 HybridFlow 论文（NeurIPS 2024）：通过把 "单线程的 controller" 和 "多进程的 worker" 解耦，**把 RLHF 的算法逻辑写成"看起来像单进程脚本，但跑起来是分布式"的样子**。

verl 已经被字节内部用于 Doubao、Skylark 等模型的 RLHF 训练，也是开源社区里和 OpenRLHF 并列的"大规模 RLHF"事实选项。R1 风格的"长思考链 GRPO"训练有不少团队就是基于 verl 做的。

## 1.2 为什么会有 verl

字节做 RLHF 遇到的问题和 OpenRLHF 类似，但他们的回答方式有差异：

- **OpenRLHF 的方案**："用 Ray 编排 vLLM + DeepSpeed + reward 模型"——好处是直观，缺点是用户要懂 Ray Actor 模型才能改算法；
- **verl/HybridFlow 的方案**：把 RL 算法的"控制流"从分布式里抽出来。**控制流跑在单进程上（看起来是普通 Python 代码），数据流通过一组高性能 worker 自动并行**。

这种"控制流 / 数据流分离"是 verl 最有辨识度的设计。它的好处是**算法工程师可以像写单机代码一样写 PPO/GRPO**，不需要关心进程间通信。论文里给的例子是：你写
```python
output = actor.generate(prompts)
rewards = reward_model.compute(output)
actor.train(output, rewards)
```
看起来就是顺序执行，但 verl 在背后自动把这些调用调度到不同的 worker group 上、自动做数据并行、自动管理通信。

这种抽象在大规模 RL 训练里非常有价值——团队的算法工程师和系统工程师可以解耦，互不打扰。

## 1.3 它的"三个核心抽象"

理解 verl 必须先理解这三个东西：

| 抽象 | 作用 | 类比 |
|---|---|---|
| **Controller** | 跑控制流的单进程，调度 actor / critic / reward / rollout | 主线程 |
| **WorkerGroup** | 一组同质 worker（比如所有 actor worker） | 分布式数据并行组 |
| **ResourcePool** | 一片 GPU 资源池 | 物理硬件抽象 |

调度逻辑大致是：**ResourcePool 提供 GPU；WorkerGroup 在 ResourcePool 上跑；Controller 调用 WorkerGroup 上的方法，背后是 Ray 远程调用。**

这种抽象让你可以做"actor 用 8 卡 ZeRO-3、reward 用 2 卡、rollout 用 4 卡 vLLM"的精细调度，而控制流代码不变。

## 1.4 它和 OpenRLHF / TRL 的对比

| 维度 | verl | OpenRLHF | TRL |
|---|---|---|---|
| 背后理论 | HybridFlow 论文 | 工程驱动 | HF Trainer 延伸 |
| 控制流 | 单进程 + 远程调用 | Ray Actor 间消息传递 | Trainer.step() 顺序 |
| 训练后端 | FSDP / Megatron 两条 | DeepSpeed | accelerate |
| 配置 | Hydra YAML | bash 脚本 | Python API |
| Megatron 集成 | 一等公民 | 没有 | 没有 |
| 入门难度 | 高 | 中-高 | 低 |
| 算法新颖度 | 跟随论文（DAPO 等都有） | 跟随论文 | 算法覆盖最广 |

**经验法则**：
- 已经在用 Megatron-Core，想把 RL 接上 → verl；
- 不用 Megatron，DeepSpeed 习惯了 → OpenRLHF；
- 模型不大、想用 offline 偏好优化 → TRL。

## 1.5 设计哲学：算法 / 系统解耦 + Megatron 友好

verl 几个鲜明特征：

- **算法工程师看到的是"顺序代码"**：在 `verl/trainer/ppo/ray_trainer.py` 里能看到 PPO 主循环几乎就像单机版本；
- **系统工程师维护的是 worker 实现**：在 `verl/workers/actor/` 等目录下，每种角色都是一个 worker 实现；
- **Megatron 后端是 first-class**：verl 是少有的开源 RLHF 框架里 Megatron 是真的能用、性能优化做了不少功夫的；
- **配置是 Hydra**：所有参数走 YAML + override，结构化、易复现。

代价：**抽象层多，初学者难以一眼看清调用栈**；**对 Hydra / Ray 不熟悉时调试复杂度高**；**版本迭代快**，0.1 / 0.2 之间 API 变化不少。

## 1.6 它适合用来做什么、不适合做什么

**适合**：

- 大规模 PPO/GRPO/DAPO 训练（百亿 - 千亿模型）；
- 已经使用 Megatron-Core 的团队做 RL 训练；
- 长思考链 RL（R1 风格）研究；
- 想做"算法新颖度高 + 系统性能也够"的研究工程结合。

**不太适合**：

- 单机 / 单卡环境，不需要分布式调度；
- 只做 offline 对齐（DPO 等）；
- 不愿意花时间搞清楚 controller / worker 这套抽象的应用层用户。

## 1.7 本书将怎么带你走完这趟旅程

verl 概念门槛较高，本书会**先讲清楚抽象再讲代码**：

- **第 2-3 章**装环境、跑通单机 GRPO；
- **第 4 章**讲透 Controller / WorkerGroup / ResourcePool 三大抽象；
- **第 5 章**完整剖析 HybridFlow 架构，给一张端到端时序图；
- **第 6-7 章**训练后端（FSDP / Megatron）+ 采样后端（vLLM / SGLang）的接入；
- **第 8 章**Hydra 配置怎么写；
- **第 9 章**算法对比 PPO / GRPO / DAPO 等；
- **第 10 章**怎么自定义算法 / reward；
- **第 11-12 章**性能调优 + 长思考链 GRPO 案例；
- **第 13 章**源码导读，从 `verl/trainer/main_ppo.py` 顺藤摸瓜。

读完之后你应该能：在 verl 框架内做"算法不变 / 调度策略大改"，或者"调度不变 / 算法大改"——这正是 HybridFlow 架构的核心承诺。

---

下一章：第 2 章 安装与依赖 → [ch02-setup.md](ch02-setup.md)（Phase 2 完成）

返回目录：[README.md](README.md)
