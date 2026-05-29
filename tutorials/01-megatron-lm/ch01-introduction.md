# 第 1 章 项目背景与定位

## 1.1 一句话定位

Megatron-LM 是 NVIDIA 出品的、**专门为千亿参数级别 Transformer 在 GPU 集群上高效预训练**而设计的代码库。它不是一个开箱即用的"训练 SaaS"，而更像 NVIDIA 自己用来跑论文、跑客户案例、再不断把"我们当时这样写最快"沉淀回 GitHub 的工程参考实现。

如果你看过 GPT-3、Megatron-Turing NLG 530B、Llama 2、Mixtral、Nemotron、Grok-1 等模型的技术报告，里面频繁出现的"我们采用 TP=8、PP=16、SP、selective activation recomputation……"这些术语，**绝大多数都是 Megatron-LM 这一行行代码里冒出来的**。它的影响力体现在两个层面：一是直接被使用，二是被其他框架（DeepSpeed-Megatron、Megatron-DeepSpeed、Megatron-Core、NeMo、ColossalAI 的部分模块）当作底座或抄作业的目标。

## 1.2 为什么要存在这样一个项目

要回答"为什么要专门写一个 Megatron-LM"，得回到 2019 年的时间点。当时业界的常态是：

- PyTorch DDP（数据并行）已经成熟，可以把同一个模型复制到很多张卡上，每张卡看不同的数据；
- 但 GPT-2 1.5B 那一代模型，**单卡显存已经塞不下完整模型**了，更别说优化器状态和激活值；
- 直接用 ZeRO 还很初期，PyTorch 自带的并行能力非常有限。

Megatron 当时给出的核心答案是"**沿着 Transformer 自身的结构去切**"：
1. Attention 的 QKV 投影和 MLP 的两层 Linear 可以按列 / 按行切到不同 GPU，靠 `AllReduce` 拼起来 —— 这就是**张量并行 (Tensor Parallelism, TP)**；
2. 不同 Transformer Layer 可以拆到不同 GPU 上，让流水线推着 micro-batch 走 —— 这就是**流水线并行 (Pipeline Parallelism, PP)**；
3. 再叠加传统的**数据并行 (DP)**，构成"3D 并行"。

之后几年里，Megatron-LM 又陆续把 Sequence Parallelism（SP）、Context Parallelism（CP）、Expert Parallelism（EP）、Selective Activation Recomputation、Distributed Optimizer 等新点子加了进来。可以说，**当下大模型工业训练里能听到的所有"并行词汇"，几乎都能在它的代码里找到对应实现**。

## 1.3 它和这些项目是什么关系

初学者最容易混淆的就是几个"长得很像"的名字：

| 名字 | 关系 | 一句话区别 |
|---|---|---|
| **Megatron-LM** | 本书主角 | NVIDIA 的预训练代码库，单仓库内可直接跑端到端 GPT/BERT/T5 |
| **Megatron-Core** | 同一团队 | Megatron-LM 内部抽出来的"并行基础库"，被 NeMo、Megatron-LM 共享 |
| **Megatron-DeepSpeed** | 微软分叉 | Microsoft 把 DeepSpeed 的 ZeRO / pipeline 引擎接到 Megatron 上的 fork，曾经用来训 MT-NLG 530B |
| **NeMo** | 同一团队 | NVIDIA 端到端框架，封装 Megatron-Core 之上，多模态全包 |
| **TransformerEngine** | 同一团队 | NVIDIA 的 fp8 / fp16 优化算子库，被 Megatron 调用 |

**学习路径推荐：先 Megatron-LM 把概念吃透，再去看 Megatron-Core 抽象，最后看 NeMo 怎么把这套能力做成"配置文件即一切"。**

## 1.4 设计哲学：硬件友好优先

通读 Megatron 源码会感觉到非常浓的"NVIDIA 工程师味"：

- **不掩盖硬件细节**。NCCL、CUDA stream、tensor 形状、通信拓扑全都写在代码里能看见的位置，没有过度的中间抽象层。
- **优先 H100/A100，其次才是其他**。fused RMSNorm、fused softmax、FlashAttention-3、TransformerEngine fp8 这些算子在 H100 上一路开到顶。
- **追求可复现的极限性能**。仓库里到处是"用 X 个 GPU 训这个尺寸的模型每秒能算多少 tokens"的硬基准，PR 合并前都要跑性能 regression。
- **不追求"封装漂亮"**。函数签名经常 20+ 个参数；同一个概念在不同地方有不同名字；CLI flag 数量惊人。它接受这一切，换来的是"读到代码就知道在哪条 stream 上算什么"。

这意味着两件事：你想用它，必须接受**陡峭的上手曲线**；但**只要你愿意读，它愿意把所有事情告诉你**。这恰恰是写一本中文 tutorial 的价值所在 —— 帮你跨过那条陡峭的曲线。

## 1.5 它适合用来做什么、不适合做什么

**适合**：

- 千亿参数级别的从零预训练（GPT 风格 / Llama 风格 / Mixtral 风格 MoE）；
- 几十亿到百亿模型的"工业级继续预训练"，需要吃满 H100 集群的场景；
- 想用 fp8 / FlashAttention-3 / Distributed Optimizer 等前沿优化的场景；
- 想看看"千亿模型工业训练代码长什么样"的学习者。

**不太适合**：

- 单卡 / 几张消费级卡的微调 —— LLaMA-Factory、Axolotl、Unsloth 这些更合适；
- 想 5 分钟跑通 demo —— Megatron 的最小复现至少需要几小时上手；
- 跑非标准结构 / 非 NVIDIA GPU 的训练；
- 大量 RLHF —— 它有相关功能但不是首选，可以看 OpenRLHF / verl / TRL。

## 1.6 本书将怎么带你走完这趟旅程

接下来的章节会按这样的顺序展开：

- **第 2-3 章**先把环境搭起来、跑通一个 345M 参数的小 GPT 预训练，让你有"这东西在我电脑上动起来了"的实感；
- **第 4 章**把整本书后面会反复出现的关键词（rank、parallel group、micro-batch、pipeline stage）讲清楚，是后续所有章节的术语字典；
- **第 5-9 章**是"硬核区"：配置系统、数据流水线、三种并行的实现细节；
- **第 10 章**讲那些让你"训得起也训得快"的优化技巧；
- **第 11-12 章**是工程师最关心的"出事了怎么办"以及"模型练好了怎么放出去用"；
- **第 13 章**给你一张代码地图，下次自己读源码不再迷路。

读完这本书的目标，不是你能"从零写一个 Megatron-LM"，而是当 Megatron-LM 出现在你的项目里时，你**敢动它、读得懂它、改得了它**。这就够了。

---

下一章：第 2 章 环境准备与安装 → [ch02-setup.md](ch02-setup.md)（Phase 2 完成）

返回目录：[README.md](README.md)
