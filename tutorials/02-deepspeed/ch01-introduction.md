# 第 1 章 项目背景与定位

## 1.1 一句话定位

DeepSpeed 是微软研究院开源的、**用"内存优化"做差异化竞争**的分布式深度学习框架。它的招牌技术 **ZeRO（Zero Redundancy Optimizer）** 通过把优化器状态、梯度、参数依次切分到不同 GPU 上，让"原本必须 8 张 A100 才能塞下的模型，现在 2 张就够"成为可能。

如果你近几年用过 HuggingFace Transformers 训过模型，那十有八九你已经在间接用 DeepSpeed：HF Trainer 的 `--deepspeed` 启动参数走的就是它，FastChat、Megatron-DeepSpeed、accelerate 也都把它当作可插拔的后端。

## 1.2 为什么会有 DeepSpeed

2019-2020 年那个时间点，业界面对的问题非常具体：

- GPT-3 出现，让"百亿到千亿参数"突然成了主流而不是实验室项目；
- 工业界很多团队**有钱买卡，但没多到能买 1024 张的程度**；
- PyTorch DDP 是"复制模型 + 同步梯度"的范式，**显存使用上完全没做优化**：N 张卡训一个 10B 模型，每张都需要 10B 的优化器状态、10B 的梯度、10B 的参数。

微软的 Samyam Rajbhandari 等人在 ZeRO 论文（2019）里给出的洞察非常朴素：**这种"全卡都存一份"的模式，里面有 N-1 份是重复的，可以切**。
- ZeRO-1：把**优化器状态**（Adam 的 m/v、约占 4× 参数量）切到 N 张卡上；
- ZeRO-2：再把**梯度**也切；
- ZeRO-3：连**参数本身**也切，每次前向反向再 all-gather 拼起来。

DeepSpeed 就是把这套"渐进式分片"工程化的产物。后来项目继续向外延伸：
- **DeepSpeed-Inference**：把训练优化的思路反向用到推理；
- **DeepSpeed-MoE**：稀疏专家模型的训练 + 推理支持；
- **DeepSpeed-Chat**：端到端 RLHF 流水线；
- **ZeRO-Offload / ZeRO-Infinity**：把分片的对象从 GPU 显存扩展到 CPU 内存乃至 NVMe SSD。

## 1.3 它和 PyTorch FSDP、Megatron-LM 是什么关系

这三者经常被一起提起，初学者很容易混淆：

| 维度 | DeepSpeed | PyTorch FSDP | Megatron-LM |
|---|---|---|---|
| 主战场 | ZeRO 分片 + 一切扩展 | PyTorch 原生 ZeRO-3 等价物 | TP/PP/SP 模型并行 |
| 切分对象 | 优化器/梯度/参数 | 参数 + 优化器 | 张量本身（按权重矩阵切） |
| 集成方式 | 包一个 `DeepSpeedEngine` | 包一个 `FullyShardedDataParallel` | 重写模型代码 |
| 配置形式 | JSON | Python API + auto_wrap | argparse / yaml |
| 易用性 | 中（JSON 字段多） | 高（PyTorch 原生） | 低（强工程化） |

**经验法则**：
- 想"基本不改业务代码、显存够紧"用 DeepSpeed ZeRO-2/3；
- 想"完全 PyTorch 原生、不引第三方"用 FSDP；
- 想"训千亿 + 极致性能 + 接受高复杂度"用 Megatron-LM。

它们不互斥——Megatron-DeepSpeed 就是把 DeepSpeed 的 ZeRO 引擎嵌进 Megatron 的并行框架里，互相补足。

## 1.4 设计哲学：JSON 即一切

DeepSpeed 最让初学者又爱又恨的设计是：**绝大多数关键参数都通过一个 JSON 文件配置**，而不是 Python API。比如这样的一份典型 config：

```json
{
  "train_batch_size": 256,
  "gradient_accumulation_steps": 4,
  "bf16": { "enabled": true },
  "zero_optimization": {
    "stage": 3,
    "offload_optimizer": { "device": "cpu" },
    "overlap_comm": true
  }
}
```

好处是非常直观，可以"换一个 config 文件就完成调度策略大改"；坏处是这份 JSON 一旦超过 30 行，**字段之间的相互约束就开始让人头疼**——zero stage 3 不能和某些 fused optimizer 同用，offload 不能和某些 dtype 同用等等。这本书第 7 章会专门给一份"字段地图"，标清楚哪些字段必须出现、哪些只在特定 stage 才有意义、哪些是"开了就有坑"。

## 1.5 它适合用来做什么、不适合做什么

**适合**：

- 显存不够、想训得动比硬件理论上能塞下的更大的模型；
- 已经在用 HF Trainer，希望最小代价获得分布式能力；
- 大规模 SFT、继续预训练、RLHF（DeepSpeed-Chat）；
- 想在普通服务器 + NVMe 上挑战训练超大模型（ZeRO-Infinity）。

**不太适合**：

- 极致 throughput 优先、有完整 NVIDIA H100 集群的预训练 —— Megatron-LM / NeMo 通常更快；
- 想用消费级 4090 / 单卡微调 —— Unsloth / LoRA 更轻；
- 不想碰 JSON，想全 Python API 控制 —— FSDP / Accelerate 更顺手。

## 1.6 本书将怎么带你走完这趟旅程

接下来章节的安排：

- **第 2-3 章**先把环境搭起来，跑通 HF Trainer + DeepSpeed 的最小例子，先有手感；
- **第 4 章**回答"`deepspeed.initialize()` 之后到底发生了什么"这个核心问题；
- **第 5-7 章**深入 ZeRO 三个阶段，配上时序图说明 all-gather / reduce-scatter 何时发生，并且把 config 字段彻底过一遍；
- **第 8-9 章**讲它怎么和 HF 集成、怎么和 Megatron 拼出 3D 并行、怎么训 MoE；
- **第 10-12 章**是工程师每天会用上的：推理、调优、踩坑；
- **第 13 章**给一张源码导读图，让你下次自己看代码不会迷路。

读完这本书的目标：你拿到任意一份 `ds_config.json`，能在脑子里立刻还原"这套配置会让 GPU 做什么、需要多大显存、有没有潜在 bug"。

---

下一章：第 2 章 安装与版本矩阵 → [ch02-setup.md](ch02-setup.md)（Phase 2 完成）

返回目录：[README.md](README.md)
