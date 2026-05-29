# 第 4 章 核心概念：rank / parallel state / micro-batch

> 📌 本章引用的所有源码路径与符号名均基于 `NVIDIA/Megatron-LM` · commit `432d76b2b8bf`。

阅读 Megatron 源码或调试它的训练任务，必须先把下面这一组"词汇表"内化掉。这一章不教你"怎么做"，而是给你一份**字典**，后续 5–10 章会反复用到它们。

## 4.1 rank 一族：global / dp / tp / pp / ep / cp

PyTorch 原生只有一个 rank（全局编号），Megatron 把它拆成了一组：

| 名字 | 含义 | 从哪取 |
|---|---|---|
| **global rank** | 这张卡在整个集群里的编号，0 ~ WORLD_SIZE-1 | `torch.distributed.get_rank()` |
| **data parallel rank**     | 在 DP group 内的位置 | `parallel_state.get_data_parallel_rank()` |
| **tensor parallel rank**   | 在 TP group 内的位置 | `parallel_state.get_tensor_model_parallel_rank()` |
| **pipeline parallel rank** | 在 PP group 内的位置（即第几个 pipeline stage） | `parallel_state.get_pipeline_model_parallel_rank()` |
| **expert parallel rank**   | 在 MoE expert group 内的位置 | `parallel_state.get_expert_model_parallel_rank()` |
| **context parallel rank**  | 在 CP group 内的位置（沿 sequence 维切分） | `parallel_state.get_context_parallel_rank()` |

> 实际源码里有时会用别名 `mpu`（model parallel utility）—— 它是 `from megatron.core import mpu`，等价于 `parallel_state`。`pretrain_gpt.py` 顶部就 import 了 `mpu`。

**为什么要拆这么细？** 因为一张物理 GPU 同时属于多个 group：它既是某个 DP group 的一员（要做梯度 all-reduce），又是某个 TP group 的一员（要做参数 all-gather），还是某个 PP group 的一员（要把激活值传给下一个 stage）。每种 group 都有自己独立的通信拓扑，所以 rank 必须分别记。

举个具体例子。8 卡机，配 `TP=2, PP=2, DP=2`：

```
        TP=2 (横向 all-reduce 算子内部)
      ┌─────┬─────┐
PP=0  │ R0  │ R1  │      ←─ DP=0
      ├─────┼─────┤
      │ R2  │ R3  │      ←─ DP=1
      └─────┴─────┘
PP=1  │ R4  │ R5  │      ←─ DP=0
      │ R6  │ R7  │      ←─ DP=1
```

- 卡 R0：global rank=0, tp_rank=0, pp_rank=0, dp_rank=0
- 卡 R3：global rank=3, tp_rank=1, pp_rank=0, dp_rank=1
- 卡 R6：global rank=6, tp_rank=0, pp_rank=1, dp_rank=1

掌握"一张卡同时持有多个身份"是后面读所有并行代码的前提。

## 4.2 parallel state：那个全局对象

`megatron/core/parallel_state.py` 维护一组 module-level 全局变量，记录上面这些 group。

初始化它的入口是：

```python
parallel_state.initialize_model_parallel(
    tensor_model_parallel_size=2,
    pipeline_model_parallel_size=2,
    # virtual_pipeline_model_parallel_size=None,
    # context_parallel_size=1,
    # expert_model_parallel_size=1,
)
```

这一个调用之后，整个进程后续所有 `get_xxx_rank()` `get_xxx_world_size()` `get_xxx_group()` 才有意义。在你的最小例子 `examples/run_simple_mcore_train_loop.py` 里，`initialize_distributed()` 就在干这件事。

**陷阱**：parallel_state 是**进程级单例**。一旦初始化，想换一套并行配置必须先 `parallel_state.destroy_model_parallel()`。在多次启动 / 测试场景容易出错。

## 4.3 micro-batch vs global-batch

Megatron 里"batch"有两层含义，记混就理解不了 PP：

| 名字 | 含义 | CLI flag |
|---|---|---|
| **micro batch** | 一次 forward 实际进 GPU 的样本数 | `--micro-batch-size` |
| **global batch** | 一次 optimizer step 累计的样本数（DP × micro × 累积步数） | `--global-batch-size` |

关系：`global_batch_size = micro_batch_size × num_micro_batches × data_parallel_size`

- `num_micro_batches`：一次 optimizer step 内塞进 pipeline 的小批次数量。**这个数对 pipeline bubble 影响巨大**——越大 bubble 占比越小，但单步显存越紧。
- `--global-batch-size 1536` 在 175B 配置里就是这么来的：单卡 micro=1，DP=12，那么 `num_micro_batches = 1536 / (1 × 12) = 128`。

记忆口诀：**micro 是显存维度，global 是收敛维度，二者通过 pipeline depth × DP 联系起来**。

## 4.4 sequence_length / context_parallel / virtual pipeline

这些是稍后才会用到、但概念要早知道的：

- **`--seq-length`**：训练时每条样本的固定 token 长度。Megatron 默认要求所有样本同长，靠 padding / packing 实现。
- **`context_parallel_size`（CP）**：沿 sequence 维度切分。用于长文本（32K / 128K / 1M）训练，避免一张卡装不下 attention 矩阵。CP=4 表示一条 64K 序列被切成 4 份，每张卡处理 16K，attention 跨卡做 ring。
- **`virtual_pipeline_model_parallel_size`（interleaved PP）**：在物理 PP 之上再做一层"虚拟切分"，让每张卡持有多个不连续的 transformer layer，减少 pipeline bubble。

第 8、9 章会详细讲，这里只要知道这些词在说什么维度即可。

## 4.5 model providers 和 forward step：你需要传给框架的两个函数

Megatron 的训练入口本质上是一个泛型循环，它要求你提供两件东西：

1. **`model_provider(pre_process, post_process)`**：告诉框架"给定这个 stage 上应不应该有 embedding 和 output layer，请构造对应 module"。`pretrain_gpt.py` 里这个函数在 `gpt_builders.gpt_builder()` 里实现。
2. **`forward_step(data_iterator, model) -> (output, loss_func)`**：定义"拿一份 micro batch 跑一次 forward 应该做什么、loss 怎么算"。`examples/run_simple_mcore_train_loop.py` 第 ~140 行附近就是教科书式范本。

框架自身（`pretrain_gpt.py` 的 main 函数）只负责调度、optimizer step、checkpoint。**算法可变的部分（模型 / 数据 / loss）通过这两个 callback 注入**。这种"框架 + 用户回调"的关系一旦内化，后面读源码就知道每个文件的角色。

## 4.6 dataset config：BlendedMegatronDatasetBuilder 与 mock

预训练的 dataset 抽象比微调复杂：

```python
from megatron.core.datasets.blended_megatron_dataset_builder import BlendedMegatronDatasetBuilder
from megatron.core.datasets.gpt_dataset import GPTDatasetConfig, MockGPTDataset

config = GPTDatasetConfig(
    random_seed=0,
    sequence_length=2048,
    reset_position_ids=False,
    reset_attention_mask=False,
    eod_mask_loss=False,
    tokenizer=...,
    ...
)
train_ds, val_ds, test_ds = BlendedMegatronDatasetBuilder(
    GPTDataset,                         # 或 MockGPTDataset 走假数据
    [train_samples, val_samples, test_samples],
    is_built_on_this_rank=lambda: True,
    config=config,
).build()
```

`BlendedMegatronDatasetBuilder` 是"按权重混合多个数据源"的工厂；`GPTDatasetConfig` 控制 padding、attention mask、文档分隔；`MockGPTDataset` 是测试用的随机数据源。第 6 章讲得更细，这里先认识它们的名字。

## 4.7 一张图把这章串起来

```
┌─────────────────────────────────────────────────────────────────┐
│                           你的训练任务                            │
│                                                                 │
│  ① parallel_state.initialize_model_parallel(TP, PP, ...)        │
│            ↓                                                    │
│  ② 拿到 (tp_rank, pp_rank, dp_rank, ...)                        │
│            ↓                                                    │
│  ③ 用 TransformerConfig 描述模型                                 │
│            ↓                                                    │
│  ④ model_provider() 在每个 stage 上构造对应部分                  │
│            ↓                                                    │
│  ⑤ BlendedMegatronDatasetBuilder 准备数据                       │
│            ↓                                                    │
│  ⑥ for step in range(N):                                       │
│       data = next(iterator)                                     │
│       loss = forward_backward_func(forward_step, data, model,   │
│                                    num_micro_batches, ...)      │
│       optimizer.step()                                          │
│                                                                 │
└─────────────────────────────────────────────────────────────────┘
```

后面所有章节都在拆这个流程里的某一格。

---

下一章：第 5 章 配置系统：`arguments.py` 全字段拆解 → [ch05-config-system.md](ch05-config-system.md)（Phase 3）

返回目录：[README.md](README.md)
