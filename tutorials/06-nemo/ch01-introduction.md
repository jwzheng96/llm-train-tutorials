# 第 1 章 项目背景与定位

## 1.1 一句话定位

NeMo 是 NVIDIA 出品的、**端到端的多模态生成式 AI 工具箱**。它涵盖大语言模型、自动语音识别（ASR）、文本转语音（TTS）、计算机视觉等多种模态，把训练、对齐、量化、部署这一整条工业流水线全装在一个仓库里。在 LLM 这条线上，它的底座是 NVIDIA 自家的 **Megatron-Core**，做的是"把 Megatron 的并行能力包成 Hydra/PyTorch Lightning 风格的开箱产品"。

如果说 Megatron-LM 像 NVIDIA 的"原料车间"，NeMo 就是用这些原料做出的"工业整机"——客户拿到能直接生产，而不是要自己组装。

## 1.2 为什么会有 NeMo

NVIDIA 的 ASR / TTS 团队（OpenSeq2Seq → NeMo 1.0）和 LLM 团队（Megatron）原本是两条线。2022 年之后，企业客户出现强烈需求：**"我希望一个框架就能把语音、视觉、语言全训了，最好结尾还能直接吐 TensorRT 引擎给我部署。"** 这正是 NeMo 2.x 之后逐渐成为的样子。

它的核心驱动力是商业化：
- NVIDIA 卖 H100 / DGX，需要一份"买我们的卡，配套这份框架就能直接出产品"的样板；
- 客户对训练框架的诉求不只是"快"，还包括**和后续推理生态打通**（TensorRT-LLM、Triton Inference Server）；
- 客户也希望"PEFT、对齐、量化"这些步骤都不用换工具。

## 1.3 它在 NVIDIA 训练栈里的位置

| 层 | 名字 | 角色 |
|---|---|---|
| 底层算子 | TransformerEngine、cuBLAS、cuDNN | fp8 / fused / softmax 加速 |
| 通信 | NCCL | GPU 间通信 |
| 并行库 | **Megatron-Core** | TP/PP/SP/EP/CP 实现 |
| 训练框架（预训练为主） | **Megatron-LM** | 直接基于 Core 的 GPT 训练脚本 |
| 端到端框架 | **NeMo** | Hydra 配置 + Lightning + 多模态 + 部署 |
| 部署 | **TensorRT-LLM** + **Triton** | 推理引擎 + 服务 |

**经验法则**：如果你只想"训 GPT，用最少抽象"，用 Megatron-LM；如果你想"配置一次跑完 SFT → LoRA → DPO → TRT 部署"，用 NeMo。

## 1.4 设计哲学：配置驱动 + 与 NV 生态共生

NeMo 有两个鲜明特征：

1. **Hydra 配置 + PyTorch Lightning 训练循环**。基本上你不用写训练 Python 代码，只需要：
   ```bash
   python megatron_gpt_pretraining.py \
     --config-path=conf --config-name=megatron_gpt_config \
     model.num_layers=32 model.hidden_size=4096
   ```
   YAML + 命令行 override 的组合，把"调参体验"做到了极致。

2. **深度绑定 NVIDIA 生态**。fp8 默认走 TransformerEngine，量化默认走 ModelOpt，推理默认导出到 TensorRT-LLM。这种"全套 NVIDIA 一条龙"在企业部署里反而是优势——别人要拼 5 个工具，你一个 NeMo 搞定。

代价是：**对非 NVIDIA 硬件几乎没考虑**；仓库巨大（~50 万行），跨语言、跨模态，定位 = 大型企业工具，新手上手有学习曲线；版本迭代快，旧文档容易过期。

## 1.5 它适合用来做什么、不适合做什么

**适合**：

- 企业 / 实验室有 NVIDIA 集群，要做端到端从训练到部署；
- 业务横跨多模态（语言 + 语音 + 视觉），不想拼框架；
- 需要 SteerLM、Reward Model、DPO 这些 NV 实现的对齐流程；
- 需要训练完直接出 TensorRT-LLM 推理引擎。

**不太适合**：

- 想用很少卡训小模型 —— 体量太重；
- 不在 NVIDIA 卡上跑；
- 学习"分布式训练底层原理"——它把底层都封装起来了，看 Megatron-LM 更直观；
- 需要快速 fork 改代码 —— 仓库太大，改起来心累。

## 1.6 本书将怎么带你走完这趟旅程

NeMo 体量大，本书会**只取 LLM 主线**：

- **第 2 章**强烈推荐 Docker 安装，并给出版本矩阵；
- **第 3 章**跑通一个最小的 NeMo Megatron 预训练；
- **第 4 章**讲清楚 NeMo Megatron 和底层 Megatron-Core 的关系；
- **第 5-6 章**Hydra 配置 + 数据准备，这是 NeMo 体验的核心；
- **第 7-8 章**PEFT 与 NeMo Aligner（SFT/DPO/SteerLM）；
- **第 9 章**蜻蜓点水带一下多模态分支（NeVA / SpeechLLM），让你知道入口在哪；
- **第 10 章**讲怎么把 NeMo 训出的模型 export 给 TensorRT-LLM；
- **第 11-13 章**调试、checkpoint 互转、源码地图。

读完之后你应该能在 NeMo 这艘"巨轮"上找到自己要去的房间，不至于在码头迷路。

---

下一章：第 2 章 安装（Docker 是首选）→ [ch02-setup.md](ch02-setup.md)（Phase 2 完成）

返回目录：[README.md](README.md)
