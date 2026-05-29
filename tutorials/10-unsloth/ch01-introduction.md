# 第 1 章 项目背景与定位

## 1.1 一句话定位

Unsloth 是兄弟二人组 Daniel & Michael Han 在 2023 年底创立的、**靠手写 Triton kernel 把 LoRA / QLoRA 微调做到"单卡 2-5× 加速 + 30%-70% 显存下降"的微调加速库**。它不像 LLaMA-Factory 那样追求"功能全"，而是死磕一件事：**让一张 4090 / 3090 / Colab T4 上的 LoRA 训练快到不像话**。

如果你在 Reddit 的 r/LocalLLaMA 或 HuggingFace 论坛上看过"如何在 24GB 显存上训 Llama-3 70B LoRA"的教程，那十有八九用到了 Unsloth。

## 1.2 为什么会有 Unsloth

LoRA 论文 2021 年就发表了，HuggingFace PEFT 把它做成开箱即用大概是 2022。但到了 2023 年下半年，社区发现一个尴尬现状：

- 同样一份 LoRA 训练脚本，**80% 的时间花在 attention 和 LoRA 自身的矩阵乘上**；
- 这些算子虽然写成了 PyTorch 调 CUDA，但**没有针对"LoRA 这种特殊形状"做 fused kernel**——基底 W 是 4096×4096，LoRA 的 A/B 是 4096×16，反复 launch kernel 浪费很多时间；
- bitsandbytes 的 4bit 反量化、cross entropy、RoPE 这些算子也都有可优化空间。

Daniel Han 是 Triton 重度用户，他和弟弟一起从零写了一组 Triton kernel，把这些算子全部 fused 起来。**结果是惊人的：同样 Llama-7B QLoRA 训练，Unsloth 比 HF PEFT 默认实现快 2 倍以上，显存少 30%+，并且数学上完全等价（没有掉点）。**

这就是 Unsloth 的全部价值主张：**不改你的训练流程，只把底层算子换成更快的版本。**

## 1.3 它和 PEFT / TRL / LLaMA-Factory 是什么关系

Unsloth **不是替代品，而是加速插件**：

| 项目 | 你用 Unsloth 之后 |
|---|---|
| HuggingFace PEFT | 仍然在用，但 LoRA 前后向走 Unsloth |
| HuggingFace TRL（SFTTrainer/DPOTrainer） | 仍然用，模型 init 时换成 `FastLanguageModel.from_pretrained` |
| LLaMA-Factory | 配置文件里加 `use_unsloth: true` 即可 |
| Axolotl | 类似，YAML 里指定 unsloth adapter |
| transformers | 仍然用，但 forward 被 patch |

Unsloth 实现的方式是**对 HF 模型做 monkey patch**：在你的模型加载完之后，把 `LlamaDecoderLayer.forward`、`F.cross_entropy`、`rotary_emb` 这些关键函数替换成 Unsloth 的 Triton 版本。**对你的训练循环来说几乎透明。**

## 1.4 设计哲学：单卡为王 + 数学正确性

Unsloth 的几个明显特征：

- **死磕单卡场景**。开源版本（Unsloth OSS）支持单 GPU；多 GPU 需要付费的 Unsloth Pro。这是它的商业模式，对开源社区来说**单卡场景就已经够用**——大量个人开发者、初创公司都是单卡或 2 卡环境。
- **数学等价**。所有 kernel 都有对比测试，确保和原版 PyTorch 在数值上是相同的（FP32 reference），不会出现"快但精度掉了"的情况。
- **不动训练算法**。你想训 SFT 就用 TRL SFTTrainer，DPO 就用 DPOTrainer，Unsloth 不发明新算法，只让你跑得更快。
- **Notebook 优先体验**。所有官方 example 都是 Colab notebook，让"打开浏览器就能微调 Llama-3"成为可能。

代价：**多卡场景下开源版能力有限**；**对 PyTorch / transformers 版本敏感**，因为 monkey patch 依赖具体类的 forward 签名；**Triton kernel 调试比 PyTorch 难**，遇到 kernel 错误对新手不友好。

## 1.5 它适合用来做什么、不适合做什么

**适合**：

- 单卡（4090 / 3090 / A100）做 7B-70B LoRA / QLoRA 微调；
- Colab、Kaggle 等免费 / 低成本 GPU 平台；
- 想"用同样硬件训更长上下文"的人；
- 个人开发者、初创团队做 PoC。

**不太适合**：

- 多机多卡千亿模型预训练；
- 想自己控制每一行训练代码的人（monkey patch 会让调试稍复杂）；
- 模型架构非常特殊不在 Unsloth 适配列表内的（虽然范围在不断扩大）。

## 1.6 本书将怎么带你走完这趟旅程

Unsloth 的特殊之处在于"看不见的加速"，本书除了实战还会专门讲原理：

- **第 2-3 章**装好环境、跑通官方 Colab；
- **第 4 章**讲清楚 `FastLanguageModel.from_pretrained` 背后发生的 patch 流程；
- **第 5 章**是本书的"硬核章"：拆解 Unsloth 的 Triton kernel 怎么实现 fused LoRA / RoPE / cross-entropy；
- **第 6-7 章**讲显存优化与长上下文支持；
- **第 8-9 章**怎么把 Unsloth 嵌进 TRL / LLaMA-Factory / 多 GPU 方案；
- **第 10 章**完整实战：4090 上训中文对话模型；
- **第 11 章**踩坑（Triton 版本不兼容、Flash-Attention 冲突等）；
- **第 12 章**导出 GGUF / merge 后量化部署；
- **第 13 章**给一份"Triton kernel 文件地图"，方便你自己看源码学 Triton。

读完之后你应该能：在单卡上把任何主流 7B-70B 模型微调跑到当前最快，并且理解 Unsloth 内部的加速来自哪里。

---

下一章：第 2 章 安装与硬件支持矩阵 → [ch02-setup.md](ch02-setup.md)（Phase 2 完成）

返回目录：[README.md](README.md)
