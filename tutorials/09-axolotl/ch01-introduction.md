# 第 1 章 项目背景与定位

## 1.1 一句话定位

Axolotl 是 OpenAccess-AI Collective（现为 Axolotl AI Cloud）维护的、**英文社区使用最广的"配置文件驱动型 LLM 微调框架"**。它的核心理念是：**用户只需要写一份 YAML config，剩下所有事 Axolotl 替你搞定。**

你在 HuggingFace Hub 上看到的很多英文社区流行模型——Hermes、OpenChat、Capybara、Solar 等——它们的发布说明里几乎都会提到 "Trained with Axolotl"。

## 1.2 为什么会有 Axolotl

2023 年中，Llama 1/2 开放权重后，社区涌现大量"我也想训一个 Llama 微调版"的需求。当时的痛点：

- HF Trainer + PEFT + accelerate + bitsandbytes + DeepSpeed 拼起来需要写不少胶水代码；
- 不同社区的数据格式（Alpaca、ShareGPT、ChatML）转换起来麻烦；
- 多卡微调需要熟悉 DeepSpeed JSON / FSDP API；
- 量化（4bit/8bit）需要单独处理。

Axolotl 的回答非常具体：**一份 YAML 配置全包。** 写法是这样：
```yaml
base_model: meta-llama/Llama-3-8B
load_in_4bit: true
adapter: qlora
datasets:
  - path: tatsu-lab/alpaca
    type: alpaca
deepspeed: deepspeed_configs/zero2.json
```
然后 `accelerate launch -m axolotl.cli.train config.yml`，剩下的事不用管。

这种"配置即一切"风格极大降低了英文社区做微调的门槛，使它成为 Llama 系微调实验的标准工具。

## 1.3 它和 LLaMA-Factory / ms-swift 的对比

| 维度 | Axolotl | LLaMA-Factory | ms-swift |
|---|---|---|---|
| 主语言社区 | 英文 | 中文 | 中文 |
| 配置形式 | YAML 一份 | YAML / WebUI | 命令行参数 |
| 数据格式 | 多种 + 自定义 `type` | 多种 + 模板 | 多种 + 模板 |
| 中文模型 | 支持但不是重点 | 一等公民 | 一等公民 |
| 多模态 | 较弱 | 强 | 强 |
| HF 生态绑定 | 强 | 强 | 中（ModelScope 优先） |
| 社区生态 | Discord 活跃 | GitHub Issues 中文活跃 | 魔搭论坛 |

可以这样选择：
- 英文社区项目 / 跟随英文 SOTA 模型微调 → Axolotl；
- 中文行业项目 / GUI 入门 → LLaMA-Factory；
- 阿里云生态 / Qwen 优先 → ms-swift。

## 1.4 设计哲学：YAML 是契约

Axolotl 把 YAML 当成"用户和框架之间的唯一契约"。这带来几个特征：

- **极简的 Python 调用**：用户基本不需要写 Python，只调一个命令；
- **配置文件可以共享、可以版本控制**：社区里发布"Hermes-3 训练配置"就是丢一个 yaml 出来，重现性很好；
- **大量约定大于配置**：很多字段有默认值，例如 `gradient_checkpointing: true` 默认开启。

它的设计代价是：
- **当 YAML 太长（300 行 +）时变得难以维护**；
- **想做"YAML 不支持的事情"需要去改源码或 monkey patch**；
- **对配置项之间的相互约束依赖文档不够明显**——某些字段组合会触发奇怪错误。

## 1.5 它适合用来做什么、不适合做什么

**适合**：

- Llama / Mistral / Mixtral / Solar 等英文社区主流模型的 SFT、DPO；
- "把别人公开的 yaml 改改就训我自己的版本"这种快速迭代；
- 单机多卡 / 云端 (Modal、RunPod、Lambda) 训练；
- 希望训练过程**可重现可分享**的研究项目。

**不太适合**：

- 中文模型为主、需要 ChatGLM / Baichuan 等深度模板支持 —— LLaMA-Factory / ms-swift 更顺；
- 多模态、语音、Agent 复杂训练 —— ms-swift / NeMo 更合适；
- 千亿模型预训练。

## 1.6 本书将怎么带你走完这趟旅程

- **第 2-3 章**最快路径装好 Axolotl，跑一个 Llama-3 8B QLoRA；
- **第 4-5 章**完整剖析一份 YAML，分门别类讲每个字段，并解释数据格式的 `type` 字段；
- **第 6-7 章**训练算法（SFT/DPO/ORPO/KTO）+ PEFT + 量化；
- **第 8 章**多 GPU 训练，DeepSpeed / FSDP 怎么接；
- **第 9 章**怎么写自己的 prompt 模板；
- **第 10 章**完整实战：训一个 Hermes 风格对话模型，全过程贴 yaml；
- **第 11-13 章**错误排查、导出推理、源码导读。

读完之后你应该能"看着别人公开的 Axolotl yaml 就知道每一行在干什么，并且能熟练写自己的"。

---

下一章：第 2 章 安装 → [ch02-setup.md](ch02-setup.md)（Phase 2 完成）

返回目录：[README.md](README.md)
