# 第 1 章 项目背景与定位

## 1.1 一句话定位

PEFT（**P**arameter-**E**fficient **F**ine-**T**uning）是 HuggingFace 官方维护的、**参数高效微调算法库**。它把 LoRA、QLoRA、AdaLoRA、IA³、LoHa、LoKr、DoRA、Prefix Tuning、Prompt Tuning、P-Tuning v2 等 20+ 种"只更新少量参数即可达到全参微调效果"的方法，封装成统一的 `PeftConfig + PeftModel` API。

如果你用 LLaMA-Factory / Axolotl / TRL / NeMo 训过 LoRA，**它们底层调的都是 PEFT**。可以说 PEFT 是当下 LLM 微调生态里最底层、最广泛被使用的库之一。

## 1.2 为什么会有 PEFT

故事要从 2021 年说起。当时 GPT-3 等大模型出现，人们想做微调但碰到现实障碍：

- 175B 模型全参微调一次显存要 1TB+，工业上根本玩不起；
- 每出一个新任务就要训一份新模型，部署和存储灾难；
- 但应用层往往只需要"在原模型上加一点行业知识 / 风格"，不需要动整个模型。

学术界给出了多种"只动一小撮参数"的方案：
- **Adapter (2019)**：在 Transformer block 中插小型 bottleneck 网络；
- **Prefix Tuning (2021)**：在每层 attention 的 K/V 前插可训练 prefix；
- **Prompt Tuning (2021)**：只在 embedding 层加可训练 prompt token；
- **LoRA (2021)**：在 W 旁边加 W + α·B·A，A/B 是低秩矩阵；
- **IA³ (2022)**：用学习到的向量逐元素 rescale activations；
- **AdaLoRA (2023)**：LoRA 的秩动态分配；
- **DoRA (2024)**：把权重分解成方向 + 模长，只动方向用 LoRA；

每篇论文都有自己 GitHub 实现，**接口五花八门**。HuggingFace 团队 2022 年决定做一个统一封装：让用户只需要：
```python
from peft import LoraConfig, get_peft_model
config = LoraConfig(r=8, target_modules=["q_proj", "v_proj"])
model = get_peft_model(model, config)
```
**剩下的事 PEFT 自动搞定**——找到指定模块、替换 Linear、训练时只更新 LoRA、保存时只保存 LoRA。这就是 PEFT。

## 1.3 它在 HF 生态里的位置

| 层 | 库 | 作用 |
|---|---|---|
| 模型 | transformers | 提供 Llama/Qwen/Mistral 等模型实现 |
| 算法 | **peft** | 提供 LoRA/QLoRA/AdaLoRA/IA³ 等 |
| 训练 | TRL / Trainer | 训练循环（SFT/DPO/PPO） |
| 加速 | accelerate / deepspeed | 多卡 / ZeRO |
| 量化 | bitsandbytes | 4bit/8bit 加载 |

PEFT 是夹在 transformers 和 training 之间的算法层。它**只关心一件事：怎么修改模型 forward 流程，让训练时只更新一小撮参数**。它不管你的训练算法是 SFT 还是 DPO，不管你的数据格式是 alpaca 还是 sharegpt——那是 TRL / LLaMA-Factory 的事。

## 1.4 设计哲学：算法工厂 + 统一接口

PEFT 几个鲜明特征：

- **统一抽象**：所有算法都继承自 `PeftConfig`，所有"加 adapter 后的模型"都是 `PeftModel`。这种统一让上层框架不需要为每种算法写适配逻辑。
- **目标模块通过字符串匹配**：用户写 `target_modules=["q_proj", "v_proj"]`，PEFT 通过 `re.match` 找到模型里所有名字符合的 Linear。这种灵活但也容易出错（写错名字 PEFT 会"成功地"什么都没替换）。
- **`get_peft_model` 是入口**：所有"原始 transformers 模型 → 加了 PEFT 的模型"的转换都过这里。
- **多 adapter 是一等公民**：可以在同一个 base model 上加多个 LoRA adapter，运行时切换或合并，做 multi-task / multi-tenant 推理。
- **跟随论文**：每出一个新 PEFT 论文，社区通常很快会贡献到 PEFT。

代价：**抽象层让初学者"以为不会用错"，但实际有不少坑**——比如 `target_modules` 写错、`task_type` 不对、`modules_to_save` 漏配、`merge_and_unload` 后保存 size 巨大等。本书第 11 章会专门讲这些。

## 1.5 它适合用来做什么、不适合做什么

**适合**：

- 想做"几行代码加 LoRA"的快速微调；
- 想理解各种 PEFT 算法原理 + 工业实现对照；
- 研究新的 PEFT 算法（PEFT 仓库是很好的扩展模板）；
- 多任务部署，需要多 adapter 切换 / 合并。

**不太适合**：

- 全参微调（不需要 PEFT，直接用 Trainer）；
- 你的模型架构非常奇葩，PEFT 找不到对应 Linear 名（需要先研究 model.named_modules()）。

## 1.6 算法选择速查

读完整本书后你会知道这些选择背后的细节，这里先给一张"早期路标"：

| 你的目标 | 推荐方法 |
|---|---|
| 显存够、想又快又好 | LoRA（基础首选） |
| 显存吃紧、想训 70B | QLoRA（4bit 加载 + LoRA） |
| 想自动决定每层 rank | AdaLoRA |
| 想要比 LoRA 略好但训练量类似 | DoRA |
| 显存极度吃紧、能接受效果略差 | IA³（参数量最小） |
| 只想加 prompt，不动模型权重 | Prompt Tuning / P-Tuning v2 |

## 1.7 本书将怎么带你走完这趟旅程

PEFT 是"算法库"而非"训练框架"，本书会**深入到每个算法的实现细节**：

- **第 2-3 章**装好环境，跑一个最小 LoRA 例子；
- **第 4 章**讲清楚 `PeftConfig` / `PeftModel` / `TUNERS` 三大抽象；
- **第 5-9 章**逐个算法剖析：LoRA / QLoRA / AdaLoRA / IA³ / Prompt 系，每个算法都会贴源码 + 论文公式对照；
- **第 10 章**多 adapter 高级用法；
- **第 11 章**踩坑合集；
- **第 12 章**让你自己写一个新的 PEFT 方法 PoC（继承 BaseTuner）；
- **第 13 章**给一张 `src/peft/tuners/` 目录的走读路线图。

读完之后你应该能：拿到任何一篇 PEFT 论文，能在脑子里把它的算法映射到 PEFT 框架的扩展点，并且能动手实现。

---

下一章：第 2 章 安装与依赖 → [ch02-setup.md](ch02-setup.md)（Phase 2 完成）

返回目录：[README.md](README.md)
