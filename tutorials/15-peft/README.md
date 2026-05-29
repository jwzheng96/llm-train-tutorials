# PEFT 中文 tutorial 入门书

> 📌 **版本基线**：本书内容基于
> `huggingface/peft` · `main` · commit `a106ff4c7061` (2026-05-22)
> 验证。详见 [../../VERSIONS.md](../../VERSIONS.md)。

> 面向：所有"听过 LoRA 但没读过 PEFT 源码"的人；想理解参数高效微调算法原理与工程实现的开发者。
> 前置：transformers 用过；理解 Linear / Embedding 等 PyTorch 基本模块。

## 本书的目标

PEFT 是 HuggingFace 官方的参数高效微调算法库，**所有上层微调框架（LLaMA-Factory / Axolotl / TRL / NeMo）做 LoRA 时都在调它**。读完本书你应该能：

- 看着论文复现/选择各种 PEFT 算法（LoRA / QLoRA / AdaLoRA / IA³ / Prefix Tuning / Prompt Tuning / DoRA 等）；
- 改 PEFT 源码加入新算法；
- 理解 LoRA 在前向 / 反向 / 优化器层面的实际开销。

## 目录

| 章节 | 标题 | 状态 |
|---|---|---|
| 序 | 为什么"参数高效"成了主流 | ✅ |
| 第 1 章 | 项目背景与定位 | ✅ |
| 第 2 章 | 安装与依赖 | ⏳ Phase 2 |
| 第 3 章 | 快速上手：3 行代码给模型加 LoRA | ⏳ Phase 2 |
| 第 4 章 | 核心抽象：PeftConfig / PeftModel / TUNERS | ⏳ Phase 2 |
| 第 5 章 | LoRA 详解（含 DoRA / LoRA+ / PiSSA） | ⏳ Phase 3 |
| 第 6 章 | QLoRA：与 bitsandbytes 联动 | ⏳ Phase 3 |
| 第 7 章 | AdaLoRA：动态秩分配 | ⏳ Phase 3 |
| 第 8 章 | IA³ / LoHa / LoKr 等其他算法 | ⏳ Phase 3 |
| 第 9 章 | Prefix / Prompt / P-Tuning：基于 prompt 的方法 | ⏳ Phase 3 |
| 第 10 章 | 多 Adapter：mix / merge / swap | ⏳ Phase 4 |
| 第 11 章 | save / load / merge_and_unload 的坑 | ⏳ Phase 4 |
| 第 12 章 | 自己写一个新 PEFT 方法（PoC） | ⏳ Phase 4 |
| 第 13 章 | 源码导读：tuners/ 目录走读 | ⏳ Phase 4 |

📁 配套源码：`../repos/peft/`
🔗 上一级：[../../index.html](../../index.html)
