# Axolotl 中文 tutorial 入门书

> 📌 **版本基线**：本书内容基于
> `axolotl-ai-cloud/axolotl` · `main` · commit `ab1a0d81dc9f` (2026-05-26)
> 验证。详见 [../../VERSIONS.md](../../VERSIONS.md)。

> 面向：习惯英文社区、想用"配置即一切"风格做 Llama 系微调的工程师。
> 前置：能流利读英文 README；熟悉 YAML；理解 LoRA。

## 本书的目标

Axolotl 是英文社区主流微调框架。读完本书你应该能：

- 写一份完整的 Axolotl `config.yml` 跑 SFT / DPO；
- 理解 OpenAccess-AI 社区 / NousResearch 经典模型（Hermes、Capybara 等）背后的训练管线；
- 利用 Axolotl 的 ChatML / Alpaca / ShareGPT 数据格式自动处理能力。

## 目录

| 章节 | 标题 | 状态 |
|---|---|---|
| 序 | 为什么 Axolotl 在英文社区无处不在 | ✅ |
| 第 1 章 | 项目背景与定位 | ✅ |
| 第 2 章 | 安装：Docker / Modal / 本地 | ⏳ Phase 2 |
| 第 3 章 | 快速上手：跑一个 Llama-3 8B QLoRA | ⏳ Phase 2 |
| 第 4 章 | 配置文件结构 | ⏳ Phase 2 |
| 第 5 章 | 数据集格式与 type 字段 | ⏳ Phase 3 |
| 第 6 章 | 训练算法：SFT / DPO / ORPO / KTO | ⏳ Phase 3 |
| 第 7 章 | PEFT 集成与 8bit/4bit 量化 | ⏳ Phase 3 |
| 第 8 章 | 多 GPU：DeepSpeed / FSDP 配置 | ⏳ Phase 3 |
| 第 9 章 | 自定义 prompt 模板 | ⏳ Phase 3 |
| 第 10 章 | 实战：训一个 Hermes 风格对话模型 | ⏳ Phase 4 |
| 第 11 章 | 常见错误与社区资源 | ⏳ Phase 4 |
| 第 12 章 | 模型导出与 Inference | ⏳ Phase 4 |
| 第 13 章 | 源码导读 | ⏳ Phase 4 |

📁 配套源码：`../repos/axolotl/`
🔗 上一级：[../../index.html](../../index.html)
