# TorchTitan 中文 tutorial 入门书

> 📌 **版本基线**：本书内容基于
> `pytorch/torchtitan` · `main` · commit `af33f763848b` (2026-05-25)
> 验证。详见 [../../VERSIONS.md](../../VERSIONS.md)。

> 面向：希望"只用 PyTorch 自带能力"训出大模型的工程师；想跟着官方实现学 FSDP2 + TP + PP 的人。
> 前置：PyTorch 2.x，对 FSDP 概念有印象；最好读过 Megatron 第 1 章再来。

## 本书的目标

把 TorchTitan 这份"PyTorch 官方分布式参考实现"啃下来。读完后你应该能：

- 看懂 PyTorch 官方推荐的并行写法：FSDP2 + DTensor + TP + PP；
- 看着 Llama-3 8B 的训练 loss 曲线，对应到 TorchTitan 的某次提交；
- 在自己的实验里复用它的 `train.py` 框架。

## 目录

| 章节 | 标题 | 状态 |
|---|---|---|
| 序 | 当 PyTorch 官方下场写训练框架 | ✅ |
| 第 1 章 | 项目背景与定位 | ✅ |
| 第 2 章 | 安装与依赖（nightly PyTorch） | ⏳ Phase 2 |
| 第 3 章 | 快速上手：跑通官方 Llama-3 8B 配置 | ⏳ Phase 2 |
| 第 4 章 | 核心概念：DTensor、DeviceMesh、ParallelStyle | ⏳ Phase 2 |
| 第 5 章 | FSDP2：和 FSDP1 的区别在哪 | ⏳ Phase 3 |
| 第 6 章 | TP/PP 的 PyTorch 原生实现 | ⏳ Phase 3 |
| 第 7 章 | 配置系统：toml + ArgumentParser | ⏳ Phase 3 |
| 第 8 章 | 训练循环：从 `train.py` 拆解每一步 | ⏳ Phase 3 |
| 第 9 章 | 性能优化：compile / async TP / float8 | ⏳ Phase 3 |
| 第 10 章 | Checkpoint：dcp 与 HF 转换 | ⏳ Phase 4 |
| 第 11 章 | 调试与常见错误 | ⏳ Phase 4 |
| 第 12 章 | 案例：用 TorchTitan 训自定义架构 | ⏳ Phase 4 |
| 第 13 章 | 源码导读 + PyTorch 路线图 | ⏳ Phase 4 |

📁 配套源码：`../repos/torchtitan/`
🔗 上一级：[../../index.html](../../index.html)
