# 第 1 章 项目背景与定位

## 1.1 一句话定位

ms-swift（**S**calable lightWeight Infrastructure for **F**ine-**T**uning，又叫 Swift）是阿里巴巴达摩院魔搭社区（ModelScope）官方推出的、**主打"200+ 大模型 / 多模态模型 一站式微调与部署"的开源框架**。它的目标客户是国内开发者，尤其是已经在使用魔搭 Hub 的人——下载模型、加载数据集、训练、推理、部署，全部走魔搭一条龙。

ms-swift 在魔搭官方教程里被推荐为标准微调工具。它和 LLaMA-Factory 是中文圈最常被并列提到的两个微调框架，定位接近但侧重点不同。

## 1.2 为什么会有 ms-swift

阿里推 ModelScope 的策略是"中国版 HuggingFace"。但仅有模型下载平台不够，需要配套训练工具，于是有了 ms-swift。它的几个核心动机：

1. **打通魔搭 Hub**：HF Hub 在国内访问不稳定，魔搭需要自家平替。从 ms-swift 里下载模型，背后调用的就是 ModelScope SDK；
2. **配合自家旗舰模型 Qwen**：Qwen 系列（Qwen2、Qwen2.5、Qwen3、Qwen2-VL）需要一份"一等公民"待遇的微调框架；
3. **覆盖多模态**：除了文本，魔搭还在大力推多模态、语音、Agent，ms-swift 需要把这些都集成进来；
4. **国产化与云端集成**：阿里云 DSW、PAI、灵积、百炼这些产品都希望有 swift 作为底层训练引擎。

## 1.3 它和 LLaMA-Factory 的对比

国内用户最常问的一个问题就是"我到底应该用 LLaMA-Factory 还是 ms-swift"。它们在功能上有 80% 的重叠，但侧重点不同：

| 维度 | ms-swift | LLaMA-Factory |
|---|---|---|
| 维护方 | 阿里魔搭官方 | 个人 + 社区 |
| 模型 Hub | ModelScope 优先 | HF Hub 优先 |
| Qwen 系适配 | 第一时间 + 深度 | 同样及时但不如官方深度 |
| Web UI | 有，但更偏 CLI | Web UI 是核心入口 |
| 多模态深度 | 强（Qwen-VL 系深度集成） | 强（LLaVA / Qwen-VL 系） |
| 阿里云生态 | 一等公民 | 不深度绑定 |
| 入门难度 | 中（命令行参数多） | 低（WebUI 直观） |
| 文档 | 中英文俱全 | 中文优先 |

**经验法则**：用过 ModelScope SDK / 在阿里云做训练 / 想第一时间用最新 Qwen 优化，用 ms-swift；不在乎云平台、想 GUI 入门、做中文行业模型，用 LLaMA-Factory。

## 1.4 设计哲学：以模型为中心 + 命令行优先

ms-swift 的代码组织非常"以模型为中心"：

- 仓库里有 `swift/llm/model/` 目录，给每一种支持的模型都注册了 `ModelType`；
- 每个模型对应一份对话模板（`Template`），处理 prompt 拼接、多模态 token 占位、tool use 格式等；
- 调用入口是统一的 `swift sft` / `swift rlhf` / `swift infer` 命令行。

它**故意把 CLI 设计得很 verbose**：你会看到一条命令几十个 `--xxx`，这是为了让"所有可调项都是显式的"。这种风格对老练用户友好（可读性 + 可重现），对新手稍重。

它和 HuggingFace 生态高度兼容，但同时引入 ModelScope SDK 作为"国内访问替代路径"，这是它区别于 LLaMA-Factory 的一个具体技术差异。

## 1.5 它适合用来做什么、不适合做什么

**适合**：

- 微调 Qwen 全家桶（Qwen2.5、Qwen3、Qwen2-VL、Qwen-Audio 等），第一时间用上官方优化；
- 国内网络下做训练，希望模型与数据集都从魔搭拉；
- 多模态微调（视觉 / 语音 / Agent）；
- 阿里云 DSW / PAI 上做训练任务调度；
- 想用命令行写 reproducible 训练脚本而不是 WebUI。

**不太适合**：

- 完全 HF 生态、不想引 ModelScope 依赖；
- 想用 GUI 拖拽训练 —— LLaMA-Factory 更顺手；
- 千亿参数预训练 —— Megatron-LM / NeMo 更合适（ms-swift 支持 Megatron 集成，但主战场仍是微调）。

## 1.6 本书将怎么带你走完这趟旅程

- **第 2-3 章**装好环境、跑通第一个 `swift sft` 命令，让你从"装不上"的迷茫脱身；
- **第 4 章**讲清楚 ModelType / Template / Dataset 三大核心抽象——这是 ms-swift 和 LLaMA-Factory 在内部组织上最大的差别；
- **第 5 章**给出"完整命令行参数地图"，让你不再为找不到某个开关发愁；
- **第 6-8 章**逐个剖析 SFT、DPO/KTO/GRPO、PEFT 各算法、多模态训练；
- **第 9 章**讲怎么在 ms-swift 里集成 Megatron 后端、怎么做多机训练；
- **第 10-12 章**推理、量化、阿里云部署的实战；
- **第 13 章**给出 swift CLI 调度链的源码地图。

读完之后你应该能：在阿里云或自有环境上，从 ModelScope 下任一支持的模型，用 ms-swift 跑通微调到部署的完整流程，并能修改它支持自己的新模型。

---

下一章：第 2 章 安装与依赖 → [ch02-setup.md](ch02-setup.md)（Phase 2 完成）

返回目录：[README.md](README.md)
