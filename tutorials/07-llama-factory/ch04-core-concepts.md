# 第 4 章 核心概念：6 类 args / template / stage / data registry

> 📌 本章引用的源码路径与文件名基于 `hiyouga/LlamaFactory` · commit `01398eb18dd4`。

第 3 章你看到的那份 YAML 之所以"分成 5 个区段"，是因为 LLaMA-Factory 内部把所有配置切成了 **6 类 dataclass**，YAML 里看到的每一行都会被分发到这 6 个 args 对象里。本章先把这 6 类讲清楚，再讲三个最容易让初学者卡住的概念：**template、stage、data registry**。

## 4.1 六类 args 是什么、文件在哪

进入仓库：

```bash
ls src/llamafactory/hparams/
# data_args.py   evaluation_args.py   finetuning_args.py
# generating_args.py   model_args.py   training_args.py
# parser.py   __init__.py
```

这 6 个 dataclass 各自负责一类配置，**互不重叠**：

| Args 类 | 文件 | 管什么 | YAML 里典型字段 |
|---|---|---|---|
| `ModelArguments`     | `model_args.py`      | 选模型、tokenizer、量化、信任远程代码 | `model_name_or_path`、`trust_remote_code`、`quantization_bit` |
| `DataArguments`      | `data_args.py`       | 选数据集、模板、切块、cutoff | `dataset`、`template`、`cutoff_len`、`max_samples` |
| `FinetuningArguments`| `finetuning_args.py` | **选训练算法 + 算法专属超参** | `stage`、`finetuning_type`、`lora_rank`、`pref_beta`、`ppo_*` |
| `TrainingArguments`  | `training_args.py`   | 复用 HF Trainer 的训练循环超参 | `per_device_train_batch_size`、`learning_rate`、`bf16`、`output_dir` |
| `GeneratingArguments`| `generating_args.py` | 推理 / chat / api 时的生成参数 | `temperature`、`top_p`、`max_new_tokens` |
| `EvaluationArguments`| `evaluation_args.py` | 评测任务参数（mmlu/ceval/cmmlu 等） | `task`、`lang`、`n_shot` |

`hparams/parser.py` 里的 `get_train_args()` / `get_infer_args()` / `get_eval_args()` 是 YAML/CLI → 这 6 个对象的统一解析入口。当你看到任何"YAML 字段不识别"的报错，**第一步永远是去这 6 个文件里搜该字段名**，能立刻定位它属于哪一类、默认值是什么。

> `TrainingArguments` 是直接继承 HuggingFace `transformers.TrainingArguments` 的，因此你能用的字段集 = HF Trainer 全部字段 + LLaMA-Factory 加的几个。

## 4.2 stage：5 个训练阶段

`FinetuningArguments.stage` 这一个字段决定你跑哪个训练管线：

| `stage` 值 | 干什么 | 对应代码（`src/llamafactory/train/`） |
|---|---|---|
| `pt`  | 继续预训练 (Pre-Training)              | `train/pt/` |
| `sft` | 监督微调 (Supervised Fine-Tuning)      | `train/sft/` |
| `rm`  | 奖励模型训练 (Reward Modeling)          | `train/rm/` |
| `ppo` | PPO（在线 RL）                          | `train/ppo/` |
| `dpo` / `kto` / `orpo` / `simpo` 等 | 偏好优化（具体看 `pref_loss`）        | `train/dpo/` |

**记忆口诀**：`stage` 选大方向、`pref_loss` 选 DPO 系内部的具体算法。

## 4.3 finetuning_type：怎么"动"模型

正交于 `stage` 的第二维：选**全参 / LoRA / 冻结**：

| `finetuning_type` | 含义 |
|---|---|
| `full`   | 全参微调，更新所有权重 |
| `lora`   | LoRA 低秩微调，只更新 LoRA 矩阵（最常用） |
| `freeze` | 冻结大部分层，只放开少数 transformer block |

加上量化 `quantization_bit: 4` 就是 QLoRA。

## 4.4 template：对话格式适配器

这是 LLaMA-Factory 最有特色、也最容易被踩坑的概念。

**问题背景**：每个对话模型都有自己的 prompt 拼接格式。Llama-3 用 `<|begin_of_text|><|start_header_id|>user<|end_header_id|>...`；Qwen 用 ChatML；ChatGLM 用 `<|user|>` `<|assistant|>`；Mistral / Yi / DeepSeek / InternLM 各有各的写法。如果你用 Llama-3 的格式去训 Qwen，**模型不会报错，但会被训坏**。

**LLaMA-Factory 的解决**：在 `src/llamafactory/data/template.py` 里维护一个"模板注册表"。你在 YAML 里写 `template: qwen3_nothink`，框架就会拿对应模板去拼接对话。

```bash
# 想看支持哪些模板，grep 一下：
grep -E "^_register_template|^register_template" \
     src/llamafactory/data/template.py | head -20
```

**两条铁律**：

1. **`template` 必须和 `model_name_or_path` 匹配**：选错模板 = 训坏；
2. **chat / api / export 时也要传同一个 template**，否则推理结果会乱码或质量塌方。

## 4.5 dataset registry：data/dataset_info.json

LLaMA-Factory 不让你"指定一个 jsonl 文件路径"，而是要求你**先把数据集注册到 `data/dataset_info.json`**，然后 YAML 里用注册名引用。

注册项的最简形式（见仓库 `data/dataset_info.json`）：

```json
{
  "alpaca_en_demo": {
    "file_name": "alpaca_en_demo.json"
  }
}
```

更复杂的：

```json
{
  "glaive_toolcall_en_demo": {
    "file_name": "glaive_toolcall_en_demo.json",
    "formatting": "sharegpt",          ← alpaca 还是 sharegpt 格式
    "columns": {                       ← 列名映射
      "messages": "conversations",
      "tools": "tools"
    }
  }
}
```

**两种内置格式**：

- **alpaca**：`{"instruction": ..., "input": ..., "output": ...}` —— 单轮 SFT 数据典型形式；
- **sharegpt**：`{"conversations": [{"from": "user", "value": ...}, {"from": "assistant", "value": ...}]}` —— 多轮对话。

YAML 里 `dataset: identity,alpaca_en_demo` 这种逗号分隔写法 = 多个数据集同时喂、自动拼接。

## 4.6 stage / finetuning_type / template / dataset 的相互约束

这四个字段经常一起出错，记下面这张"必须同时改"清单：

- **换基座模型** → `template` 通常要换
- **换 `template`** → 数据集格式可能要换（多轮 vs 单轮）
- **换 `stage`** → 数据集格式 *必须* 换：sft 用 alpaca/sharegpt、dpo 用 preference 格式、rm 用 pairwise

例子（错误诊断）：你把 `examples/train_lora/qwen3_lora_dpo.yaml` 改成 SFT 但忘了换数据集 →  `dataset: dpo_en_demo` 是 preference 格式，SFT 处理不了 → 启动报错 "missing field 'output'"。

## 4.7 launcher：CLI 到底是怎么调度的

`src/llamafactory/launcher.py` 的 `launch()` 函数大致流程：

```
sys.argv[1] = command  (train / chat / webui / api / ...)
  ↓
if command == "train":
   要不要走 torchrun? (多卡 / DeepSpeed) → 是 → 用 torchrun 重新拉起一个 child
                                                否 → 直接 in-process 调 train.workflow.run_exp()
elif command == "chat":   → cli_chat
elif command == "webui":  → webui_app
elif command == "api":    → api_app
...
```

**这就是为什么有的命令需要 `FORCE_TORCHRUN=1`**：单卡时框架会跳过 torchrun，但有时即使单卡你也想用 torchrun（比如想用 DeepSpeed 单卡 ZeRO-Offload），就强制打开。

`v1/` 目录是一套新的入口（启用环境变量 `USE_V1=1`），是仓库正在向 1.0 API 演进的产物，**新功能会先在 v1 里出现**。

## 4.8 一图收尾

```
                       YAML / CLI args
                              │
              parser.py 把字段分发给 6 类 args
                              │
   ┌───────────┬───────────┬───────────┬───────────┬───────────┐
   ▼           ▼           ▼           ▼           ▼           ▼
ModelArgs   DataArgs  FinetuningArgs  TrainingArgs  GeneratingArgs  EvalArgs
   │           │           │              │
   │       template +      stage      HF Trainer
   │       dataset_info    +              超参
   │           │       finetuning_type
   ▼           ▼           ▼              ▼
 模型加载    数据加载    选 trainer    训练循环
 (HF/MS)    (data/)    (train/<stage>) (HF Trainer)
```

记住这张图，后续配置、PEFT、DeepSpeed、多模态、加速集成等高级章节都只是在某一格里加细节。

---

下一章：第 5 章 配置系统：YAML 全字段拆解 → [ch05-config-system.md](ch05-config-system.md)（Phase 3）

返回目录：[README.md](README.md)
