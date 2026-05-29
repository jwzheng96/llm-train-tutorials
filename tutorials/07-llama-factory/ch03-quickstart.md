# 第 3 章 快速上手：跑通你的第一次 LoRA SFT

> 📌 本章命令基于 `hiyouga/LlamaFactory` · commit `01398eb18dd4`。本地源码已克隆在 `repos/llama-factory/`。

## 3.1 两种入口：YAML 还是 Web UI？

LLaMA-Factory 提供两种使用方式，**互为镜像**：

| 入口 | 命令 | 适合什么场景 |
|---|---|---|
| **YAML + CLI** | `llamafactory-cli train xxx.yaml` | 可复现、可写脚本、可上 git、生产环境 |
| **Web UI**     | `llamafactory-cli webui`            | 第一次跑、不会写 YAML、要演示给同事看 |

它们在底层调的是**完全同一份训练代码**——Web UI 只是把 YAML 的每个字段做成了网页表单。本章带你两种都跑一次。

## 3.2 路线 A：用 Web UI 跑通

```bash
# 进 LlamaFactory 目录（无论怎么装的，CLI 入口都一样）
cd /Users/zjw/Documents/LLM/train/repos/llama-factory

# 启动 Web UI（默认 7860 端口，可加 --server_port 7861 改）
llamafactory-cli webui
```

浏览器开 `http://localhost:7860/`，进入 **LLaMA Board** 界面，关键操作步骤：

1. **顶部 Lang** 选 `zh`，整个界面变中文；
2. **Model name** 选 `Qwen3-4B-Instruct-2507`（或任何你想训的）；模型源国内用户可在右上角 **Model path source** 里切到 ModelScope；
3. **Stage** 选 `Supervised Fine-Tuning`；
4. **Dataset** 勾选 `identity,alpaca_en_demo`（这两个是仓库自带的 demo 数据，无需下载）；
5. **LoRA configurations** → 把 `lora_rank` 拉到 8、`lora_target` 设为 `all`；
6. **训练参数**：默认值就行；
7. 点 **Preview command**，会输出对应的 CLI 命令（这一步非常宝贵——你能马上学到对应的 YAML 长什么样）；
8. 点 **Start** 开始训练，下方就会实时显示 loss 曲线。

预期：在一张 24 GB 显卡上，3 epoch × 1000 条样本，大约 5–10 分钟跑完，loss 从 ~2 降到 ~0.6。

## 3.3 路线 B：用 YAML + CLI 跑通

打开仓库自带的范例：

```bash
cat examples/train_lora/qwen3_lora_sft.yaml
```

这份文件就是本章最重要的"教学样本"，它的结构非常清晰，分成 5 个区段：

```yaml
### model           ← 选基座模型
model_name_or_path: Qwen/Qwen3-4B-Instruct-2507
trust_remote_code: true

### method          ← 选训练算法
stage: sft
do_train: true
finetuning_type: lora
lora_rank: 8
lora_target: all

### dataset         ← 喂什么数据
dataset: identity,alpaca_en_demo
template: qwen3_nothink
cutoff_len: 2048
max_samples: 1000
preprocessing_num_workers: 16
dataloader_num_workers: 4

### output          ← 保存到哪、日志去哪
output_dir: saves/qwen3-4b/lora/sft
logging_steps: 10
save_steps: 500
plot_loss: true
overwrite_output_dir: true
save_only_model: false
report_to: none

### train           ← 标准训练超参
per_device_train_batch_size: 1
gradient_accumulation_steps: 8
learning_rate: 1.0e-4
num_train_epochs: 3.0
lr_scheduler_type: cosine
warmup_ratio: 0.1
bf16: true
ddp_timeout: 180000000
resume_from_checkpoint: null
```

启动：

```bash
llamafactory-cli train examples/train_lora/qwen3_lora_sft.yaml
```

**就一行**，所有事情都封装在 YAML 里。

> 任何 YAML 字段都能在命令行 override：
>
> ```bash
> llamafactory-cli train examples/train_lora/qwen3_lora_sft.yaml \
>   learning_rate=2e-4 num_train_epochs=1
> ```
> 适合做超参 sweep。

## 3.4 训完之后

`output_dir`（这里是 `saves/qwen3-4b/lora/sft/`）会出现这些文件：

```
adapter_config.json            ← LoRA 配置
adapter_model.safetensors      ← LoRA 权重（增量，几十 MB）
tokenizer*                     ← tokenizer 副本（推理需要）
training_args.bin
trainer_state.json
training_loss.png              ← plot_loss=true 自动生成的曲线
```

**注意只有 LoRA 增量**，没有完整模型。如果要拿出去部署完整模型，要 merge 回基座：

```bash
llamafactory-cli export \
  model_name_or_path=Qwen/Qwen3-4B-Instruct-2507 \
  adapter_name_or_path=saves/qwen3-4b/lora/sft \
  template=qwen3_nothink \
  export_dir=merged_model
```

merged_model 目录下就是普通 HuggingFace 格式模型，可以 `transformers.AutoModelForCausalLM.from_pretrained()` 直接加载。

## 3.5 立刻试用训完的模型

在没 merge 的情况下也能 chat：

```bash
llamafactory-cli chat \
  model_name_or_path=Qwen/Qwen3-4B-Instruct-2507 \
  adapter_name_or_path=saves/qwen3-4b/lora/sft \
  template=qwen3_nothink \
  finetuning_type=lora
```

或者开 OpenAI 兼容 API：

```bash
llamafactory-cli api \
  model_name_or_path=Qwen/Qwen3-4B-Instruct-2507 \
  adapter_name_or_path=saves/qwen3-4b/lora/sft \
  template=qwen3_nothink \
  finetuning_type=lora
```

默认 `8000` 端口，curl 测试：

```bash
curl http://localhost:8000/v1/chat/completions \
  -H "Content-Type: application/json" \
  -d '{
    "model": "default",
    "messages": [{"role":"user","content":"你是谁？"}]
  }'
```

`identity` 数据集会让模型回答自己叫 LLaMA Board ——你能直接看到 LoRA 起效了。

## 3.6 把整套子命令记一下

LLaMA-Factory 用 `llamafactory-cli <command>` 的子命令风格，本章已经用到 4 个，全套见 `src/llamafactory/launcher.py` 顶部的 USAGE：

```
llamafactory-cli api       启动 OpenAI 兼容 API
llamafactory-cli chat      CLI 聊天
llamafactory-cli export    merge LoRA、导出模型
llamafactory-cli train     训练（本章重点）
llamafactory-cli webchat   Web 聊天
llamafactory-cli webui     LLaMA Board 训练 UI
llamafactory-cli env       打印环境
llamafactory-cli version   打印版本
```

可以用 `lmf` 作为 `llamafactory-cli` 的别名缩写。

## 3.7 这章给你留下什么

- 跑通了一次完整的 SFT：从 YAML → 训练 → 推理 → API 全链路；
- 知道 Web UI 只是 YAML 的可视化壳，最终都是同一份训练代码；
- 知道 8 个 CLI 子命令分别用来做什么；
- 还不需要懂 `data/dataset_info.json`、template、stage 这些抽象的细节——**第 4 章才进入概念地图**。

---

下一章：第 4 章 核心概念：6 类 args / template / stage / data registry → [ch04-core-concepts.md](ch04-core-concepts.md)

返回目录：[README.md](README.md)
