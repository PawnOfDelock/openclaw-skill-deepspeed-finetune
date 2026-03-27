---
name: deepspeed-finetune
description: "Fine-tune large language models using DeepSpeed on local or remote GPUs."
metadata:
  openclaw:
    requires:
      bins:
        - python3
        - deepspeed
    emoji: "⚡"
    homepage: https://github.com/PawnOfDelock/openclaw-skill-deepspeed-finetune
    version: 1.1.0
---

# DeepSpeed Fine-tuning Skill

This skill enables OpenClaw to perform efficient model fine-tuning using DeepSpeed with various optimization strategies.

## Prerequisites

- Python 3.8+
- GPU(s) or accelerator(s) with DeepSpeed-supported backend (CUDA, ROCm, Intel XPU, etc.)
- DeepSpeed: `pip install deepspeed`
- Transformers, Datasets, PEFT (for LoRA support)
- sshpass: `sudo apt-get install sshpass` (for remote training)

## Remote Training

**When training must run on a remote GPU server, use async mode — never block the main process.**

### Security Model

密码和口令通过 **环境变量** 传入子进程，**从不写入任何本地文件**。首次连接后建立 SSH ControlMaster socket，后续所有操作复用已认证通道，不再需要密码。

支持配置 SSH 密钥认证来彻底消除密码传输（见下方"SSH 密钥认证配置"流程）。

### Agent 操作指南（重要！）

**你（agent）在处理远程训练时，必须遵循以下流程：**

#### Step 0: 询问进度汇报偏好（远程训练必问）

**在开始任何远程训练操作之前**，必须询问用户希望如何接收进度更新：

> 在开始之前确认一下：你希望我每完成一步操作都向你汇报状态吗？
>
> 比如"正在连接远程机器…"、"依赖安装完成…"、"训练已启动…"这样。
>
> - **实时汇报**：每一步都告诉你，你能随时知道进展
> - **关键节点汇报**：只在重要节点（连接成功、训练开始、训练完成/出错）通知你
> - **完成后汇报**：只在全部完成或出错时才通知你，中间安静跑

根据用户选择，在整个远程训练流程中遵循对应的汇报策略。

#### 🔴 关键规则：所有远程操作必须通过 subagent 执行

**所有远程操作（连接、安装依赖、启动训练、检查状态）都不得在主 agent 中直接执行，必须通过 `sessions_spawn` 分派给 subagent。**

**原因**：SSH 远程操作可能耗时很长（安装依赖几分钟到几十分钟），直接 `exec` 会阻塞主 agent，用户在 channel 看到转圈圈无任何反馈。`sessions_spawn` 是 OpenClaw 框架级异步机制——主 agent spawn 后立即恢复控制权，可以继续与用户交互；subagent 在后台完成工作后自动 push 结果回来。

**操作模式：**

1. 主 agent 用 `sessions_spawn` 创建 subagent，task 中描述要执行的远程操作
2. 主 agent **立即向用户发送消息**告知任务已启动
3. 主 agent 用 `sessions_yield` 释放控制权，等待 subagent 完成
4. subagent 完成后自动通知主 agent，主 agent 将结果转达给用户
5. 主 agent 继续下一步操作（如有）

**示例流程：**

```
# 1. 主 agent spawn subagent 执行远程操作
sessions_spawn(
  task="连接远程服务器并安装依赖。执行命令：
    REMOTE_SSH_PASSWORD=xxx python3 scripts/remote_train.py install-deps --packages 'torch deepspeed transformers peft'
    安装完成后运行 dep-status 确认结果，返回安装是否成功及日志摘要。",
  label="install-deps",
  mode="run"
)

# 2. 主 agent 立即告诉用户（不等待 subagent）
message(action=send, text="📦 已启动后台任务安装依赖，完成后会自动通知你。")

# 3. 等待 subagent 完成
sessions_yield()

# 4. 收到 subagent 结果后，转达给用户
message(action=send, text="✅ 依赖安装完成！torch、deepspeed、transformers、peft 均已就绪。")
```

**多步骤场景**（安装依赖 → 启动训练 → 监控）：

```
# Step 1: spawn subagent 安装依赖
sessions_spawn(task="远程安装依赖...", label="step1-install")
message(action=send, text="📦 第1步：安装依赖中...")
sessions_yield()
# → 收到结果后

# Step 2: spawn subagent 启动训练
sessions_spawn(task="远程启动训练...", label="step2-launch")
message(action=send, text="🚀 第2步：启动训练中...")
sessions_yield()
# → 收到结果后

# Step 3: spawn subagent 检查初始状态
sessions_spawn(task="检查训练状态...", label="step3-status")
sessions_yield()
# → 汇报结果
```

**⚠️ 绝对禁止**：在主 agent 中直接 `exec` 执行远程 SSH 命令（remote_train.py 的任何子命令）。这会导致阻塞，用户看到转圈圈。

#### Step 1: 获取密码并验证连接

当用户提供远程机器的密码时，**spawn subagent** 去验证连接，不要在主 agent 中直接 exec：

**spawn subagent 去验证连接**：
```
sessions_spawn(
  task="验证远程连接并执行后续操作。
    执行命令（通过 env 传入密码，不要写入文件）：
    exec(command='python3 scripts/remote_train.py check-connection', env={'REMOTE_SSH_PASSWORD': 'xxx'})
    返回连接结果。",
  label="connect-check",
  mode="run"
)
```

#### Step 2: 连接成功后，询问是否配置密钥认证

连接成功后，向用户展示以下话术（使用你的自然语言风格，不要照搬）：

> ✅ 已成功连接到远程机器。
>
> 接下来我建议配置 SSH 密钥认证，以后就不需要再输密码了。
>
> 原理是这样的：我会在本地生成一对钥匙——**私钥**和**公钥**。可以理解为一把锁和一把开锁的钥匙：
>
> - **公钥（锁）** → 装到远程机器上，谁都能看到，但只有配对的钥匙才能开
> - **私钥（钥匙）** → 留在本地，永远不离开这台服务器，这才是真正用来开门的
>
> 所以公钥放在远程机器上是安全的，没有私钥它就是一块废铁。
>
> 但在配置之前，需要确认一件事：
>
> **这台运行我的服务器是你独占使用的吗？**（只有你能登录）
>
> - **是** → 私钥不设口令，以后连接全自动，最省心
> - **否 / 不确定** → 建议给私钥设一道口令。连接时需要输入一次口令来解锁私钥，稍微麻烦一点，但即使别人拿到了私钥文件，没有口令也用不了

#### Step 3: 根据用户选择配置密钥

- 如果用户选择**独占环境**：
  ```
  exec(
    command="python3 scripts/remote_train.py setup-keys --host root@... --port 37474",
    env={"REMOTE_SSH_PASSWORD": "密码"}
  )
  ```

- 如果用户选择**非独占环境**，用户指定口令后：
  ```
  exec(
    command="python3 scripts/remote_train.py setup-keys --host root@... --port 37474 --use-passphrase",
    env={"REMOTE_SSH_PASSWORD": "密码", "REMOTE_SSH_KEY_PASSPHRASE": "用户指定的口令"}
  )
  ```

- 如果用户**跳过**密钥配置：继续使用当前密码连接，后续操作仍需通过环境变量传入密码。

#### 后续连接（密钥已配置场景）

- **无口令密钥**：直接连接，不需要任何环境变量
  ```
  exec(command="python3 scripts/remote_train.py status")
  ```

- **有口令密钥**：通过 `REMOTE_SSH_KEY_PASSPHRASE` 环境变量传入口令，由脚本通过 SSH_ASKPASS 自动解锁私钥
  ```
  exec(
    command="python3 scripts/remote_train.py launch --host root@... --port 37474 --script train.py",
    env={"REMOTE_SSH_KEY_PASSPHRASE": "用户指定的口令"}
  )
  ```
  注意：ControlMaster 建立后会复用连接，只有首次或 socket 断开时才需要传口令

### Commands

```bash
# 1. Launch remote training (password via env var)
REMOTE_SSH_PASSWORD=xxx python3 scripts/remote_train.py launch \
  --host root@connect.example.com \
  --port 37474 \
  --script train_qwen25_0.5b.py \
  --log train_log.txt

# 2. Install dependencies in background (non-blocking!)
python3 scripts/remote_train.py install-deps \
  --packages "torch deepspeed transformers peft datasets accelerate"

# or install from requirements file
python3 scripts/remote_train.py install-deps \
  --requirements /root/requirements.txt

# 3. Check dependency installation progress
python3 scripts/remote_train.py dep-status [--tail-lines 20]

# 4. Check training status (reuses ControlMaster, no password needed)
python3 scripts/remote_train.py status --tail-lines 20

# 5. Get more logs
python3 scripts/remote_train.py logs --tail-lines 100

# 6. Run a quick command on remote (for checks like nvidia-smi, free -h)
python3 scripts/remote_train.py remote-exec "nvidia-smi"

# 7. Stop if needed
python3 scripts/remote_train.py stop

# 8. Setup SSH key authentication
REMOTE_SSH_PASSWORD=xxx python3 scripts/remote_train.py setup-keys \
  --host root@connect.example.com \
  --port 37474 \
  [--use-passphrase]  # 从 REMOTE_SSH_KEY_PASSPHRASE 环境变量读取

# 9. Check connection status
python3 scripts/remote_train.py check-connection
```

### Log Format Requirements

Training scripts must:
- Use `python3 -u` (unbuffered output)
- Redirect output to log file (`> train_log.txt 2>&1`)
- Include parseable loss/epoch info (e.g., HF Trainer JSON log format)

### ⚠️ Security Notes

- **Host Key Verification**: SSH connections use `StrictHostKeyChecking=no`, which skips host key verification. This is necessary for automated password-based connections (sshpass doesn't support interactive host key prompts), but exposes the connection to potential man-in-the-middle attacks. **Mitigation**: After initial setup, configure SSH key authentication and run `ssh-keyscan <host> >> ~/.ssh/known_hosts` to permanently trust the host key. Subsequent connections via ControlMaster will use the saved host key.
- **密码/口令**: 仅通过环境变量传入子进程，从不写入任何文件
- **Session 文件**: `.remote_train_session.json` 只存 host/port/pid/log 等非敏感信息
- **SSH ControlMaster socket**: 存储在系统临时目录，建议定期清理（`rm -rf /tmp/deepspeed_remote_ssh/`）

### Session Management

`remote_train.py launch` creates `.remote_train_session.json` locally with **non-sensitive** connection info only (host, port, pid, log path). **No passwords or passphrases are ever written to this file.**

Subsequent `status`, `logs`, `stop` commands auto-read this file and reuse the ControlMaster socket — no need to repeat connection args or provide passwords.

## Core Capabilities

### 0. Plan Selection Workflow (Important!)

**Never auto-select a plan.** You must list viable options based on user hardware and requirements, and let the user decide.

#### Step 1: Gather Information

Confirm the following with the user:
- **Target model**: Model name and parameter count (e.g., Qwen2.5-7B)
- **Hardware environment**:
  - GPU VRAM × count (e.g., "single 24GB GPU")
  - CPU core count
  - RAM size
  - Free disk space
  - NVMe SSD availability (affects ZeRO NVMe offload)
- **Training goal**: Full fine-tuning or parameter-efficient? Dataset size? Expected quality?
- **Budget/time constraints**: Acceptable training duration?

If the user only provides an SSH or remote machine address, connect first and auto-detect hardware (`nvidia-smi`, `free -h`, `df -h`, `nproc`).

#### Step 2: Evaluate Feasibility

Estimate VRAM requirements based on model size (bf16):

| Params | Model Weights (bf16) | + Adam Optimizer + Gradients |
|--------|---------------------|----------------------------|
| 0.5B | ~1 GB | ~5 GB |
| 1.5B | ~3 GB | ~15 GB |
| 3B | ~6 GB | ~30 GB |
| 7B | ~14 GB | ~70 GB |
| 14B | ~28 GB | ~140 GB |
| 32B | ~64 GB | ~320 GB |
| 72B | ~144 GB | ~720 GB |

**Breakdown**: Adam optimizer stores 2 fp32 state tensors (momentum + variance) = 8 bytes/param. Gradients = 2 bytes/param (bf16). Total ≈ 10 bytes/param (5× model weight size).

**Activation memory**: Depends on sequence length and batch size, not model params alone.
- Formula: `activation ≈ 34 × seq_len × hidden_size × batch_size × bytes_per_element`
- Example: 7B model (hidden=4096), seq_len=2048, batch_size=4, bf16 → ~1.5 GB per layer; ~60 GB total (can dominate VRAM)
- Gradient checkpointing reduces this by ~80% (recomputes instead of storing), but adds ~20% compute overhead
- **Rule of thumb**: if seq_len × batch_size > 8192, activation memory likely exceeds model weights

**LoRA/QLoRA**: VRAM depends on rank, target modules, and layer dimensions — not directly proportional to total model params. See `references/lora_guide.md` for LoRA-specific memory estimation.

#### Step 2.5: Activation Checkpointing (Critical for VRAM)

If VRAM is tight, activation checkpointing is the most impactful knob to turn — it can reduce activation memory by ~80%.

**How it works**: Instead of storing all intermediate activations for backprop, only save checkpoints at select layers. Remaining activations are recomputed during backward pass. Trades compute for memory.

**Two ways to enable:**

1. **HF Trainer flag** (simplest, works out of the box):
```bash
python scripts/ds_train.py --gradient_checkpointing ...
```

2. **DeepSpeed config** (fine-grained control):
```json
{
  "activation_checkpointing": {
    "partition_activations": true,
    "cpu_checkpointing": true,
    "contiguous_memory_optimization": true,
    "number_checkpoints": 4
  }
}
```

| Option | Effect | When to use |
|--------|--------|-------------|
| `partition_activations` | Shard checkpoints across model-parallel GPUs | Multi-GPU with model parallelism |
| `cpu_checkpointing` | Store checkpoints in CPU RAM instead of GPU | GPU memory very tight |
| `contiguous_memory_optimization` | Reduce memory fragmentation | Large models, many checkpoints |
| `number_checkpoints` | Control checkpoint frequency (fewer = less VRAM, more compute) | Tune based on VRAM budget |

**Recommendation**: Always consider activation checkpointing when total VRAM estimate (weights + optimizer + activation) exceeds available GPU memory. The ~20% compute overhead is almost always worth the VRAM savings.

#### Step 3: List Options

Based on the VRAM assessment, list all viable approaches. Example:

```
Based on your hardware (single 24GB GPU, 64GB RAM, 500GB disk),
Qwen2.5-7B has these training options:

Option A: LoRA Fine-tuning (Recommended)
  - VRAM needed: ~22 GB
  - Speed: Fast
  - Quality: Good for instruction alignment, style adaptation
  - Trainable params: ~20M (0.4% of total)

Option B: QLoRA Fine-tuning (Saves VRAM)
  - VRAM needed: ~12 GB
  - Speed: Medium (quantization/dequantization overhead)
  - Quality: Slightly below LoRA, but gap is small

Option C: Full Fine-tuning (Not feasible)
  - VRAM needed: ~56 GB (exceeds 24GB)
  - Requires ZeRO-2 + CPU offload, or larger GPU

Which option do you prefer?
```

#### Step 4: Hardware Insufficient? Make Recommendations

If no plan is viable on current hardware, recommend specs using generic hardware metrics (no brand names):

```
You want to fully fine-tune a 7B model, but current hardware (single 24GB GPU) is insufficient.
Recommended hardware specs:

Minimum:
  - GPU: single 80GB VRAM
  - CPU: 16+ cores
  - RAM: 128 GB+
  - Disk: 200 GB+ free space

Recommended:
  - GPU: 2× 80GB VRAM (ZeRO-2 doubles training speed)
  - CPU: 32+ cores
  - RAM: 256 GB+
  - Disk: 500 GB+ free space

Alternatively, use LoRA — 24GB VRAM is sufficient for 7B models.
```

#### Key Principles

- **Never auto-select and start training** — always list options and wait for user confirmation
- **Recommend but don't decide** — say "I recommend Option A because..." but let the user choose
- **Use generic hardware metrics** — VRAM in GB, GPU count, CPU cores, RAM in GB, disk in GB. No brand names.
- **Leave VRAM headroom** — recommend at least 20% buffer to avoid OOM
- **If user picks an infeasible option, warn them clearly** rather than silently switching

### 1. Training Configuration

Generate DeepSpeed ZeRO configurations:

```python
from scripts.generate_ds_config import generate_zero_config

# ZeRO Stage 2 with optimizer offloading
config = generate_zero_config(
    zero_stage=2,
    offload_optimizer=True,
    offload_device="nvme",
    nvme_path="/local_nvme"
)
```

### 2. Training Launch

Use the training launcher script:

```bash
python scripts/ds_train.py \
  --model_name_or_path meta-llama/Llama-2-7b-hf \
  --dataset_path data/my_dataset \
  --output_dir ./outputs \
  --deepspeed assets/ds_config_zero2.json \
  --num_train_epochs 3 \
  --per_device_train_batch_size 4 \
  --learning_rate 2e-5 \
  --lora_r 16 \
  --lora_alpha 32
```

### 3. LoRA/QLoRA Integration

For parameter-efficient fine-tuning:

```python
# LoRA config is auto-generated based on arguments
peft_config = {
    "peft_type": "LORA",
    "r": 16,
    "lora_alpha": 32,
    "target_modules": ["q_proj", "v_proj", "k_proj", "o_proj"],
    "lora_dropout": 0.05,
    "bias": "none",
    "task_type": "CAUSAL_LM"
}
```

### 4. Multi-GPU Training

Use the `deepspeed` launcher for multi-GPU training (recommended over `torchrun`):

```bash
# Multi-GPU on single node
deepspeed --num_gpus=4 scripts/ds_train.py \
  --model_name_or_path meta-llama/Llama-2-7b-hf \
  --deepspeed assets/ds_config_zero3.json \
  ...

# Multi-node
deepspeed --hostfile hosts.txt scripts/ds_train.py \
  --model_name_or_path meta-llama/Llama-2-7b-hf \
  --deepspeed assets/ds_config_zero3.json \
  ...
```

### 5. Training Monitoring

Monitor training progress:

```python
from scripts.monitor_training import TrainingMonitor

monitor = TrainingMonitor(log_dir="./outputs")
monitor.plot_loss()
monitor.get_latest_checkpoint()
```

### 6. Early Stopping

Automatically monitors eval loss and stops training early when there's no improvement across consecutive evaluations, then loads the best checkpoint.

**Parameters:**
- `--early_stopping_patience` — How many consecutive evals without improvement to tolerate. Set to 0 to disable (default). Recommended: 3-10.
- `--early_stopping_threshold` — Minimum eval loss improvement to count as an improvement. Default 0.0 (any decrease counts).

**Example:**

```bash
python scripts/ds_train.py \
  --model_name_or_path Qwen/Qwen2.5-0.5B \
  --dataset_path tatsu-lab/alpaca \
  --use_peft True \
  --early_stopping_patience 5 \
  --early_stopping_threshold 0.001 \
  --eval_strategy steps \
  --eval_steps 100 \
  --num_train_epochs 3 \
  ...
```

**Auto-configuration:** When `early_stopping_patience > 0`, the script automatically:
1. Enables `load_best_model_at_end=True`
2. Sets `metric_for_best_model=eval_loss`, `greater_is_better=False`
3. Aligns `save_strategy` with `eval_strategy` (synced saving is needed to restore best checkpoint)

**Notes:**
- Must also set `eval_strategy` (e.g., `steps` + `eval_steps`), otherwise early stopping won't work
- Don't set `patience` too low (<3) — early training fluctuations may cause premature stopping
- For LoRA fine-tuning, `patience=5` with `eval_steps=100` typically works well

## Troubleshooting

### OOM Errors
- Reduce batch size or increase gradient accumulation steps
- Enable gradient checkpointing: `--gradient_checkpointing`
- Use ZeRO-3 with CPU/NVMe offloading
- Reduce LoRA rank: `--lora_r 8`
- → See [references/troubleshooting.md](references/troubleshooting.md) for detailed solutions

### Slow Training
- Ensure bf16/fp16 is enabled
- Check GPU utilization with `nvidia-smi`
- Use FlashAttention if available
- Optimize data loading with `--dataloader_num_workers`
- → See [references/troubleshooting.md](references/troubleshooting.md) for detailed solutions

### Checkpoint Issues
- Use `--save_strategy steps` with `--save_steps`
- Enable `--save_total_limit` to cap checkpoint count
- For ZeRO-3, use `--zero3_save_16bit_model` to save FP16 weights
- → See [references/troubleshooting.md](references/troubleshooting.md) for detailed solutions

### MPI Errors (multi-GPU only)
- Single-GPU training does **not** need MPI
- If you see MPI errors on single GPU, use `python3` directly instead of `deepspeed` launcher
- → See [references/troubleshooting.md](references/troubleshooting.md#mpi-errors) for full MPI debugging guide

### Single-GPU Strategy
- → See [references/single_gpu_strategy.md](references/single_gpu_strategy.md) for strategy selection, CPU/NVMe offload examples, and decision principles

## References

- **[Quick Start Guide](references/quick_start.md)** — Common training patterns and full examples
- **[DeepSpeed Guide](references/deepspeed_guide.md)** — DeepSpeed documentation and configuration reference
- **[LoRA/PEFT Best Practices](references/lora_guide.md)** — LoRA/QLoRA parameter tuning guide
- **[ZeRO Optimization Guide](references/zero_optimization.md)** — ZeRO stage comparison and optimization tips
- **[Single-GPU Strategy](references/single_gpu_strategy.md)** — Strategy selection for single-GPU training
- **[Troubleshooting](references/troubleshooting.md)** — Common errors and solutions (OOM, NaN loss, MPI, NCCL, etc.)
