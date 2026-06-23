# DFlash Hidden State Data Generation

本文记录 `scripts/speculative/generate_dflash_data.sh` 的使用方式，以及长 system prompt 数据在生成 DFlash hidden state 时需要注意的截断、磁盘和有效标签问题。

## 背景

DFlash/DFlare 离线训练分两步：

1. 用 target model 对 SFT 数据做前向，保存每条样本的 target hidden states。
2. 离线 draft 训练直接读取这些 `.ckpt`，不再每个 step 重复前向 target model。

每个 `.ckpt` 包含：

```text
input_ids
attention_mask
loss_mask
hidden_states
```

其中 `hidden_states` 的 shape 通常是 `[1, seq_len, hidden_dim * num_target_layers]`。以当前 Qwen3.6 35B DFlash 配置为例，`seq_len=3072`、拼接 hidden size 为 `10240`，单条 hidden states 约：

```text
3072 * 10240 * 2 bytes ~= 60 MB
```

所以数据量会很快放大：

```text
500 条   ~= 30 GB
2000 条  ~= 120 GB
26273 条 ~= 1.5 TB
```

实际大小会随 `MODEL_MAX_LENGTH`、target layer 数量和序列长度变化。

## 推荐命令

小规模验证：

```shell
cd /mlx_devbox/users/jinyibo.kim/playground/AngelSlim

SAMPLE_NUM=500 \
OUTPUT_DIR=/mlx_devbox/users/jinyibo.kim/playground/dflash_train_output_sft_500 \
bash scripts/speculative/generate_dflash_data.sh 4 flex_attention
```

完整参数示例：

```shell
cd /mlx_devbox/users/jinyibo.kim/playground/AngelSlim

TARGET_MODEL_PATH=/path/to/target_model \
TRAIN_DATA_PATH=/path/to/sft_dataset.jsonl \
OUTPUT_DIR=/path/to/dflash_train_output_sft \
DRAFT_CONFIG_PATH=./configs/qwen3d6_dflash.json \
SAMPLE_NUM=2000 \
MODEL_MAX_LENGTH=8192 \
TRUNCATION_SIDE=right \
bash scripts/speculative/generate_dflash_data.sh 4 flex_attention
```

脚本主要环境变量：

```text
TARGET_MODEL_PATH              target model 路径
TRAIN_DATA_PATH                SFT JSONL 数据路径
OUTPUT_DIR                     .ckpt 输出目录
DRAFT_CONFIG_PATH              DFlash draft config
SAMPLE_NUM                     采样条数；为空表示不截断样本数
MODEL_MAX_LENGTH               tokenizer 最大长度，默认 3072
TRUNCATION_SIDE                tokenizer 截断方向，默认 right
TARGET_ATTN_IMPLEMENTATION     target model attention，默认 sdpa
TARGET_DEVICE_MAP              target model device_map，默认 auto
SHARD_SIZE                     每个 shard 子目录保存多少条样本
```

## 长 System Prompt 的截断问题

当前 `sft_dataset.jsonl` 的 system prompt 很长，且在每条样本中高度重复。这会带来两个问题：

1. 大量 token 是重复 prompt，保存 hidden state 时会占用大量磁盘。
2. 如果 `MODEL_MAX_LENGTH` 太短，截断方向会决定是否保留 assistant 标签。

右截断 `TRUNCATION_SIDE=right` 的特点：

```text
保留序列开头，system prompt 最完整。
如果 system prompt 和前几轮 user 内容过长，尾部 assistant/COT/response 会被截掉。
一旦 assistant 内容被截掉，loss_mask 可能变成 0，样本会被 DFlash 的 min_loss_tokens 过滤。
```

左截断 `TRUNCATION_SIDE=left` 的特点：

```text
保留序列尾部，通常能保住最后几轮 assistant/COT/response。
更容易得到非 0 loss_mask。
但 system prompt 可能不完整，尤其是长角色设定会被截掉。
```

在这份数据上做过一次验证：

```text
MODEL_MAX_LENGTH=3072 + right truncation:
  Dataset size: 0
  原因是 assistant 标签被截掉，loss_mask 为 0 后被过滤。

MODEL_MAX_LENGTH=3072 + left truncation:
  Dataset size: 2000
  可以正常生成 ckpt，但 system prompt 不完整。
```

因此，如果希望尽可能保留完整 system prompt，建议优先使用右截断，但必须配合下面至少一种策略。

## 数据处理建议

### 方案 A：提高 MODEL_MAX_LENGTH

如果显存、时间和磁盘允许，直接提高长度是最接近原始数据分布的做法：

```shell
MODEL_MAX_LENGTH=8192 TRUNCATION_SIDE=right SAMPLE_NUM=500 \
bash scripts/speculative/generate_dflash_data.sh 4 flex_attention
```

注意：磁盘占用近似随 `MODEL_MAX_LENGTH` 线性增长。`8192` token 的单条 ckpt 可能超过 `160MB`。

### 方案 B：压缩重复 System Prompt

如果线上推理实际不会携带完整超长 system prompt，建议先把重复 system prompt 压缩成更短版本，再生成 hidden states。这样右截断可以同时保留 system 约束和 assistant 标签。

这通常是更实用的方案，因为 draft 训练主要学习 target 的局部分布和 speculative token 预测，重复的超长 system prompt 对每条样本都存一份 hidden state，性价比很低。

### 方案 C：构造“完整 System + 尾部对话”的训练样本

如果线上确实需要完整 system prompt，但单条多轮对话太长，可以预处理为：

```text
完整 system prompt + 最近 N 轮 user/assistant
```

这样右截断下更容易保留 system prompt 和最后的 COT/response 标签。这个方案通常比纯左截断更符合“system prompt 完整”的诉求。

### 方案 D：先小样本验证 loss_mask

每次换数据、长度或截断策略后，先跑小样本：

```shell
SAMPLE_NUM=100 MODEL_MAX_LENGTH=3072 TRUNCATION_SIDE=right \
bash scripts/speculative/generate_dflash_data.sh 4 flex_attention
```

然后检查：

```shell
python - <<'PY'
from pathlib import Path
import torch

paths = sorted(Path("/path/to/output").rglob("*.ckpt"))
print("count:", len(paths))
for p in paths[:3]:
    data = torch.load(p, map_location="cpu")
    print(p.name)
    print("input_ids:", tuple(data["input_ids"].shape))
    print("hidden_states:", tuple(data["hidden_states"].shape), data["hidden_states"].dtype)
    print("loss_sum:", int(data["loss_mask"].sum()))
PY
```

如果 `count=0` 或 `loss_sum=0`，说明当前截断策略没有保留有效 assistant 标签。

## 当前建议

对这份 `sft_dataset.jsonl`，更稳妥的路线是：

1. 先保留 `TRUNCATION_SIDE=right`，因为 system prompt 对角色约束很重要。
2. 不要直接全量生成，先用 `SAMPLE_NUM=100` 或 `500` 做验证。
3. 尝试提高 `MODEL_MAX_LENGTH`，观察 `Dataset size` 和单条 ckpt 大小。
4. 如果磁盘压力过大，优先做数据预处理：压缩重复 system prompt，或构造“完整 system + 最近 N 轮对话”的样本。

对于当前磁盘容量，不建议直接生成 2000 条 `seq_len=3072` 以上的数据；实际验证中 3072 token 单条约 `60MB`，2000 条预计约 `120GB`。
