#!/bin/bash

# ==========================================================================
# AngelSlim DFlare Offline Training — Fully Aligned Configuration
# ==========================================================================
#
# Trains a DFlare draft model from pre-computed hidden-state .ckpt files.
# DFlare is the enhanced DFlash variant with separate context/noise k/v
# projections and learnable per-layer fusion weights. Training-side logic
# is identical to DFlash, so this script reuses tools/train_dflash_offline.py
# and selects DFlare via --draft_arch.
#
# Prerequisite: run scripts/speculative/generate_dflash_data.sh with a
# DFlare-compatible draft config first to produce the .ckpt files at
# $TRAIN_HIDDEN_PATH. Specifically the .ckpt's hidden_states must contain
# the SAME number of target layers that the DFlare config expects (i.e.
# len(dflash_config.target_layer_ids) in qwen3_dflare.json).
#
# Enables all AngelSlim DFlash alignment features (same as the online entry,
# minus the on-the-fly target-model forward):
#
#   - block_size: 16, num_anchors: 512.
#   - batch_size: 2, lr: 6e-4, cosine schedule, warmup_ratio: 0.04.
#   - max_length: 3072.
#   - dataloader_drop_last=True (avoids FSDP shape mismatches on the
#     trailing batch).
#   - FP32 master weights optimizer (fp32 accumulation + fp32 grad clip;
#     only the final copy-back introduces bf16 quantization).
#   - FSDP shard_grad_op + auto_wrap (with configs/fsdp_config.json:
#     NO_WRAP, use_orig_params=True).
#   - loss_decay_gamma: 7 (fixed by default; pass --gamma_warmup to enable
#     per-epoch increment via --gamma_warmup_step).
#
# Usage:
#   bash scripts/speculative/run_dflare_offline.sh [NUM_GPUS] [ATTENTION_BACKEND]
#
# ==========================================================================

set -euo pipefail

SCRIPT_DIR=$( cd -- "$( dirname -- "${BASH_SOURCE[0]}" )" &> /dev/null && pwd )
ROOT_DIR=$(dirname $(dirname $SCRIPT_DIR))

# Use local source code instead of installed site-packages
export PYTHONPATH=$ROOT_DIR:${PYTHONPATH:-}

NUM_GPUS=${1:-8}
ATTENTION_BACKEND=${2:-flex_attention}
PER_DEVICE_TRAIN_BATCH_SIZE=${PER_DEVICE_TRAIN_BATCH_SIZE:-1}
NUM_ANCHORS=${NUM_ANCHORS:-64}
LOGGING_STEPS=${LOGGING_STEPS:-1}

# ==========================================================================
# Paths — set these before running (left empty by default for portability)
# ==========================================================================
TARGET_MODEL_PATH=${TARGET_MODEL_PATH:-"/mlx_devbox/users/jinyibo.kim/playground/models/qwen3d5_35b_a3b"}
DRAFT_CONFIG_PATH=${DRAFT_CONFIG_PATH:-"${ROOT_DIR}/configs/qwen3d6_dflash.json"}
DRAFT_INIT_MODEL_PATH=${DRAFT_INIT_MODEL_PATH:-"/mlx_devbox/users/jinyibo.kim/playground/models/dflash/Qwen3.6-35B-A3B-DFlash"}
TRAIN_HIDDEN_PATH=${TRAIN_HIDDEN_PATH:-"/mlx_devbox/users/jinyibo.kim/playground/dflash_train_output/shard_00000/"}
EVAL_HIDDEN_PATH=${EVAL_HIDDEN_PATH:-""}
OUTPUT_DIR=${OUTPUT_DIR:-"${ROOT_DIR}/outputs/qwen3d6-35b-dflare-offline-dflash-init-matplotlib"}

if [ -z "$TARGET_MODEL_PATH" ]; then
    echo "[ERROR] TARGET_MODEL_PATH is empty. Export it to your local Qwen3 (or other) HF model dir."
    exit 1
fi
if [ -z "$TRAIN_HIDDEN_PATH" ]; then
    echo "[ERROR] TRAIN_HIDDEN_PATH is empty. Set it to the directory holding "
    echo "        pre-computed .ckpt files (output of generate_dflash_data.sh"
    echo "        run with a DFlare-compatible draft config so target_layer_ids match)."
    exit 1
fi

# ==========================================================================
# torch.compile / inductor kernel cache
# ==========================================================================
export TMPDIR=${TMPDIR:-/tmp/angelslim_${USER:-user}}
mkdir -p "$TMPDIR"
export TRITON_CACHE_DIR=${TRITON_CACHE_DIR:-${TMPDIR}/triton_cache}
export TORCHINDUCTOR_CACHE_DIR=${TORCHINDUCTOR_CACHE_DIR:-${TMPDIR}/compiled_kernels}
export MPLCONFIGDIR=${MPLCONFIGDIR:-${TMPDIR}/matplotlib}
mkdir -p "$TRITON_CACHE_DIR" "$TORCHINDUCTOR_CACHE_DIR" "$MPLCONFIGDIR"
export PYTORCH_CUDA_ALLOC_CONF=${PYTORCH_CUDA_ALLOC_CONF:-expandable_segments:True}

# ==========================================================================
# WandB configuration
# ==========================================================================
export WANDB_PROJECT=${WANDB_PROJECT:-"angelslim-qwen3d6-35b-dflare"}
WANDB_RUN_NAME=${WANDB_RUN_NAME:-"angelslim-qwen3d6-35b-dflare-offline-fp32master"}

# ==========================================================================
# Multi-node configuration (optional)
# ==========================================================================
NNODES=${NNODES:-1}
NODE_RANK=${NODE_RANK:-0}
MASTER_ADDR=${MASTER_ADDR:-"localhost"}
MASTER_PORT=${MASTER_PORT:-12347}

if [ "$NNODES" -gt 1 ]; then
    DISTRIBUTED_ARGS="--nproc_per_node $NUM_GPUS --nnodes=$NNODES --node_rank=$NODE_RANK --master_addr=$MASTER_ADDR --master_port=$MASTER_PORT"
    echo "[INFO] Multi-node training: nnodes=$NNODES, node_rank=$NODE_RANK, master=$MASTER_ADDR:$MASTER_PORT"
else
    DISTRIBUTED_ARGS="--standalone --nproc_per_node $NUM_GPUS"
    echo "[INFO] Single-node training: $NUM_GPUS GPUs"
fi

# ==========================================================================
# NCCL multi-node communication (for H20 + RoCE 400Gbps); harmless on single node
# ==========================================================================
if [ "$NNODES" -gt 1 ]; then
    export NCCL_IB_DISABLE=0
    export NCCL_SOCKET_IFNAME=bond1
    export NCCL_IB_HCA=mlx5_bond_1,mlx5_bond_2,mlx5_bond_3,mlx5_bond_4,mlx5_bond_5,mlx5_bond_6,mlx5_bond_7,mlx5_bond_8
    export NCCL_IB_GID_INDEX=3
    export NCCL_IB_TIMEOUT=23
    export NCCL_IB_RETRY_CNT=7
    export NCCL_NET_GDR_LEVEL=2
    export NCCL_IB_QPS_PER_CONNECTION=4
    export NCCL_CROSS_NIC=1
    export NCCL_ALGO=Ring
    export NCCL_PROTO=Simple
    export NCCL_DEBUG=${NCCL_DEBUG:-INFO}
    export CUDA_DEVICE_MAX_CONNECTIONS=1
    export NCCL_TIMEOUT=1800
fi

# Optional eval-data argument (only added if path provided)
EVAL_FLAGS=""
if [ -n "$EVAL_HIDDEN_PATH" ]; then
    EVAL_FLAGS="--eval_hidden_path $EVAL_HIDDEN_PATH"
fi

echo "[INFO] Draft config: $DRAFT_CONFIG_PATH"
echo "[INFO] Draft init model: ${DRAFT_INIT_MODEL_PATH:-<none>}"
echo "[INFO] Target model: $TARGET_MODEL_PATH"
echo "[INFO] Train hidden path: $TRAIN_HIDDEN_PATH"
echo "[INFO] Eval hidden path: ${EVAL_HIDDEN_PATH:-<none>}"
echo "[INFO] Output dir: $OUTPUT_DIR"
echo "[INFO] Attention backend (draft): $ATTENTION_BACKEND"
echo "[INFO] Draft architecture: dflare (--draft_arch dflare)"
echo "[INFO] WandB project: $WANDB_PROJECT, run: $WANDB_RUN_NAME"
echo ""

# ==========================================================================
# Launch training
# ==========================================================================
torchrun $DISTRIBUTED_ARGS \
    $ROOT_DIR/tools/train_dflash_offline.py \
    --target_model_name_or_path $TARGET_MODEL_PATH \
    --draft_model_config_path $DRAFT_CONFIG_PATH \
    ${DRAFT_INIT_MODEL_PATH:+--draft_model_init_path $DRAFT_INIT_MODEL_PATH} \
    --draft_arch dflare \
    --train_hidden_path $TRAIN_HIDDEN_PATH \
    $EVAL_FLAGS \
    --output_dir $OUTPUT_DIR \
    --num_train_epochs 12 \
    --per_device_train_batch_size $PER_DEVICE_TRAIN_BATCH_SIZE \
    --learning_rate 6e-4 \
    --warmup_ratio 0.04 \
    --max_grad_norm 1.0 \
    --model_max_length 3072 \
    --chat_template_type qwen3 \
    --attention_backend $ATTENTION_BACKEND \
    --block_size 16 \
    --num_anchors $NUM_ANCHORS \
    --loss_decay_gamma 7 \
    --logging_steps $LOGGING_STEPS \
    --save_strategy steps \
    --save_steps 5000 \
    --bf16 \
    --lr_scheduler_type cosine \
    --dataloader_drop_last \
    --fsdp "shard_grad_op auto_wrap" \
    --fsdp_config ${ROOT_DIR}/configs/fsdp_config.json \
    --report_to none \
    --plot_metrics \
    --wandb_project $WANDB_PROJECT \
    --wandb_run_name $WANDB_RUN_NAME
