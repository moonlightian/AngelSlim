#!/bin/bash
# =============================================================================
# Step 1: Pre-generate DFlash training data (hidden states) from target model.
#
# Usage:
#   bash scripts/speculative/generate_qwen3_dflash_data.sh [NUM_GPUS] [ATTENTION_BACKEND]
#
# Output:
#   One .ckpt file per training sample, saved to OUTPUT_DIR.
#   Each file contains: input_ids, hidden_states (5-layer concat), loss_mask,
#   attention_mask.
# =============================================================================

SCRIPT_DIR=$( cd -- "$( dirname -- "${BASH_SOURCE[0]}" )" &> /dev/null && pwd )
ROOT_DIR=$(dirname $(dirname $SCRIPT_DIR))

# Use local source code instead of installed site-packages
export PYTHONPATH=$ROOT_DIR:$PYTHONPATH

NUM_GPUS=${1:-8}
ATTENTION_BACKEND=${2:-flex_attention}
TARGET_ATTN_IMPLEMENTATION=${TARGET_ATTN_IMPLEMENTATION:-sdpa}
TARGET_DEVICE_MAP=${TARGET_DEVICE_MAP:-auto}

# ---- Paths -- modify these to match your environment ----
TARGET_MODEL_PATH="/mlx_devbox/users/jinyibo.kim/playground/models/qwen3d5_35b_a3b"
TRAIN_DATA_PATH="/mlx_devbox/users/jinyibo.kim/playground/AngelSlim/dataset/sharegpt_gpt4_qwen/sharegpt_gpt4-qwen3_a22B_output.jsonl"
OUTPUT_DIR="/mlx_devbox/users/jinyibo.kim/playground/dflash_train_output"  # directory for .ckpt files

COMMON_ARGS="\
    $ROOT_DIR/tools/generate_dflash_data.py \
    --target_model_name_or_path $TARGET_MODEL_PATH \
    --target_attn_implementation $TARGET_ATTN_IMPLEMENTATION \
    --target_device_map $TARGET_DEVICE_MAP \
    --draft_model_config_path $ROOT_DIR/configs/qwen3d6_dflash.json \
    --attention_backend $ATTENTION_BACKEND \
    --train_data_path $TRAIN_DATA_PATH \
    --output_dir $OUTPUT_DIR \
    --model_max_length 3072 \
    --chat_template_type qwen3 \
    --batch_size 1 \
    --num_proc 16 \
    --sample_num 128 \
    --shard_size 10000"

if [ "$TARGET_DEVICE_MAP" = "auto" ]; then
    CUDA_VISIBLE_DEVICES=$(seq -s, 0 $((NUM_GPUS - 1))) python $COMMON_ARGS
else
    torchrun \
        --standalone \
        --nproc_per_node $NUM_GPUS \
        $COMMON_ARGS
fi
