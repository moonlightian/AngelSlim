#!/usr/bin/env bash
set -euo pipefail

ROOT=/root/workspace/jinyibo
PROJECT=${ROOT}/codehub/AngelSlim
WORK=${ROOT}/workspace/dflash_sft
DATA_SRC=${ROOT}/workspace/sft_short_and_long_and_safety_v10.jsonl
TARGET_MODEL=${ROOT}/modelhub/qwen3d5_35b_a3b
ORIG_DFLASH=${ROOT}/modelhub/z-lab/Qwen3.6-35B-A3B-DFlash

GEN_OUT=${WORK}/data/target_generated_v10_full.jsonl
GEN_OK=${WORK}/data/target_generated_v10_full.ok.jsonl
GEN_STATS=${WORK}/data/target_generated_v10_full.stats.json
GEN_LOG=${WORK}/logs/generate_target_v10_full_b4.log
TRAIN_OUT=${WORK}/checkpoints/online_targetgen_v10_notrunc_lr5e6_ms600
TRAIN_LOG=${WORK}/logs/train_online_targetgen_v10_notrunc_lr5e6_ms600.log

mkdir -p "${WORK}/data" "${WORK}/logs" "${WORK}/checkpoints"
cd "${PROJECT}"

export PYTHONPATH="${PROJECT}"
export VLLM_USE_DEEP_GEMM=0
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
export TORCHINDUCTOR_CACHE_DIR=${PROJECT}/cache/compiled_kernels

echo "===== target response generation started: $(date -Iseconds) ====="
echo "source=${DATA_SRC}"
echo "output=${GEN_OUT}"
echo "model=${TARGET_MODEL}"

CUDA_VISIBLE_DEVICES=1 .venv/bin/python "${WORK}/scripts/generate_target_responses.py" \
  --input "${DATA_SRC}" \
  --output "${GEN_OUT}" \
  --model "${TARGET_MODEL}" \
  --batch-size 4 \
  --max-num-seqs 4 \
  --max-model-len 32768 \
  --max-new-tokens 512 \
  --temperature 0 \
  --top-p 1.0 \
  --top-k -1 \
  --gpu-memory-utilization 0.9 \
  --print-every 100 \
  2>&1 | tee -a "${GEN_LOG}"

echo "===== filtering generated data: $(date -Iseconds) ====="
.venv/bin/python - <<PY
import collections
import json
from pathlib import Path

src = Path("${GEN_OUT}")
ok = Path("${GEN_OK}")
stats_path = Path("${GEN_STATS}")

statuses = collections.Counter()
finish = collections.Counter()
assistant_turns = []
gen_lens = []
prompt_lens = []
kept = 0
total = 0

with src.open(encoding="utf-8") as f, ok.open("w", encoding="utf-8") as out:
    for line in f:
        if not line.strip():
            continue
        total += 1
        obj = json.loads(line)
        md = obj.get("metadata", {})
        status = md.get("status")
        reasons = md.get("finish_reasons", [])
        statuses[status] += 1
        finish.update(reasons)
        assistant_turns.append(md.get("generated_assistants", 0))
        gen_lens.extend(md.get("generated_token_counts", []))
        prompt_lens.extend(md.get("prompt_token_counts", []))
        if status == "ok" and reasons and all(x == "stop" for x in reasons):
            out.write(json.dumps({"messages": obj["messages"]}, ensure_ascii=False) + "\\n")
            kept += 1

def dist(values):
    if not values:
        return {}
    values = sorted(values)
    return {
        "n": len(values),
        "min": values[0],
        "p50": values[len(values)//2],
        "p90": values[int(len(values)*0.9)],
        "p95": values[int(len(values)*0.95)],
        "p99": values[int(len(values)*0.99)],
        "max": values[-1],
        "avg": sum(values) / len(values),
    }

stats = {
    "total": total,
    "kept": kept,
    "statuses": dict(statuses),
    "finish_reasons": dict(finish),
    "assistant_turns": dist(assistant_turns),
    "generated_token_counts": dist(gen_lens),
    "prompt_token_counts": dist(prompt_lens),
    "source": str(src),
    "filtered_output": str(ok),
}
stats_path.write_text(json.dumps(stats, ensure_ascii=False, indent=2), encoding="utf-8")
print(json.dumps(stats, ensure_ascii=False, indent=2))

if kept < 25000:
    raise SystemExit(f"too few kept samples: {kept}")
PY

echo "===== online DFlash training started: $(date -Iseconds) ====="
CUDA_VISIBLE_DEVICES=1,2,3,4,5,6 .venv/bin/python -m torch.distributed.run \
  --standalone --nproc_per_node=6 tools/train_dflash_online.py \
  --target_model_name_or_path "${TARGET_MODEL}" \
  --target_attn_implementation sdpa \
  --draft_model_config_path configs/qwen3d6_dflash.json \
  --draft_model_init_path "${ORIG_DFLASH}" \
  --draft_arch dflash \
  --train_data_path "${GEN_OK}" \
  --output_dir "${TRAIN_OUT}" \
  --modal_type DFlash \
  --training_mode online \
  --num_train_epochs 1 \
  --max_steps 600 \
  --per_device_train_batch_size 1 \
  --gradient_accumulation_steps 4 \
  --learning_rate 5e-6 \
  --warmup_ratio 0.03 \
  --max_grad_norm 1.0 \
  --model_max_length 32768 \
  --no_truncation \
  --chat_template_type qwen3 \
  --attention_backend flex_attention \
  --block_size 16 \
  --num_anchors 64 \
  --loss_decay_gamma 7 \
  --num_proc 32 \
  --logging_steps 10 \
  --save_strategy steps \
  --save_steps 100 \
  --save_total_limit 8 \
  --bf16 \
  --lr_scheduler_type cosine \
  --dataloader_drop_last \
  --fsdp "shard_grad_op auto_wrap" \
  --fsdp_config configs/fsdp_config.json \
  --report_to none \
  2>&1 | tee -a "${TRAIN_LOG}"

echo "===== pipeline completed: $(date -Iseconds) ====="
