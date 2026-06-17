#!/usr/bin/env python3
# Copyright 2025 Tencent Inc. All Rights Reserved.
#
# DFlash offline training script.
# Trains a DFlash draft model using pre-computed hidden states (.ckpt files).
#
# Workflow:
#   Step 1 (data generation):
#       bash scripts/speculative/generate_qwen3_dflash_data.sh
#   Step 2 (offline training, this script):
#       bash scripts/speculative/run_qwen3_dflash_offline.sh

import argparse
import json
import os
from pathlib import Path

import torch
import transformers
from safetensors import safe_open

from angelslim.compressor.speculative import (
    DraftModelConfig,
    Eagle3TrainerFactory,
    create_draft_model,
    get_supported_chat_template_type_strings,
)
from angelslim.compressor.speculative.train.data.data_utils import (
    DataCollatorWithPadding,
)
from angelslim.compressor.speculative.train.data.dataset_builder.offline_dataset_builder import (
    OfflineEagle3Dataset,
)
from angelslim.utils import rank0_print

# ---------------------------------------------------------------------------
# Offline DFlash Dataset
# ---------------------------------------------------------------------------


class OfflineDFlashDataset(OfflineEagle3Dataset):
    """
    DFlash variant of the offline dataset.

    Each .ckpt file must contain:
        - input_ids:      LongTensor  [1, S]
        - hidden_states:  BFloat16Tensor [1, S, D*num_target_layers]   ← multi-layer hidden states
        - loss_mask:      LongTensor  [1, S]
        - attention_mask: LongTensor  [1, S]   (auto-generated if missing)

    Note: DFlash does NOT need target_hiddens (only Eagle3 offline uses the
    single final-layer hidden state). The multi-layer hidden_states is the
    context feature passed directly to the DFlash cross-attention.
    """

    REQUIRED_KEYS = ["input_ids", "hidden_states", "loss_mask"]

    def _load_ckpt(self, idx: int):
        import warnings

        ckpt_path = self.ckpt_files[idx]
        try:
            data = torch.load(ckpt_path, map_location="cpu", weights_only=False)
        except Exception as e:
            warnings.warn(
                f"Failed to load {ckpt_path}: {e}. Skipping.", RuntimeWarning, stacklevel=2
            )
            return None

        missing = [k for k in self.REQUIRED_KEYS if k not in data]
        if missing:
            warnings.warn(
                f"{ckpt_path} missing keys {missing}. Skipping.", RuntimeWarning, stacklevel=2
            )
            return None

        # Auto-generate attention_mask if absent
        if "attention_mask" not in data:
            data["attention_mask"] = torch.ones_like(data["input_ids"])

        return data


# ---------------------------------------------------------------------------
# Argument parser
# ---------------------------------------------------------------------------


def parse_args():
    parser = argparse.ArgumentParser(description="Train DFlash draft model (offline mode)")

    # Model
    m = parser.add_argument_group("Model Arguments")
    m.add_argument("--target_model_name_or_path", type=str, required=True)
    m.add_argument("--draft_model_config_path", type=str, required=True)
    m.add_argument(
        "--torch_dtype", type=str, default="bfloat16", choices=["float16", "bfloat16", "float32"]
    )
    m.add_argument("--trust_remote_code", action="store_true", default=True)
    m.add_argument("--embed_weight_key", type=str, default="model.embed_tokens.weight")
    m.add_argument("--lm_head_key", type=str, default="lm_head.weight")
    m.add_argument(
        "--draft_model_init_path",
        type=str,
        default=None,
        help=(
            "Optional DFlash/DFlare draft checkpoint directory or file used to "
            "initialize the draft model before training. DFlare can partially "
            "initialize from DFlash weights: matching keys are loaded directly, "
            "and k_proj_target/v_proj_target fall back to k_proj/v_proj."
        ),
    )
    m.add_argument(
        "--draft_arch",
        type=str,
        default=None,
        choices=["dflash", "dflare"],
        help=(
            "Override draft model architecture. If unset, uses the "
            "'architectures' field from the draft_model_config JSON. "
            "'dflash' -> QwenDFlashDraftModel, 'dflare' -> QwenDFlareDraftModel."
        ),
    )

    # DFlash-specific (override values in config JSON)
    d = parser.add_argument_group("DFlash Arguments")
    d.add_argument("--block_size", type=int, default=None)
    d.add_argument("--num_anchors", type=int, default=None)
    d.add_argument("--loss_decay_gamma", type=float, default=None)
    d.add_argument("--mask_token_id", type=int, default=None)
    d.add_argument(
        "--attention_backend", type=str, default=None, choices=["flex_attention", "sdpa", "eager"]
    )

    # Data
    da = parser.add_argument_group("Data Arguments")
    da.add_argument(
        "--train_hidden_path",
        type=str,
        required=True,
        help="Directory of pre-computed training .ckpt files",
    )
    da.add_argument(
        "--eval_hidden_path",
        type=str,
        default=None,
        help="Directory of pre-computed eval .ckpt files (optional)",
    )
    da.add_argument(
        "--chat_template_type",
        type=str,
        default="qwen3",
        help=f"Supported: {', '.join(get_supported_chat_template_type_strings())}",
    )
    da.add_argument("--model_max_length", type=int, default=3072)
    da.add_argument("--num_proc", type=int, default=16)
    da.add_argument(
        "--cache_in_memory",
        action="store_true",
        default=False,
        help="Cache all .ckpt files in RAM (fast but memory-intensive)",
    )

    # Training
    t = parser.add_argument_group("Training Arguments")
    t.add_argument("--output_dir", type=str, required=True)
    t.add_argument("--optim", type=str, default="adamw_torch")
    t.add_argument("--num_train_epochs", type=int, default=6)
    t.add_argument("--per_device_train_batch_size", type=int, default=2)
    t.add_argument("--per_device_eval_batch_size", type=int, default=2)
    t.add_argument("--gradient_accumulation_steps", type=int, default=1)
    t.add_argument("--learning_rate", type=float, default=6e-4)
    t.add_argument("--weight_decay", type=float, default=0.0)
    t.add_argument("--warmup_steps", type=int, default=0)
    t.add_argument("--warmup_ratio", type=float, default=0.04)
    t.add_argument("--max_grad_norm", type=float, default=1.0)
    t.add_argument("--logging_steps", type=int, default=50)
    t.add_argument("--save_steps", type=float, default=2500)
    t.add_argument("--save_total_limit", type=int, default=None)
    t.add_argument("--eval_steps", type=int, default=500)
    t.add_argument("--save_strategy", type=str, default="steps")
    t.add_argument("--eval_strategy", type=str, default="no")
    t.add_argument("--lr_scheduler_type", type=str, default="cosine")
    t.add_argument("--fp16", action="store_true")
    t.add_argument("--bf16", action="store_true")
    t.add_argument("--deepspeed", type=str, default=None)
    t.add_argument(
        "--fsdp",
        type=str,
        default="",
        help="FSDP configuration string passed to TrainingArguments "
        "(e.g. 'shard_grad_op auto_wrap'). Empty disables FSDP.",
    )
    t.add_argument(
        "--fsdp_config",
        type=str,
        default=None,
        help="Path to FSDP config JSON file (consumed by TrainingArguments).",
    )
    t.add_argument(
        "--dataloader_drop_last",
        action="store_true",
        default=False,
        help=(
            "Drop last incomplete batch. Note: when using DFlash trainer this "
            "is forced True internally to avoid FSDP shape mismatches on the "
            "trailing batch."
        ),
    )
    t.add_argument(
        "--gamma_warmup",
        action="store_true",
        default=False,
        help=(
            "Enable gamma warmup. When set, loss_decay_gamma is increased "
            "per epoch as: gamma = loss_decay_gamma + gamma_warmup_step * epoch."
        ),
    )
    t.add_argument(
        "--gamma_warmup_step",
        type=float,
        default=0.5,
        help="Per-epoch increment for gamma warmup. Default 0.5.",
    )
    t.add_argument("--report_to", type=str, default="none")
    t.add_argument("--run_name", type=str, default=None)
    t.add_argument("--training_time_test_length", type=int, default=7)
    t.add_argument(
        "--plot_metrics",
        action="store_true",
        default=False,
        help="Save loss and grad_norm curves as PNG files in output_dir after training.",
    )

    # WandB
    w = parser.add_argument_group("WandB Arguments")
    w.add_argument("--wandb_project", type=str, default=None)
    w.add_argument("--wandb_run_name", type=str, default=None)

    return parser.parse_args()


def _setup_wandb(args):
    if args.report_to not in ("wandb", "all"):
        return
    if args.wandb_project:
        os.environ["WANDB_PROJECT"] = args.wandb_project
    run_name = args.wandb_run_name or args.run_name or os.environ.get("WANDB_RUN_NAME")
    if run_name:
        os.environ["WANDB_RUN_NAME"] = run_name
        args.run_name = run_name
    local_rank = int(os.environ.get("LOCAL_RANK", 0))
    if local_rank == 0:
        try:
            import wandb

            wandb.init(
                project=os.environ.get("WANDB_PROJECT", "angelslim-dflash"),
                name=run_name,
                resume="allow",
            )
        except ImportError:
            print("[WARNING] wandb not installed. Install via: pip install wandb")


def _iter_checkpoint_tensors(checkpoint_path: str):
    path = Path(checkpoint_path)
    if path.is_dir():
        index_path = path / "model.safetensors.index.json"
        if index_path.exists():
            weight_map = json.loads(index_path.read_text())["weight_map"]
            file_to_keys = {}
            for key, filename in weight_map.items():
                file_to_keys.setdefault(path / filename, []).append(key)
            for tensor_file, keys in file_to_keys.items():
                with safe_open(str(tensor_file), framework="pt", device="cpu") as f:
                    for key in keys:
                        yield key, f.get_tensor(key)
            return

        safetensor_files = sorted(path.glob("*.safetensors"))
        if safetensor_files:
            for tensor_file in safetensor_files:
                with safe_open(str(tensor_file), framework="pt", device="cpu") as f:
                    for key in f.keys():
                        yield key, f.get_tensor(key)
            return

        bin_file = path / "pytorch_model.bin"
        if bin_file.exists():
            for key, value in torch.load(bin_file, map_location="cpu").items():
                yield key, value
            return

        raise FileNotFoundError(f"No supported checkpoint weights found in {checkpoint_path}")

    if path.suffix == ".safetensors":
        with safe_open(str(path), framework="pt", device="cpu") as f:
            for key in f.keys():
                yield key, f.get_tensor(key)
        return

    for key, value in torch.load(path, map_location="cpu").items():
        yield key, value


def _source_key_for_draft_param(param_key: str, source_keys: set[str]) -> str | None:
    if param_key in source_keys:
        return param_key
    dflash_fallbacks = {
        ".self_attn.k_proj_target.": ".self_attn.k_proj.",
        ".self_attn.v_proj_target.": ".self_attn.v_proj.",
    }
    for dst, src in dflash_fallbacks.items():
        if dst in param_key:
            source_key = param_key.replace(dst, src)
            if source_key in source_keys:
                return source_key
    return None


def _load_draft_model_init_weights(draft_model: torch.nn.Module, init_path: str):
    rank0_print(f"Initializing draft model from: {init_path}")
    model_state = draft_model.state_dict()
    source_tensors = dict(_iter_checkpoint_tensors(init_path))
    source_keys = set(source_tensors)

    load_state = {}
    skipped_shape = []
    for param_key, param_value in model_state.items():
        source_key = _source_key_for_draft_param(param_key, source_keys)
        if source_key is None:
            continue
        source_value = source_tensors[source_key]
        if tuple(source_value.shape) != tuple(param_value.shape):
            skipped_shape.append((param_key, source_key, tuple(source_value.shape), tuple(param_value.shape)))
            continue
        load_state[param_key] = source_value.to(dtype=param_value.dtype)

    missing, unexpected = draft_model.load_state_dict(load_state, strict=False)
    mapped_target_kv = sum(
        1
        for key in load_state
        if ".self_attn.k_proj_target." in key or ".self_attn.v_proj_target." in key
    )
    rank0_print(
        "Draft init loaded "
        f"{len(load_state)}/{len(model_state)} tensors "
        f"({mapped_target_kv} DFlare target KV tensors initialized from DFlash KV)."
    )
    if skipped_shape:
        rank0_print(f"Draft init skipped {len(skipped_shape)} tensors due to shape mismatch.")
    if missing:
        rank0_print(f"Draft init left {len(missing)} model tensors at random/default initialization.")
    if unexpected:
        rank0_print(f"Draft init ignored {len(unexpected)} unexpected tensors.")


def _save_metric_plots(log_history, output_dir: Path, draft_arch: str | None = None):
    if int(os.environ.get("RANK", "0")) != 0:
        return

    metric_series = {
        "optimizer_loss": _metric_points(log_history, "loss"),
        "batch_loss": _metric_points(log_history, "train/loss"),
        "accuracy": _metric_points(log_history, "train/accuracy"),
        "learning_rate": _metric_points(log_history, "learning_rate"),
        "grad_norm": _metric_points(log_history, "grad_norm"),
    }
    if not any(metric_series.values()):
        rank0_print("No plottable metric entries found.")
        return

    summary = {
        name: _metric_summary(points) for name, points in metric_series.items() if points
    }
    summary_path = output_dir / "metrics_summary.json"
    summary_path.write_text(json.dumps(summary, indent=2, sort_keys=True))
    rank0_print(f"Saved metrics summary to: {summary_path}")

    try:
        import matplotlib

        matplotlib.use("Agg")
        import matplotlib.pyplot as plt

        plt.style.use("seaborn-v0_8-whitegrid")

        def save_curve(points, ylabel, filename, color, rolling_window=None):
            if not points:
                return
            steps, values = zip(*points)
            fig, ax = plt.subplots(figsize=(11, 5.8))
            ax.plot(steps, values, color=color, alpha=0.45, linewidth=1.2, label=ylabel)
            if rolling_window and len(points) >= rolling_window:
                smooth = _rolling_average(values, rolling_window)
                ax.plot(
                    steps,
                    smooth,
                    color=color,
                    linewidth=2.3,
                    label=f"{ylabel} rolling-{rolling_window}",
                )
            ax.set_title(ylabel.replace("_", " ").title(), fontsize=14, weight="bold")
            ax.set_xlabel("step")
            ax.set_ylabel(ylabel)
            if values and min(values) == max(values):
                ax.text(
                    0.5,
                    0.92,
                    f"logged value is constant: {values[0]:.4g}",
                    transform=ax.transAxes,
                    ha="center",
                    va="center",
                    fontsize=10,
                    color="#6b7280",
                    bbox={"boxstyle": "round,pad=0.35", "fc": "white", "ec": "#d1d5db"},
                )
            ax.legend(loc="best")
            ax.grid(True, alpha=0.25)
            fig.tight_layout()
            out_path = output_dir / filename
            fig.savefig(out_path, dpi=180)
            plt.close(fig)
            rank0_print(f"Saved {ylabel} curve to: {out_path}")

        save_curve(
            metric_series["optimizer_loss"],
            "optimizer_loss",
            "loss_curve.png",
            "#2563eb",
            rolling_window=7,
        )
        save_curve(
            metric_series["batch_loss"],
            "batch_loss",
            "batch_loss_curve.png",
            "#7c3aed",
            rolling_window=7,
        )
        save_curve(
            metric_series["accuracy"],
            "accuracy",
            "accuracy_curve.png",
            "#059669",
            rolling_window=7,
        )
        save_curve(
            metric_series["learning_rate"],
            "learning_rate",
            "learning_rate_curve.png",
            "#d97706",
        )
        save_curve(
            metric_series["grad_norm"],
            "grad_norm",
            "grad_norm_curve.png",
            "#dc2626",
        )
        _save_training_dashboard(metric_series, output_dir, plt, draft_arch)
    except ImportError:
        rank0_print("matplotlib is unavailable; falling back to simple PNG line plots.")
        fallback_metrics = {
            "loss_curve.png": ("loss", metric_series["optimizer_loss"]),
            "batch_loss_curve.png": ("batch_loss", metric_series["batch_loss"]),
            "accuracy_curve.png": ("accuracy", metric_series["accuracy"]),
            "learning_rate_curve.png": ("learning_rate", metric_series["learning_rate"]),
            "grad_norm_curve.png": ("grad_norm", metric_series["grad_norm"]),
        }
        for filename, (ylabel, points) in fallback_metrics.items():
            if points:
                out_path = output_dir / filename
                _save_simple_png_curve(points, ylabel, out_path)
                rank0_print(f"Saved {ylabel} curve to: {out_path}")


def _metric_points(log_history, key):
    points = []
    for idx, entry in enumerate(log_history):
        if key not in entry:
            continue
        step = entry.get("step", idx)
        value = entry[key]
        if isinstance(step, (int, float)) and isinstance(value, (int, float)):
            points.append((step, float(value)))
    return points


def _metric_summary(points):
    values = [value for _, value in points]
    return {
        "points": len(points),
        "first": values[0],
        "last": values[-1],
        "min": min(values),
        "max": max(values),
    }


def _rolling_average(values, window):
    smoothed = []
    for idx in range(len(values)):
        start = max(0, idx - window + 1)
        segment = values[start : idx + 1]
        smoothed.append(sum(segment) / len(segment))
    return smoothed


def _draft_arch_label(draft_arch: str | None) -> str:
    if draft_arch == "dflare":
        return "DFlare"
    return "DFlash"


def _save_training_dashboard(metric_series, output_dir: Path, plt, draft_arch: str | None = None):
    fig, axes = plt.subplots(2, 2, figsize=(15, 10))
    panels = [
        (axes[0, 0], "optimizer_loss", "Optimizer Loss", "#2563eb", True),
        (axes[0, 1], "accuracy", "Token Accuracy", "#059669", True),
        (axes[1, 0], "learning_rate", "Learning Rate", "#d97706", False),
        (axes[1, 1], "grad_norm", "Grad Norm", "#dc2626", False),
    ]
    for ax, key, title, color, smooth in panels:
        points = metric_series.get(key) or []
        if not points:
            ax.set_title(f"{title} (missing)")
            ax.axis("off")
            continue
        steps, values = zip(*points)
        ax.plot(steps, values, color=color, alpha=0.45, linewidth=1.1, label=key)
        if smooth and len(points) >= 7:
            ax.plot(steps, _rolling_average(values, 7), color=color, linewidth=2.2, label="rolling-7")
        ax.set_title(title, fontsize=13, weight="bold")
        ax.set_xlabel("step")
        if values and min(values) == max(values):
            ax.text(
                0.5,
                0.88,
                f"constant logged value: {values[0]:.4g}",
                transform=ax.transAxes,
                ha="center",
                va="center",
                fontsize=9,
                color="#6b7280",
                bbox={"boxstyle": "round,pad=0.3", "fc": "white", "ec": "#d1d5db"},
            )
        ax.grid(True, alpha=0.25)
        ax.legend(loc="best")

    fig.suptitle(
        f"{_draft_arch_label(draft_arch)} Offline Training Metrics",
        fontsize=16,
        weight="bold",
    )
    fig.tight_layout(rect=[0, 0, 1, 0.97])
    out_path = output_dir / "training_metrics_dashboard.png"
    fig.savefig(out_path, dpi=180)
    plt.close(fig)
    rank0_print(f"Saved training dashboard to: {out_path}")


def _save_simple_png_curve(points, ylabel: str, out_path: Path):
    import struct
    import zlib

    width, height = 1000, 500
    margin_left, margin_right, margin_top, margin_bottom = 70, 30, 30, 60
    plot_w = width - margin_left - margin_right
    plot_h = height - margin_top - margin_bottom
    image = bytearray([255] * width * height * 3)

    def set_pixel(x, y, color):
        if 0 <= x < width and 0 <= y < height:
            offset = (y * width + x) * 3
            image[offset : offset + 3] = bytes(color)

    def draw_line(x0, y0, x1, y1, color):
        dx = abs(x1 - x0)
        dy = -abs(y1 - y0)
        sx = 1 if x0 < x1 else -1
        sy = 1 if y0 < y1 else -1
        err = dx + dy
        while True:
            set_pixel(x0, y0, color)
            if x0 == x1 and y0 == y1:
                break
            e2 = 2 * err
            if e2 >= dy:
                err += dy
                x0 += sx
            if e2 <= dx:
                err += dx
                y0 += sy

    x_axis_y = height - margin_bottom
    y_axis_x = margin_left
    axis_color = (30, 30, 30)
    grid_color = (225, 225, 225)
    line_color = (38, 96, 180) if ylabel == "loss" else (190, 70, 50)

    for i in range(6):
        x = margin_left + i * plot_w // 5
        y = margin_top + i * plot_h // 5
        draw_line(x, margin_top, x, x_axis_y, grid_color)
        draw_line(y_axis_x, y, width - margin_right, y, grid_color)
    draw_line(y_axis_x, margin_top, y_axis_x, x_axis_y, axis_color)
    draw_line(y_axis_x, x_axis_y, width - margin_right, x_axis_y, axis_color)

    xs, ys = zip(*points)
    min_x, max_x = min(xs), max(xs)
    min_y, max_y = min(ys), max(ys)
    if min_x == max_x:
        min_x -= 1
        max_x += 1
    if min_y == max_y:
        pad = abs(min_y) * 0.1 or 1.0
        min_y -= pad
        max_y += pad
    y_pad = (max_y - min_y) * 0.08
    min_y -= y_pad
    max_y += y_pad

    coords = []
    for step, value in points:
        x = margin_left + round((step - min_x) / (max_x - min_x) * plot_w)
        y = x_axis_y - round((value - min_y) / (max_y - min_y) * plot_h)
        coords.append((x, y))
    for (x0, y0), (x1, y1) in zip(coords, coords[1:]):
        draw_line(x0, y0, x1, y1, line_color)
    for x, y in coords:
        for dx in range(-2, 3):
            for dy in range(-2, 3):
                set_pixel(x + dx, y + dy, line_color)

    raw = b"".join(
        b"\x00" + bytes(image[row * width * 3 : (row + 1) * width * 3])
        for row in range(height)
    )

    def chunk(kind, data):
        return (
            struct.pack(">I", len(data))
            + kind
            + data
            + struct.pack(">I", zlib.crc32(kind + data) & 0xFFFFFFFF)
        )

    png = (
        b"\x89PNG\r\n\x1a\n"
        + chunk(b"IHDR", struct.pack(">IIBBBBB", width, height, 8, 2, 0, 0, 0))
        + chunk(b"IDAT", zlib.compress(raw, 9))
        + chunk(b"IEND", b"")
    )
    out_path.write_bytes(png)


def _latest_checkpoint(output_dir: Path) -> Path | None:
    checkpoints = []
    for path in output_dir.glob("checkpoint-*"):
        try:
            step = int(path.name.split("-")[-1])
        except ValueError:
            continue
        checkpoints.append((step, path))
    if not checkpoints:
        return None
    return max(checkpoints, key=lambda item: item[0])[1]


def _try_finalize_existing_checkpoint(
    output_dir: Path, plot_metrics: bool, draft_arch: str | None = None
) -> bool:
    checkpoint = _latest_checkpoint(output_dir)
    if checkpoint is None:
        return False

    trainer_state_path = checkpoint / "trainer_state.json"
    model_path = checkpoint / "model.safetensors"
    fsdp_resume_path = checkpoint / "pytorch_model_fsdp.bin"
    if not trainer_state_path.exists() or not model_path.exists() or fsdp_resume_path.exists():
        return False

    rank0_print(
        "Found a completed final checkpoint saved as model.safetensors. "
        "Skipping FSDP resume because this checkpoint is not a FSDP training-state checkpoint."
    )
    if plot_metrics:
        state = json.loads(trainer_state_path.read_text())
        _save_metric_plots(state.get("log_history", []), output_dir, draft_arch)
    rank0_print("Training already completed!")
    return True


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------


def train():
    args = parse_args()
    _setup_wandb(args)

    # dtype_map = {"float16": torch.float16, "bfloat16": torch.bfloat16, "float32": torch.float32}
    # torch_dtype = dtype_map.get(args.torch_dtype, torch.bfloat16)

    # ------------------------------------------------------------------
    # 1. Draft model config
    # ------------------------------------------------------------------
    rank0_print("Loading draft model config...")
    draft_model_config = DraftModelConfig.from_file(args.draft_model_config_path)
    draft_model_config.target_model_name_or_path = args.target_model_name_or_path
    draft_model_config.embed_weight_key = args.embed_weight_key
    draft_model_config.trust_remote_code = args.trust_remote_code

    # Optionally override draft architecture from CLI. Both DFlash and DFlare
    # share the same Qwen3Config schema (block_size, dflash_config, etc.), so
    # swapping the architectures field is sufficient to route create_draft_model
    # to the desired class.
    if args.draft_arch is not None:
        arch_map = {
            "dflash": "QwenDFlashDraftModel",
            "dflare": "QwenDFlareDraftModel",
        }
        new_arch = arch_map[args.draft_arch]
        rank0_print(
            f"Overriding draft architecture: "
            f"{getattr(draft_model_config, 'architectures', None)} -> [{new_arch}]"
        )
        draft_model_config.architectures = [new_arch]

    # Override DFlash params from CLI if specified
    if args.block_size is not None:
        draft_model_config.block_size = args.block_size
    if args.num_anchors is not None:
        draft_model_config.num_anchors = args.num_anchors
    if args.loss_decay_gamma is not None:
        draft_model_config.loss_decay_gamma = args.loss_decay_gamma
    # Always propagate gamma_warmup flags to the draft model config so the
    # trainer can pick them up regardless of CLI defaults.
    draft_model_config.gamma_warmup = args.gamma_warmup
    draft_model_config.gamma_warmup_step = args.gamma_warmup_step
    if args.attention_backend is not None:
        draft_model_config.attention_backend = args.attention_backend
        draft_model_config._attn_implementation = args.attention_backend
    if args.mask_token_id is not None:
        dfc = getattr(draft_model_config, "dflash_config", None) or {}
        dfc["mask_token_id"] = args.mask_token_id
        draft_model_config.dflash_config = dfc

    # ------------------------------------------------------------------
    # 2. Draft model
    # ------------------------------------------------------------------
    rank0_print("Loading draft model...")
    draft_model = create_draft_model(draft_model_config)
    if args.draft_model_init_path:
        _load_draft_model_init_weights(draft_model, args.draft_model_init_path)
    rank0_print(f"Draft model parameters: {sum(p.numel() for p in draft_model.parameters()):,}")

    # ------------------------------------------------------------------
    # 3. Offline datasets
    # ------------------------------------------------------------------
    rank0_print(f"Loading offline training data from: {args.train_hidden_path}")
    train_dataset = OfflineDFlashDataset(
        data_dir=args.train_hidden_path,
        file_pattern="*.ckpt",
        cache_in_memory=args.cache_in_memory,
    )
    rank0_print(f"Training samples: {len(train_dataset)}")

    eval_dataset = None
    if args.eval_hidden_path:
        rank0_print(f"Loading offline eval data from: {args.eval_hidden_path}")
        eval_dataset = OfflineDFlashDataset(
            data_dir=args.eval_hidden_path,
            file_pattern="*.ckpt",
            cache_in_memory=args.cache_in_memory,
        )
        rank0_print(f"Eval samples: {len(eval_dataset)}")

    data_collator = DataCollatorWithPadding()

    # ------------------------------------------------------------------
    # 4. TrainingArguments
    # ------------------------------------------------------------------
    ta_kwargs = dict(
        output_dir=args.output_dir,
        num_train_epochs=args.num_train_epochs,
        per_device_train_batch_size=args.per_device_train_batch_size,
        per_device_eval_batch_size=args.per_device_eval_batch_size,
        gradient_accumulation_steps=args.gradient_accumulation_steps,
        learning_rate=args.learning_rate,
        weight_decay=args.weight_decay,
        warmup_steps=args.warmup_steps,
        warmup_ratio=args.warmup_ratio,
        max_grad_norm=args.max_grad_norm,
        optim=args.optim,
        lr_scheduler_type=args.lr_scheduler_type,
        fp16=args.fp16,
        bf16=args.bf16,
        eval_strategy=args.eval_strategy,
        save_strategy=args.save_strategy,
        save_steps=args.save_steps,
        save_total_limit=args.save_total_limit,
        eval_steps=args.eval_steps,
        logging_steps=args.logging_steps,
        report_to=args.report_to,
        run_name=args.run_name,
        deepspeed=args.deepspeed,
        fsdp=args.fsdp,
        # Force drop_last=True (AngelSlim default) to avoid FSDP shape
        # mismatches on the trailing batch.
        dataloader_drop_last=True,
        remove_unused_columns=False,
    )
    if args.fsdp_config:
        ta_kwargs["fsdp_config"] = args.fsdp_config

    training_args = transformers.TrainingArguments(**ta_kwargs)
    output_dir = Path(training_args.output_dir)
    if _try_finalize_existing_checkpoint(output_dir, args.plot_metrics, args.draft_arch):
        return

    # ------------------------------------------------------------------
    # 5. Trainer -- use Eagle3TrainerFactory
    # ------------------------------------------------------------------
    rank0_print("Initializing trainer...")
    trainer = Eagle3TrainerFactory.create(
        training_mode="offline",
        modal_type="DFlash",
        draft_model=draft_model,
        target_model=None,  # Not needed — hidden states are pre-computed
        length=args.training_time_test_length,
        draft_model_config=draft_model_config,
        args=training_args,
        train_dataset=train_dataset,
        eval_dataset=eval_dataset,
        data_collator=data_collator,
    )

    # ------------------------------------------------------------------
    # 6. Train
    # ------------------------------------------------------------------
    if list(output_dir.glob("checkpoint-*")):
        rank0_print("Resuming training from checkpoint...")
        trainer.train(resume_from_checkpoint=True)
    else:
        rank0_print("Starting fresh training run...")
        trainer.train()

    if args.plot_metrics:
        _save_metric_plots(trainer.state.log_history, output_dir, args.draft_arch)

    rank0_print("Training completed!")


if __name__ == "__main__":
    train()
