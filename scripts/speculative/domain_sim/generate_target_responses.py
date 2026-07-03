#!/usr/bin/env python3
"""Generate target-model response trajectories from an SFT JSONL file.

The output keeps system/user turns from the source data and replaces every
assistant turn with the target model's own generation. Multi-turn examples are
generated sequentially, so later assistant turns are conditioned on earlier
target-generated assistant turns.
"""

from __future__ import annotations

import argparse
import json
import os
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from transformers import AutoTokenizer
from vllm import LLM, SamplingParams
from vllm.inputs import TokensPrompt


@dataclass
class ConversationState:
    source_index: int
    source_messages: list[dict[str, str]]
    output_messages: list[dict[str, str]] = field(default_factory=list)
    pos: int = 0
    generated_assistants: int = 0
    finish_reasons: list[str | None] = field(default_factory=list)
    generated_token_counts: list[int] = field(default_factory=list)
    prompt_token_counts: list[int] = field(default_factory=list)
    status: str = "running"
    error: str | None = None


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--input", required=True, help="Source SFT JSONL with messages/conversations.")
    parser.add_argument("--output", required=True, help="Output target-response JSONL.")
    parser.add_argument("--model", required=True, help="Target model path.")
    parser.add_argument("--num-samples", type=int, default=None)
    parser.add_argument("--start-index", type=int, default=0)
    parser.add_argument("--batch-size", type=int, default=2)
    parser.add_argument("--max-model-len", type=int, default=32768)
    parser.add_argument("--max-new-tokens", type=int, default=1024)
    parser.add_argument("--temperature", type=float, default=0.0)
    parser.add_argument("--top-p", type=float, default=1.0)
    parser.add_argument("--top-k", type=int, default=-1)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--gpu-memory-utilization", type=float, default=0.9)
    parser.add_argument("--max-num-seqs", type=int, default=None)
    parser.add_argument("--trust-remote-code", action="store_true", default=True)
    parser.add_argument("--skip-existing", action="store_true", default=True)
    parser.add_argument("--print-every", type=int, default=20)
    return parser.parse_args()


def normalize_content(content: Any) -> str:
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        parts: list[str] = []
        for item in content:
            if isinstance(item, dict) and item.get("type") == "text":
                parts.append(str(item.get("text", "")))
        return "".join(parts)
    return "" if content is None else str(content)


def normalize_messages(obj: dict[str, Any]) -> list[dict[str, str]]:
    raw = obj.get("messages") or obj.get("conversations")
    if not isinstance(raw, list):
        return []

    messages: list[dict[str, str]] = []
    for turn in raw:
        if not isinstance(turn, dict):
            continue
        role = turn.get("role") or {"human": "user", "gpt": "assistant"}.get(turn.get("from"))
        content = normalize_content(turn.get("content", turn.get("value", ""))).strip()
        if role in {"system", "user", "assistant"} and content:
            messages.append({"role": role, "content": content})
    return messages


def load_completed_indices(path: str) -> set[int]:
    completed: set[int] = set()
    if not os.path.exists(path):
        return completed
    with open(path, encoding="utf-8") as f:
        for line in f:
            if not line.strip():
                continue
            try:
                obj = json.loads(line)
            except json.JSONDecodeError:
                continue
            idx = obj.get("source_index")
            if isinstance(idx, int):
                completed.add(idx)
    return completed


def iter_source(path: str, start_index: int, num_samples: int | None, skip: set[int]):
    yielded = 0
    with open(path, encoding="utf-8") as f:
        for idx, line in enumerate(f):
            if idx < start_index or idx in skip:
                continue
            if num_samples is not None and yielded >= num_samples:
                break
            if not line.strip():
                continue
            obj = json.loads(line)
            messages = normalize_messages(obj)
            yielded += 1
            yield idx, messages


def advance_to_next_assistant(state: ConversationState) -> bool:
    while state.pos < len(state.source_messages):
        msg = state.source_messages[state.pos]
        role = msg["role"]

        if role == "system":
            if not state.output_messages:
                state.output_messages.append(msg)
            state.pos += 1
            continue

        if role == "user":
            state.output_messages.append(msg)
            state.pos += 1
            continue

        if role == "assistant":
            if state.output_messages and state.output_messages[-1]["role"] == "user":
                return True
            state.pos += 1
            continue

        state.pos += 1

    state.status = "ok" if state.generated_assistants > 0 else "no_assistant_turn"
    return False


def build_prompt_ids(tokenizer, messages: list[dict[str, str]]) -> list[int]:
    return tokenizer.apply_chat_template(
        messages,
        tokenize=True,
        add_generation_prompt=True,
        return_dict=False,
    )


def write_result(out_f, state: ConversationState, input_path: str, model_path: str) -> None:
    obj = {
        "messages": state.output_messages,
        "source_index": state.source_index,
        "metadata": {
            "source_file": input_path,
            "target_model": model_path,
            "status": state.status,
            "generated_assistants": state.generated_assistants,
            "finish_reasons": state.finish_reasons,
            "generated_token_counts": state.generated_token_counts,
            "prompt_token_counts": state.prompt_token_counts,
            "error": state.error,
        },
    }
    out_f.write(json.dumps(obj, ensure_ascii=False) + "\n")
    out_f.flush()


def main() -> None:
    args = parse_args()
    Path(args.output).parent.mkdir(parents=True, exist_ok=True)
    completed = load_completed_indices(args.output) if args.skip_existing else set()
    print(f"skip_existing={len(completed)} output={args.output}", flush=True)

    tokenizer = AutoTokenizer.from_pretrained(args.model, trust_remote_code=args.trust_remote_code)
    max_num_seqs = args.max_num_seqs or args.batch_size
    llm = LLM(
        model=args.model,
        trust_remote_code=args.trust_remote_code,
        dtype="bfloat16",
        tensor_parallel_size=1,
        max_model_len=args.max_model_len,
        max_num_seqs=max_num_seqs,
        gpu_memory_utilization=args.gpu_memory_utilization,
        seed=args.seed,
        enable_prefix_caching=True,
    )
    sampling_params = SamplingParams(
        temperature=args.temperature,
        top_p=args.top_p,
        top_k=args.top_k,
        max_tokens=args.max_new_tokens,
    )

    pending_iter = iter_source(args.input, args.start_index, args.num_samples, completed)
    active: list[ConversationState] = []
    written = 0
    started_at = time.time()

    with open(args.output, "a", encoding="utf-8") as out_f:
        while True:
            while len(active) < args.batch_size:
                try:
                    idx, messages = next(pending_iter)
                except StopIteration:
                    break
                state = ConversationState(source_index=idx, source_messages=messages)
                if not messages:
                    state.status = "bad_format"
                    state.error = "No messages/conversations found"
                    write_result(out_f, state, args.input, args.model)
                    written += 1
                    continue
                advance_to_next_assistant(state)
                if state.status != "running":
                    write_result(out_f, state, args.input, args.model)
                    written += 1
                    continue
                active.append(state)

            if not active:
                break

            batch_states: list[ConversationState] = []
            batch_prompts: list[TokensPrompt] = []
            next_active: list[ConversationState] = []

            for state in active:
                try:
                    prompt_ids = build_prompt_ids(tokenizer, state.output_messages)
                    state.prompt_token_counts.append(len(prompt_ids))
                    if len(prompt_ids) + args.max_new_tokens > args.max_model_len:
                        state.status = "context_too_long"
                        state.error = (
                            f"prompt_tokens={len(prompt_ids)} max_new_tokens={args.max_new_tokens} "
                            f"max_model_len={args.max_model_len}"
                        )
                        write_result(out_f, state, args.input, args.model)
                        written += 1
                        continue
                    batch_states.append(state)
                    batch_prompts.append(TokensPrompt(prompt_token_ids=prompt_ids))
                except Exception as exc:  # noqa: BLE001
                    state.status = "prompt_error"
                    state.error = repr(exc)
                    write_result(out_f, state, args.input, args.model)
                    written += 1

            if batch_prompts:
                outputs = llm.generate(batch_prompts, sampling_params=sampling_params)
                for state, output in zip(batch_states, outputs):
                    generated = output.outputs[0]
                    state.output_messages.append(
                        {"role": "assistant", "content": generated.text.strip()}
                    )
                    state.generated_assistants += 1
                    state.finish_reasons.append(getattr(generated, "finish_reason", None))
                    state.generated_token_counts.append(len(generated.token_ids))
                    state.pos += 1
                    advance_to_next_assistant(state)
                    if state.status == "running":
                        next_active.append(state)
                    else:
                        write_result(out_f, state, args.input, args.model)
                        written += 1
                        total_done = len(completed) + written
                        if total_done % args.print_every == 0:
                            elapsed = time.time() - started_at
                            print(
                                f"done={total_done} new_written={written} "
                                f"elapsed={elapsed:.1f}s last_source={state.source_index}",
                                flush=True,
                            )

            active = next_active

    print(f"finished new_written={written} elapsed={time.time() - started_at:.1f}s", flush=True)


if __name__ == "__main__":
    main()
