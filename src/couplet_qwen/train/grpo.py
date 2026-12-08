"""Stage-2 verifiable-reward GRPO training script for Chinese couplet hard constraints."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

from couplet_qwen.prompts import format_prompt
from couplet_qwen.rules import compute_grpo_reward, compute_grpo_reward_v2
from couplet_qwen.train.collator import LORA_TARGET_MODULES


def _extract_completion_text(completion: Any) -> str:
    if isinstance(completion, str):
        return completion
    if isinstance(completion, list) and completion:
        first = completion[0]
        if isinstance(first, dict) and "content" in first:
            return str(first["content"])
        return str(first)
    if isinstance(completion, dict) and "content" in completion:
        return str(completion["content"])
    return str(completion)


def couplet_rule_reward(completions: list[Any], upper: list[str], **kwargs: Any) -> list[float]:
    """TRL-compatible verifiable reward function backed by `couplet_qwen.rules` (v1)."""
    rewards: list[float] = []
    for comp, u in zip(completions, upper):
        text = _extract_completion_text(comp)
        score, _ = compute_grpo_reward(u, text)
        rewards.append(score)
    return rewards


def couplet_rule_reward_v2(completions: list[Any], upper: list[str], **kwargs: Any) -> list[float]:
    """TRL-compatible v2 verifiable reward (stronger tone, length, repeat, strict bonus)."""
    rewards: list[float] = []
    for comp, u in zip(completions, upper):
        text = _extract_completion_text(comp)
        score, _ = compute_grpo_reward_v2(u, text)
        rewards.append(score)
    return rewards


def _load_grpo_prompts(path: Path, max_samples: int | None = None) -> list[dict[str, str]]:
    rows: list[dict[str, str]] = []
    with path.open("r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            obj = json.loads(line)
            u = obj["upper"]
            rows.append({"prompt": format_prompt(u), "upper": u})
            if max_samples and len(rows) >= max_samples:
                break
    return rows


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Stage-2 Verifiable-Reward GRPO for couplets")
    parser.add_argument(
        "--model-path",
        type=Path,
        required=True,
        help="Path to Stage-1 text-only Qwen3_5ForCausalLM checkpoint",
    )
    parser.add_argument(
        "--prompts-file",
        type=Path,
        default=Path("data/processed/grpo_prompts.jsonl"),
    )
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--max-samples", type=int, default=10000)
    parser.add_argument("--max-steps", type=int, default=1200)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--grad-accum", type=int, default=2)
    parser.add_argument("--num-generations", type=int, default=8)
    parser.add_argument("--max-completion-length", type=int, default=48)
    parser.add_argument("--temperature", type=float, default=0.9)
    parser.add_argument("--beta", type=float, default=0.04, help="KL penalty coefficient")
    parser.add_argument("--lr", type=float, default=1e-5)
    parser.add_argument("--full-ft", action="store_true", help="Full fine-tune instead of LoRA")
    parser.add_argument("--lora-r", type=int, default=32)
    parser.add_argument("--lora-alpha", type=int, default=64)
    parser.add_argument("--grad-checkpointing", action="store_true")
    parser.add_argument(
        "--precision",
        choices=("auto", "bf16", "fp16"),
        default="auto",
    )
    parser.add_argument(
        "--reward-version",
        choices=("v1", "v2"),
        default="v1",
        help="Verifiable reward profile (v1=original, v2=stronger tone/length/repeat/strict)",
    )
    parser.add_argument("--seed", type=int, default=42)
    return parser.parse_args()


def _resolve_precision(requested: str) -> tuple[bool, bool]:
    import torch

    if requested == "bf16":
        return True, False
    if requested == "fp16":
        return False, True
    if torch.cuda.is_available():
        major, minor = torch.cuda.get_device_capability()
        print(f"[grpo] Detected CUDA compute capability: sm_{major}{minor}")
        if major >= 8:
            return True, False
        return False, True
    return False, False


def main() -> None:
    args = parse_args()

    import torch
    from datasets import Dataset
    from transformers import AutoTokenizer, Qwen3_5ForCausalLM
    from trl import GRPOConfig, GRPOTrainer

    use_bf16, use_fp16 = _resolve_precision(args.precision)
    load_dtype = torch.bfloat16 if use_bf16 else (torch.float16 if use_fp16 else torch.float32)
    if use_fp16 and args.full_ft:
        load_dtype = torch.float32
    print(f"[grpo] Precision config: bf16={use_bf16}, fp16={use_fp16}, load_dtype={load_dtype}")

    tokenizer = AutoTokenizer.from_pretrained(args.model_path)
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token = tokenizer.eos_token
    tokenizer.padding_side = "left"

    print(f"[grpo] Loading Stage-1 text-only model from {args.model_path}")
    model = Qwen3_5ForCausalLM.from_pretrained(
        args.model_path,
        dtype=load_dtype,
    )

    peft_config = None
    if not args.full_ft:
        from peft import LoraConfig

        peft_config = LoraConfig(
            r=args.lora_r,
            lora_alpha=args.lora_alpha,
            lora_dropout=0.0,
            bias="none",
            task_type="CAUSAL_LM",
            target_modules=list(LORA_TARGET_MODULES),
        )

    rows = _load_grpo_prompts(args.prompts_file, max_samples=args.max_samples)
    train_ds = Dataset.from_list(rows)

    grpo_cfg = GRPOConfig(
        output_dir=str(args.output_dir),
        max_steps=args.max_steps,
        per_device_train_batch_size=args.batch_size,
        gradient_accumulation_steps=args.grad_accum,
        num_generations=args.num_generations,
        max_completion_length=args.max_completion_length,
        temperature=args.temperature,
        beta=args.beta,
        learning_rate=args.lr,
        lr_scheduler_type="cosine",
        warmup_steps=max(1, int(args.max_steps * 0.05)),
        max_grad_norm=1.0,
        bf16=use_bf16,
        fp16=use_fp16,
        gradient_checkpointing=args.grad_checkpointing,
        logging_steps=10,
        save_steps=max(50, args.max_steps // 4),
        save_total_limit=4,
        report_to="none",
        seed=args.seed,
    )

    reward_fn = couplet_rule_reward_v2 if args.reward_version == "v2" else couplet_rule_reward
    print(f"[grpo] Using verifiable reward profile: {args.reward_version}")

    trainer = GRPOTrainer(
        model=model,
        processing_class=tokenizer,
        reward_funcs=[reward_fn],
        args=grpo_cfg,
        train_dataset=train_ds,
        peft_config=peft_config,
    )
    if use_fp16 and peft_config is not None:
        for p in trainer.model.parameters():
            if p.requires_grad and p.dtype != torch.float32:
                p.data = p.data.to(torch.float32)

    trainer.train()

    final_dir = args.output_dir / "final"
    final_dir.mkdir(parents=True, exist_ok=True)
    if peft_config is not None:
        print(f"[grpo] Merging GRPO LoRA adapter into text-only checkpoint at {final_dir}")
        merged = trainer.model.merge_and_unload()
        merged.to(torch.bfloat16).save_pretrained(final_dir, safe_serialization=True)
    else:
        trainer.model.to(torch.bfloat16).save_pretrained(final_dir, safe_serialization=True)
    tokenizer.save_pretrained(final_dir)
    print(f"[grpo] Done. Saved text-only GRPO checkpoint to {final_dir}")


if __name__ == "__main__":
    main()
