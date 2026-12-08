"""Stage-1 SFT training script for Qwen3.5 text-only backbones (Full SFT or High-Rank LoRA)."""

from __future__ import annotations

import argparse
import importlib.util
import json
import random
from pathlib import Path
from typing import Any

from couplet_qwen.prompts import (
    PROMPT_PREFIX,
    PROMPT_SEP,
    build_split_upper_token_ids,
    extract_lower_from_completion,
    format_prompt,
)
from couplet_qwen.rules import evaluate_pair
from couplet_qwen.train.collator import (
    LORA_TARGET_MODULES,
    TorchCoupletSFTCollator,
    build_length_bucketed_indices,
    build_sft_example,
)


def _check_accelerated_kernels() -> dict[str, bool]:
    status = {
        "fla": importlib.util.find_spec("fla") is not None,
        "causal_conv1d": importlib.util.find_spec("causal_conv1d") is not None,
        "flash_attn": importlib.util.find_spec("flash_attn") is not None,
    }
    print(f"[kernels] availability: {status}")
    if not status["fla"] or not status["causal_conv1d"]:
        print(
            "[WARNING] `flash-linear-attention` (fla) or `causal-conv1d` is missing! "
            "Qwen3.5 Gated DeltaNet layers will fall back to slower PyTorch reference kernels."
        )
    return status


def _load_jsonl_pairs(path: Path) -> list[dict[str, str]]:
    rows: list[dict[str, str]] = []
    with path.open("r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            obj = json.loads(line)
            rows.append({"upper": obj["upper"], "lower": obj["lower"]})
    return rows


def _load_sample_uppers(path: Path | None, limit: int = 10) -> list[str]:
    if path is None or not path.exists():
        return [
            "春风又绿江南岸",
            "上海自来水来自海上",
            "代码写完无报错",
            "魔法少女伊莉雅",
            "人工智能改变世界",
        ]
    uppers: list[str] = []
    with path.open("r", encoding="utf-8") as f:
        for line in f:
            if not line.strip():
                continue
            uppers.append(json.loads(line)["upper"])
            if len(uppers) >= limit:
                break
    return uppers


def _build_hf_dataset(
    rows: list[dict[str, str]],
    tokenizer: Any,
    max_length: int,
    char_split_prob: float = 0.0,
    seed: int = 42,
) -> Any:
    from datasets import Dataset

    eos_id = tokenizer.eos_token_id
    if eos_id is None:
        raise ValueError("Tokenizer must define `eos_token_id`")

    prefix_ids = tokenizer.encode(PROMPT_PREFIX, add_special_tokens=False)
    sep_ids = tokenizer.encode(PROMPT_SEP, add_special_tokens=False)
    rng = random.Random(seed)
    piece_cache: dict[int, str] = {}

    def _tok_with_pieces(text: str) -> list[tuple[int, str | None]]:
        ids = tokenizer.encode(text, add_special_tokens=False)
        out: list[tuple[int, str | None]] = []
        for tid in ids:
            piece = piece_cache.get(tid)
            if piece is None:
                piece = tokenizer.decode(
                    [tid], skip_special_tokens=False, clean_up_tokenization_spaces=False
                )
                piece_cache[tid] = piece
            out.append((tid, piece))
        return out

    def _encode_batch(batch: dict[str, list[str]]) -> dict[str, list[list[int]]]:
        prompts = [format_prompt(u) for u in batch["upper"]]
        p_enc = tokenizer(prompts, add_special_tokens=False)["input_ids"]
        t_enc = tokenizer(batch["lower"], add_special_tokens=False)["input_ids"]
        out_ids, out_labels, out_masks = [], [], []
        for u, p_ids, t_ids in zip(batch["upper"], p_enc, t_enc):
            if char_split_prob > 0.0 and rng.random() < char_split_prob:
                split_u_ids, modified = build_split_upper_token_ids(
                    u, _tok_with_pieces, split_all_cjk=True
                )
                if modified:
                    p_ids = [*prefix_ids, *split_u_ids, *sep_ids]
            ex = build_sft_example(p_ids, t_ids, eos_token_id=eos_id, max_length=max_length)
            out_ids.append(ex["input_ids"])
            out_labels.append(ex["labels"])
            out_masks.append(ex["attention_mask"])
        return {"input_ids": out_ids, "labels": out_labels, "attention_mask": out_masks}

    ds = Dataset.from_list(rows)
    return ds.map(
        _encode_batch,
        batched=True,
        batch_size=4096,
        remove_columns=ds.column_names,
        desc="Tokenizing couplets",
    )


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Stage-1 SFT for Qwen3.5 text-only couplets")
    parser.add_argument(
        "--model-id",
        type=str,
        default="Qwen/Qwen3.5-2B-Base",
        help="HF model ID or local checkpoint (e.g. Qwen3.5-2B-Base or 0.8B-Base)",
    )
    parser.add_argument("--train-file", type=Path, default=Path("data/processed/train_clean.jsonl"))
    parser.add_argument("--val-file", type=Path, default=Path("data/processed/val_classical.jsonl"))
    parser.add_argument("--modern-preview-file", type=Path, default=Path("data/test_modern.jsonl"))
    parser.add_argument(
        "--mix-modern-jsonl",
        type=Path,
        default=None,
        help="Optional v2 synthetic modern couplets JSONL to mix into training",
    )
    parser.add_argument("--mix-modern-repeat", type=int, default=1)
    parser.add_argument(
        "--char-split-prob",
        type=float,
        default=0.0,
        help="Probability of splitting multi-char CJK tokens in upper prompt (v2 BPE-dropout)",
    )
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--mode", choices=("full", "lora"), default="full")
    parser.add_argument("--lora-r", type=int, default=64)
    parser.add_argument("--lora-alpha", type=int, default=128)
    parser.add_argument("--lora-dropout", type=float, default=0.0)
    parser.add_argument("--merge-and-save", action="store_true", default=True)
    parser.add_argument("--epochs", type=float, default=2.0)
    parser.add_argument("--max-steps", type=int, default=-1)
    parser.add_argument("--max-train-samples", type=int, default=None)
    parser.add_argument("--batch-size", type=int, default=128)
    parser.add_argument("--eval-batch-size", type=int, default=128)
    parser.add_argument("--grad-accum", type=int, default=2)
    parser.add_argument("--lr", type=float, default=None)
    parser.add_argument("--warmup-ratio", type=float, default=0.03)
    parser.add_argument("--weight-decay", type=float, default=0.01)
    parser.add_argument("--max-length", type=int, default=160)
    parser.add_argument("--eval-fraction", type=float, default=0.25)
    parser.add_argument(
        "--save-steps",
        type=int,
        default=0,
        help="Override checkpoint save interval in steps (0 = match eval_steps)",
    )
    parser.add_argument("--optim", type=str, default="adamw_torch_fused")
    parser.add_argument("--grad-checkpointing", action="store_true")
    parser.add_argument("--resume-from-checkpoint", type=str, default=None)
    parser.add_argument(
        "--precision",
        choices=("auto", "bf16", "fp16"),
        default="auto",
        help="auto uses bf16 on sm_80+ (A100/H100/5080) and fp16 AMP on sm_75 (T4)",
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
        print(f"[sft] Detected CUDA compute capability: sm_{major}{minor}")
        if major >= 8:
            return True, False
        return False, True
    return False, False


def main() -> None:
    args = parse_args()

    import torch
    from transformers import (
        AutoTokenizer,
        Qwen3_5ForCausalLM,
        Trainer,
        TrainerCallback,
        TrainingArguments,
    )

    _check_accelerated_kernels()
    use_bf16, use_fp16 = _resolve_precision(args.precision)
    if use_fp16 and args.mode == "full":
        # Full-model FP16 weights cannot be unscaled by GradScaler; load FP32 master weights
        # when doing full FT with fp16 AMP, or use LoRA on 16GB T4.
        load_dtype = torch.float32
    elif use_bf16:
        load_dtype = torch.bfloat16
    elif use_fp16:
        load_dtype = torch.float16
    else:
        load_dtype = torch.float32

    print(
        f"[sft] Precision config: bf16={use_bf16}, fp16={use_fp16}, "
        f"load_dtype={load_dtype}, mode={args.mode}"
    )

    tokenizer = AutoTokenizer.from_pretrained(args.model_id)
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token = tokenizer.eos_token

    print(f"[sft] Loading text-only Qwen3_5ForCausalLM from {args.model_id} (vision dropped)")
    model = Qwen3_5ForCausalLM.from_pretrained(
        args.model_id,
        dtype=load_dtype,
    )
    model.config.use_cache = False

    if args.grad_checkpointing:
        model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})

    if args.mode == "lora":
        from peft import LoraConfig, get_peft_model

        lora_cfg = LoraConfig(
            r=args.lora_r,
            lora_alpha=args.lora_alpha,
            lora_dropout=args.lora_dropout,
            bias="none",
            task_type="CAUSAL_LM",
            target_modules=list(LORA_TARGET_MODULES),
        )
        model = get_peft_model(model, lora_cfg)
        # Keep trainable LoRA weights in FP32 so GradScaler under FP16 AMP never fails.
        if use_fp16:
            for p in model.parameters():
                if p.requires_grad and p.dtype != torch.float32:
                    p.data = p.data.to(torch.float32)
        if args.grad_checkpointing and hasattr(model, "enable_input_require_grads"):
            model.enable_input_require_grads()
        model.print_trainable_parameters()

    total_params = sum(p.numel() for p in model.parameters())
    trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(
        f"[sft] Parameters: total={total_params / 1e6:.1f}M, "
        f"trainable={trainable_params / 1e6:.1f}M ({100 * trainable_params / total_params:.1f}%)"
    )

    train_rows = _load_jsonl_pairs(args.train_file)
    if args.mix_modern_jsonl is not None:
        modern_rows = _load_jsonl_pairs(args.mix_modern_jsonl)
        train_rows.extend(modern_rows * max(1, args.mix_modern_repeat))
        print(
            f"[sft] Mixed {len(modern_rows)} x {args.mix_modern_repeat} modern couplets into train"
        )

    rng = random.Random(args.seed)
    rng.shuffle(train_rows)
    if args.max_train_samples:
        train_rows = train_rows[: args.max_train_samples]

    val_rows = _load_jsonl_pairs(args.val_file)
    train_ds = _build_hf_dataset(
        train_rows,
        tokenizer,
        args.max_length,
        char_split_prob=args.char_split_prob,
        seed=args.seed,
    )
    val_ds = _build_hf_dataset(val_rows, tokenizer, args.max_length)

    lr = args.lr if args.lr is not None else (2e-4 if args.mode == "lora" else 2e-5)
    steps_per_epoch = max(1, len(train_ds) // (args.batch_size * args.grad_accum))
    eval_steps = max(10, int(steps_per_epoch * args.eval_fraction))
    if args.max_steps > 0:
        eval_steps = min(eval_steps, max(5, args.max_steps // 2))

    preview_uppers = _load_sample_uppers(args.modern_preview_file, limit=6)

    class PreviewCallback(TrainerCallback):
        def on_evaluate(self, cb_args: Any, state: Any, control: Any, model: Any = None, **kw: Any):
            if model is None or not state.is_world_process_zero:
                return
            was_training = model.training
            prev_cache = getattr(model.config, "use_cache", False)
            model.eval()
            model.config.use_cache = True
            print(f"\n[preview @ step {state.global_step}]")
            with torch.no_grad():
                for u in preview_uppers:
                    enc = tokenizer(format_prompt(u), return_tensors="pt").to(model.device)
                    out = model.generate(
                        **enc,
                        max_new_tokens=40,
                        do_sample=False,
                        pad_token_id=tokenizer.pad_token_id,
                        eos_token_id=tokenizer.eos_token_id,
                    )
                    gen = tokenizer.decode(
                        out[0][enc["input_ids"].shape[1] :], skip_special_tokens=True
                    )
                    lower = extract_lower_from_completion(gen)
                    sc = evaluate_pair(u, lower)
                    flag = "PASS" if sc.strict_pass else f"len={sc.length_ok},tone={sc.end_tone_ok}"
                    print(f"  {u} -> {lower}  [{flag}, meter={sc.meter_score:.2f}]")
            model.config.use_cache = prev_cache
            if was_training:
                model.train()

    optim_name = args.optim
    if use_fp16 and optim_name == "adamw_torch_fused":
        # Safe across Turing/PyTorch versions with GradScaler
        optim_name = "adamw_torch"

    total_train_steps = (
        args.max_steps
        if args.max_steps > 0
        else max(1, int(steps_per_epoch * args.epochs))
    )
    warmup_steps = max(1, int(total_train_steps * args.warmup_ratio))

    save_steps = args.save_steps if args.save_steps > 0 else eval_steps

    training_args = TrainingArguments(
        output_dir=str(args.output_dir),
        num_train_epochs=args.epochs,
        max_steps=args.max_steps,
        per_device_train_batch_size=args.batch_size,
        per_device_eval_batch_size=args.eval_batch_size,
        gradient_accumulation_steps=args.grad_accum,
        learning_rate=lr,
        lr_scheduler_type="cosine",
        warmup_steps=warmup_steps,
        weight_decay=args.weight_decay,
        max_grad_norm=1.0,
        bf16=use_bf16,
        fp16=use_fp16,
        tf32=use_bf16,
        optim=optim_name,
        logging_steps=25,
        eval_strategy="steps",
        eval_steps=eval_steps,
        save_strategy="steps",
        save_steps=save_steps,
        save_total_limit=4,
        load_best_model_at_end=False,
        prediction_loss_only=True,
        dataloader_num_workers=2,
        report_to="none",
        seed=args.seed,
        remove_unused_columns=False,
    )

    collator = TorchCoupletSFTCollator(pad_token_id=tokenizer.pad_token_id)

    # Pre-order training dataset with length-bucketed batches so short 5/7-char couplets
    # are not padded out by occasional long couplets (replaces removed group_by_length).
    train_lengths = [len(ids) for ids in train_ds["input_ids"]]
    bucket_order = build_length_bucketed_indices(
        train_lengths, batch_size=args.batch_size, seed=args.seed
    )
    train_ds = train_ds.select(bucket_order)

    import torch.nn.functional as F
    from torch.utils.data import SequentialSampler

    class FastCoupletTrainer(Trainer):
        """Computes lm_head + FP32 CE strictly on valid target tokens (labels != -100).

        With Qwen3.5's 248k vocab, skipping prompt & padding positions cuts lm_head FLOPs
        and logits VRAM by ~70% with exact numerical equivalence (diff < 1e-5).
        """

        def _get_train_sampler(self, train_dataset: Any = None) -> Any:
            ds = train_dataset if train_dataset is not None else self.train_dataset
            return SequentialSampler(ds)

        def compute_loss(
            self,
            model: Any,
            inputs: dict[str, Any],
            return_outputs: bool = False,
            num_items_in_batch: Any = None,
        ) -> Any:
            labels = inputs["labels"]
            base = model.get_base_model() if hasattr(model, "get_base_model") else model
            outputs = base.model(
                input_ids=inputs["input_ids"],
                attention_mask=inputs["attention_mask"],
                use_cache=False,
            )
            hidden = outputs.last_hidden_state[:, :-1, :]
            shift_labels = labels[:, 1:]
            valid = shift_labels != -100
            valid_hidden = hidden[valid]
            valid_labels = shift_labels[valid]
            logits = base.lm_head(valid_hidden)
            if num_items_in_batch is not None:
                loss = (
                    F.cross_entropy(logits.float(), valid_labels, reduction="sum")
                    / num_items_in_batch
                )
            else:
                loss = F.cross_entropy(logits.float(), valid_labels, reduction="mean")
            return (loss, outputs) if return_outputs else loss

    trainer = FastCoupletTrainer(
        model=model,
        args=training_args,
        train_dataset=train_ds,
        eval_dataset=val_ds,
        data_collator=collator,
        callbacks=[PreviewCallback()],
    )

    resume_arg: bool | str | None = args.resume_from_checkpoint
    if resume_arg == "auto":
        ckpts = sorted(args.output_dir.glob("checkpoint-*"))
        resume_arg = str(ckpts[-1]) if ckpts else None
    trainer.train(resume_from_checkpoint=resume_arg)

    if torch.cuda.is_available():
        peak_gb = torch.cuda.max_memory_allocated() / (1024**3)
        print(f"[sft] Peak CUDA memory allocated: {peak_gb:.2f} GB")

    final_dir = args.output_dir / "final"
    final_dir.mkdir(parents=True, exist_ok=True)
    if args.mode == "lora" and args.merge_and_save:
        print(f"[sft] Saving LoRA adapter + merging text-only weights at {final_dir}")
        adapter_dir = args.output_dir / "lora_adapter"
        model.save_pretrained(adapter_dir)
        merged = model.merge_and_unload()
        merged.to(torch.bfloat16).save_pretrained(final_dir, safe_serialization=True)
    else:
        model.to(torch.bfloat16).save_pretrained(final_dir, safe_serialization=True)
    tokenizer.save_pretrained(final_dir)

    meta = {
        "base_model": args.model_id,
        "mode": args.mode,
        "lr": lr,
        "epochs": args.epochs,
        "train_samples": len(train_ds),
        "val_samples": len(val_ds),
    }
    (args.output_dir / "run_meta.json").write_text(
        json.dumps(meta, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    print(f"[sft] Done. Saved text-only checkpoint to {final_dir}")


if __name__ == "__main__":
    main()
