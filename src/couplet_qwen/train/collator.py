"""Pure-Python & PyTorch collator for couplet SFT with EOS-safe label masking.

Critical invariant for Qwen3.5-Base:
  eos_token == pad_token == '<|endoftext|>' (id 248044).
Never mask labels by checking `token_id == pad_token_id`, because that would silently zero out
loss on the real target EOS token and cause the model to never stop generating.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Sequence

# Exact linear projection module names verified against Qwen/Qwen3.5-2B-Base and 0.8B-Base
# model.safetensors.index.json (covers full_attention GQA, linear_attention GDN, and MLP).
LORA_TARGET_MODULES: tuple[str, ...] = (
    # Full attention (GQA, every 4th layer)
    "q_proj",
    "k_proj",
    "v_proj",
    "o_proj",
    # Hybrid Gated DeltaNet (linear_attention, 3 of every 4 layers)
    "in_proj_qkv",
    "in_proj_z",
    "in_proj_a",
    "in_proj_b",
    "out_proj",
    # Feed-forward MLP
    "gate_proj",
    "up_proj",
    "down_proj",
)


def build_sft_example(
    prompt_ids: Sequence[int],
    target_ids: Sequence[int],
    eos_token_id: int,
    max_length: int = 160,
) -> dict[str, list[int]]:
    """Combine prompt and target token IDs with EOS appended and prompt tokens masked to -100."""
    target_with_eos = list(target_ids)
    if not target_with_eos or target_with_eos[-1] != eos_token_id:
        target_with_eos.append(eos_token_id)

    prompt_list = list(prompt_ids)
    total = len(prompt_list) + len(target_with_eos)
    if total > max_length:
        # Keep the full target+EOS whenever possible; trim prompt only if needed.
        keep_target = min(len(target_with_eos), max_length - 1)
        keep_prompt = max_length - keep_target
        prompt_list = prompt_list[:keep_prompt]
        target_with_eos = target_with_eos[: keep_target - 1] + [eos_token_id]

    input_ids = prompt_list + target_with_eos
    labels = [-100] * len(prompt_list) + target_with_eos
    attention_mask = [1] * len(input_ids)
    return {
        "input_ids": input_ids,
        "labels": labels,
        "attention_mask": attention_mask,
    }


def collate_sft_batch(
    features: Sequence[dict[str, Sequence[int]]],
    pad_token_id: int,
    pad_to_multiple_of: int | None = 8,
) -> dict[str, list[list[int]]]:
    """Right-pad a batch of SFT examples without ever masking the real target EOS token."""
    if not features:
        raise ValueError("Cannot collate an empty batch")

    max_len = max(len(f["input_ids"]) for f in features)
    if pad_to_multiple_of and max_len % pad_to_multiple_of != 0:
        max_len = ((max_len // pad_to_multiple_of) + 1) * pad_to_multiple_of

    batch_input_ids: list[list[int]] = []
    batch_labels: list[list[int]] = []
    batch_attention_mask: list[list[int]] = []

    for f in features:
        seq_len = len(f["input_ids"])
        pad_len = max_len - seq_len
        batch_input_ids.append(list(f["input_ids"]) + [pad_token_id] * pad_len)
        batch_labels.append(list(f["labels"]) + [-100] * pad_len)
        batch_attention_mask.append(list(f["attention_mask"]) + [0] * pad_len)

    return {
        "input_ids": batch_input_ids,
        "labels": batch_labels,
        "attention_mask": batch_attention_mask,
    }


@dataclass
class TorchCoupletSFTCollator:
    """PyTorch-ready wrapper around `collate_sft_batch` for HuggingFace Trainer."""

    pad_token_id: int
    pad_to_multiple_of: int | None = 8

    def __call__(self, features: Sequence[dict[str, Any]]) -> dict[str, Any]:
        import torch

        raw = collate_sft_batch(
            features,
            pad_token_id=self.pad_token_id,
            pad_to_multiple_of=self.pad_to_multiple_of,
        )
        return {
            "input_ids": torch.tensor(raw["input_ids"], dtype=torch.long),
            "labels": torch.tensor(raw["labels"], dtype=torch.long),
            "attention_mask": torch.tensor(raw["attention_mask"], dtype=torch.long),
        }


def build_length_bucketed_indices(
    lengths: Sequence[int],
    batch_size: int,
    seed: int = 42,
    megabatch_mult: int = 64,
) -> list[int]:
    """Group similar-length examples into batches while randomizing batch order.

    Prevents a single long couplet from forcing 3x padding across short 5/7-char batches,
    replacing `group_by_length` removed in transformers 5.26.
    """
    import random

    rng = random.Random(seed)
    n = len(lengths)
    if n == 0:
        return []
    indices = list(range(n))
    rng.shuffle(indices)

    mega = max(batch_size, batch_size * megabatch_mult)
    batches: list[list[int]] = []
    for start in range(0, n, mega):
        chunk = indices[start : start + mega]
        chunk.sort(key=lambda idx: lengths[idx])
        for b_start in range(0, len(chunk), batch_size):
            batches.append(chunk[b_start : b_start + batch_size])

    rng.shuffle(batches)
    return [idx for batch in batches for idx in batch]
