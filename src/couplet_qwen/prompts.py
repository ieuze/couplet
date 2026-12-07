"""Shared prompt formatting and completion extraction utilities."""

from __future__ import annotations

PROMPT_PREFIX = "上联："
PROMPT_SEP = "\n下联："
EOS_TOKEN = "<|endoftext|>"


def format_prompt(upper: str) -> str:
    """Format the input upper couplet into the minimal fixed prompt."""
    return f"{PROMPT_PREFIX}{upper}{PROMPT_SEP}"


def format_training_pair(upper: str, lower: str, eos_token: str = EOS_TOKEN) -> tuple[str, str]:
    """Return (prompt, target_with_eos) for SFT training."""
    return format_prompt(upper), f"{lower}{eos_token}"


def extract_lower_from_completion(raw: str) -> str:
    """Extract the generated lower couplet from raw model completion text."""
    text = raw.strip()
    if EOS_TOKEN in text:
        text = text.split(EOS_TOKEN, 1)[0]
    # Stop at the first newline if the model keeps generating.
    if "\n" in text:
        text = text.split("\n", 1)[0]
    for prefix in ("下联：", "下联:", "对曰：", "对曰:"):
        if text.startswith(prefix):
            text = text[len(prefix) :]
            break
    return text.strip()
