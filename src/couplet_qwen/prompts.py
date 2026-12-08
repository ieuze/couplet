"""Shared prompt formatting, BPE-safe upper token splitting, and completion extraction utilities."""

from __future__ import annotations

from typing import Awaitable, Callable

from couplet_qwen.rules import is_cjk

PROMPT_PREFIX = "上联："
PROMPT_SEP = "\n下联："
EOS_TOKEN = "<|endoftext|>"


def format_prompt(upper: str) -> str:
    """Format the input upper couplet into the minimal fixed prompt."""
    return f"{PROMPT_PREFIX}{upper}{PROMPT_SEP}"


def split_de_segments(piece: str) -> list[str]:
    """Split a multi-character token containing '的' so '的' is always a standalone segment.

    Qwen3.5's BPE merges '的' into 2,697 three-char tokens (e.g. '名字的', '的问题'). Because
    classical couplet data almost never contains '的' (0.02%), the absorbed '的' is systematically
    under-counted by 1 character unless isolated into its own token slot.
    """
    if len(piece) < 2 or "的" not in piece:
        return [piece]
    segs: list[str] = []
    buf: list[str] = []
    for ch in piece:
        if ch == "的":
            if buf:
                segs.append("".join(buf))
                buf = []
            segs.append("的")
        else:
            buf.append(ch)
    if buf:
        segs.append("".join(buf))
    return segs


def _split_cjk_chars(piece: str) -> list[str]:
    """Split each CJK character in `piece` into a 1-char segment, preserving non-CJK runs."""
    segs: list[str] = []
    buf: list[str] = []
    for ch in piece:
        if is_cjk(ch):
            if buf:
                segs.append("".join(buf))
                buf = []
            segs.append(ch)
        else:
            buf.append(ch)
    if buf:
        segs.append("".join(buf))
    return segs


def plan_token_split(piece: str | None, *, split_all_cjk: bool = False) -> list[str] | None:
    """Return sub-segments to replace `piece`, or None if the token should be kept as-is."""
    if not isinstance(piece, str) or "\ufffd" in piece or len(piece) < 2:
        return None
    segs: list[str] | None = None
    if split_all_cjk and any(is_cjk(ch) for ch in piece):
        segs = _split_cjk_chars(piece)
    elif "的" in piece:
        segs = split_de_segments(piece)
    if segs is not None and len(segs) > 1:
        return segs
    return None


def build_split_upper_token_ids(
    upper: str,
    tokenize_with_pieces: Callable[[str], list[tuple[int, str | None]]],
    *,
    split_all_cjk: bool = False,
) -> tuple[list[int], bool]:
    """Tokenize `upper` while breaking BPE merges that cause character-count misalignments.

    - `split_all_cjk=False`: isolates '的' out of any multi-char token containing '的'
      (e.g. '名字的' -> ['名字', '的'], '的问题' -> ['的', '问题']).
    - `split_all_cjk=True`: splits all multi-char tokens containing CJK characters into
      single characters (used on length-mismatch fallback retries).

    Returns `(token_ids, was_modified)`. Any token with `piece=None` or containing U+FFFD
    (partial UTF-8 bytes) is passed through untouched to preserve byte-exact decoding.
    """
    tokens = tokenize_with_pieces(upper)
    out_ids: list[int] = []
    modified = False

    for tid, piece in tokens:
        segs = plan_token_split(piece, split_all_cjk=split_all_cjk)
        if segs is not None:
            sub_ids: list[int] = []
            for seg in segs:
                sub_toks = tokenize_with_pieces(seg)
                sub_ids.extend(sub_tid for sub_tid, _ in sub_toks)
            if sub_ids:
                out_ids.extend(sub_ids)
                modified = True
                continue
        out_ids.append(tid)

    return out_ids, modified


async def abuild_split_upper_token_ids(
    upper: str,
    tokenize_with_pieces: Callable[[str], Awaitable[list[tuple[int, str | None]]]],
    *,
    split_all_cjk: bool = False,
) -> tuple[list[int], bool]:
    """Async counterpart to `build_split_upper_token_ids` for async HTTP llama-server callers."""
    tokens = await tokenize_with_pieces(upper)
    out_ids: list[int] = []
    modified = False

    for tid, piece in tokens:
        segs = plan_token_split(piece, split_all_cjk=split_all_cjk)
        if segs is not None:
            sub_ids: list[int] = []
            for seg in segs:
                sub_toks = await tokenize_with_pieces(seg)
                sub_ids.extend(sub_tid for sub_tid, _ in sub_toks)
            if sub_ids:
                out_ids.extend(sub_ids)
                modified = True
                continue
        out_ids.append(tid)

    return out_ids, modified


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
