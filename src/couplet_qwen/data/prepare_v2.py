"""Build leak-free v2 continual-SFT and GRPO datasets from train_clean + v2 modern/BPE pools.

Design targets every v1 failure mode without external proprietary data:
  1. Balanced tonal opposition (ping->ze): flips strict ze->ping real human pairs `(lower, upper)`
     so ping-ending modern uppers stop collapsing to ping-ending lowers (~22% of SFT, 25% of GRPO).
  2. Absorbed-'的' 3-char BPE counting: mixes real `之->的` transformed classical pairs plus
     Token-Split Self-Distilled `XX的`/`的XX` modern pairs (strictly excluding every upper and
     every 3-char '的' token present in held-out `data/test_de_bpe.jsonl` and `test_modern.jsonl`).
  3. Repeat/palindrome & long multi-clause couplets: oversamples verified strict repeat & long
     classical pairs in both SFT and GRPO.
  4. Zero catastrophic forgetting: keeps ~57% classical replay from `train_clean.jsonl`.
"""

from __future__ import annotations

import argparse
import json
import random
from pathlib import Path

from couplet_qwen.prompts import format_prompt
from couplet_qwen.rules import evaluate_pair, get_tones, has_repeat, is_punct, normalize_couplet


def _load_jsonl(path: Path) -> list[dict[str, str]]:
    if not path.exists():
        return []
    rows: list[dict[str, str]] = []
    with path.open("r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                rows.append(json.loads(line))
    return rows


def _end_tone(text: str) -> str:
    chars = "".join(ch for ch in text if not is_punct(ch))
    if not chars:
        return "unknown"
    return get_tones(chars)[-1]


def _collect_forbidden_uppers(paths: list[Path]) -> set[str]:
    forbidden: set[str] = set()
    for p in paths:
        for obj in _load_jsonl(p):
            u = normalize_couplet(obj.get("upper", ""))
            if u:
                forbidden.add(u)
            d = normalize_couplet(obj.get("lower", ""))
            if d:
                forbidden.add(d)
    return forbidden


def prepare_v2_datasets(
    train_clean_file: Path = Path("data/processed/train_clean.jsonl"),
    v2_modern_sft_file: Path = Path("data/v2_de_modern_sft.jsonl"),
    v2_modern_grpo_file: Path = Path("data/v2_de_modern_grpo_prompts.jsonl"),
    holdout_files: list[Path] | None = None,
    output_dir: Path = Path("data/processed"),
    classical_replay_n: int = 90000,
    flipped_ping_n: int = 35000,
    repeat_long_n: int = 20000,
    modern_sft_repeat: int = 10,
    grpo_total: int = 16000,
    seed: int = 2026,
) -> dict[str, object]:
    rng = random.Random(seed)
    if holdout_files is None:
        holdout_files = [
            Path("data/processed/val_classical.jsonl"),
            Path("data/processed/test_classical.jsonl"),
            Path("data/test_modern.jsonl"),
            Path("data/test_de_bpe.jsonl"),
        ]
    forbidden = _collect_forbidden_uppers(holdout_files)

    # Single streaming pass over train_clean.jsonl to collect clean pools
    all_train: list[tuple[str, str]] = []
    repeat_or_long_candidates: list[tuple[str, str]] = []
    zhi_candidates: list[tuple[str, str]] = []

    with train_clean_file.open("r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            obj = json.loads(line)
            u = normalize_couplet(obj["upper"])
            d = normalize_couplet(obj["lower"])
            if u in forbidden:
                continue
            all_train.append((u, d))
            if has_repeat(u) or len(u) >= 10:
                repeat_or_long_candidates.append((u, d))
            if "之" in u and "的" not in u:
                zhi_candidates.append((u, d))

    rng.shuffle(all_train)
    rng.shuffle(repeat_or_long_candidates)
    rng.shuffle(zhi_candidates)

    # 1. Classical replay
    classical_replay = all_train[:classical_replay_n]

    # 2. Flipped real human ping->ze pairs `(lower, upper)` where lower is NOT in forbidden
    #    and original (upper, lower) passes strict rules with ze->ping.
    flipped_ping: list[tuple[str, str]] = []
    seen_flipped_u: set[str] = set()
    for u, d in all_train:
        if len(flipped_ping) >= flipped_ping_n:
            break
        if d in forbidden or d in seen_flipped_u:
            continue
        if _end_tone(d) != "ping" or _end_tone(u) != "ze":
            continue
        if evaluate_pair(d, u).strict_pass:
            seen_flipped_u.add(d)
            flipped_ping.append((d, u))

    # 3. Oversampled verified strict repeat / long classical pairs
    repeat_long: list[tuple[str, str]] = []
    for u, d in repeat_or_long_candidates:
        if len(repeat_long) >= repeat_long_n:
            break
        if evaluate_pair(u, d).strict_pass:
            repeat_long.append((u, d))

    # 4. Real classical `之 -> 的` transformed pairs (keeps authentic human lower!)
    #    Exclude the exact 23 held-out 3-char '的' BPE tokens from test_de_bpe.jsonl so
    #    test_de_bpe remains a strict out-of-distribution generalization benchmark.
    heldout_de_tokens = frozenset(
        {
            "名字的", "感情的", "意义的", "结果的", "价值的", "未来的", "温度的", "故事的",
            "颜色的", "灵魂的", "记忆的", "希望的", "过去的", "城市的", "世界的", "未知的",
            "的问题", "的房间", "的世界", "的事情", "的时候", "的答案", "的秘密",
        }
    )

    zhi_to_de_pairs: list[tuple[str, str]] = []
    seen_zhi_u: set[str] = set()
    for u, d in zhi_candidates:
        if len(zhi_to_de_pairs) >= 600:
            break
        idx = u.find("之")
        if idx <= 0 or idx >= len(u) - 1:
            continue
        new_u = u[:idx] + "的" + u[idx + 1 :]
        if new_u in forbidden or new_u in seen_zhi_u:
            continue
        if any(tok in new_u for tok in heldout_de_tokens):
            continue
        if evaluate_pair(new_u, d).strict_pass:
            seen_zhi_u.add(new_u)
            zhi_to_de_pairs.append((new_u, d))

    # 5. Token-Split Self-Distilled modern & '的'-BPE SFT pairs
    modern_sft_raw = _load_jsonl(v2_modern_sft_file)
    modern_sft_pairs: list[tuple[str, str]] = []
    for obj in modern_sft_raw:
        u = normalize_couplet(obj["upper"])
        d = normalize_couplet(obj["lower"])
        if u in forbidden or any(tok in u for tok in heldout_de_tokens):
            continue
        if evaluate_pair(u, d).strict_pass:
            modern_sft_pairs.append((u, d))

    # Combine v2 SFT dataset
    v2_sft: list[tuple[str, str]] = []
    v2_sft.extend(classical_replay)
    v2_sft.extend(flipped_ping)
    v2_sft.extend(repeat_long)
    v2_sft.extend(zhi_to_de_pairs * 4)
    v2_sft.extend(modern_sft_pairs * max(1, modern_sft_repeat))
    rng.shuffle(v2_sft)

    # Build v2 GRPO prompts: 30% classical ze, 25% flipped ping, 15% repeat, 10% long, 20% modern
    n_cls = int(grpo_total * 0.30)
    n_ping = int(grpo_total * 0.25)
    n_rep = int(grpo_total * 0.15)
    n_long = int(grpo_total * 0.10)
    n_mod = grpo_total - (n_cls + n_ping + n_rep + n_long)

    grpo_seen: set[str] = set()
    grpo_rows: list[dict[str, str]] = []

    def _add_grpo(items: list[str], limit: int, source: str) -> int:
        added = 0
        for u in items:
            if added >= limit:
                break
            u = normalize_couplet(u)
            if not u or u in forbidden or u in grpo_seen:
                continue
            grpo_seen.add(u)
            grpo_rows.append({"upper": u, "prompt": format_prompt(u), "source": source})
            added += 1
        return added

    # Modern & '的'-BPE GRPO prompts
    mod_pool = [
        normalize_couplet(x["upper"])
        for x in _load_jsonl(v2_modern_grpo_file)
        if not any(tok in normalize_couplet(x["upper"]) for tok in heldout_de_tokens)
    ] + [u for u, _ in zhi_to_de_pairs]
    rng.shuffle(mod_pool)

    rep_only = [u for u, _ in repeat_or_long_candidates if has_repeat(u)]
    long_only = [u for u, _ in repeat_or_long_candidates if len(u) >= 10 and not has_repeat(u)]
    ping_only = [u for u, _ in flipped_ping]
    cls_only = [u for u, _ in classical_replay]

    c_mod = _add_grpo(mod_pool, n_mod, "v2_de_modern")
    c_ping = _add_grpo(ping_only, n_ping, "v2_ping_flipped")
    c_rep = _add_grpo(rep_only, n_rep, "v2_repeat")
    c_long = _add_grpo(long_only, n_long, "v2_long")
    c_cls = _add_grpo(cls_only, grpo_total - len(grpo_rows), "v2_classical")
    rng.shuffle(grpo_rows)

    # Hard zero-leakage assertions!
    sft_u_set = {u for u, _ in v2_sft}
    grpo_u_set = {r["upper"] for r in grpo_rows}
    assert sft_u_set.isdisjoint(forbidden), "Leakage detected in v2 SFT!"
    assert grpo_u_set.isdisjoint(forbidden), "Leakage detected in v2 GRPO!"

    output_dir.mkdir(parents=True, exist_ok=True)
    sft_path = output_dir / "train_v2_sft.jsonl"
    with sft_path.open("w", encoding="utf-8") as f:
        for u, d in v2_sft:
            f.write(
                json.dumps({"upper": u, "lower": d, "prompt": format_prompt(u)}, ensure_ascii=False)
                + "\n"
            )

    grpo_path = output_dir / "grpo_prompts_v2.jsonl"
    with grpo_path.open("w", encoding="utf-8") as f:
        for r in grpo_rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")

    stats = {
        "seed": seed,
        "forbidden_holdout_count": len(forbidden),
        "heldout_de_tokens_count": len(heldout_de_tokens),
        "sft": {
            "total": len(v2_sft),
            "classical_replay": len(classical_replay),
            "flipped_ping_ze": len(flipped_ping),
            "repeat_long": len(repeat_long),
            "zhi_to_de_unique": len(zhi_to_de_pairs),
            "modern_self_distilled_unique": len(modern_sft_pairs),
            "modern_self_distilled_weighted": len(modern_sft_pairs) * max(1, modern_sft_repeat),
        },
        "grpo": {
            "total": len(grpo_rows),
            "v2_classical": c_cls,
            "v2_ping_flipped": c_ping,
            "v2_repeat": c_rep,
            "v2_long": c_long,
            "v2_de_modern": c_mod,
        },
    }
    (output_dir / "v2_stats.json").write_text(
        json.dumps(stats, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    return stats


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Prepare leak-free v2 continual-SFT & GRPO splits."
    )
    parser.add_argument(
        "--train-clean", type=Path, default=Path("data/processed/train_clean.jsonl")
    )
    parser.add_argument("--v2-modern-sft", type=Path, default=Path("data/v2_de_modern_sft.jsonl"))
    parser.add_argument(
        "--v2-modern-grpo", type=Path, default=Path("data/v2_de_modern_grpo_prompts.jsonl")
    )
    parser.add_argument("--output-dir", type=Path, default=Path("data/processed"))
    parser.add_argument("--seed", type=int, default=2026)
    args = parser.parse_args()

    stats = prepare_v2_datasets(
        train_clean_file=args.train_clean,
        v2_modern_sft_file=args.v2_modern_sft,
        v2_modern_grpo_file=args.v2_modern_grpo,
        output_dir=args.output_dir,
        seed=args.seed,
    )
    print(json.dumps(stats, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
