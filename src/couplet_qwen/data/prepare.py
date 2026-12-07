"""Data download, cleaning, deduplication, and leak-free splitting for wb14123/couplet."""

from __future__ import annotations

import argparse
import csv
import gzip
import json
import random
from collections import Counter, defaultdict
from pathlib import Path
from typing import Iterable

from couplet_qwen.prompts import format_prompt
from couplet_qwen.rules import evaluate_pair, has_repeat, is_cjk, is_punct, normalize_couplet

DATASET_ID = "wb14123/couplet"


def _iter_raw_pairs_from_csv(path: Path) -> Iterable[tuple[str, str]]:
    opener = gzip.open if path.suffix == ".gz" else open
    with opener(path, "rt", encoding="utf-8") as f:
        reader = csv.reader(f)
        header = next(reader, None)
        if header and len(header) >= 2 and header[0].lower() not in ("in", "upper", "src", "input"):
            yield header[0], header[1]
        for row in reader:
            if len(row) >= 2:
                yield row[0], row[1]


def _iter_raw_pairs_from_hf(dataset_id: str = DATASET_ID) -> Iterable[tuple[str, str]]:
    from datasets import load_dataset

    ds_dict = load_dataset(dataset_id)
    for split_name in ds_dict:
        split = ds_dict[split_name]
        cols = split.column_names
        # wb14123/couplet typically uses ("in", "out") or ("input", "output") or first 2 columns.
        c_in = next((c for c in ("in", "input", "upper", "src") if c in cols), cols[0])
        c_out = next((c for c in ("out", "output", "lower", "tgt") if c in cols), cols[1])
        for row in split:
            yield str(row[c_in]), str(row[c_out])


def _length_bucket(text: str) -> str:
    n = sum(1 for ch in text if not is_punct(ch))
    rep = "rep" if has_repeat(text) else "std"
    if n <= 5:
        return f"len_le5_{rep}"
    if n <= 7:
        return f"len_6_7_{rep}"
    if n <= 11:
        return f"len_8_11_{rep}"
    return f"len_ge12_{rep}"


def clean_pairs(
    raw_pairs: Iterable[tuple[str, str]],
) -> tuple[list[tuple[str, str]], dict[str, int]]:
    """Normalize, filter corrupt/dirty rows, and deduplicate exact (upper, lower) pairs."""
    stats = Counter()
    seen: set[tuple[str, str]] = set()
    cleaned: list[tuple[str, str]] = []

    for raw_u, raw_d in raw_pairs:
        stats["raw_total"] += 1
        u = normalize_couplet(raw_u)
        d = normalize_couplet(raw_d)

        if not u or not d:
            stats["drop_empty"] += 1
            continue
        if len(u) != len(d):
            stats["drop_length_mismatch"] += 1
            continue
        if len(u) < 2 or len(u) > 64:
            stats["drop_length_range"] += 1
            continue
        if u == d:
            stats["drop_identical"] += 1
            continue

        non_punct_u = [ch for ch in u if not is_punct(ch)]
        non_punct_d = [ch for ch in d if not is_punct(ch)]
        if not non_punct_u or len(non_punct_u) != len(non_punct_d):
            stats["drop_punct_mismatch"] += 1
            continue

        # Require clean CJK-dominant text on both sides.
        if (
            sum(is_cjk(ch) for ch in non_punct_u) / len(non_punct_u) < 0.85
            or sum(is_cjk(ch) for ch in non_punct_d) / len(non_punct_d) < 0.85
        ):
            stats["drop_non_cjk"] += 1
            continue

        # Drop severely colliding rows (>50% identical characters at the same position).
        collisions = sum(1 for a, b in zip(non_punct_u, non_punct_d) if a == b)
        if collisions > len(non_punct_u) * 0.5:
            stats["drop_high_collision"] += 1
            continue

        pair = (u, d)
        if pair in seen:
            stats["drop_duplicate"] += 1
            continue
        seen.add(pair)
        cleaned.append(pair)

    stats["clean_total"] = len(cleaned)
    return cleaned, dict(stats)


def split_leak_free(
    pairs: list[tuple[str, str]],
    val_size: int = 2000,
    test_size: int = 2000,
    grpo_size: int = 15000,
    seed: int = 42,
) -> dict[str, list[tuple[str, str]]]:
    """Group by `upper` first so no upper couplet leaks across train/val/test,
    and stratify val/test across length and repeat-pattern buckets."""
    rng = random.Random(seed)
    by_upper: dict[str, list[tuple[str, str]]] = defaultdict(list)
    for u, d in pairs:
        by_upper[u].append((u, d))

    # Bucket unique uppers for stratified sampling of holdout sets.
    buckets: dict[str, list[str]] = defaultdict(list)
    for u in by_upper:
        buckets[_length_bucket(u)].append(u)
    for b_uppers in buckets.values():
        rng.shuffle(b_uppers)

    total_unique = len(by_upper)
    holdout_target = min(val_size + test_size, max(0, total_unique // 3))

    holdout_uppers: list[str] = []
    # Proportional allocation across buckets.
    for _, b_uppers in sorted(buckets.items()):
        quota = round(holdout_target * (len(b_uppers) / max(total_unique, 1)))
        quota = min(quota, len(b_uppers))
        holdout_uppers.extend(b_uppers[:quota])

    # Top up or trim to exact holdout_target.
    holdout_set = set(holdout_uppers)
    if len(holdout_uppers) < holdout_target:
        remaining = [u for u in by_upper if u not in holdout_set]
        rng.shuffle(remaining)
        need = holdout_target - len(holdout_uppers)
        holdout_uppers.extend(remaining[:need])
    elif len(holdout_uppers) > holdout_target:
        rng.shuffle(holdout_uppers)
        holdout_uppers = holdout_uppers[:holdout_target]

    rng.shuffle(holdout_uppers)
    actual_val = min(val_size, len(holdout_uppers) // 2)
    val_uppers = set(holdout_uppers[:actual_val])
    test_uppers = set(holdout_uppers[actual_val : actual_val + test_size])

    train_pairs: list[tuple[str, str]] = []
    val_pairs: list[tuple[str, str]] = []
    test_pairs: list[tuple[str, str]] = []

    for u, group in by_upper.items():
        if u in val_uppers:
            # Pick one deterministic representative per unique upper for clean 1-to-1 evaluation.
            val_pairs.append(group[0])
        elif u in test_uppers:
            test_pairs.append(group[0])
        else:
            train_pairs.extend(group)

    rng.shuffle(train_pairs)
    rng.shuffle(val_pairs)
    rng.shuffle(test_pairs)

    # Sample diverse GRPO prompts strictly from training uppers (oversample repeat & long couplets).
    train_uppers_unique = list({u for u, _ in train_pairs})
    rep_uppers = [u for u in train_uppers_unique if has_repeat(u)]
    std_uppers = [u for u in train_uppers_unique if not has_repeat(u)]
    rng.shuffle(rep_uppers)
    rng.shuffle(std_uppers)

    n_grpo = min(grpo_size, len(train_uppers_unique))
    n_rep = min(len(rep_uppers), int(n_grpo * 0.2))
    selected_grpo = rep_uppers[:n_rep] + std_uppers[: max(0, n_grpo - n_rep)]
    rng.shuffle(selected_grpo)
    grpo_pairs = [(u, by_upper[u][0][1]) for u in selected_grpo]

    # Safety assertions against leakage.
    train_u_set = {u for u, _ in train_pairs}
    val_u_set = {u for u, _ in val_pairs}
    test_u_set = {u for u, _ in test_pairs}
    assert train_u_set.isdisjoint(val_u_set), "Data leakage between train and val!"
    assert train_u_set.isdisjoint(test_u_set), "Data leakage between train and test!"
    assert val_u_set.isdisjoint(test_u_set), "Data leakage between val and test!"

    return {
        "train": train_pairs,
        "val": val_pairs,
        "test": test_pairs,
        "grpo": grpo_pairs,
    }


def _write_jsonl(path: Path, pairs: list[tuple[str, str]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as f:
        for u, d in pairs:
            rec = {"upper": u, "lower": d, "prompt": format_prompt(u)}
            f.write(json.dumps(rec, ensure_ascii=False) + "\n")


def _write_imatrix_calibration(path: Path, val_pairs: list[tuple[str, str]]) -> None:
    """Create calibration corpus for llama-imatrix from held-out validation couplets."""
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as f:
        for u, d in val_pairs:
            f.write(f"上联：{u}\n下联：{d}\n\n")


def summarize_split(pairs: list[tuple[str, str]], sample_limit: int = 2000) -> dict[str, object]:
    sample = pairs[:sample_limit]
    if not sample:
        return {"count": 0}
    scores = [evaluate_pair(u, d) for u, d in sample]
    n = len(scores)
    rep_scores = [s for s in scores if s.has_upper_repeat]
    return {
        "count": len(pairs),
        "sampled_for_metrics": n,
        "length_ok_rate": round(sum(s.length_ok for s in scores) / n, 4),
        "punct_ok_rate": round(sum(s.punct_ok for s in scores) / n, 4),
        "no_same_pos_rate": round(sum(s.no_same_pos_char for s in scores) / n, 4),
        "repeat_ratio": round(len(rep_scores) / n, 4),
        "repeat_mirror_rate": (
            round(sum(s.repeat_mirror_ok for s in rep_scores) / len(rep_scores), 4)
            if rep_scores
            else None
        ),
        "end_tone_ok_rate": round(sum(s.end_tone_ok for s in scores) / n, 4),
        "traditional_end_rate": round(sum(s.traditional_end_ok for s in scores) / n, 4),
        "avg_meter_score": round(sum(s.meter_score for s in scores) / n, 4),
        "strict_pass_rate": round(sum(s.strict_pass for s in scores) / n, 4),
    }


def prepare_dataset(
    output_dir: Path,
    input_csv: Path | None = None,
    dataset_id: str = DATASET_ID,
    val_size: int = 2000,
    test_size: int = 2000,
    grpo_size: int = 15000,
    seed: int = 42,
) -> dict[str, object]:
    raw_pairs = (
        _iter_raw_pairs_from_csv(input_csv)
        if input_csv is not None
        else _iter_raw_pairs_from_hf(dataset_id)
    )
    cleaned, clean_stats = clean_pairs(raw_pairs)
    splits = split_leak_free(
        cleaned,
        val_size=val_size,
        test_size=test_size,
        grpo_size=grpo_size,
        seed=seed,
    )

    output_dir.mkdir(parents=True, exist_ok=True)
    _write_jsonl(output_dir / "train_clean.jsonl", splits["train"])
    _write_jsonl(output_dir / "val_classical.jsonl", splits["val"])
    _write_jsonl(output_dir / "test_classical.jsonl", splits["test"])
    _write_jsonl(output_dir / "grpo_prompts.jsonl", splits["grpo"])
    _write_imatrix_calibration(output_dir / "val_imatrix.txt", splits["val"])

    report = {
        "source": str(input_csv) if input_csv else dataset_id,
        "seed": seed,
        "cleaning": clean_stats,
        "splits": {
            "train": summarize_split(splits["train"], sample_limit=2000),
            "val": summarize_split(splits["val"], sample_limit=len(splits["val"])),
            "test": summarize_split(splits["test"], sample_limit=len(splits["test"])),
            "grpo": {"count": len(splits["grpo"])},
        },
    }
    (output_dir / "stats.json").write_text(
        json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    return report


def main() -> None:
    parser = argparse.ArgumentParser(description="Prepare clean leak-free couplet splits.")
    parser.add_argument("--output-dir", type=Path, default=Path("data/processed"))
    parser.add_argument("--input-csv", type=Path, default=None, help="Optional local CSV/CSV.GZ")
    parser.add_argument("--dataset-id", type=str, default=DATASET_ID)
    parser.add_argument("--val-size", type=int, default=2000)
    parser.add_argument("--test-size", type=int, default=2000)
    parser.add_argument("--grpo-size", type=int, default=15000)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    report = prepare_dataset(
        output_dir=args.output_dir,
        input_csv=args.input_csv,
        dataset_id=args.dataset_id,
        val_size=args.val_size,
        test_size=args.test_size,
        grpo_size=args.grpo_size,
        seed=args.seed,
    )
    print(json.dumps(report, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
