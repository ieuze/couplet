import csv
import json
from collections import Counter
from pathlib import Path

from couplet_qwen.data.prepare import prepare_dataset
from couplet_qwen.data.prepare_v2 import prepare_v2_datasets
from couplet_qwen.rules import evaluate_pair, get_tones


def test_prepare_dataset_cleaning_and_zero_leakage(tmp_path: Path):
    csv_path = tmp_path / "mini.csv"
    rows = [
        ("in", "out"),
        # Duplicate + same upper with two lowers (must stay in the same split!)
        ("春 风 又 绿 江 南 岸", "秋 月 重 辉 塞 北 天"),
        ("春 风 又 绿 江 南 岸", "秋 月 重 辉 塞 北 天"),
        ("春 风 又 绿 江 南 岸", "明 月 何 时 照 我 还"),
        # Dirty rows that must be dropped
        ("空", ""),
        ("长度不等测试", "短了"),
        ("完全相同测试", "完全相同测试"),
        ("abcdefg", "hijklmn"),
    ]
    # Add 40 distinct clean pairs across lengths and repeats
    for i in range(40):
        c1 = chr(0x4E00 + i)
        c2 = chr(0x4E50 + i)
        c3 = chr(0x4EA0 + i)
        c4 = chr(0x4EF0 + i)
        if i % 4 == 0:
            rows.append((f"{c1} {c2} {c1} {c2} 岸", f"{c3} {c4} {c3} {c4} 天"))
        else:
            rows.append((f"{c1} {c2} 风 云 岸", f"{c3} {c4} 雨 雪 天"))

    with csv_path.open("w", encoding="utf-8", newline="") as f:
        csv.writer(f).writerows(rows)

    out_dir = tmp_path / "out"
    report = prepare_dataset(
        output_dir=out_dir,
        input_csv=csv_path,
        val_size=6,
        test_size=6,
        grpo_size=15,
        seed=7,
    )
    assert report["cleaning"]["drop_duplicate"] == 1
    assert report["cleaning"]["drop_empty"] == 1
    assert report["cleaning"]["drop_length_mismatch"] == 1
    assert report["cleaning"]["drop_identical"] == 1
    assert report["cleaning"]["drop_non_cjk"] == 1

    def _read_uppers(name: str) -> set[str]:
        return {
            json.loads(ln)["upper"]
            for ln in (out_dir / name).read_text(encoding="utf-8").splitlines()
            if ln.strip()
        }

    train_u = _read_uppers("train_clean.jsonl")
    val_u = _read_uppers("val_classical.jsonl")
    test_u = _read_uppers("test_classical.jsonl")
    assert train_u.isdisjoint(val_u)
    assert train_u.isdisjoint(test_u)
    assert val_u.isdisjoint(test_u)
    assert (out_dir / "val_imatrix.txt").exists()
    assert (out_dir / "stats.json").exists()


def test_curated_modern_benchmark_integrity():
    path = Path("data/test_modern.jsonl")
    rows = [json.loads(ln) for ln in path.read_text(encoding="utf-8").splitlines() if ln.strip()]
    assert len(rows) == 100
    uppers = [r["upper"] for r in rows]
    assert len(set(uppers)) == 100
    counts = Counter(r["category"] for r in rows)
    assert counts == {
        "tech": 20,
        "acg_name": 20,
        "daily_meme": 20,
        "repeat_modern": 20,
        "long_mixed": 20,
    }


def test_de_bpe_benchmark_and_v2_prepare_zero_leakage(tmp_path: Path):
    de_path = Path("data/test_de_bpe.jsonl")
    de_rows = [
        json.loads(ln)
        for ln in de_path.read_text(encoding="utf-8").splitlines()
        if ln.strip()
    ]
    assert len(de_rows) == 50
    assert len({r["upper"] for r in de_rows}) == 50
    assert any(r["upper"] == "没有名字的怪物" for r in de_rows)

    # Synthetic mini train_clean + holdout + modern files to test prepare_v2_datasets
    train_p = tmp_path / "train_clean.jsonl"
    hold_p = tmp_path / "holdout.jsonl"
    mod_sft_p = tmp_path / "mod_sft.jsonl"
    mod_grpo_p = tmp_path / "mod_grpo.jsonl"

    train_pairs = [
        ("春风又绿江南岸", "秋月重辉塞北天"),  # ze -> ping (flippable!)
        ("白雪飘飞寒岁晚", "红梅绽放暖春光"),  # ze -> ping (flippable!)
        ("山高月小水落石出", "风清云淡花开鸟鸣"),
        ("幸福之家年年顺", "和谐门第岁岁安"),  # has 之 -> 的 transform
        ("上海自来水来自海上", "黄山落叶松叶落山黄"),  # repeat
    ]
    train_p.write_text(
        "\n".join(json.dumps({"upper": u, "lower": d}, ensure_ascii=False) for u, d in train_pairs)
        + "\n",
        encoding="utf-8",
    )
    hold_p.write_text(
        json.dumps({"upper": "没有名字的怪物", "lower": "难为情爱之佳人"}, ensure_ascii=False)
        + "\n",
        encoding="utf-8",
    )
    mod_sft_p.write_text(
        "\n".join(
            [
                # Held-out leak attempt must be filtered out!
                json.dumps(
                    {"upper": "没有名字的怪物", "lower": "难为情爱之佳人"}, ensure_ascii=False
                ),
                # Clean non-held-out pair must be kept!
                json.dumps(
                    {"upper": "寻找时光的旅人", "lower": "守望星河之过客"}, ensure_ascii=False
                ),
            ]
        )
        + "\n",
        encoding="utf-8",
    )
    mod_grpo_p.write_text(
        "\n".join(
            [
                json.dumps({"upper": "没有名字的怪物"}, ensure_ascii=False),
                json.dumps({"upper": "寻找时光的旅人"}, ensure_ascii=False),
            ]
        )
        + "\n",
        encoding="utf-8",
    )

    out_dir = tmp_path / "out_v2"
    stats = prepare_v2_datasets(
        train_clean_file=train_p,
        v2_modern_sft_file=mod_sft_p,
        v2_modern_grpo_file=mod_grpo_p,
        holdout_files=[hold_p, de_path],
        output_dir=out_dir,
        classical_replay_n=10,
        flipped_ping_n=10,
        repeat_long_n=10,
        modern_sft_repeat=2,
        grpo_total=10,
        seed=42,
    )
    assert stats["sft"]["flipped_ping_ze"] >= 1
    assert stats["sft"]["modern_self_distilled_unique"] == 1
    sft_rows = [
        json.loads(ln)
        for ln in (out_dir / "train_v2_sft.jsonl").read_text(encoding="utf-8").splitlines()
    ]
    grpo_rows = [
        json.loads(ln)
        for ln in (out_dir / "grpo_prompts_v2.jsonl").read_text(encoding="utf-8").splitlines()
    ]
    assert all(r["upper"] != "没有名字的怪物" for r in sft_rows)
    assert all(r["upper"] != "没有名字的怪物" for r in grpo_rows)
    # Confirm flipped ping->ze pairs actually end in ping -> ze
    flipped_seen = [
        r
        for r in sft_rows
        if get_tones(r["upper"])[-1] == "ping" and get_tones(r["lower"])[-1] == "ze"
    ]
    assert len(flipped_seen) >= 1
    assert all(evaluate_pair(r["upper"], r["lower"]).strict_pass for r in flipped_seen)
