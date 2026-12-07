import csv
import json
from collections import Counter
from pathlib import Path

from couplet_qwen.data.prepare import prepare_dataset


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
