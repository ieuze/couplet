import json
from pathlib import Path

from couplet_qwen.eval.llm_judge import aggregate_judgments, export_blind_pairs
from couplet_qwen.train.grpo import couplet_rule_reward


def test_blind_judge_export_and_aggregate(tmp_path: Path):
    left = tmp_path / "left.jsonl"
    right = tmp_path / "right.jsonl"
    rows_l = [
        {
            "id": f"m_{i}",
            "category": "tech",
            "upper": f"代码测试第{i}句",
            "prediction": f"模型优化第{i}回",
        }
        for i in range(6)
    ]
    rows_r = [
        {
            "id": f"m_{i}",
            "category": "tech",
            "upper": f"代码测试第{i}句",
            "prediction": f"古风套话第{i}回",
        }
        for i in range(6)
    ]
    left.write_text("\n".join(json.dumps(r, ensure_ascii=False) for r in rows_l), encoding="utf-8")
    right.write_text("\n".join(json.dumps(r, ensure_ascii=False) for r in rows_r), encoding="utf-8")

    judge_dir = tmp_path / "judge"
    exp = export_blind_pairs(
        left_preds_path=left,
        right_preds_path=right,
        left_name="qwen35-2b",
        right_name="t5-2022",
        output_dir=judge_dir,
        batch_size=3,
        seed=42,
    )
    assert exp["total_pairs"] == 6
    assert len(exp["batch_files"]) == 2

    # Ensure blind tasks never leak model names and positions are 50/50 balanced.
    tasks_raw = Path(exp["tasks_file"]).read_text(encoding="utf-8")
    assert "qwen35-2b" not in tasks_raw
    assert "t5-2022" not in tasks_raw

    key_data = json.loads(Path(exp["key_file"]).read_text(encoding="utf-8"))
    a_models = [v["model_A"] for v in key_data["pairs"].values()]
    assert a_models.count("qwen35-2b") == 3
    assert a_models.count("t5-2022") == 3

    # Simulate judge picking whichever candidate starts with "模型优化" (always qwen35-2b).
    j_path = tmp_path / "judgments.jsonl"
    j_lines = []
    for line in tasks_raw.splitlines():
        t = json.loads(line)
        winner = "A" if t["candidate_A"].startswith("模型优化") else "B"
        j_lines.append(
            json.dumps(
                {"pair_id": t["pair_id"], "winner": winner, "reason": "更贴合现代词"},
                ensure_ascii=False,
            )
        )
    j_path.write_text("\n".join(j_lines), encoding="utf-8")

    out_md = judge_dir / "EVAL_REPORT.md"
    agg = aggregate_judgments(Path(exp["key_file"]), [j_path], out_md)
    assert agg["judged"] == 6
    assert agg["overall"]["qwen35-2b"] == 6
    assert "100.0%" in out_md.read_text(encoding="utf-8")


def test_grpo_reward_wrapper_handles_string_and_dict():
    rewards = couplet_rule_reward(
        completions=[
            "秋月重辉塞北天",
            [{"role": "assistant", "content": "一行白鹭上青天"}],
            "太短",
        ],
        upper=["春风又绿江南岸", "两个黄鹂鸣翠柳", "人工智能改变世界"],
    )
    assert len(rewards) == 3
    assert rewards[0] > 1.3
    assert rewards[1] > 1.3
    assert rewards[2] < 0.0
