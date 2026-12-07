"""Anonymous pairwise blind LLM-as-a-Judge harness.

Supports two execution workflows:
  1. Subagent workflow (recommended in T3 Code):
       `couplet-judge export-pairs ...` -> produces de-identified JSONL batches + rubric prompt
       -> spawn `gemini-4-hydrogen` (low effort) subagent(s) to write `judgments.jsonl`
       -> `couplet-judge aggregate ...` -> de-anonymizes and writes `EVAL_REPORT.md`
  2. OpenAI-compatible API workflow:
       `couplet-judge run-api ...` -> calls API directly -> `couplet-judge aggregate ...`
"""

from __future__ import annotations

import argparse
import json
import os
import random
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

from tabulate import tabulate

JUDGE_RUBRIC = """你是一位精通中文对联格律与现代流行文化的匿名盲评裁判。
你将收到若干条上联以及两位匿名选手（A 和 B）给出的下联。请严格按以下优先级打分并判定胜负：
1. **硬规则**：字数与上联完全一致、标点位置对齐、若上联含重字则下联重字结构镜像、
   不与上联同位同字、不输出乱码/套话跑题。
2. **现代/语义对仗**：词性工整、语义真对得上（特别是现代词、科技词、动漫/影视人名，
   能准确对应同类概念者远胜生硬套用古风套话者）。
3. **格律与文采**：平仄合律、意境自然流畅。

对每一条输入，严格输出一行合法 JSON（不要额外解释文字）：
{"pair_id": "<原pair_id>", "winner": "A" | "B" | "tie", "reason": "<20字以内简评>"}
"""


def _load_preds(path: Path) -> dict[str, dict[str, Any]]:
    data: dict[str, dict[str, Any]] = {}
    with path.open("r", encoding="utf-8") as f:
        for line in f:
            if line.strip():
                obj = json.loads(line)
                data[obj["id"]] = obj
    return data


def export_blind_pairs(
    left_preds_path: Path,
    right_preds_path: Path,
    left_name: str,
    right_name: str,
    output_dir: Path,
    sample_limit: int | None = None,
    batch_size: int = 25,
    seed: int = 42,
) -> dict[str, Any]:
    """Create position-balanced anonymous (A, B) judging tasks and a separate key file."""
    left_map = _load_preds(left_preds_path)
    right_map = _load_preds(right_preds_path)
    common_ids = sorted(set(left_map) & set(right_map))
    rng = random.Random(seed)
    if sample_limit and len(common_ids) > sample_limit:
        common_ids = sorted(rng.sample(common_ids, sample_limit))

    # Position-balanced random A/B assignment to cancel LLM position bias.
    swaps = [i % 2 == 1 for i in range(len(common_ids))]
    rng.shuffle(swaps)

    tasks: list[dict[str, Any]] = []
    key_map: dict[str, dict[str, Any]] = {}
    for idx, (cid, swap) in enumerate(zip(common_ids, swaps)):
        pair_id = f"pair_{idx:04d}"
        l_row = left_map[cid]
        r_row = right_map[cid]
        if swap:
            cand_a, cand_b = r_row["prediction"], l_row["prediction"]
            model_a, model_b = right_name, left_name
        else:
            cand_a, cand_b = l_row["prediction"], r_row["prediction"]
            model_a, model_b = left_name, right_name

        tasks.append(
            {
                "pair_id": pair_id,
                "category": l_row.get("category", "classical"),
                "upper": l_row["upper"],
                "candidate_A": cand_a,
                "candidate_B": cand_b,
            }
        )
        key_map[pair_id] = {
            "source_id": cid,
            "category": l_row.get("category", "classical"),
            "upper": l_row["upper"],
            "model_A": model_a,
            "model_B": model_b,
            "candidate_A": cand_a,
            "candidate_B": cand_b,
        }

    output_dir.mkdir(parents=True, exist_ok=True)
    tasks_path = output_dir / "blind_tasks.jsonl"
    with tasks_path.open("w", encoding="utf-8") as f:
        for t in tasks:
            f.write(json.dumps(t, ensure_ascii=False) + "\n")

    key_path = output_dir / "blind_key.json"
    key_payload = {
        "left_model": left_name,
        "right_model": right_name,
        "total_pairs": len(tasks),
        "pairs": key_map,
    }
    key_path.write_text(
        json.dumps(key_payload, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )

    # Split into subagent-friendly batches so low-effort subagents stay crisp and parallelizable.
    batches_dir = output_dir / "batches"
    batches_dir.mkdir(parents=True, exist_ok=True)
    batch_files: list[str] = []
    for start in range(0, len(tasks), batch_size):
        chunk = tasks[start : start + batch_size]
        b_idx = start // batch_size + 1
        b_path = batches_dir / f"batch_{b_idx:03d}.jsonl"
        with b_path.open("w", encoding="utf-8") as f:
            for t in chunk:
                f.write(json.dumps(t, ensure_ascii=False) + "\n")
        batch_files.append(str(b_path))

    (output_dir / "RUBRIC.md").write_text(JUDGE_RUBRIC, encoding="utf-8")
    return {
        "tasks_file": str(tasks_path),
        "key_file": str(key_path),
        "batch_files": batch_files,
        "total_pairs": len(tasks),
    }


def run_api_judge(
    tasks_file: Path,
    out_judgments: Path,
    model: str,
    base_url: str | None = None,
    api_key_env: str = "OPENAI_API_KEY",
) -> None:
    from openai import OpenAI

    api_key = os.environ.get(api_key_env)
    if not api_key:
        raise RuntimeError(f"Environment variable {api_key_env} is not set")
    client = OpenAI(api_key=api_key, base_url=base_url)

    tasks = [
        json.loads(ln)
        for ln in tasks_file.read_text(encoding="utf-8").splitlines()
        if ln.strip()
    ]
    out_judgments.parent.mkdir(parents=True, exist_ok=True)
    with out_judgments.open("w", encoding="utf-8") as f:
        for t in tasks:
            user_msg = json.dumps(t, ensure_ascii=False)
            resp = client.chat.completions.create(
                model=model,
                temperature=0.0,
                messages=[
                    {"role": "system", "content": JUDGE_RUBRIC},
                    {"role": "user", "content": user_msg},
                ],
            )
            content = (resp.choices[0].message.content or "").strip()
            # Extract first JSON object line robustly.
            parsed = None
            for line in content.splitlines():
                line = line.strip().strip("`")
                if line.startswith("{") and line.endswith("}"):
                    parsed = json.loads(line)
                    break
            if parsed is None:
                parsed = {
                    "pair_id": t["pair_id"],
                    "winner": "tie",
                    "reason": f"parse_error: {content[:40]}",
                }
            f.write(json.dumps(parsed, ensure_ascii=False) + "\n")
            f.flush()


def aggregate_judgments(
    key_file: Path,
    judgment_files: list[Path],
    output_md: Path,
) -> dict[str, Any]:
    """De-anonymize judgment JSONL(s) and generate Markdown win-rate matrix report."""
    key_data = json.loads(key_file.read_text(encoding="utf-8"))
    left = key_data["left_model"]
    right = key_data["right_model"]
    pairs = key_data["pairs"]

    judgments: dict[str, dict[str, Any]] = {}
    for jf in judgment_files:
        for line in jf.read_text(encoding="utf-8").splitlines():
            line = line.strip()
            if not line:
                continue
            obj = json.loads(line)
            judgments[obj["pair_id"]] = obj

    overall = Counter()
    by_cat: dict[str, Counter] = defaultdict(Counter)
    samples: list[dict[str, Any]] = []

    for pid, meta in pairs.items():
        j = judgments.get(pid)
        if not j:
            continue
        w = str(j.get("winner", "tie")).strip().upper()
        if w == "A":
            winner_model = meta["model_A"]
        elif w == "B":
            winner_model = meta["model_B"]
        else:
            winner_model = "tie"

        cat = meta["category"]
        overall[winner_model] += 1
        by_cat[cat][winner_model] += 1
        samples.append(
            {
                "category": cat,
                "upper": meta["upper"],
                left: meta["candidate_A"] if meta["model_A"] == left else meta["candidate_B"],
                right: meta["candidate_A"] if meta["model_A"] == right else meta["candidate_B"],
                "winner": winner_model,
                "reason": j.get("reason", ""),
            }
        )

    total = sum(overall.values())
    rows = []

    def _fmt_row(label: str, c: Counter) -> list[Any]:
        n = sum(c.values())
        if n == 0:
            return [label, 0, "0.0%", "0.0%", "0.0%"]
        lw, rw, ti = c[left], c[right], c["tie"]
        return [
            label,
            n,
            f"{lw} ({100 * lw / n:.1f}%)",
            f"{ti} ({100 * ti / n:.1f}%)",
            f"{rw} ({100 * rw / n:.1f}%)",
        ]

    rows.append(_fmt_row("**ALL**", overall))
    for cat, c in sorted(by_cat.items()):
        rows.append(_fmt_row(cat, c))

    table_md = tabulate(
        rows,
        headers=["Category", "N", f"{left} Win", "Tie", f"{right} Win"],
        tablefmt="github",
    )

    showcase_rows = [
        [s["category"], s["upper"], s[left], s[right], s["winner"], s["reason"]]
        for s in samples[:20]
    ]
    showcase_md = tabulate(
        showcase_rows,
        headers=["Cat", "上联", left, right, "Winner", "简评"],
        tablefmt="github",
    )

    md = (
        f"# 盲评胜率报告：{left} vs {right}\n\n"
        f"- 有效评判条数：{total} / {len(pairs)}\n\n"
        f"## 胜率统计\n\n{table_md}\n\n"
        f"## 样例摘录（前 20 条）\n\n{showcase_md}\n"
    )
    output_md.parent.mkdir(parents=True, exist_ok=True)
    output_md.write_text(md, encoding="utf-8")

    return {
        "left_model": left,
        "right_model": right,
        "judged": total,
        "overall": dict(overall),
        "by_category": {k: dict(v) for k, v in by_cat.items()},
        "report_md": str(output_md),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Anonymous pairwise LLM-as-a-Judge toolkit")
    sub = parser.add_subparsers(dest="cmd", required=True)

    p_exp = sub.add_parser("export-pairs", help="Export de-identified (A, B) pairs for judging")
    p_exp.add_argument("--left-preds", type=Path, required=True)
    p_exp.add_argument("--right-preds", type=Path, required=True)
    p_exp.add_argument("--left-name", type=str, required=True)
    p_exp.add_argument("--right-name", type=str, required=True)
    p_exp.add_argument("--output-dir", type=Path, required=True)
    p_exp.add_argument("--sample-limit", type=int, default=None)
    p_exp.add_argument("--batch-size", type=int, default=25)
    p_exp.add_argument("--seed", type=int, default=42)

    p_api = sub.add_parser("run-api", help="Run blind judging via OpenAI-compatible API")
    p_api.add_argument("--tasks-file", type=Path, required=True)
    p_api.add_argument("--output-file", type=Path, required=True)
    p_api.add_argument("--model", type=str, required=True)
    p_api.add_argument("--base-url", type=str, default=None)
    p_api.add_argument("--api-key-env", type=str, default="OPENAI_API_KEY")

    p_agg = sub.add_parser("aggregate", help="De-anonymize judgments and write EVAL_REPORT.md")
    p_agg.add_argument("--key-file", type=Path, required=True)
    p_agg.add_argument("--judgments", type=Path, nargs="+", required=True)
    p_agg.add_argument("--output-md", type=Path, required=True)

    args = parser.parse_args()
    if args.cmd == "export-pairs":
        res = export_blind_pairs(
            left_preds_path=args.left_preds,
            right_preds_path=args.right_preds,
            left_name=args.left_name,
            right_name=args.right_name,
            output_dir=args.output_dir,
            sample_limit=args.sample_limit,
            batch_size=args.batch_size,
            seed=args.seed,
        )
        print(json.dumps(res, ensure_ascii=False, indent=2))
    elif args.cmd == "run-api":
        run_api_judge(
            tasks_file=args.tasks_file,
            out_judgments=args.output_file,
            model=args.model,
            base_url=args.base_url,
            api_key_env=args.api_key_env,
        )
    elif args.cmd == "aggregate":
        res = aggregate_judgments(
            key_file=args.key_file,
            judgment_files=args.judgments,
            output_md=args.output_md,
        )
        print(json.dumps(res, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
