"""Automated couplet evaluation across HF, llama-server/API, 2022 T5, and 2017 binwang backends."""

from __future__ import annotations

import argparse
import json
import statistics
import time
import urllib.parse
from collections import defaultdict
from pathlib import Path
from typing import Any, Callable

import httpx
from tabulate import tabulate

from couplet_qwen.prompts import extract_lower_from_completion, format_prompt
from couplet_qwen.rules import evaluate_pair, normalize_couplet


def _load_eval_items(path: Path, limit: int | None = None) -> list[dict[str, Any]]:
    items: list[dict[str, Any]] = []
    with path.open("r", encoding="utf-8") as f:
        for idx, line in enumerate(f):
            line = line.strip()
            if not line:
                continue
            obj = json.loads(line)
            items.append(
                {
                    "id": obj.get("id", f"{path.stem}_{idx:04d}"),
                    "category": obj.get("category", "classical"),
                    "upper": normalize_couplet(obj["upper"]),
                    "reference": normalize_couplet(obj["lower"]) if obj.get("lower") else None,
                }
            )
            if limit and len(items) >= limit:
                break
    return items


def _make_binwang_predictor(delay_s: float = 0.25) -> Callable[[str], str]:
    client = httpx.Client(timeout=20.0, follow_redirects=True)
    host = "https://seq2seq-couplet-model.rssbrain.com"

    def _predict(upper: str) -> str:
        encoded = urllib.parse.quote(upper, safe="")
        url = f"{host}/v0.2/couplet/{encoded}"
        resp = client.get(url)
        resp.raise_for_status()
        data = resp.json()
        out = data.get("output", "")
        if isinstance(out, list):
            out = out[0] if out else ""
        if delay_s > 0:
            time.sleep(delay_s)
        return normalize_couplet(str(out))

    return _predict


def _make_api_predictor(endpoint: str, mode: str = "app") -> Callable[[str], str]:
    client = httpx.Client(timeout=60.0)
    endpoint = endpoint.rstrip("/")

    def _predict(upper: str) -> str:
        if mode == "app":
            resp = client.post(f"{endpoint}/api/couplet", json={"upper": upper, "reroll": False})
            resp.raise_for_status()
            return normalize_couplet(resp.json()["lower"])
        # Raw llama-server `/completion` endpoint
        payload = {
            "prompt": format_prompt(upper),
            "n_predict": max(24, len(upper) * 2 + 8),
            "temperature": 0.0,
            "repeat_penalty": 1.0,
            "stop": ["\n", "<|endoftext|>"],
            "cache_prompt": True,
        }
        resp = client.post(f"{endpoint}/completion", json=payload)
        resp.raise_for_status()
        raw = resp.json().get("content", "")
        return normalize_couplet(extract_lower_from_completion(raw))

    return _predict


def _make_hf_predictor(model_path: str, max_new_tokens: int = 48) -> Callable[[str], str]:
    import torch
    from transformers import AutoTokenizer, Qwen3_5ForCausalLM

    tokenizer = AutoTokenizer.from_pretrained(model_path)
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token = tokenizer.eos_token
    device = "cuda" if torch.cuda.is_available() else "cpu"
    dtype = torch.bfloat16 if device == "cuda" else torch.float32
    model = Qwen3_5ForCausalLM.from_pretrained(model_path, dtype=dtype).to(device)
    model.eval()

    def _predict(upper: str) -> str:
        enc = tokenizer(format_prompt(upper), return_tensors="pt").to(device)
        with torch.no_grad():
            out = model.generate(
                **enc,
                max_new_tokens=max_new_tokens,
                do_sample=False,
                pad_token_id=tokenizer.pad_token_id,
                eos_token_id=tokenizer.eos_token_id,
            )
        gen = tokenizer.decode(out[0][enc["input_ids"].shape[1] :], skip_special_tokens=True)
        return normalize_couplet(extract_lower_from_completion(gen))

    return _predict


def _make_t5_predictor(
    model_id: str = "hululuzhu/chinese-couplet-t5-mengzi-finetune",
) -> Callable[[str], str]:
    import torch
    from transformers import AutoModelForSeq2SeqLM, AutoTokenizer

    tokenizer = AutoTokenizer.from_pretrained(model_id)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    model = AutoModelForSeq2SeqLM.from_pretrained(model_id).to(device)
    model.eval()

    def _predict(upper: str) -> str:
        prompt = f"对联：{upper}"
        enc = tokenizer(prompt, return_tensors="pt").to(device)
        with torch.no_grad():
            out = model.generate(
                **enc,
                max_new_tokens=max(32, len(upper) + 8),
                num_beams=4,
            )
        gen = tokenizer.decode(out[0], skip_special_tokens=True)
        return normalize_couplet(gen)

    return _predict


def _summarize_predictions(records: list[dict[str, Any]]) -> dict[str, Any]:
    if not records:
        return {"count": 0}
    n = len(records)
    scores = [r["rule_score"] for r in records]
    latencies = [r["latency_ms"] for r in records if r.get("latency_ms") is not None]
    rep = [s for s in scores if s["has_upper_repeat"]]

    summary: dict[str, Any] = {
        "count": n,
        "length_ok": round(sum(s["length_ok"] for s in scores) / n, 4),
        "punct_ok": round(sum(s["punct_ok"] for s in scores) / n, 4),
        "repeat_mirror_ok": (
            round(sum(s["repeat_mirror_ok"] for s in rep) / len(rep), 4) if rep else None
        ),
        "no_same_pos": round(sum(s["no_same_pos_char"] for s in scores) / n, 4),
        "end_tone_ok": round(sum(s["end_tone_ok"] for s in scores) / n, 4),
        "avg_meter": round(sum(s["meter_score"] for s in scores) / n, 4),
        "strict_pass": round(sum(s["strict_pass"] for s in scores) / n, 4),
    }
    if latencies:
        lat_sorted = sorted(latencies)
        p95_idx = min(len(lat_sorted) - 1, int(0.95 * len(lat_sorted)))
        summary["p50_ms"] = round(statistics.median(lat_sorted), 1)
        summary["p95_ms"] = round(lat_sorted[p95_idx], 1)

    by_cat: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for r in records:
        by_cat[r["category"]].append(r)
    if len(by_cat) > 1:
        summary["by_category"] = {
            cat: {
                "count": len(cat_rows),
                "strict_pass": round(
                    sum(x["rule_score"]["strict_pass"] for x in cat_rows) / len(cat_rows), 4
                ),
                "length_ok": round(
                    sum(x["rule_score"]["length_ok"] for x in cat_rows) / len(cat_rows), 4
                ),
                "avg_meter": round(
                    sum(x["rule_score"]["meter_score"] for x in cat_rows) / len(cat_rows), 4
                ),
            }
            for cat, cat_rows in sorted(by_cat.items())
        }
    return summary


def evaluate_split(
    items: list[dict[str, Any]],
    predict_fn: Callable[[str], str],
    out_jsonl: Path,
    resume: bool = True,
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    cached: dict[str, dict[str, Any]] = {}
    if resume and out_jsonl.exists():
        with out_jsonl.open("r", encoding="utf-8") as f:
            for line in f:
                if line.strip():
                    rec = json.loads(line)
                    cached[rec["id"]] = rec

    records: list[dict[str, Any]] = []
    out_jsonl.parent.mkdir(parents=True, exist_ok=True)
    with out_jsonl.open("w", encoding="utf-8") as f:
        for item in items:
            if item["id"] in cached:
                rec = cached[item["id"]]
            else:
                t0 = time.perf_counter()
                try:
                    pred = predict_fn(item["upper"])
                    err = None
                except Exception as exc:  # noqa: BLE001
                    pred = ""
                    err = str(exc)
                latency_ms = round((time.perf_counter() - t0) * 1000.0, 2)
                sc = evaluate_pair(item["upper"], pred)
                rec = {
                    "id": item["id"],
                    "category": item["category"],
                    "upper": item["upper"],
                    "reference": item["reference"],
                    "prediction": pred,
                    "latency_ms": latency_ms,
                    "error": err,
                    "rule_score": sc.to_dict(),
                }
            records.append(rec)
            f.write(json.dumps(rec, ensure_ascii=False) + "\n")
            f.flush()

    return records, _summarize_predictions(records)


def compare_eval_dirs(dirs: list[Path]) -> str:
    rows = []
    headers = [
        "Model",
        "Split",
        "N",
        "Strict%",
        "Len%",
        "Punct%",
        "RepMir%",
        "NoCopy%",
        "EndTone%",
        "Meter",
        "P50(ms)",
    ]
    for d in dirs:
        meta_path = d / "metrics.json"
        if not meta_path.exists():
            continue
        m = json.loads(meta_path.read_text(encoding="utf-8"))
        name = m["model_name"]
        for split_key in ("classical", "modern", "de_bpe"):
            s = m.get(split_key)
            if not s or not s.get("count"):
                continue
            rows.append(
                [
                    name,
                    split_key,
                    s["count"],
                    f"{100 * s['strict_pass']:.1f}",
                    f"{100 * s['length_ok']:.1f}",
                    f"{100 * s['punct_ok']:.1f}",
                    f"{100 * s['repeat_mirror_ok']:.1f}"
                    if s.get("repeat_mirror_ok") is not None
                    else "-",
                    f"{100 * s['no_same_pos']:.1f}",
                    f"{100 * s['end_tone_ok']:.1f}",
                    f"{s['avg_meter']:.3f}",
                    s.get("p50_ms", "-"),
                ]
            )
    return tabulate(rows, headers=headers, tablefmt="github")


def main() -> None:
    parser = argparse.ArgumentParser(description="Run couplet automated rule & latency evaluation")
    parser.add_argument(
        "--backend",
        choices=("hf", "llama_server", "app_api", "t5_2022", "binwang_2017", "compare"),
        required=True,
    )
    parser.add_argument("--model-path", type=str, default="")
    parser.add_argument("--endpoint", type=str, default="http://127.0.0.1:7860")
    parser.add_argument("--model-name", type=str, default="model")
    parser.add_argument("--classical-file", type=Path, default=None)
    parser.add_argument("--modern-file", type=Path, default=Path("data/test_modern.jsonl"))
    parser.add_argument("--de-bpe-file", type=Path, default=None)
    parser.add_argument("--classical-limit", type=int, default=None)
    parser.add_argument("--modern-limit", type=int, default=None)
    parser.add_argument("--output-dir", type=Path, default=Path("eval_outputs/run"))
    parser.add_argument("--compare-dirs", type=Path, nargs="*", default=[])
    parser.add_argument("--delay-s", type=float, default=0.25)
    parser.add_argument("--no-resume", action="store_true")
    args = parser.parse_args()

    if args.backend == "compare":
        print(compare_eval_dirs(args.compare_dirs))
        return

    if args.backend == "hf":
        predict_fn = _make_hf_predictor(args.model_path)
    elif args.backend == "llama_server":
        predict_fn = _make_api_predictor(args.endpoint, mode="llama_server")
    elif args.backend == "app_api":
        predict_fn = _make_api_predictor(args.endpoint, mode="app")
    elif args.backend == "t5_2022":
        predict_fn = _make_t5_predictor(
            args.model_path or "hululuzhu/chinese-couplet-t5-mengzi-finetune"
        )
    else:
        predict_fn = _make_binwang_predictor(delay_s=args.delay_s)

    metrics: dict[str, Any] = {
        "model_name": args.model_name,
        "backend": args.backend,
    }
    args.output_dir.mkdir(parents=True, exist_ok=True)

    if args.classical_file and args.classical_file.exists():
        c_items = _load_eval_items(args.classical_file, limit=args.classical_limit)
        _, metrics["classical"] = evaluate_split(
            c_items,
            predict_fn,
            args.output_dir / "predictions_classical.jsonl",
            resume=not args.no_resume,
        )

    if args.modern_file and args.modern_file.exists():
        m_items = _load_eval_items(args.modern_file, limit=args.modern_limit)
        _, metrics["modern"] = evaluate_split(
            m_items,
            predict_fn,
            args.output_dir / "predictions_modern.jsonl",
            resume=not args.no_resume,
        )

    if args.de_bpe_file and args.de_bpe_file.exists():
        d_items = _load_eval_items(args.de_bpe_file)
        _, metrics["de_bpe"] = evaluate_split(
            d_items,
            predict_fn,
            args.output_dir / "predictions_de_bpe.jsonl",
            resume=not args.no_resume,
        )

    (args.output_dir / "metrics.json").write_text(
        json.dumps(metrics, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    print(json.dumps(metrics, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
