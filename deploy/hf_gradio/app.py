"""HuggingFace ZeroGPU Gradio app for couplet-qwen with automatic llama.cpp CPU fallback (AGPL-3.0).

Architecture:
- Primary path: BF16 Qwen3_5ForCausalLM loaded on CPU RAM at startup, moved to CUDA inside
  `@spaces.GPU(duration=5)` only during generation (~150-250ms).
- Zero-quota fallback path: Official prebuilt `llama-server` (AVX2/AVX-512) serving
  `couplet-qwen3.5-2b-q4_k_m.gguf` on host CPU threads whenever a visitor exhausts their
  daily anonymous ZeroGPU quota (~400-700ms, unlimited requests).
"""

from __future__ import annotations

import html
import os
import random
import subprocess
import sys
import tarfile
import tempfile
import threading
import time
from pathlib import Path
from typing import Any

# Ensure bundled `src/couplet_qwen` is importable inside HF Space root.
_SRC_DIR = Path(__file__).resolve().parent / "src"
if _SRC_DIR.is_dir() and str(_SRC_DIR) not in sys.path:
    sys.path.insert(0, str(_SRC_DIR))

import gradio as gr  # noqa: E402
import httpx  # noqa: E402
import torch  # noqa: E402
from huggingface_hub import hf_hub_download  # noqa: E402
from transformers import AutoTokenizer, Qwen3_5ForCausalLM  # noqa: E402

from couplet_qwen.prompts import (  # noqa: E402
    PROMPT_PREFIX,
    PROMPT_SEP,
    build_split_upper_token_ids,
    extract_lower_from_completion,
    format_prompt,
)
from couplet_qwen.rules import compute_grpo_reward, evaluate_pair, normalize_couplet  # noqa: E402

try:
    import spaces
except ImportError:  # Local CPU/GPU testing fallback without HF spaces package

    class _DummySpaces:
        @staticmethod
        def GPU(duration: int = 5):  # noqa: N802
            def _decorator(fn):
                return fn

            return _decorator

    spaces = _DummySpaces()  # type: ignore[assignment]

MODEL_ID = os.environ.get("MODEL_HF_REPO", "ieuze/couplet-qwen3.5-2b")
GGUF_REPO = os.environ.get("GGUF_HF_REPO", "ieuze/couplet-qwen3.5-2b-gguf")
GGUF_FILE = os.environ.get("GGUF_HF_FILE", "couplet-qwen3.5-2b-q4_k_m.gguf")
LLAMA_TARBALL_URL = (
    "https://github.com/ggml-org/llama.cpp/releases/download/b13056/"
    "llama-b13056-bin-ubuntu-x64.tar.gz"
)
LLAMA_PORT = 18080
LLAMA_URL = f"http://127.0.0.1:{LLAMA_PORT}"
HF_TOKEN = os.environ.get("HF_TOKEN") or None
MAX_UPPER_LEN = 32
MIN_UPPER_LEN = 2

EXAMPLES = [
    "春风又绿江南岸",
    "魔法少女伊莉雅",
    "模型微调梯度爆炸",
    "开源模型型模源开",
    "高并发低延迟高可用",
    "今天中午吃什么",
]

print(f"[startup] Loading tokenizer & BF16 model '{MODEL_ID}' onto CPU RAM...", flush=True)
tokenizer = AutoTokenizer.from_pretrained(MODEL_ID, token=HF_TOKEN)
if tokenizer.pad_token_id is None:
    tokenizer.pad_token = tokenizer.eos_token
_TORCH_PREFIX_IDS = tokenizer.encode(PROMPT_PREFIX, add_special_tokens=False)
_TORCH_SEP_IDS = tokenizer.encode(PROMPT_SEP, add_special_tokens=False)
_LLAMA_FRAME_IDS: tuple[list[int], list[int]] | None = None

model = Qwen3_5ForCausalLM.from_pretrained(
    MODEL_ID,
    dtype=torch.bfloat16,
    device_map="cpu",
    token=HF_TOKEN,
)
model.eval()
print("[startup] BF16 model loaded to CPU RAM cleanly.", flush=True)

_llama_ready = threading.Event()
_llama_proc: subprocess.Popen[bytes] | None = None


def _bootstrap_cpu_llama_server() -> None:
    """Download prebuilt llama-server + Q4_K_M GGUF in background for zero-quota CPU fallback."""
    global _llama_proc
    try:
        cache_dir = Path(tempfile.gettempdir()) / "couplet_llama_cpu"
        cache_dir.mkdir(parents=True, exist_ok=True)
        bin_dir = cache_dir / "llama-b13056"
        server_bin = bin_dir / "llama-server"

        if not server_bin.exists():
            print("[cpu-fallback] Downloading prebuilt llama-server (b13056)...", flush=True)
            tar_path = cache_dir / "llama.tar.gz"
            with httpx.Client(timeout=120.0, follow_redirects=True) as client:
                with client.stream("GET", LLAMA_TARBALL_URL) as resp:
                    resp.raise_for_status()
                    with tar_path.open("wb") as f:
                        for chunk in resp.iter_bytes(65536):
                            f.write(chunk)
            with tarfile.open(tar_path, "r:gz") as tf:
                tf.extractall(cache_dir)
            tar_path.unlink(missing_ok=True)
            server_bin.chmod(0o755)

        print(f"[cpu-fallback] Ensuring GGUF {GGUF_REPO}/{GGUF_FILE}...", flush=True)
        gguf_path = hf_hub_download(
            repo_id=GGUF_REPO,
            filename=GGUF_FILE,
            token=HF_TOKEN,
        )

        threads = str(min(6, max(2, (os.cpu_count() or 4) // 2)))
        env = os.environ.copy()
        env["LD_LIBRARY_PATH"] = f"{bin_dir}:{env.get('LD_LIBRARY_PATH', '')}".rstrip(":")
        print(f"[cpu-fallback] Starting llama-server (threads={threads})...", flush=True)
        _llama_proc = subprocess.Popen(
            [
                str(server_bin),
                "--model",
                gguf_path,
                "--host",
                "127.0.0.1",
                "--port",
                str(LLAMA_PORT),
                "--threads",
                threads,
                "--parallel",
                "2",
                "--ctx-size",
                "512",
                "--no-webui",
            ],
            env=env,
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
        )

        with httpx.Client(timeout=3.0) as client:
            for _ in range(60):
                try:
                    r = client.get(f"{LLAMA_URL}/health")
                    if r.status_code == 200:
                        _llama_ready.set()
                        print("[cpu-fallback] llama-server READY!", flush=True)
                        return
                except Exception:  # noqa: BLE001
                    pass
                time.sleep(0.5)
        print("[cpu-fallback] llama-server did not become healthy in time.", flush=True)
    except Exception as exc:  # noqa: BLE001
        print(f"[cpu-fallback] Bootstrap failed: {exc}", flush=True)


threading.Thread(target=_bootstrap_cpu_llama_server, daemon=True).start()


def _select_best_with_fallback(
    upper: str,
    reroll: bool,
    avoid_set: set[str],
    use_seed: int,
    decode_fn: Any,
) -> tuple[str, Any, bool]:
    temp1 = 0.85 if reroll else 0.0
    cand1 = decode_fn(temp1, use_seed, False)
    sc1 = evaluate_pair(upper, cand1)
    rew1, _ = compute_grpo_reward(upper, cand1)

    best_cand, best_sc = cand1, sc1
    fallback_used = False

    if (not sc1.strict_pass) or (reroll and cand1 in avoid_set):
        fallback_used = True
        retry_seed = use_seed + 9973
        retry_split_all = not sc1.length_ok
        retry_temp = 0.35 if (retry_split_all and not reroll) else (0.95 if reroll else 0.65)
        cand2 = decode_fn(retry_temp, retry_seed, retry_split_all)
        sc2 = evaluate_pair(upper, cand2)
        rew2, _ = compute_grpo_reward(upper, cand2)

        prefer_second = False
        if reroll and cand1 in avoid_set and cand2 not in avoid_set and sc2.length_ok:
            prefer_second = True
        elif sc2.strict_pass and not sc1.strict_pass:
            prefer_second = True
        elif rew2 > rew1:
            prefer_second = True

        if prefer_second:
            best_cand, best_sc = cand2, sc2

    return best_cand, best_sc, fallback_used


def _encode_prompt_ids_torch(upper: str, *, split_all_cjk: bool = False) -> list[int]:
    if not split_all_cjk and "的" not in upper:
        return tokenizer.encode(format_prompt(upper), add_special_tokens=False)

    def _tok(text: str) -> list[tuple[int, str | None]]:
        ids = tokenizer.encode(text, add_special_tokens=False)
        return [
            (
                tid,
                tokenizer.decode(
                    [tid], skip_special_tokens=False, clean_up_tokenization_spaces=False
                ),
            )
            for tid in ids
        ]

    upper_ids, modified = build_split_upper_token_ids(upper, _tok, split_all_cjk=split_all_cjk)
    if not modified:
        return tokenizer.encode(format_prompt(upper), add_special_tokens=False)
    return [*_TORCH_PREFIX_IDS, *upper_ids, *_TORCH_SEP_IDS]


def _decode_torch(
    upper: str,
    max_new_tokens: int,
    temperature: float,
    seed: int,
    device: str,
    split_all_cjk: bool = False,
) -> str:
    torch.manual_seed(seed)
    if device == "cuda":
        torch.cuda.manual_seed_all(seed)

    prompt_ids = _encode_prompt_ids_torch(upper, split_all_cjk=split_all_cjk)
    input_ids = torch.tensor([prompt_ids], dtype=torch.long, device=device)
    attention_mask = torch.ones_like(input_ids)
    gen_kwargs: dict[str, Any] = {
        "max_new_tokens": max_new_tokens,
        "pad_token_id": tokenizer.pad_token_id,
        "eos_token_id": tokenizer.eos_token_id,
    }
    if temperature <= 0.05:
        gen_kwargs["do_sample"] = False
    else:
        gen_kwargs["do_sample"] = True
        gen_kwargs["temperature"] = temperature
        gen_kwargs["top_p"] = 0.92

    with torch.inference_mode():
        out = model.generate(input_ids=input_ids, attention_mask=attention_mask, **gen_kwargs)

    gen_ids = out[0][input_ids.shape[1] :]
    raw = tokenizer.decode(gen_ids, skip_special_tokens=True)
    return normalize_couplet(extract_lower_from_completion(raw))


@spaces.GPU(duration=5)
def _generate_on_zerogpu(
    upper: str,
    reroll: bool,
    avoid_set: set[str],
    use_seed: int,
) -> dict[str, Any]:
    global model
    device = "cuda" if torch.cuda.is_available() else "cpu"
    if device == "cuda":
        model = model.to("cuda")

    t0 = time.perf_counter()
    max_new_tokens = min(64, max(20, len(upper) * 2 + 8))

    best_cand, best_sc, fb = _select_best_with_fallback(
        upper,
        reroll,
        avoid_set,
        use_seed,
        lambda temp, s, split_all: _decode_torch(
            upper, max_new_tokens, temp, s, device, split_all_cjk=split_all
        ),
    )
    latency_ms = round((time.perf_counter() - t0) * 1000.0, 1)
    return {
        "upper": upper,
        "lower": best_cand,
        "checks": best_sc.to_dict(),
        "model": MODEL_ID,
        "latency_ms": latency_ms,
        "fallback_used": fb,
        "via": "ZeroGPU" if device == "cuda" else "CPU",
    }


def _build_llama_prompt_sync(
    client: httpx.Client,
    upper: str,
    *,
    split_all_cjk: bool = False,
) -> str | list[int]:
    global _LLAMA_FRAME_IDS
    if not split_all_cjk and "的" not in upper:
        return format_prompt(upper)

    def _tok(text: str) -> list[tuple[int, str | None]]:
        r = client.post(
            f"{LLAMA_URL}/tokenize",
            json={"content": text, "add_special": False, "with_pieces": True},
        )
        r.raise_for_status()
        toks = r.json().get("tokens", [])
        return [
            (int(t["id"]), t["piece"] if isinstance(t.get("piece"), str) else None)
            for t in toks
        ]

    upper_ids, modified = build_split_upper_token_ids(upper, _tok, split_all_cjk=split_all_cjk)
    if not modified:
        return format_prompt(upper)

    if _LLAMA_FRAME_IDS is None:
        prefix_ids = [tid for tid, _ in _tok(PROMPT_PREFIX)]
        suffix_ids = [tid for tid, _ in _tok(PROMPT_SEP)]
        _LLAMA_FRAME_IDS = (prefix_ids, suffix_ids)
    prefix_ids, suffix_ids = _LLAMA_FRAME_IDS
    return [*prefix_ids, *upper_ids, *suffix_ids]


def _generate_on_cpu_llama(
    upper: str,
    reroll: bool,
    avoid_set: set[str],
    use_seed: int,
) -> dict[str, Any]:
    if not _llama_ready.is_set():
        _llama_ready.wait(timeout=12.0)

    t0 = time.perf_counter()
    max_new_tokens = min(64, max(20, len(upper) * 2 + 8))

    if _llama_ready.is_set():
        with httpx.Client(timeout=30.0) as client:

            def _decode_llama(temp: float, seed: int, split_all: bool) -> str:
                prompt_payload = _build_llama_prompt_sync(
                    client, upper, split_all_cjk=split_all
                )
                r = client.post(
                    f"{LLAMA_URL}/completion",
                    json={
                        "prompt": prompt_payload,
                        "n_predict": max_new_tokens,
                        "temperature": temp,
                        "top_p": 0.92 if temp > 0.1 else 1.0,
                        "repeat_penalty": 1.0,
                        "seed": seed,
                        "stop": ["\n", "<|endoftext|>"],
                        "cache_prompt": True,
                    },
                )
                r.raise_for_status()
                raw = str(r.json().get("content", ""))
                return normalize_couplet(extract_lower_from_completion(raw))

            best_cand, best_sc, fb = _select_best_with_fallback(
                upper, reroll, avoid_set, use_seed, _decode_llama
            )
        latency_ms = round((time.perf_counter() - t0) * 1000.0, 1)
        return {
            "upper": upper,
            "lower": best_cand,
            "checks": best_sc.to_dict(),
            "model": "couplet-qwen3.5-2b-q4_k_m",
            "latency_ms": latency_ms,
            "fallback_used": fb,
            "via": "CPU",
        }

    # Emergency fallback if llama-server failed to download: run BF16 on host CPU directly.
    best_cand, best_sc, fb = _select_best_with_fallback(
        upper,
        reroll,
        avoid_set,
        use_seed,
        lambda temp, s, split_all: _decode_torch(
            upper, max_new_tokens, temp, s, "cpu", split_all_cjk=split_all
        ),
    )
    latency_ms = round((time.perf_counter() - t0) * 1000.0, 1)
    return {
        "upper": upper,
        "lower": best_cand,
        "checks": best_sc.to_dict(),
        "model": MODEL_ID,
        "latency_ms": latency_ms,
        "fallback_used": fb,
        "via": "CPU",
    }


def generate_couplet_core(
    upper_raw: str,
    reroll: bool = False,
    avoid: list[str] | None = None,
    seed: int | None = None,
) -> dict[str, Any]:
    """Generate lower couplet via ZeroGPU with transparent zero-quota CPU fallback."""
    upper = normalize_couplet(upper_raw or "")
    if len(upper) < MIN_UPPER_LEN or len(upper) > MAX_UPPER_LEN:
        return {
            "error": f"上联长度需在 {MIN_UPPER_LEN} 到 {MAX_UPPER_LEN} 字之间。",
            "upper": upper,
            "lower": "",
        }

    avoid_set = {normalize_couplet(x) for x in (avoid or []) if x and x.strip()}
    use_seed = seed if seed is not None else (random.randint(1, 2_000_000) if reroll else 42)

    try:
        return _generate_on_zerogpu(upper, reroll, avoid_set, use_seed)
    except Exception as exc:  # noqa: BLE001
        print(f"[fallback] ZeroGPU unavailable ({exc!r}); serving via CPU llama.cpp", flush=True)
        return _generate_on_cpu_llama(upper, reroll, avoid_set, use_seed)


def render_stage_html(result: dict[str, Any]) -> str:
    if result.get("error"):
        err = html.escape(str(result["error"]))
        return f'<div class="cq-error">{err}</div>'

    upper = html.escape(result["upper"])
    lower = html.escape(result["lower"])
    chk = result["checks"]

    pills = [
        ("字数对齐", chk["length_ok"]),
        ("标点对齐", chk["punct_ok"]),
    ]
    if chk["has_upper_repeat"]:
        pills.append(("重字镜像", chk["repeat_mirror_ok"]))
    pills.extend(
        [
            ("同位不重字", chk["no_same_pos_char"]),
            ("联脚平仄", chk["end_tone_ok"]),
        ]
    )

    pills_html = "".join(
        f'<span class="cq-pill {"ok" if ok else "warn"}">{label} {"✓" if ok else "△"}</span>'
        for label, ok in pills
    )
    meter_pct = round(float(chk.get("meter_score", 0.0)) * 100)
    pills_html += f'<span class="cq-pill neutral">偶位平仄 {meter_pct}%</span>'

    via = html.escape(str(result.get("via", "ZeroGPU")))
    fb_note = " · 规则兜底重采" if result.get("fallback_used") else ""
    meta = f"{html.escape(str(result['model']))} · {result['latency_ms']} ms · {via}{fb_note}"

    return f"""
    <div class="cq-stage">
      <div class="cq-scrolls">
        <div class="cq-scroll">
          <div class="cq-tag">上联</div>
          <div class="cq-text">{upper}</div>
        </div>
        <div class="cq-scroll">
          <div class="cq-tag">下联</div>
          <div class="cq-text">{lower}</div>
        </div>
      </div>
      <div class="cq-pills">{pills_html}</div>
      <div class="cq-meta">{meta}</div>
    </div>
    """


def on_submit(upper: str) -> tuple[str, str, list[str], dict[str, Any]]:
    res = generate_couplet_core(upper, reroll=False, avoid=[])
    stage = render_stage_html(res)
    if res.get("error"):
        return stage, "", [], res
    return stage, res["upper"], [res["lower"]], res


def on_reroll(
    upper_input: str, current_upper: str, seen_lowers: list[str]
) -> tuple[str, str, list[str], dict[str, Any]]:
    target = normalize_couplet(upper_input or current_upper or "")
    avoid = list(seen_lowers) if target == current_upper else []
    res = generate_couplet_core(target, reroll=True, avoid=avoid)
    stage = render_stage_html(res)
    if res.get("error"):
        return stage, current_upper, seen_lowers, res
    new_seen = avoid if res["lower"] in avoid else [*avoid, res["lower"]]
    return stage, res["upper"], new_seen[-8:], res


def api_couplet(upper: str, reroll: bool = False) -> dict[str, Any]:
    """Programmatic JSON API endpoint exposed via Gradio `/gradio_api/call/couplet`."""
    return generate_couplet_core(upper, reroll=reroll, avoid=[])


CUSTOM_CSS = """
.gradio-container {
  max-width: 760px !important;
  margin: 0 auto !important;
  font-family: "Songti SC", "Noto Serif SC", "PingFang SC", serif !important;
}
.cq-hero { text-align: center; padding: 18px 0 8px; }
.cq-seal {
  display: inline-block; border: 2px solid #b52b27; color: #b52b27;
  font-weight: 700; font-size: 13px; padding: 2px 10px;
  border-radius: 4px; letter-spacing: 0.2em; margin-bottom: 8px;
}
.cq-hero h1 { margin: 4px 0 6px; font-size: 28px; letter-spacing: 0.08em; }
.cq-hero p { margin: 0; font-size: 13.5px; opacity: 0.78; }
.cq-stage {
  background: linear-gradient(180deg, rgba(181,43,39,0.04), rgba(181,43,39,0.015));
  border: 1px solid rgba(181,43,39,0.22); border-radius: 12px;
  padding: 22px 18px 16px; margin-top: 8px;
}
.cq-scrolls { display: flex; flex-direction: column; gap: 12px; }
.cq-scroll {
  display: flex; align-items: center; gap: 14px;
  background: rgba(181,43,39,0.08); border-left: 4px solid #b52b27;
  border-radius: 6px; padding: 12px 16px;
}
.cq-tag {
  flex: 0 0 auto; background: #b52b27; color: #fff;
  font-size: 12px; font-weight: 700; padding: 3px 8px;
  border-radius: 4px; letter-spacing: 0.12em;
}
.cq-text { font-size: 22px; font-weight: 600; letter-spacing: 0.1em; line-height: 1.5; }
.cq-pills { display: flex; flex-wrap: wrap; gap: 7px; margin-top: 14px; }
.cq-pill {
  font-family: system-ui, -apple-system, sans-serif; font-size: 12px;
  padding: 3px 9px; border-radius: 999px; border: 1px solid transparent;
}
.cq-pill.ok {
  background: rgba(22, 163, 74, 0.14); color: #16a34a;
  border-color: rgba(22, 163, 74, 0.32);
}
.cq-pill.warn {
  background: rgba(217, 119, 6, 0.14); color: #d97706;
  border-color: rgba(217, 119, 6, 0.32);
}
.cq-pill.neutral {
  background: rgba(128, 128, 128, 0.12);
  border-color: rgba(128, 128, 128, 0.28);
}
.cq-meta {
  margin-top: 10px; font-family: ui-monospace, SFMono-Regular, monospace;
  font-size: 11.5px; opacity: 0.65;
}
.cq-error {
  padding: 12px 14px; border-radius: 8px; background: rgba(220, 38, 38, 0.12);
  color: #dc2626; border: 1px solid rgba(220, 38, 38, 0.3);
}
.cq-footer { text-align: center; margin-top: 18px; font-size: 12px; opacity: 0.68; }
"""

with gr.Blocks(title="AI 给您对对联 · ieuze", css=CUSTOM_CSS) as demo:
    gr.HTML(
        """
        <div class="cq-hero">
          <div class="cq-seal">对联</div>
          <h1>AI 给您对对联</h1>
          <p>
            独立网页：<a href="https://duilian.ieuze.com" target="_blank">duilian.ieuze.com</a> ·
            Qwen3.5-2B + 可验证格律规则 GRPO（ZeroGPU + CPU 无额度上限兜底）
          </p>
        </div>
        """
    )

    state_upper = gr.State("")
    state_seen = gr.State([])

    with gr.Row():
        upper_box = gr.Textbox(
            label="上联（2–32字）",
            placeholder="请输入上联，例如：模型微调梯度爆炸",
            max_lines=1,
            scale=5,
        )
    with gr.Row():
        submit_btn = gr.Button("对下联", variant="primary", scale=2)
        reroll_btn = gr.Button("换一条", variant="secondary", scale=1)

    gr.Examples(
        examples=[[x] for x in EXAMPLES],
        inputs=[upper_box],
        label="试试看（点击填入）",
    )

    stage_html = gr.HTML()
    raw_json = gr.JSON(visible=False)

    submit_btn.click(
        fn=on_submit,
        inputs=[upper_box],
        outputs=[stage_html, state_upper, state_seen, raw_json],
        api_name=False,
    )
    upper_box.submit(
        fn=on_submit,
        inputs=[upper_box],
        outputs=[stage_html, state_upper, state_seen, raw_json],
        api_name=False,
    )
    reroll_btn.click(
        fn=on_reroll,
        inputs=[upper_box, state_upper, state_seen],
        outputs=[stage_html, state_upper, state_seen, raw_json],
        api_name=False,
    )

    with gr.Accordion("API 调试接口（JSON）", open=False):
        api_in_upper = gr.Textbox(label="upper", value="春风又绿江南岸")
        api_in_reroll = gr.Checkbox(label="reroll", value=False)
        api_btn = gr.Button("调用 /api/couplet")
        api_out = gr.JSON(label="response")
        api_btn.click(
            fn=api_couplet,
            inputs=[api_in_upper, api_in_reroll],
            outputs=[api_out],
            api_name="couplet",
        )

    gr.HTML(
        """
        <div class="cq-footer">
          © 2026 ieuze ·
          <a href="https://github.com/ieuze/couplet/blob/main/LICENSE"
            target="_blank">AGPL-3.0</a>
          · <a href="https://github.com/ieuze/couplet" target="_blank">ieuze/couplet</a>
          · <a href="https://huggingface.co/datasets/wb14123/couplet"
            target="_blank">wb14123/couplet</a>
        </div>
        """
    )


if __name__ == "__main__":
    demo.queue(default_concurrency_limit=4).launch()
