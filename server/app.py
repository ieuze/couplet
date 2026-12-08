"""Thin FastAPI server sitting in front of llama-server for couplet generation & rule validation."""

from __future__ import annotations

import os
import random
import time
from pathlib import Path
from typing import Any, Awaitable, Callable

import httpx
from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field

from couplet_qwen.prompts import (
    PROMPT_PREFIX,
    PROMPT_SEP,
    abuild_split_upper_token_ids,
    extract_lower_from_completion,
    format_prompt,
)
from couplet_qwen.rules import compute_grpo_reward, evaluate_pair, normalize_couplet

LLAMA_SERVER_URL = os.environ.get("LLAMA_SERVER_URL", "http://127.0.0.1:8080").rstrip("/")
MODEL_NAME = os.environ.get("COUPLET_MODEL_NAME", "couplet-qwen3.5-2b-q4_k_m")
MAX_UPPER_LEN = int(os.environ.get("COUPLET_MAX_LEN", "32"))
MIN_UPPER_LEN = 2

GenerateFn = Callable[[str, float, int | None, int], Awaitable[str]]


class CoupletRequest(BaseModel):
    upper: str = Field(..., description="上联文本（2–32字）")
    reroll: bool = Field(False, description="是否换一条（提高采样温度并换种子）")
    avoid: list[str] = Field(default_factory=list, description="换一条时尽量避开的已有下联")
    seed: int | None = Field(default=None, description="可选随机种子")


class CoupletChecks(BaseModel):
    length_ok: bool
    punct_ok: bool
    has_upper_repeat: bool
    repeat_mirror_ok: bool
    no_same_pos_char: bool
    end_tone_ok: bool
    traditional_end_ok: bool
    meter_score: float
    strict_pass: bool


class CoupletResponse(BaseModel):
    upper: str
    lower: str
    checks: CoupletChecks
    model: str
    latency_ms: float
    fallback_used: bool = False


_LLAMA_PROMPT_FRAME_CACHE: dict[str, tuple[list[int], list[int]]] = {}


async def _llama_tokenize_with_pieces(
    client: httpx.AsyncClient,
    text: str,
) -> list[tuple[int, str | None]]:
    resp = await client.post(
        f"{LLAMA_SERVER_URL}/tokenize",
        json={"content": text, "add_special": False, "with_pieces": True},
    )
    if resp.status_code == 503:
        raise HTTPException(status_code=503, detail="Model is still loading, please retry.")
    resp.raise_for_status()
    toks = resp.json().get("tokens", [])
    return [
        (int(t["id"]), t["piece"] if isinstance(t.get("piece"), str) else None)
        for t in toks
    ]


async def _build_llama_prompt(
    client: httpx.AsyncClient,
    upper: str,
    *,
    split_all_cjk: bool = False,
) -> str | list[int]:
    if not split_all_cjk and "的" not in upper:
        return format_prompt(upper)

    async def _tok(text: str) -> list[tuple[int, str | None]]:
        return await _llama_tokenize_with_pieces(client, text)

    upper_ids, modified = await abuild_split_upper_token_ids(
        upper,
        _tok,
        split_all_cjk=split_all_cjk,
    )
    if not modified:
        return format_prompt(upper)

    frame = _LLAMA_PROMPT_FRAME_CACHE.get(LLAMA_SERVER_URL)
    if frame is None:
        prefix_ids = [tid for tid, _ in await _tok(PROMPT_PREFIX)]
        suffix_ids = [tid for tid, _ in await _tok(PROMPT_SEP)]
        frame = (prefix_ids, suffix_ids)
        _LLAMA_PROMPT_FRAME_CACHE[LLAMA_SERVER_URL] = frame
    prefix_ids, suffix_ids = frame
    return [*prefix_ids, *upper_ids, *suffix_ids]


async def _default_llama_generate(
    prompt: str,
    temperature: float,
    seed: int | None,
    max_tokens: int,
    *,
    upper: str | None = None,
    split_all_cjk: bool = False,
) -> str:
    async with httpx.AsyncClient(timeout=45.0) as client:
        prompt_payload: str | list[int] = (
            await _build_llama_prompt(client, upper, split_all_cjk=split_all_cjk)
            if upper is not None
            else prompt
        )
        payload: dict[str, Any] = {
            "prompt": prompt_payload,
            "n_predict": max_tokens,
            "temperature": temperature,
            "top_p": 0.92 if temperature > 0.1 else 1.0,
            "repeat_penalty": 1.0,
            "stop": ["\n", "<|endoftext|>"],
            "cache_prompt": True,
        }
        if seed is not None:
            payload["seed"] = seed

        resp = await client.post(f"{LLAMA_SERVER_URL}/completion", json=payload)
        if resp.status_code == 503:
            raise HTTPException(status_code=503, detail="Model is still loading, please retry.")
        resp.raise_for_status()
        data = resp.json()
        return str(data.get("content", ""))


def create_app(generate_fn: GenerateFn | None = None) -> FastAPI:
    app = FastAPI(
        title="couplet-qwen inference API",
        version="0.1.0",
        description="AGPL-3.0 modern Chinese couplet inference backend powered by llama.cpp",
    )
    app.add_middleware(
        CORSMiddleware,
        allow_origins=["*"],
        allow_methods=["GET", "POST", "OPTIONS"],
        allow_headers=["*"],
    )
    app.state.generate_fn = generate_fn or _default_llama_generate

    @app.get("/health")
    async def health() -> dict[str, Any]:
        if generate_fn is not None:
            return {"status": "ok", "model": MODEL_NAME}
        try:
            async with httpx.AsyncClient(timeout=3.0) as client:
                r = await client.get(f"{LLAMA_SERVER_URL}/health")
            if r.status_code == 200:
                return {"status": "ok", "model": MODEL_NAME}
            return {"status": "loading", "model": MODEL_NAME, "upstream_status": r.status_code}
        except Exception as exc:  # noqa: BLE001
            raise HTTPException(status_code=503, detail=f"Backend unavailable: {exc}") from exc

    @app.post("/api/couplet", response_model=CoupletResponse)
    async def generate_couplet(req: CoupletRequest) -> CoupletResponse:
        upper = normalize_couplet(req.upper)
        if len(upper) < MIN_UPPER_LEN or len(upper) > MAX_UPPER_LEN:
            raise HTTPException(
                status_code=400,
                detail=f"上联长度需在 {MIN_UPPER_LEN} 到 {MAX_UPPER_LEN} 字之间。",
            )

        t0 = time.perf_counter()
        prompt = format_prompt(upper)
        max_tokens = min(64, max(20, len(upper) * 2 + 8))
        avoid_set = {normalize_couplet(x) for x in req.avoid if x.strip()}
        gen_fn: GenerateFn = app.state.generate_fn

        default_seed = random.randint(1, 2_000_000) if req.reroll else 42
        seed = req.seed if req.seed is not None else default_seed
        temp = 0.85 if req.reroll else 0.0

        async def _call_gen(t: float, s: int | None, split_all: bool) -> str:
            if gen_fn is _default_llama_generate:
                return await _default_llama_generate(
                    prompt, t, s, max_tokens, upper=upper, split_all_cjk=split_all
                )
            return await gen_fn(prompt, t, s, max_tokens)

        raw1 = await _call_gen(temp, seed, False)
        cand1 = normalize_couplet(extract_lower_from_completion(raw1))
        sc1 = evaluate_pair(upper, cand1)
        rew1, _ = compute_grpo_reward(upper, cand1)

        best_cand, best_sc = cand1, sc1
        fallback_used = False

        need_retry = (not sc1.strict_pass) or (req.reroll and cand1 in avoid_set)
        if need_retry:
            fallback_used = True
            retry_seed = (seed + 9973) if seed is not None else random.randint(1, 2_000_000)
            retry_split_all = not sc1.length_ok
            retry_temp = 0.35 if (retry_split_all and not req.reroll) else (
                0.95 if req.reroll else 0.65
            )
            raw2 = await _call_gen(retry_temp, retry_seed, retry_split_all)
            cand2 = normalize_couplet(extract_lower_from_completion(raw2))
            sc2 = evaluate_pair(upper, cand2)
            rew2, _ = compute_grpo_reward(upper, cand2)

            prefer_second = False
            if req.reroll and cand1 in avoid_set and cand2 not in avoid_set and sc2.length_ok:
                prefer_second = True
            elif sc2.strict_pass and not sc1.strict_pass:
                prefer_second = True
            elif rew2 > rew1:
                prefer_second = True

            if prefer_second:
                best_cand, best_sc = cand2, sc2

        latency_ms = round((time.perf_counter() - t0) * 1000.0, 1)
        return CoupletResponse(
            upper=upper,
            lower=best_cand,
            checks=CoupletChecks(
                length_ok=best_sc.length_ok,
                punct_ok=best_sc.punct_ok,
                has_upper_repeat=best_sc.has_upper_repeat,
                repeat_mirror_ok=best_sc.repeat_mirror_ok,
                no_same_pos_char=best_sc.no_same_pos_char,
                end_tone_ok=best_sc.end_tone_ok,
                traditional_end_ok=best_sc.traditional_end_ok,
                meter_score=best_sc.meter_score,
                strict_pass=best_sc.strict_pass,
            ),
            model=MODEL_NAME,
            latency_ms=latency_ms,
            fallback_used=fallback_used,
        )

    web_dir = Path(__file__).resolve().parent.parent / "web" / "public"
    if web_dir.is_dir():
        app.mount("/", StaticFiles(directory=str(web_dir), html=True), name="static")

    return app


app = create_app()
