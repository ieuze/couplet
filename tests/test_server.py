import asyncio
from unittest.mock import AsyncMock, MagicMock, patch

from fastapi.testclient import TestClient

from couplet_qwen.prompts import (
    abuild_split_upper_token_ids,
    build_split_upper_token_ids,
    split_de_segments,
)
from server import app as server_module
from server.app import create_app


def test_server_happy_path():
    calls = []

    async def fake_gen(prompt: str, temp: float, seed: int | None, max_tokens: int) -> str:
        calls.append((prompt, temp, seed))
        return "秋月重辉塞北天"

    client = TestClient(create_app(generate_fn=fake_gen))
    assert client.get("/health").json()["status"] == "ok"
    assert client.get("/").status_code == 200
    assert "AI 给您对对联" in client.get("/").text

    resp = client.post("/api/couplet", json={"upper": "春风又绿江南岸"})
    assert resp.status_code == 200
    data = resp.json()
    assert data["lower"] == "秋月重辉塞北天"
    assert data["checks"]["strict_pass"] is True
    assert data["fallback_used"] is False
    assert len(calls) == 1


def test_server_fallback_on_rule_violation():
    outputs = iter(["太短了", "秋月重辉塞北天"])

    async def fake_gen(prompt: str, temp: float, seed: int | None, max_tokens: int) -> str:
        return next(outputs)

    client = TestClient(create_app(generate_fn=fake_gen))
    resp = client.post("/api/couplet", json={"upper": "春风又绿江南岸"})
    assert resp.status_code == 200
    data = resp.json()
    assert data["lower"] == "秋月重辉塞北天"
    assert data["checks"]["strict_pass"] is True
    assert data["fallback_used"] is True


def test_server_reroll_avoids_seen():
    outputs = iter(["秋月重辉塞北天", "明月何时照我还"])

    async def fake_gen(prompt: str, temp: float, seed: int | None, max_tokens: int) -> str:
        return next(outputs)

    client = TestClient(create_app(generate_fn=fake_gen))
    resp = client.post(
        "/api/couplet",
        json={"upper": "春风又绿江南岸", "reroll": True, "avoid": ["秋月重辉塞北天"]},
    )
    assert resp.status_code == 200
    data = resp.json()
    assert data["lower"] == "明月何时照我还"
    assert data["fallback_used"] is True


def test_server_rejects_invalid_length():
    async def fake_gen(prompt: str, temp: float, seed: int | None, max_tokens: int) -> str:
        return "不会调用"

    client = TestClient(create_app(generate_fn=fake_gen))
    assert client.post("/api/couplet", json={"upper": "一"}).status_code == 400
    assert client.post("/api/couplet", json={"upper": "字" * 40}).status_code == 400


def test_split_de_segments_and_token_builder():
    assert split_de_segments("名字的") == ["名字", "的"]
    assert split_de_segments("的问题") == ["的", "问题"]
    assert split_de_segments("界的") == ["界", "的"]
    assert split_de_segments("有的没的") == ["有", "的", "没", "的"]
    assert split_de_segments("名字") == ["名字"]
    assert split_de_segments("的") == ["的"]

    vocab = {
        "没有": [(10, "没有")],
        "名字的": [(11, "名字的")],
        "怪物": [(12, "怪物")],
        "名字": [(20, "名字")],
        "的": [(21, "的")],
        "没": [(30, "没")],
        "有": [(31, "有")],
        "名": [(32, "名")],
        "字": [(33, "字")],
        "怪": [(34, "怪")],
        "物": [(35, "物")],
        "没有名字的怪物": [(10, "没有"), (11, "名字的"), (12, "怪物")],
        "春风又绿江南岸": [(40, "春风"), (41, "又"), (42, "绿"), (43, "江南"), (44, "岸")],
        "春": [(50, "春")],
        "风": [(51, "风")],
        "江": [(52, "江")],
        "南": [(53, "南")],
    }

    def fake_tok(text: str):
        return vocab[text]

    # Default mode: only breaks '名字的' -> ['名字', '的'], keeping '没有' and '怪物' intact
    ids, mod = build_split_upper_token_ids("没有名字的怪物", fake_tok, split_all_cjk=False)
    assert mod is True
    assert ids == [10, 20, 21, 12]

    # Default mode on couplet without '的': untouched
    ids_c, mod_c = build_split_upper_token_ids("春风又绿江南岸", fake_tok, split_all_cjk=False)
    assert mod_c is False
    assert ids_c == [40, 41, 42, 43, 44]

    # Fallback split_all_cjk mode: every multi-char CJK token split to single chars
    ids_all, mod_all = build_split_upper_token_ids("没有名字的怪物", fake_tok, split_all_cjk=True)
    assert mod_all is True
    assert ids_all == [30, 31, 32, 33, 21, 34, 35]

    # Partial UTF-8 byte tokens (piece=None or U+FFFD) pass through safely
    def byte_tok(text: str):
        return [(99, None), (100, "\ufffd"), (11, "名字的")] if text == "x" else vocab[text]

    ids_b, mod_b = build_split_upper_token_ids("x", byte_tok, split_all_cjk=True)
    assert mod_b is True
    assert ids_b == [99, 100, 32, 33, 21]

    # Async builder parity
    async def async_tok(text: str):
        return vocab[text]

    a_ids, a_mod = asyncio.run(abuild_split_upper_token_ids("没有名字的怪物", async_tok))
    assert a_mod is True
    assert a_ids == [10, 20, 21, 12]


def test_default_llama_prompt_splits_de_and_retries_all_cjk():
    tok_map = {
        "上联：": [{"id": 1, "piece": "上"}, {"id": 2, "piece": "联"}, {"id": 3, "piece": "："}],
        "\n下联：": [
            {"id": 4, "piece": "\n"},
            {"id": 5, "piece": "下"},
            {"id": 2, "piece": "联"},
            {"id": 3, "piece": "："},
        ],
        "没有名字的怪物": [
            {"id": 10, "piece": "没有"},
            {"id": 11, "piece": "名字的"},
            {"id": 12, "piece": "怪物"},
        ],
        "名字": [{"id": 20, "piece": "名字"}],
        "的": [{"id": 21, "piece": "的"}],
        "堵车两小时心焦躁": [
            {"id": 60, "piece": "堵车"},
            {"id": 61, "piece": "两"},
            {"id": 62, "piece": "小时"},
            {"id": 63, "piece": "心"},
            {"id": 64, "piece": "焦"},
            {"id": 65, "piece": "躁"},
        ],
        "堵": [{"id": 70, "piece": "堵"}],
        "车": [{"id": 71, "piece": "车"}],
        "小": [{"id": 72, "piece": "小"}],
        "时": [{"id": 73, "piece": "时"}],
    }
    completion_payloads = []
    completion_outputs = iter(
        [
            "难为情爱之佳人",  # 7 chars for 没有名字的怪物 (pass on attempt 1!)
            "行舟一水月苍茫",  # 7 chars for 8-char 堵车两小时心焦躁 (triggers length fallback!)
            "行舟千里意态从容",  # 8 chars on split_all_cjk retry
        ]
    )

    async def fake_post(url: str, json: dict):
        resp = MagicMock()
        resp.status_code = 200
        resp.raise_for_status = MagicMock()
        if url.endswith("/tokenize"):
            resp.json.return_value = {"tokens": tok_map[json["content"]]}
        else:
            completion_payloads.append(json)
            resp.json.return_value = {"content": next(completion_outputs)}
        return resp

    fake_client = MagicMock()
    fake_client.post = AsyncMock(side_effect=fake_post)
    fake_cm = MagicMock()
    fake_cm.__aenter__ = AsyncMock(return_value=fake_client)
    fake_cm.__aexit__ = AsyncMock(return_value=False)

    server_module._LLAMA_PROMPT_FRAME_CACHE.clear()
    with patch("server.app.httpx.AsyncClient", return_value=fake_cm):
        client = TestClient(create_app())

        # Case 1: '没有名字的怪物' proactively splits '名字的' into ['名字', '的'] on attempt 1
        r1 = client.post("/api/couplet", json={"upper": "没有名字的怪物"})
        assert r1.status_code == 200
        d1 = r1.json()
        assert d1["lower"] == "难为情爱之佳人"
        assert d1["checks"]["length_ok"] is True
        assert completion_payloads[0]["prompt"] == [1, 2, 3, 10, 20, 21, 12, 4, 5, 2, 3]

        # Case 2: '堵车两小时心焦躁' (no '的') uses string prompt on attempt 1, then
        # splits all multi-char CJK tokens on length-mismatch fallback!
        r2 = client.post("/api/couplet", json={"upper": "堵车两小时心焦躁"})
        assert r2.status_code == 200
        d2 = r2.json()
        assert d2["lower"] == "行舟千里意态从容"
        assert d2["checks"]["length_ok"] is True
        assert d2["fallback_used"] is True
        assert isinstance(completion_payloads[1]["prompt"], str)
        assert completion_payloads[2]["prompt"] == [
            1, 2, 3, 70, 71, 61, 72, 73, 63, 64, 65, 4, 5, 2, 3,
        ]
        assert completion_payloads[2]["temperature"] == 0.35
