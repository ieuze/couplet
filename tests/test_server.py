from fastapi.testclient import TestClient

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
