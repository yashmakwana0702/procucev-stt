"""CRUD + search + pagination tests against the real (throwaway) Postgres DB."""

import pytest

pytestmark = pytest.mark.asyncio(loop_scope="session")


async def test_create_then_get(client):
    resp = await client.post("/api/transcriptions", json={"title": "Note 1", "text": "Hello world"})
    assert resp.status_code == 201
    body = resp.json()
    assert body["engine"] == "manual"
    assert body["raw_text"] == "Hello world"

    get_resp = await client.get(f"/api/transcriptions/{body['id']}")
    assert get_resp.status_code == 200
    assert get_resp.json()["title"] == "Note 1"


async def test_get_missing_returns_404(client):
    resp = await client.get("/api/transcriptions/00000000-0000-0000-0000-000000000000")
    assert resp.status_code == 404


async def test_update_partial_fields(client):
    create = await client.post("/api/transcriptions", json={"title": "Old", "text": "Old text"})
    tid = create.json()["id"]

    patch = await client.patch(f"/api/transcriptions/{tid}", json={"title": "New"})
    assert patch.status_code == 200
    body = patch.json()
    assert body["title"] == "New"
    assert body["text"] == "Old text"


async def test_update_missing_returns_404(client):
    resp = await client.patch(
        "/api/transcriptions/00000000-0000-0000-0000-000000000000", json={"title": "x"}
    )
    assert resp.status_code == 404


async def test_delete_then_get_404(client):
    create = await client.post("/api/transcriptions", json={"title": "Temp", "text": "Temp text"})
    tid = create.json()["id"]

    delete = await client.delete(f"/api/transcriptions/{tid}")
    assert delete.status_code == 204

    get_resp = await client.get(f"/api/transcriptions/{tid}")
    assert get_resp.status_code == 404


async def test_delete_missing_returns_404(client):
    resp = await client.delete("/api/transcriptions/00000000-0000-0000-0000-000000000000")
    assert resp.status_code == 404


async def test_list_newest_first_with_pagination(client):
    for i in range(3):
        await client.post("/api/transcriptions", json={"title": f"T{i}", "text": f"text {i}"})

    page1 = await client.get("/api/transcriptions", params={"limit": 2, "offset": 0})
    assert page1.status_code == 200
    body1 = page1.json()
    assert body1["total"] == 3
    assert len(body1["items"]) == 2
    assert body1["items"][0]["title"] == "T2"  # newest first

    page2 = await client.get("/api/transcriptions", params={"limit": 2, "offset": 2})
    assert len(page2.json()["items"]) == 1


async def test_search_filters_by_title_or_text(client):
    await client.post("/api/transcriptions", json={"title": "Hindi greeting", "text": "namaste"})
    await client.post("/api/transcriptions", json={"title": "English greeting", "text": "hello"})

    by_title = await client.get("/api/transcriptions", params={"q": "Hindi"})
    assert by_title.json()["total"] == 1

    by_text = await client.get("/api/transcriptions", params={"q": "hello"})
    assert by_text.json()["total"] == 1

    case_insensitive = await client.get("/api/transcriptions", params={"q": "GREETING"})
    assert case_insensitive.json()["total"] == 2


async def test_search_escapes_like_wildcards(client):
    await client.post("/api/transcriptions", json={"title": "100% done", "text": "x"})
    await client.post("/api/transcriptions", json={"title": "normal title", "text": "y"})

    literal_percent = await client.get("/api/transcriptions", params={"q": "100%"})
    assert literal_percent.json()["total"] == 1

    literal_underscore = await client.get("/api/transcriptions", params={"q": "_"})
    assert literal_underscore.json()["total"] == 0


async def test_create_rejects_empty_title(client):
    resp = await client.post("/api/transcriptions", json={"title": "", "text": "x"})
    assert resp.status_code == 422
