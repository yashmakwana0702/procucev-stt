"""Health endpoint test (DB reachable, llama-swap not running in this test env)."""

import pytest

pytestmark = pytest.mark.asyncio(loop_scope="session")


async def test_health_reports_db_up_and_llama_swap_down(client):
    resp = await client.get("/api/health")
    assert resp.status_code == 200
    body = resp.json()
    assert body["db"] is True
    assert body["llama_swap"] is False
