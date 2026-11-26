"""Health endpoint test.

llama-swap reachability depends on the real network (Tailscale), so this only checks the
DB (always real, always GPU/network-free) and the response shape, not a fixed llama_swap
value.
"""

import pytest

pytestmark = pytest.mark.asyncio(loop_scope="session")


async def test_health_reports_db_up(client):
    resp = await client.get("/api/health")
    assert resp.status_code == 200
    body = resp.json()
    assert body["db"] is True
    assert isinstance(body["llama_swap"], bool)
