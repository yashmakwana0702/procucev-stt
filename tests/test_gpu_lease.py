"""GpuLease unit tests: fake model, fake clock, httpx MockTransport. No real torch/GPU."""

import httpx
import pytest

from app.stt.gpu_lease import GpuLease

pytestmark = pytest.mark.asyncio(loop_scope="session")


class FakeClock:
    def __init__(self) -> None:
        self.now = 0.0

    def __call__(self) -> float:
        return self.now

    def advance(self, seconds: float) -> None:
        self.now += seconds


class FakeModel:
    def __init__(self, raise_oom: bool = False) -> None:
        self.device = "cpu"
        self.to_calls: list[str] = []
        self._raise_oom = raise_oom

    def to(self, device: str) -> "FakeModel":
        self.to_calls.append(device)
        if device == "cuda" and self._raise_oom:
            raise RuntimeError("CUDA out of memory. Tried to allocate 20.00 MiB")
        self.device = device
        return self


def _make_lease(model, clock, cuda_available, unload_calls, device_setting="auto", gpu_idle_ttl_s=120):
    def handler(request: httpx.Request) -> httpx.Response:
        unload_calls.append(str(request.url))
        return httpx.Response(200, json={"msg": "ok"})

    http_client = httpx.AsyncClient(transport=httpx.MockTransport(handler))
    empty_cache_calls = []
    return GpuLease(
        model=model,
        llama_swap_url="https://llm.example.ts.net",
        gpu_idle_ttl_s=gpu_idle_ttl_s,
        device_setting=device_setting,
        http_client=http_client,
        clock=clock,
        cuda_available=cuda_available,
        empty_cuda_cache=lambda: empty_cache_calls.append(True),
    ), empty_cache_calls


async def test_acquire_on_cpu_setting_never_calls_llama_swap():
    model = FakeModel()
    unload_calls: list[str] = []
    lease, _ = _make_lease(model, FakeClock(), lambda: True, unload_calls, device_setting="cpu")

    device = await lease.acquire()

    assert device == "cpu"
    assert unload_calls == []
    assert model.to_calls == []  # never touched; already on cpu


async def test_acquire_with_no_cuda_available_falls_back_to_cpu_without_unload():
    model = FakeModel()
    unload_calls: list[str] = []
    lease, _ = _make_lease(model, FakeClock(), lambda: False, unload_calls, device_setting="auto")

    device = await lease.acquire()

    assert device == "cpu"
    assert unload_calls == []


async def test_acquire_moves_to_cuda_after_unloading_llama_swap():
    model = FakeModel()
    unload_calls: list[str] = []
    lease, _ = _make_lease(model, FakeClock(), lambda: True, unload_calls, device_setting="auto")

    device = await lease.acquire()

    assert device == "cuda"
    assert unload_calls == ["https://llm.example.ts.net/api/models/unload"]
    assert model.to_calls == ["cuda"]


async def test_acquire_oom_falls_back_to_cpu_for_this_session():
    model = FakeModel(raise_oom=True)
    unload_calls: list[str] = []
    lease, _ = _make_lease(model, FakeClock(), lambda: True, unload_calls, device_setting="auto")

    device = await lease.acquire()

    assert device == "cpu"
    assert model.to_calls == ["cuda", "cpu"]  # tried cuda, fell back to cpu


async def test_pinned_session_is_not_evicted_while_active():
    model = FakeModel()
    clock = FakeClock()
    lease, empty_cache_calls = _make_lease(model, clock, lambda: True, [], device_setting="auto")

    await lease.acquire()
    clock.advance(1000)  # way past GPU_IDLE_TTL_S, but still pinned/active

    assert lease.evict_if_idle() is False
    assert lease.device == "cuda"
    assert empty_cache_calls == []


async def test_idle_session_is_evicted_after_ttl_elapses():
    model = FakeModel()
    clock = FakeClock()
    lease, empty_cache_calls = _make_lease(
        model, clock, lambda: True, [], device_setting="auto", gpu_idle_ttl_s=120
    )

    await lease.acquire()
    lease.release()

    clock.advance(119)
    assert lease.evict_if_idle() is False
    assert lease.device == "cuda"

    clock.advance(2)  # now 121s idle, past the 120s TTL
    assert lease.evict_if_idle() is True
    assert lease.device == "cpu"
    assert model.to_calls == ["cuda", "cpu"]
    assert empty_cache_calls == [True]


async def test_reacquire_after_eviction_moves_back_to_cuda():
    model = FakeModel()
    clock = FakeClock()
    lease, _ = _make_lease(model, clock, lambda: True, [], device_setting="auto", gpu_idle_ttl_s=10)

    await lease.acquire()
    lease.release()
    clock.advance(11)
    assert lease.evict_if_idle() is True

    device = await lease.acquire()
    assert device == "cuda"
    assert model.to_calls == ["cuda", "cpu", "cuda"]
