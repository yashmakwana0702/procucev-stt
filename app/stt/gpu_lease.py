"""Just-in-time GPU lease for the in-process SraVaani model on a 4 GB shared card.

Only one model may be on GPU at a time: before SraVaani takes the GPU, llama-swap's
currently-loaded model is unloaded. On a laptop with no CUDA runtime at all (this dev
machine) `acquire()` degrades straight to CPU without ever calling llama-swap -- there is
no GPU contention to resolve. All `.to(device)` calls happen on the single worker thread
via `run_on_worker` (see worker.py); this class only decides *what* to call, not *where*.
"""

import logging
import time
from collections.abc import Callable
from typing import Protocol

import httpx

logger = logging.getLogger(__name__)


class DeviceModel(Protocol):
    """The subset of the SraVaani model's interface GpuLease depends on."""

    def to(self, device: str) -> object: ...


def _is_oom(exc: Exception) -> bool:
    return "out of memory" in str(exc).lower()


class GpuLease:
    """Tracks and moves one in-process model between CPU and GPU on demand."""

    def __init__(
        self,
        model: DeviceModel,
        llama_swap_url: str,
        gpu_idle_ttl_s: int,
        device_setting: str,
        http_client: httpx.AsyncClient,
        clock: Callable[[], float] = time.monotonic,
        cuda_available: Callable[[], bool] | None = None,
        empty_cuda_cache: Callable[[], None] | None = None,
    ) -> None:
        self._model = model
        self._llama_swap_url = llama_swap_url
        self._gpu_idle_ttl_s = gpu_idle_ttl_s
        self._device_setting = device_setting
        self._http = http_client
        self._clock = clock
        self._cuda_available = cuda_available or _torch_cuda_available
        self._empty_cuda_cache = empty_cuda_cache or _torch_empty_cuda_cache
        self._device = "cpu"
        self._pinned = False
        self._idle_since: float | None = None

    @property
    def device(self) -> str:
        """Current device the model physically sits on."""
        return self._device

    async def acquire(self) -> str:
        """Pin the model for an active session, moving it to GPU if configured/available.

        Returns the device the model ends up on ("cuda" or "cpu"); CUDA OOM falls back to
        CPU for this session rather than raising.
        """
        self._pinned = True
        self._idle_since = None

        if self._device == "cuda":
            return self._device
        if self._device_setting == "cpu" or not self._cuda_available():
            self._device = "cpu"
            return self._device

        await self._unload_llama_swap()
        try:
            self._model.to("cuda")
            self._device = "cuda"
        except Exception as exc:  # noqa: BLE001 - must fall back on *any* CUDA failure
            if not _is_oom(exc):
                logger.warning("unexpected error moving SraVaani to cuda, falling back to cpu: %s", exc)
            self._model.to("cpu")
            self._device = "cpu"
        return self._device

    def release(self) -> None:
        """Unpin the model and start its idle-eviction clock."""
        self._pinned = False
        self._idle_since = self._clock()

    def evict_if_idle(self) -> bool:
        """Offload an idle GPU-resident model back to CPU. Returns True if it evicted."""
        if self._pinned or self._device != "cuda" or self._idle_since is None:
            return False
        if self._clock() - self._idle_since < self._gpu_idle_ttl_s:
            return False
        self._model.to("cpu")
        self._empty_cuda_cache()
        self._device = "cpu"
        self._idle_since = None
        return True

    def ensure_off_gpu(self) -> bool:
        """Unconditionally move the model to CPU if it's on GPU, ignoring idle TTL/pin.

        Called before a llama-swap call (whisper/kokoro): the 4 GB card can't hold both
        models, and giving llama-swap priority for its own call matters more than respecting
        SraVaani's idle timer right now. On this laptop (no CUDA), `device` is always "cpu",
        so this is a no-op -- it only does real work on the GPU server. Returns True if it
        actually moved anything.
        """
        if self._device != "cuda":
            return False
        self._model.to("cpu")
        self._empty_cuda_cache()
        self._device = "cpu"
        self._idle_since = None
        return True

    async def _unload_llama_swap(self) -> None:
        try:
            resp = await self._http.post(f"{self._llama_swap_url}/api/models/unload")
            resp.raise_for_status()
        except httpx.HTTPError as exc:
            logger.warning("failed to unload llama-swap before taking GPU: %s", exc)


def _torch_cuda_available() -> bool:
    import torch

    return torch.cuda.is_available()


def _torch_empty_cuda_cache() -> None:
    import torch

    torch.cuda.empty_cache()
