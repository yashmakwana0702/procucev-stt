"""The single worker thread all model calls (SraVaani, GPU moves) are serialized through.

Never call into a model directly from the event loop or from a request handler's own
thread; always go through `run_on_worker`. This is what makes "no concurrent calls into
the same SraVaani stream" and "max one model on GPU" hold without extra locking.
"""

import asyncio
from collections.abc import Callable
from concurrent.futures import ThreadPoolExecutor
from typing import TypeVar

T = TypeVar("T")

_WORKER = ThreadPoolExecutor(max_workers=1, thread_name_prefix="stt-worker")


async def run_on_worker(func: Callable[..., T], *args: object) -> T:
    """Run a blocking callable on the dedicated worker thread and await its result."""
    loop = asyncio.get_running_loop()
    return await loop.run_in_executor(_WORKER, func, *args)
