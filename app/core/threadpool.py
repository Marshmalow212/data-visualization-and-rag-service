import asyncio
import logging
import time
from collections.abc import Callable, Iterable
from concurrent.futures import ThreadPoolExecutor
from functools import partial
from typing import Any

from app.config import get_settings

logger = logging.getLogger(__name__)

_executor: ThreadPoolExecutor | None = None


def _get_executor() -> ThreadPoolExecutor:
    global _executor
    if _executor is None:
        _executor = ThreadPoolExecutor(
            max_workers=get_settings().thread_pool_max_workers, thread_name_prefix="app-thread"
        )
    return _executor


async def run_in_thread(fn: Callable[..., Any], *args: Any, **kwargs: Any) -> Any:
    """Run blocking I/O (file access, sync SDKs) off the event loop."""
    started = time.monotonic()
    try:
        return await asyncio.get_running_loop().run_in_executor(_get_executor(), partial(fn, *args, **kwargs))
    except Exception:
        logger.exception("thread task %s failed after %.2fs", fn.__name__, time.monotonic() - started)
        raise
    finally:
        logger.debug("thread task %s finished in %.2fs", fn.__name__, time.monotonic() - started)


async def map_in_threads(fn: Callable[[Any], Any], items: Iterable[Any]) -> list[Any]:
    """Run fn over items concurrently in the thread pool, results in input order."""
    return await asyncio.gather(*(run_in_thread(fn, item) for item in items))


def shutdown() -> None:
    global _executor
    if _executor is not None:
        try:
            _executor.shutdown(wait=True, cancel_futures=True)
        except Exception:
            logger.exception("failed to shut down thread pool")
        finally:
            _executor = None
