import asyncio
import logging
import time
from collections.abc import Callable, Iterable
from concurrent.futures import ProcessPoolExecutor
from concurrent.futures.process import BrokenProcessPool
from functools import partial
from typing import Any

from app.config import get_settings

logger = logging.getLogger(__name__)

_executor: ProcessPoolExecutor | None = None


def _get_executor() -> ProcessPoolExecutor:
    global _executor
    if _executor is None:
        _executor = ProcessPoolExecutor(max_workers=get_settings().process_pool_max_workers)
    return _executor


async def run_in_process(fn: Callable[..., Any], *args: Any, **kwargs: Any) -> Any:
    """Run CPU-bound work in a separate process.

    fn, its arguments and its return value must be picklable, so fn has to be
    a module-level function (no lambdas or closures).
    """
    global _executor
    started = time.monotonic()
    try:
        return await asyncio.get_running_loop().run_in_executor(_get_executor(), partial(fn, *args, **kwargs))
    except BrokenProcessPool:
        # A worker died (e.g. OOM-killed); the pool is unusable, so drop it and
        # let the next call start a fresh one.
        logger.exception("process pool broken while running %s; resetting", fn.__name__)
        _executor = None
        raise
    except Exception:
        logger.exception("process task %s failed after %.2fs", fn.__name__, time.monotonic() - started)
        raise
    finally:
        logger.debug("process task %s finished in %.2fs", fn.__name__, time.monotonic() - started)


async def map_in_processes(fn: Callable[[Any], Any], items: Iterable[Any]) -> list[Any]:
    """Run fn over items concurrently in the process pool, results in input order."""
    return await asyncio.gather(*(run_in_process(fn, item) for item in items))


def shutdown() -> None:
    global _executor
    if _executor is not None:
        try:
            _executor.shutdown(wait=True, cancel_futures=True)
        except Exception:
            logger.exception("failed to shut down process pool")
        finally:
            _executor = None
