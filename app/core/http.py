import logging
import time
from typing import Any

import httpx

logger = logging.getLogger(__name__)


class HttpError(Exception):
    def __init__(self, message: str, status_code: int | None = None) -> None:
        super().__init__(message)
        self.status_code = status_code


class HttpRetriableError(HttpError):
    """Rate-limited (429), server-side (5xx) or transport failure."""


async def request(
    method: str,
    url: str,
    *,
    params: dict[str, Any] | None = None,
    json: Any = None,
    headers: dict[str, str] | None = None,
    timeout: float = 30.0,
) -> httpx.Response:
    """Make one outbound RPC call. Raises HttpRetriableError or HttpError on failure."""
    started = time.monotonic()
    try:
        async with httpx.AsyncClient(timeout=timeout, headers=headers, follow_redirects=True) as client:
            response = await client.request(method, url, params=params, json=json)
            response.raise_for_status()
    except httpx.HTTPStatusError as exc:
        status = exc.response.status_code
        elapsed = time.monotonic() - started
        if status == 429 or status >= 500:
            logger.warning("http %s %s -> %d in %.2fs (retriable)", method, url, status, elapsed)
            raise HttpRetriableError(f"{method} {url} returned {status}", status_code=status) from exc
        logger.error("http %s %s -> %d in %.2fs: %s", method, url, status, elapsed, exc.response.text[:500])
        raise HttpError(f"{method} {url} returned {status}", status_code=status) from exc
    except httpx.TransportError as exc:
        logger.warning("http %s %s transport error after %.2fs: %r", method, url, time.monotonic() - started, exc)
        raise HttpRetriableError(f"{method} {url} failed: {exc!r}") from exc
    except httpx.HTTPError as exc:
        logger.error("http %s %s failed after %.2fs: %r", method, url, time.monotonic() - started, exc)
        raise HttpError(f"{method} {url} failed: {exc!r}") from exc

    logger.debug("http %s %s -> %d in %.2fs", method, url, response.status_code, time.monotonic() - started)
    return response


async def get(url: str, **kwargs: Any) -> httpx.Response:
    return await request("GET", url, **kwargs)


async def post(url: str, **kwargs: Any) -> httpx.Response:
    return await request("POST", url, **kwargs)
