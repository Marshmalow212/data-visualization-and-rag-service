import asyncio
import logging
import time
from typing import Self

from tenacity import retry, retry_if_exception_type, stop_after_attempt, wait_exponential

from app.adapters.base import BaseAdapter
from app.config import get_settings
from app.core import http
from app.core.http import HttpError, HttpRetriableError
from app.normalizers.arxiv_normalizer import ArxivNormalizer

logger = logging.getLogger(__name__)

settings = get_settings()


class ArxivBadRequestError(Exception):
    """Non-retriable: invalid query params (e.g. start + max_results > 30000)."""


class ArxivAdapter(BaseAdapter):
    """Throttled (≤1 request / 3s), retrying adapter for the arXiv Atom API.

        page = (await adapter.query(["cs.AI"], start=0, max_results=100).fetch()).normalize().get()
        # -> {"records": [...], "total_results": int}
    """

    normalizer = ArxivNormalizer()

    def __init__(self, throttle_seconds: float | None = None, http_get=http.get) -> None:
        super().__init__()
        self._throttle_seconds = settings.arxiv_throttle_seconds if throttle_seconds is None else throttle_seconds
        self._http_get = http_get
        self._lock = asyncio.Lock()
        self._last_call = 0.0
        self._params: dict = {}

    def query(self, categories: list[str], start: int, max_results: int) -> Self:
        self._params = {
            "search_query": " OR ".join(f"cat:{c}" for c in categories),
            "start": start,
            "max_results": max_results,
            "sortBy": "submittedDate",
            "sortOrder": "ascending",
        }
        return self

    @retry(
        retry=retry_if_exception_type(HttpRetriableError),
        wait=wait_exponential(multiplier=2, min=2, max=30),
        stop=stop_after_attempt(4),
        reraise=True,
    )
    async def call(self) -> str:
        async with self._lock:
            remaining = self._throttle_seconds - (time.monotonic() - self._last_call)
            if remaining > 0:
                await asyncio.sleep(remaining)
            self._last_call = time.monotonic()

        logger.info("arxiv fetch %s", self._params)
        try:
            response = await self._http_get(
                settings.arxiv_base_url, params=self._params, headers={"User-Agent": settings.arxiv_user_agent}
            )
        except HttpError as exc:
            if exc.status_code == 400:
                raise ArxivBadRequestError(f"Invalid arXiv query params: {self._params}") from exc
            raise
        return response.text
