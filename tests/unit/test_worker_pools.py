import threading

import pytest

from app.core import processpool, threadpool


def _square(x: int) -> int:
    return x * x


def _boom() -> None:
    raise ValueError("boom")


async def test_run_in_thread_runs_off_the_event_loop_thread():
    main_thread = threading.get_ident()
    assert await threadpool.run_in_thread(threading.get_ident) != main_thread
    assert await threadpool.map_in_threads(_square, [1, 2, 3]) == [1, 4, 9]
    with pytest.raises(ValueError):
        await threadpool.run_in_thread(_boom)
    threadpool.shutdown()


async def test_run_in_process_returns_results_and_propagates_errors():
    assert await processpool.run_in_process(_square, 4) == 16
    assert await processpool.map_in_processes(_square, [1, 2, 3]) == [1, 4, 9]
    with pytest.raises(ValueError):
        await processpool.run_in_process(_boom)
    processpool.shutdown()


def _tokenize(text: str) -> list[str]:
    return text.split()


def _lengths(tokens: list[str]) -> list[int]:
    return [len(t) for t in tokens]


def _total(values: list[int]) -> int:
    return sum(values)


def _add(x: int, y: int) -> int:
    return x + y


def _stamp(value: int) -> tuple[int, int]:
    return value, threading.get_ident()


async def test_sequential_pipeline_alternating_thread_and_process_pools():
    # Each stage consumes the previous stage's output, hopping between pools.
    tokens = await threadpool.run_in_thread(_tokenize, "alpha beta gamma")
    lengths = await processpool.run_in_process(_lengths, tokens)
    squares = await threadpool.map_in_threads(_square, lengths)
    doubled = [await processpool.run_in_process(_add, s, s) for s in squares]
    total = await threadpool.run_in_thread(_total, doubled)
    final = await processpool.run_in_process(_square, total)

    assert tokens == ["alpha", "beta", "gamma"]
    assert lengths == [5, 4, 5]
    assert squares == [25, 16, 25]
    assert doubled == [50, 32, 50]
    assert total == 132
    assert final == 132 * 132

    threadpool.shutdown()
    processpool.shutdown()


async def test_sequential_chain_feeds_each_result_into_next_pool_call():
    value = 1
    main_thread = threading.get_ident()
    for step in range(6):
        if step % 2 == 0:
            value, worker = await threadpool.run_in_thread(_stamp, _add(value, step))
            assert worker != main_thread
        else:
            value = await processpool.run_in_process(_add, value, value)
    # 1 -> +0=1 -> x2=2 -> +2=4 -> x2=8 -> +4=12 -> x2=24
    assert value == 24

    threadpool.shutdown()
    processpool.shutdown()


async def test_sequential_chain_stops_when_an_intermediate_stage_fails():
    tokens = await threadpool.run_in_thread(_tokenize, "a bb")
    with pytest.raises(TypeError):
        # Wrong shape handed downstream: _total cannot sum strings.
        await processpool.run_in_process(_total, tokens)

    # Pools remain usable for a fresh chain after the failure.
    lengths = await processpool.run_in_process(_lengths, tokens)
    assert await threadpool.run_in_thread(_total, lengths) == 3

    threadpool.shutdown()
    processpool.shutdown()


async def test_pool_sizes_default_to_four_threads_and_two_processes():
    from app.config import Settings

    settings = Settings(_env_file=None)
    assert settings.thread_pool_max_workers == 4
    assert settings.process_pool_max_workers == 2


async def test_adapter_normalize_in_process_matches_inline_normalize():
    from pathlib import Path

    from app.adapters.arxiv_adapter import ArxivAdapter

    feed = (Path(__file__).parent / "fixtures" / "sample_feed.xml").read_text()

    class _Resp:
        text = feed

    async def fake_get(url, **kwargs):
        return _Resp()

    inline = (await ArxivAdapter(throttle_seconds=0, http_get=fake_get).query(["cs.AI"], 0, 10).fetch()).normalize().get()
    fetched = await ArxivAdapter(throttle_seconds=0, http_get=fake_get).query(["cs.AI"], 0, 10).fetch()
    pooled = (await fetched.normalize_in_process()).get()

    assert pooled == inline
    assert pooled["records"]
    processpool.shutdown()


async def test_ollama_embed_runs_requests_concurrently_and_keeps_order(monkeypatch):
    import asyncio

    import httpx

    from app.llm.ollama_provider import OllamaProvider, settings

    # Concurrency is capped at EMBEDDING_CHUNK_SIZE; shrink it below the batch to see the cap.
    monkeypatch.setattr(settings, "embedding_chunk_size", 4)

    in_flight = 0
    peak = 0

    async def handler(request: httpx.Request) -> httpx.Response:
        nonlocal in_flight, peak
        in_flight += 1
        peak = max(peak, in_flight)
        [prompt] = __import__("json").loads(request.content)["input"]
        # Later prompts finish first, so order must come from gather, not completion.
        await asyncio.sleep(0.05 / (int(prompt) + 1))
        in_flight -= 1
        return httpx.Response(200, json={"embeddings": [[float(prompt)] * settings.embedding_dim]})

    client = httpx.AsyncClient(transport=httpx.MockTransport(handler), base_url="http://ollama")
    vectors = await OllamaProvider(http_client=client).embed([str(i) for i in range(8)])
    await client.aclose()

    assert vectors == [[float(i)] * settings.embedding_dim for i in range(8)]
    assert 1 < peak <= 4
