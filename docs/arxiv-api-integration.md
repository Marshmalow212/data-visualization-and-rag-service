# arXiv API Integration Guide

Engineering reference for pulling paper data from the arXiv API into this pipeline's ingestion service (FastAPI + async).

## 1. Base URL, path, and query parameters

**Base URL:** `http://export.arxiv.org/api/`
**Endpoint (only one):** `GET /query`

Full request: `http://export.arxiv.org/api/query?<params>`

There are no path variables — everything is a query parameter.

| Parameter | Type | Default | Description |
|---|---|---|---|
| `search_query` | string | — | Query using field-prefixed terms and boolean operators (see §3). Mutually usable alongside `id_list`; if both given, results are the `id_list` papers filtered by `search_query`. |
| `id_list` | comma-separated string | — | Specific arXiv IDs to fetch directly, e.g. `2101.00001,2101.00002`. Use for refreshing known records, not for discovery. |
| `start` | integer ≥ 0 | `0` | Zero-based offset into the result set. This is the pagination cursor. |
| `max_results` | integer | `10` | Page size. Hard ceiling of **2000** per request; requests are rejected (HTTP 400) if `start + max_results` would exceed **30,000** — arXiv does not support deep pagination past that. |
| `sortBy` | `relevance` \| `lastUpdatedDate` \| `submittedDate` | `relevance` | Use `submittedDate` for reproducible incremental ingestion. |
| `sortOrder` | `ascending` \| `descending` | `descending` | Use `ascending` with `submittedDate` so paging never skips a paper inserted between requests. |

Response is **Atom 1.0 XML**, not JSON — plan to parse it with `feedparser` or `lxml`, not `response.json()`.

Key response elements per entry: `id` (abs URL, last path segment is the arXiv ID + version), `title`, `summary` (abstract), `author/name` (repeatable), `published`, `updated`, `category`/`arxiv:primary_category` (repeatable), `arxiv:doi`, `arxiv:journal_ref`, `arxiv:comment`.

Feed-level metadata: `opensearch:totalResults`, `opensearch:startIndex`, `opensearch:itemsPerPage` — use `totalResults` to know when to stop paginating.

## 2. Lifecycle of a single API call

```
1. Build query
   category filter + date/window filter → URL-encoded search_query
   set start = current offset, max_results = page size (e.g. 100)

2. Throttle
   ensure ≥3s since the last request completed (arXiv's stated courtesy limit)
   otherwise: await asyncio.sleep(remaining)

3. Send GET request
   httpx.AsyncClient with a timeout (e.g. 30s) and a descriptive User-Agent

4. Handle transport failures
   network error / timeout → retry with exponential backoff (cap attempts, e.g. 3)
   HTTP 400 → parameters are invalid (e.g. start+max_results > 30000); do not retry, log and stop paging
   HTTP 5xx → retry with backoff

5. Parse Atom XML
   feedparser.parse(response.text)
   if feed.bozo (malformed XML) → log raw body, treat as failure, retry once

6. Map entries to internal records
   extract arxiv_id (strip version suffix from the id URL), title, authors[], abstract,
   primary_category, categories[], published, updated, doi, journal_ref
   normalize dates to UTC datetime; empty doi/journal_ref → None, not ""

7. Upsert into DB
   ON CONFLICT (arxiv_id) DO UPDATE — keyed on arxiv_id so re-running ingestion is idempotent
   only touch downstream embeddings if updated_at changed

8. Advance pagination state
   start += max_results
   stop when: entries returned == 0, or start >= opensearch:totalResults, or start hits 30,000

9. Repeat from step 2 for the next page
```

Each call is independent and stateless except for the `start` cursor, which the ingestion job persists (e.g. in a checkpoint row) so a crash mid-run can resume without re-fetching from zero.

## 3. `search_query` field prefixes

Format: `prefix:term`, joined with boolean operators, URL-encoded (spaces → `+`, parentheses → `%28`/`%29`, quotes → `%22`).

| Prefix | Field | Example |
|---|---|---|
| `ti` | Title | `ti:transformer` |
| `au` | Author | `au:Hinton` |
| `abs` | Abstract | `abs:%22diffusion+model%22` |
| `co` | Comment | `co:accepted` |
| `jr` | Journal reference | `jr:Nature` |
| `cat` | Subject category | `cat:cs.AI` |
| `rn` | Report number | `rn:...` |
| `all` | All fields combined | `all:reinforcement+learning` |

Boolean operators: `AND`, `OR`, `ANDNOT`. Group with parentheses; phrase-match with double quotes.

Date-range filter (submission window), combine with `AND`:
`submittedDate:[20240101000000+TO+20240131235959]`

**Example — ingest `cs.AI` papers submitted in a date window, oldest first, page 3 of 100:**

```
search_query=cat:cs.AI+AND+submittedDate:[20240101000000+TO+20240131235959]
&sortBy=submittedDate&sortOrder=ascending
&start=200&max_results=100
```

**Example — multiple categories:**

```
search_query=cat:cs.AI+OR+cat:cs.LG+OR+cat:cs.CL
```

## 4. Parsing the Atom/XML response

The response body is Atom 1.0 XML, not JSON. Use **`feedparser`** — it understands Atom natively, exposes arXiv's custom `arxiv:*` namespace elements as plain attributes, and tolerates minor feed quirks without needing a hand-rolled XML parser.

```
pip install feedparser httpx
```

```python
import feedparser
from datetime import datetime, timezone

def parse_entry(entry: feedparser.FeedParserDict) -> dict:
    # entry.id looks like: http://arxiv.org/abs/2101.00001v2
    arxiv_id_full = entry.id.split("/abs/")[-1]
    arxiv_id = arxiv_id_full.rsplit("v", 1)[0]   # strip version suffix
    version = int(arxiv_id_full.rsplit("v", 1)[1]) if "v" in arxiv_id_full else 1

    authors = [a.name for a in entry.get("authors", [])]

    categories = [t["term"] for t in entry.get("tags", [])]
    primary_category = entry.get("arxiv_primary_category", {}).get("term")

    return {
        "arxiv_id": arxiv_id,
        "version": version,
        "title": " ".join(entry.title.split()),          # collapse embedded newlines/whitespace
        "abstract": " ".join(entry.summary.split()),
        "authors": authors,
        "primary_category": primary_category,
        "categories": categories,
        "published": datetime.strptime(entry.published, "%Y-%m-%dT%H:%M:%SZ").replace(tzinfo=timezone.utc),
        "updated": datetime.strptime(entry.updated, "%Y-%m-%dT%H:%M:%SZ").replace(tzinfo=timezone.utc),
        "doi": entry.get("arxiv_doi"),                    # None if absent
        "journal_ref": entry.get("arxiv_journal_ref"),    # None if absent
        "comment": entry.get("arxiv_comment"),
        "pdf_url": next(
            (l.href for l in entry.links if l.get("title") == "pdf"), None
        ),
    }


def parse_feed(xml_text: str) -> list[dict]:
    feed = feedparser.parse(xml_text)
    if feed.bozo:
        raise ValueError(f"Malformed Atom feed: {feed.bozo_exception}")
    return [parse_entry(e) for e in feed.entries]
```

### Field-to-source mapping

| Internal field | Atom source | Notes |
|---|---|---|
| `arxiv_id` | `entry.id` | Last path segment of the abs URL; strip trailing `vN` |
| `version` | `entry.id` | The `vN` suffix; defaults to 1 if absent |
| `title` | `entry.title` | May contain embedded newlines — normalize whitespace |
| `abstract` | `entry.summary` | Same whitespace normalization |
| `authors` | `entry.authors[].name` | List; each author is a dict with a `name` key |
| `primary_category` | `entry.arxiv_primary_category.term` | feedparser flattens the `arxiv:primary_category` element's `term` attribute |
| `categories` | `entry.tags[].term` | Atom `<category>` elements become `entry.tags`; includes the primary category too |
| `published` | `entry.published` | ISO 8601 UTC string, version-1 submission date |
| `updated` | `entry.updated` | ISO 8601 UTC string, current version's date |
| `doi` | `entry.arxiv_doi` | Only present when arXiv has a registered DOI |
| `journal_ref` | `entry.arxiv_journal_ref` | Free-text, only present if the author supplied one |
| `comment` | `entry.arxiv_comment` | Free-text author comment (e.g. page count, venue) |
| `pdf_url` | `entry.links[]` where `title == "pdf"` | Atom `<link>` elements; also contains the abs-page link with no `title` |

Feed-level pagination metadata (for the stop condition in §2) lives outside `entries`:

```python
total_results = int(feed.feed.opensearch_totalresults)
start_index   = int(feed.feed.opensearch_startindex)
items_per_page = int(feed.feed.opensearch_itemsperpage)
```

Note the lowercase, underscore-joined attribute names — feedparser normalizes namespaced XML tags (`opensearch:totalResults` → `opensearch_totalresults`) to lowercase Python-safe identifiers.

## 5. FastAPI async integration guidelines

- **HTTP client:** use a single shared `httpx.AsyncClient` (app-lifespan-scoped, not created per request) so connections are pooled and the client is cleanly closed on shutdown.
- **Throttling:** arXiv asks for ≤1 request per 3 seconds. Enforce this centrally — e.g. an `asyncio.Lock` + last-call timestamp in the client wrapper — not per-caller, so concurrent ingestion tasks can't collectively exceed the rate.
- **Don't call arXiv from a request handler.** Ingestion is a background job (CLI command / scheduled task / `BackgroundTasks` for manual triggers), not something a client HTTP request waits on synchronously — a single ingestion run for 1,000+ papers takes minutes given the throttle.
- **Retries:** wrap the fetch in bounded retry-with-backoff (e.g. `tenacity`) for timeouts and 5xx; treat 400 as a non-retriable programming error (bad params).
- **Parsing off the event loop is unnecessary here** — `feedparser` on a single page (≤2000 entries) is fast enough inline; only offload to a thread pool if profiling shows otherwise.
- **Idempotent upserts:** key all writes on `arxiv_id` with `ON CONFLICT DO UPDATE`, so re-running ingestion (including overlapping/re-fetched pages) never duplicates rows.
- **Checkpointing:** persist the last successful `start` (and query params used) so a restart resumes rather than re-pulling from page 0.
- **Logging:** log each page fetch (query, start, count returned, duration) and every retry/failure — this is the only visibility into a multi-minute background job.
- **Separation of concerns:** keep the arXiv client (fetch + parse) as a standalone module with no DB or FastAPI imports, so it's independently testable against recorded XML fixtures.
