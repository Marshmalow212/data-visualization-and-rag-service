import hashlib
import json
import re
from datetime import datetime, timezone

import feedparser

from app.normalizers.base import BaseNormalizer

# The fields that identify a paper and drive its embedding, which is built from
# "title: abstract". Bibliographic fields that arXiv fills in later — doi,
# journal_ref, cross-listed categories — are deliberately excluded so a purely
# bibliographic revision doesn't trigger a re-embed.
HASHED_FIELDS = (
    "arxiv_id",
    "title",
    "authors",
    "primary_category",
    "abstract",  # arXiv's <summary>
    "published_date",
    "updated_date",
)


class MalformedFeedError(Exception):
    pass


def clean_text(text: str) -> str:
    return re.sub(r"\s+", " ", text).strip()


def metadata_hash(record: dict) -> str:
    """sha256 over the canonical form of the record's HASHED_FIELDS."""
    payload = json.dumps(
        {key: record[key] for key in HASHED_FIELDS},
        sort_keys=True,
        separators=(",", ":"),
        default=str,
    ).encode()
    return hashlib.sha256(payload).hexdigest()


def _dedupe(values: list[str]) -> list[str]:
    """Clean, drop empties, and deduplicate while preserving order."""
    return list(dict.fromkeys(v for v in map(clean_text, values) if v))


def _parse_dt(value: str) -> datetime:
    return datetime.strptime(value, "%Y-%m-%dT%H:%M:%SZ").replace(tzinfo=timezone.utc)


def parse_entry(entry: feedparser.FeedParserDict) -> dict:
    # entry.id is "http://arxiv.org/abs/2101.00001v2" -> "2101.00001v2" -> "2101.00001"
    arxiv_id_full = entry.id.split("/abs/")[-1]
    arxiv_id = arxiv_id_full.rsplit("v", 1)[0]

    return {
        "arxiv_id": arxiv_id,
        "title": entry.title,
        "abstract": entry.summary,
        "authors": [a.name for a in entry.get("authors", [])],
        "primary_category": entry.get("arxiv_primary_category", {}).get("term"),
        "categories": [t["term"] for t in entry.get("tags", [])],
        "published": _parse_dt(entry.published),
        "updated": _parse_dt(entry.updated),
        "doi": entry.get("arxiv_doi") or None,
        "journal_ref": entry.get("arxiv_journal_ref") or None,
    }


def normalize_record(raw: dict) -> dict:
    """Normalize a parsed arXiv entry into the shape IngestionService expects.

    - Whitespace-clean title/abstract
    - Deduplicate authors/categories while preserving order
    - Missing doi/journal_ref stay None (never empty string)
    - Derive metadata_hash for change detection / re-embed gating
    """
    record = {
        "arxiv_id": raw["arxiv_id"],
        "title": clean_text(raw["title"]),
        "abstract": clean_text(raw["abstract"]),
        "authors": _dedupe(raw["authors"]),
        "primary_category": raw.get("primary_category"),
        "categories": _dedupe(raw["categories"]),
        "published_date": raw["published"],
        "updated_date": raw["updated"],
        "doi": raw.get("doi") or None,
        "journal_ref": raw.get("journal_ref") or None,
        "raw_metadata": {
            **raw,
            "title": clean_text(raw["title"]),
            "abstract": clean_text(raw["abstract"]),
            "published": raw["published"].isoformat(),
            "updated": raw["updated"].isoformat(),
        },
    }
    record["metadata_hash"] = metadata_hash(record)
    return record


class ArxivNormalizer(BaseNormalizer):
    def normalize(self, raw: str) -> dict:
        """Atom XML page -> {"records": [...], "total_results": int}."""
        feed = feedparser.parse(raw)
        if feed.bozo and not feed.entries:
            raise MalformedFeedError(str(feed.bozo_exception))
        return {
            "records": [normalize_record(parse_entry(e)) for e in feed.entries],
            "total_results": int(feed.feed.get("opensearch_totalresults", 0)),
        }
