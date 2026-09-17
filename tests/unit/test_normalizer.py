from datetime import datetime, timezone

from app.normalizers.arxiv_normalizer import metadata_hash, normalize_record


def _raw(**overrides) -> dict:
    base = {
        "arxiv_id": "2101.00001",
        "title": "  Messy   Title  ",
        "abstract": "  Messy   abstract   text  ",
        "authors": ["Jane Doe", "Jane Doe", "  John Smith  "],
        "primary_category": "cs.AI",
        "categories": ["cs.AI", "cs.AI", "cs.LG"],
        "published": datetime(2021, 1, 1, tzinfo=timezone.utc),
        "updated": datetime(2021, 1, 2, tzinfo=timezone.utc),
        "doi": None,
        "journal_ref": "J. Base 1 (2021)",
    }
    base.update(overrides)
    return base


def test_normalize_record_cleans_whitespace_and_dedupes():
    record = normalize_record(_raw())

    assert record["title"] == "Messy Title"
    assert record["abstract"] == "Messy abstract text"
    assert record["authors"] == ["Jane Doe", "John Smith"]
    assert record["categories"] == ["cs.AI", "cs.LG"]


def test_normalize_record_keeps_raw_metadata_json_serializable():
    record = normalize_record(_raw())
    assert record["raw_metadata"]["arxiv_id"] == "2101.00001"
    assert record["raw_metadata"]["published"] == "2021-01-01T00:00:00+00:00"
    assert record["raw_metadata"]["updated"] == "2021-01-02T00:00:00+00:00"


def test_normalize_record_treats_empty_strings_as_none():
    record = normalize_record(_raw(journal_ref="", doi="10.1000/xyz"))
    assert record["journal_ref"] is None
    record = normalize_record(_raw(doi=""))
    assert record["doi"] is None


def test_normalize_record_skips_paper_without_doi_or_journal_ref():
    assert normalize_record(_raw(doi=None, journal_ref=None)) is None
    assert normalize_record(_raw(doi="", journal_ref="")) is None


def test_normalize_record_keeps_paper_with_either_reference():
    assert normalize_record(_raw(doi="10.1000/xyz", journal_ref=None)) is not None
    assert normalize_record(_raw(doi=None, journal_ref="J. Foo 12 (2024)")) is not None


def test_metadata_hash_matches_direct_computation():
    record = normalize_record(_raw())
    assert record["metadata_hash"] == metadata_hash(record)


def test_metadata_hash_is_stable_across_equivalent_input():
    # Differing only by whitespace, which normalization strips.
    first = normalize_record(_raw(title="Messy Title", abstract="Messy abstract text"))
    second = normalize_record(_raw())
    assert first["metadata_hash"] == second["metadata_hash"]


def test_metadata_hash_changes_when_abstract_changes():
    first = normalize_record(_raw(abstract="Abstract A"))
    second = normalize_record(_raw(abstract="Abstract B"))
    assert first["metadata_hash"] != second["metadata_hash"]


def test_metadata_hash_changes_when_authors_change():
    """Author edits must invalidate the hash — the vector store's source
    metadata carries the author list, so it would otherwise go stale."""
    first = normalize_record(_raw(authors=["Jane Doe"]))
    second = normalize_record(_raw(authors=["Jane Doe", "John Smith"]))
    assert first["metadata_hash"] != second["metadata_hash"]


def test_metadata_hash_changes_when_primary_category_changes():
    first = normalize_record(_raw(primary_category="cs.AI"))
    second = normalize_record(_raw(primary_category="cs.LG"))
    assert first["metadata_hash"] != second["metadata_hash"]


def test_metadata_hash_ignores_bibliographic_fields():
    """doi, journal_ref and cross-listed categories are filled in by arXiv long
    after submission and don't affect the embedding, so they must not trigger
    a re-embed."""
    base = normalize_record(_raw())
    assert base["metadata_hash"] == normalize_record(_raw(doi="10.1000/xyz"))["metadata_hash"]
    assert base["metadata_hash"] == normalize_record(_raw(journal_ref="J. Foo 12 (2024)"))["metadata_hash"]
    assert base["metadata_hash"] == normalize_record(_raw(categories=["cs.AI", "cs.CV"]))["metadata_hash"]


def test_metadata_hash_ignores_raw_metadata():
    """raw_metadata is carried through untouched and stays out of the hash."""
    base = normalize_record(_raw())
    other = normalize_record(_raw(journal_ref="J. Foo 12 (2024)"))
    assert base["raw_metadata"] != other["raw_metadata"]
    assert base["metadata_hash"] == other["metadata_hash"]
