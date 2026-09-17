from pathlib import Path

from app.normalizers.arxiv_normalizer import ArxivNormalizer

FIXTURE = (Path(__file__).parent / "fixtures" / "sample_feed.xml").read_text()


def test_normalize_extracts_entry_fields():
    page = ArxivNormalizer().normalize(FIXTURE)

    assert len(page["records"]) == 1
    record = page["records"][0]
    assert record["arxiv_id"] == "2101.00001"
    assert record["title"] == "A Sample Paper Title"
    assert record["abstract"] == "This is a sample abstract."
    assert record["authors"] == ["Jane Doe", "John Smith"]
    assert record["primary_category"] == "cs.AI"
    assert set(record["categories"]) == {"cs.AI", "cs.LG"}
    assert record["doi"] is None
    assert record["journal_ref"] == "J. Sample Res. 1 (2021)"
    assert record["metadata_hash"]


def test_normalize_skips_entries_without_doi_or_journal_ref():
    no_refs = FIXTURE.replace("<arxiv:journal_ref>J. Sample Res. 1 (2021)</arxiv:journal_ref>", "")
    page = ArxivNormalizer().normalize(no_refs)

    assert page["records"] == []
    # Still counted, so ingestion pagination advances past the skipped entry.
    assert page["entry_count"] == 1


def test_normalize_keeps_entries_with_only_a_doi():
    doi_only = FIXTURE.replace(
        "<arxiv:journal_ref>J. Sample Res. 1 (2021)</arxiv:journal_ref>", "<arxiv:doi>10.1000/xyz</arxiv:doi>"
    )
    [record] = ArxivNormalizer().normalize(doi_only)["records"]

    assert record["doi"] == "10.1000/xyz"
    assert record["journal_ref"] is None


def test_normalize_reads_total_results():
    assert ArxivNormalizer().normalize(FIXTURE)["total_results"] == 1
