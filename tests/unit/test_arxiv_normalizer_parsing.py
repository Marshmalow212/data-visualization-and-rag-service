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
    assert record["journal_ref"] is None
    assert record["metadata_hash"]


def test_normalize_reads_total_results():
    assert ArxivNormalizer().normalize(FIXTURE)["total_results"] == 1
