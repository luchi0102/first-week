from __future__ import annotations

from collections import Counter
from pathlib import Path

from customer_service.indexer import (
    CATEGORY_MAP,
    count_metadata_entries,
    describe_knowledge_base,
    load_documents,
    split_documents,
)
from customer_service.vector_admin import (
    ALL_FILTER,
    BUSINESS_FILTER,
    count_embedding_metadata,
    fetch_chunk_metadata,
    fetch_embedding_metadata,
    fetch_raw_embedding_metadata,
    metadata_keys,
    metadata_overview,
)


def test_knowledge_base_loads_and_splits(settings):
    documents = load_documents(settings.knowledge_dir)
    assert len(documents) == 8
    assert {doc.metadata["source"] for doc in documents} == set(CATEGORY_MAP)
    assert all(len(doc.metadata["doc_md5"]) == 32 for doc in documents)

    chunks = split_documents(documents, settings, indexed_at="2026-12-26 12:00:00")
    assert len(chunks) == 33
    assert len({chunk.metadata["chunk_id"] for chunk in chunks}) == len(chunks)
    counts = Counter(chunk.metadata["source"] for chunk in chunks)
    assert sum(counts.values()) == len(chunks)
    assert all(count > 0 for count in counts.values())

    required = {
        "source",
        "title",
        "section",
        "category",
        "chunk_id",
        "chunk_no",
        "content_hash",
        "doc_md5",
        "doc_type",
        "indexed_at",
        "start_index",
    }
    for index, chunk in enumerate(chunks, 1):
        metadata = chunk.metadata
        assert required.issubset(metadata)
        assert metadata["chunk_id"] == f"cs-{index:03d}"
        assert metadata["chunk_no"] == index
        assert len(metadata["content_hash"]) == 32
        assert metadata["section"]
        assert metadata["indexed_at"] == "2026-12-26 12:00:00"
        assert chunk.page_content.strip()

    summary = describe_knowledge_base(settings)
    assert summary["document_count"] == 8
    assert summary["chunk_count"] == len(chunks)
    assert len(summary["documents"]) == 8
    assert sum(doc["chunks"] for doc in summary["documents"]) == len(chunks)


def test_chroma_embedding_metadata_is_readable(settings):
    overview = metadata_overview(settings)
    assert overview["exists"] is True
    assert overview["collection_exists"] is True
    assert overview["vectors"] == 33
    assert overview["dimension"] == 512
    assert overview["metadata_rows"] == 396
    assert overview["metadata_keys"] == 12
    assert count_metadata_entries(settings) == 396

    keys = metadata_keys(settings)
    for required_key in (
        "source",
        "title",
        "section",
        "category",
        "chunk_id",
        "chunk_no",
        "content_hash",
        "doc_md5",
        "indexed_at",
        "chroma:document",
    ):
        assert required_key in keys

    business_count = count_embedding_metadata(settings, BUSINESS_FILTER)
    all_count = count_embedding_metadata(settings, ALL_FILTER)
    assert all_count == 396
    assert business_count == 363
    assert business_count == all_count - 33

    business_rows = fetch_embedding_metadata(settings, BUSINESS_FILTER, limit=30)
    assert len(business_rows) == 30
    assert [row["embedding_id"] for row in business_rows[:3]] == [1, 1, 1]
    assert all(row["metadata_key"] != "chroma:document" for row in business_rows)
    assert all(row["metadata_value"] for row in business_rows)
    assert {row["metadata_key"] for row in business_rows} >= {"category", "chunk_id", "source"}
    source_row = next(row for row in business_rows if row["metadata_key"] == "source")
    assert source_row["metadata_value"].endswith(".md")

    raw_rows = fetch_raw_embedding_metadata(settings, BUSINESS_FILTER, limit=5)
    assert set(raw_rows[0]) == {
        "id",
        "key",
        "string_value",
        "int_value",
        "float_value",
        "bool_value",
    }

    chunk_rows = fetch_chunk_metadata(settings, limit=5)
    assert len(chunk_rows) == 5
    assert [row["chunk_id"] for row in chunk_rows] == [
        "cs-001",
        "cs-002",
        "cs-003",
        "cs-004",
        "cs-005",
    ]
    assert chunk_rows[0]["source"] == "01_订单与支付.md"
    assert chunk_rows[0]["category"] == "订单支付"


def test_index_manifest_matches_metadata(settings):
    manifest = settings.root / "data" / "index_manifest.json"
    assert manifest.exists()
    import json

    data = json.loads(manifest.read_text(encoding="utf-8"))
    assert data["document_count"] == 8
    assert data["chunk_count"] == 33
    assert data["dimension"] == 512
    assert data["metadata_entries"] == 396
    assert data["chroma_collection"] == settings.chroma_collection
    assert data["chunk_size"] == settings.chunk_size
    assert data["chunk_overlap"] == settings.chunk_overlap
