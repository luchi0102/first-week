"""以只读方式查询 Chroma 持久化库中的 embedding_metadata，供页面与测试使用。"""
from __future__ import annotations

import sqlite3
from pathlib import Path
from typing import Any

from .config import Settings

BUSINESS_FILTER = "__business__"
ALL_FILTER = "__all__"


def _connect_readonly(db_path: Path) -> sqlite3.Connection:
    uri = db_path.resolve().as_uri() + "?mode=ro"
    conn = sqlite3.connect(uri, uri=True, timeout=10)
    conn.row_factory = sqlite3.Row
    return conn


def _collection_id(conn: sqlite3.Connection, collection_name: str) -> str | None:
    row = conn.execute(
        "SELECT id FROM collections WHERE name = ? LIMIT 1", (collection_name,)
    ).fetchone()
    return str(row["id"]) if row else None


def _metadata_from(collection_name: str) -> tuple[str, list[Any]]:
    """限定当前应用 collection 的 embedding_metadata 关联查询。"""
    return (
        """
        FROM embedding_metadata em
        JOIN embeddings e ON e.id = em.id
        JOIN segments s ON s.id = e.segment_id
        JOIN collections c ON c.id = s.collection
        WHERE c.name = ?
        """,
        [collection_name],
    )


def metadata_overview(settings: Settings) -> dict[str, Any]:
    """返回页面顶部的向量库指标；数据库不存在时给出安全的空状态。"""
    db_path = settings.chroma_db_path
    empty = {
        "exists": False,
        "collection": settings.chroma_collection,
        "collection_exists": False,
        "dimension": 0,
        "vectors": 0,
        "metadata_rows": 0,
        "metadata_keys": 0,
        "db_size_kb": 0.0,
        "path": db_path,
    }
    if not db_path.exists():
        return empty
    size_kb = round(
        sum(path.stat().st_size for path in settings.chroma_dir.rglob("*") if path.is_file())
        / 1024,
        1,
    )
    try:
        conn = _connect_readonly(db_path)
        try:
            row = conn.execute(
                "SELECT id, name, dimension FROM collections WHERE name = ?",
                (settings.chroma_collection,),
            ).fetchone()
            if row is None:
                return {**empty, "exists": True, "db_size_kb": size_kb}
            vectors = int(
                conn.execute(
                    """
                    SELECT COUNT(*) FROM embeddings e
                    JOIN segments s ON s.id = e.segment_id
                    WHERE s.collection = ?
                    """,
                    (row["id"],),
                ).fetchone()[0]
            )
            metadata_rows = int(
                conn.execute(
                    """
                    SELECT COUNT(*) FROM embedding_metadata em
                    JOIN embeddings e ON e.id = em.id
                    JOIN segments s ON s.id = e.segment_id
                    WHERE s.collection = ?
                    """,
                    (row["id"],),
                ).fetchone()[0]
            )
            metadata_keys = int(
                conn.execute(
                    """
                    SELECT COUNT(DISTINCT em.key) FROM embedding_metadata em
                    JOIN embeddings e ON e.id = em.id
                    JOIN segments s ON s.id = e.segment_id
                    WHERE s.collection = ?
                    """,
                    (row["id"],),
                ).fetchone()[0]
            )
            return {
                "exists": True,
                "collection": settings.chroma_collection,
                "collection_exists": True,
                "dimension": int(row["dimension"] or 0),
                "vectors": vectors,
                "metadata_rows": metadata_rows,
                "metadata_keys": metadata_keys,
                "db_size_kb": size_kb,
                "path": db_path,
            }
        finally:
            conn.close()
    except sqlite3.Error:
        return {**empty, "exists": True, "db_size_kb": size_kb}


def metadata_keys(settings: Settings) -> list[str]:
    """列出当前 collection 在 embedding_metadata 中出现过的 key。"""
    db_path = settings.chroma_db_path
    if not db_path.exists():
        return []
    try:
        conn = _connect_readonly(db_path)
        try:
            collection_id = _collection_id(conn, settings.chroma_collection)
            if collection_id is None:
                return []
            rows = conn.execute(
                """
                SELECT DISTINCT em.key FROM embedding_metadata em
                JOIN embeddings e ON e.id = em.id
                JOIN segments s ON s.id = e.segment_id
                WHERE s.collection = ?
                ORDER BY em.key
                """,
                (collection_id,),
            ).fetchall()
            return [str(row["key"]) for row in rows]
        finally:
            conn.close()
    except sqlite3.Error:
        return []


def _metadata_where(key_filter: str) -> tuple[str, list[Any]]:
    if key_filter == ALL_FILTER:
        return "", []
    if key_filter == BUSINESS_FILTER:
        return " AND em.key <> 'chroma:document'", []
    return " AND em.key = ?", [key_filter]


def count_embedding_metadata(settings: Settings, key_filter: str = ALL_FILTER) -> int:
    db_path = settings.chroma_db_path
    if not db_path.exists():
        return 0
    try:
        conn = _connect_readonly(db_path)
        try:
            where, params = _metadata_where(key_filter)
            row = conn.execute(
                """
                SELECT COUNT(*) FROM embedding_metadata em
                JOIN embeddings e ON e.id = em.id
                JOIN segments s ON s.id = e.segment_id
                JOIN collections c ON c.id = s.collection
                WHERE c.name = ?
                """
                + where,
                [settings.chroma_collection, *params],
            ).fetchone()
            return int(row[0])
        finally:
            conn.close()
    except sqlite3.Error:
        return 0


def fetch_embedding_metadata(
    settings: Settings,
    key_filter: str = BUSINESS_FILTER,
    limit: int = 60,
    offset: int = 0,
    newest_first: bool = False,
) -> list[dict[str, Any]]:
    """返回 embedding_metadata 的可读键值视图，值已合并为字符串。"""
    db_path = settings.chroma_db_path
    if not db_path.exists():
        return []
    try:
        conn = _connect_readonly(db_path)
        try:
            where, params = _metadata_where(key_filter)
            order = "DESC" if newest_first else "ASC"
            rows = conn.execute(
                """
                SELECT
                    em.id AS embedding_id,
                    em.key AS metadata_key,
                    CASE
                        WHEN em.string_value IS NOT NULL THEN em.string_value
                        WHEN em.int_value IS NOT NULL THEN CAST(em.int_value AS TEXT)
                        WHEN em.float_value IS NOT NULL THEN CAST(em.float_value AS TEXT)
                        WHEN em.bool_value IS NOT NULL THEN
                            CASE WHEN em.bool_value = 1 THEN 'true' ELSE 'false' END
                        ELSE ''
                    END AS metadata_value,
                    CASE
                        WHEN em.string_value IS NOT NULL THEN 'TEXT'
                        WHEN em.int_value IS NOT NULL THEN 'INTEGER'
                        WHEN em.float_value IS NOT NULL THEN 'REAL'
                        WHEN em.bool_value IS NOT NULL THEN 'BOOLEAN'
                        ELSE 'NULL'
                    END AS value_type
                FROM embedding_metadata em
                JOIN embeddings e ON e.id = em.id
                JOIN segments s ON s.id = e.segment_id
                JOIN collections c ON c.id = s.collection
                WHERE c.name = ?
                """
                + where
                + f" ORDER BY em.id {order}, em.key ASC LIMIT ? OFFSET ?",
                [settings.chroma_collection, *params, limit, offset],
            ).fetchall()
            return [dict(row) for row in rows]
        finally:
            conn.close()
    except sqlite3.Error:
        return []


def fetch_raw_embedding_metadata(
    settings: Settings, key_filter: str = BUSINESS_FILTER, limit: int = 80
) -> list[dict[str, Any]]:
    """返回 embedding_metadata 的原始六列结构，便于核对 Chroma 原始数据。"""
    db_path = settings.chroma_db_path
    if not db_path.exists():
        return []
    try:
        conn = _connect_readonly(db_path)
        try:
            where, params = _metadata_where(key_filter)
            rows = conn.execute(
                """
                SELECT em.id, em.key, em.string_value, em.int_value, em.float_value,
                       em.bool_value
                FROM embedding_metadata em
                JOIN embeddings e ON e.id = em.id
                JOIN segments s ON s.id = e.segment_id
                JOIN collections c ON c.id = s.collection
                WHERE c.name = ?
                """
                + where
                + " ORDER BY em.id ASC, em.key ASC LIMIT ?",
                [settings.chroma_collection, *params, limit],
            ).fetchall()
            return [dict(row) for row in rows]
        finally:
            conn.close()
    except sqlite3.Error:
        return []


def fetch_chunk_metadata(
    settings: Settings, limit: int = 40
) -> list[dict[str, Any]]:
    """把一个文本块的业务元数据透视为一行，便于人工检查来源和章节。"""
    rows = fetch_embedding_metadata(
        settings, key_filter=BUSINESS_FILTER, limit=2000, offset=0
    )
    by_id: dict[int, dict[str, Any]] = {}
    for row in rows:
        item = by_id.setdefault(row["embedding_id"], {})
        item[row["metadata_key"]] = row["metadata_value"]
    fields = ["chunk_id", "source", "category", "section", "chunk_no", "start_index"]
    chunks: list[dict[str, Any]] = []
    for item in by_id.values():
        result = {field: item.get(field, "") for field in fields}
        chunks.append(result)
    chunks.sort(key=lambda item: str(item.get("chunk_id", "")))
    return chunks[:limit]
