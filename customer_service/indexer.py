"""RAG 离线索引：加载 → 标题分节/递归切割 → 向量化 → 持久化到 ChromaDB。"""
from __future__ import annotations

import hashlib
import time
from collections import Counter
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from typing import Any

from langchain_community.document_loaders import DirectoryLoader, TextLoader
from langchain_core.documents import Document
from langchain_core.embeddings import Embeddings
from langchain_core.vectorstores import VectorStore
from langchain_text_splitters import (
    MarkdownHeaderTextSplitter,
    RecursiveCharacterTextSplitter,
)

from .config import Settings

CATEGORY_MAP = {
    "01_订单与支付.md": "订单支付",
    "02_配送与物流.md": "配送物流",
    "03_退换货与退款.md": "退换退款",
    "04_商品质量与保修.md": "质量保修",
    "05_会员积分与优惠券.md": "会员权益",
    "06_发票与电子凭证.md": "发票凭证",
    "07_账户安全与隐私.md": "账户安全",
    "08_人工服务与投诉.md": "人工服务",
}


@dataclass
class IndexStats:
    document_count: int
    chunk_count: int
    dimension: int
    documents: list[str]
    chunks_per_document: dict[str, int]
    metadata_entries: int
    elapsed_seconds: float
    collection: str
    chroma_dir: str
    vector_dimension: int = 512


def _md5_text(text: str) -> str:
    return hashlib.md5(text.encode("utf-8")).hexdigest()


def load_documents(knowledge_dir: Path) -> list[Document]:
    """使用 LangChain DirectoryLoader + TextLoader 读取客服知识库 Markdown。"""
    if not knowledge_dir.exists():
        raise FileNotFoundError(f"知识库目录不存在：{knowledge_dir}")
    loader = DirectoryLoader(
        str(knowledge_dir),
        glob="**/*.md",
        loader_cls=TextLoader,
        loader_kwargs={"encoding": "utf-8"},
        show_progress=False,
    )
    documents = loader.load()
    if not documents:
        raise ValueError(f"知识库为空，请放入 .md 文件：{knowledge_dir}")
    for document in documents:
        source_path = Path(document.metadata["source"])
        document.metadata["source"] = source_path.name
        document.metadata["doc_md5"] = hashlib.md5(source_path.read_bytes()).hexdigest()
        document.metadata["title"] = document.metadata.get("title", source_path.stem)
    return sorted(documents, key=lambda d: d.metadata["source"])


def split_documents(
    documents: list[Document], settings: Settings, indexed_at: str | None = None
) -> list[Document]:
    """按标题保留章节信息，再递归切割，并将客服业务元数据附加到每个文本块。"""
    header_splitter = MarkdownHeaderTextSplitter(
        headers_to_split_on=[("#", "title"), ("##", "section")],
        strip_headers=False,
    )
    size_splitter = RecursiveCharacterTextSplitter(
        chunk_size=settings.chunk_size,
        chunk_overlap=settings.chunk_overlap,
        length_function=len,
        add_start_index=True,
        separators=["\n\n", "\n", "。", "；", "！", "？", "，", " ", ""],
        keep_separator="end",
    )
    indexed_at = indexed_at or datetime.now().astimezone().strftime("%Y-%m-%d %H:%M:%S")
    chunks: list[Document] = []
    for document in documents:
        for section in header_splitter.split_text(document.page_content):
            section.metadata["source"] = document.metadata["source"]
            section.metadata["doc_md5"] = document.metadata["doc_md5"]
            for chunk in size_splitter.split_documents([section]):
                metadata: dict[str, Any] = dict(chunk.metadata)
                metadata["chunk_id"] = f"cs-{len(chunks) + 1:03d}"
                metadata["chunk_no"] = len(chunks) + 1
                metadata["source"] = document.metadata["source"]
                metadata["title"] = metadata.get("title") or document.metadata["title"]
                metadata["section"] = metadata.get("section") or "全文"
                metadata["category"] = CATEGORY_MAP.get(
                    document.metadata["source"], "客服知识"
                )
                metadata["doc_type"] = "客服知识库"
                metadata["content_hash"] = _md5_text(chunk.page_content)
                metadata["doc_md5"] = document.metadata["doc_md5"]
                metadata["indexed_at"] = indexed_at
                metadata["start_index"] = int(metadata.get("start_index", 0))
                chunk.metadata = metadata
                chunks.append(chunk)
    if not chunks:
        raise ValueError("文档切割后没有得到有效文本块")
    return chunks


def _open_chroma(settings: Settings, embeddings: Embeddings) -> VectorStore:
    from chromadb.config import Settings as ChromaClientSettings
    from langchain_chroma import Chroma

    settings.chroma_dir.mkdir(parents=True, exist_ok=True)
    return Chroma(
        collection_name=settings.chroma_collection,
        embedding_function=embeddings,
        persist_directory=str(settings.chroma_dir),
        collection_configuration={"hnsw": {"space": "cosine"}},
        client_settings=ChromaClientSettings(anonymized_telemetry=False),
    )


def open_vector_store(
    settings: Settings, embeddings: Embeddings, *, reset: bool = False
) -> VectorStore:
    """打开或重建固定的 Chroma collection，不触碰数据库中的其他数据。"""
    store = _open_chroma(settings, embeddings)
    if reset:
        store.delete_collection()
        store = _open_chroma(settings, embeddings)
    return store


def build_index(
    settings: Settings, embeddings: Embeddings
) -> tuple[VectorStore, IndexStats]:
    """重建 Chroma 索引，并返回可展示的索引统计。"""
    started = time.perf_counter()
    documents = load_documents(settings.knowledge_dir)
    chunks = split_documents(documents, settings)
    store = open_vector_store(settings, embeddings, reset=True)
    store.add_documents(chunks, ids=[chunk.metadata["chunk_id"] for chunk in chunks])
    dimension = len(embeddings.embed_query("向量维度检测"))
    counts = Counter(chunk.metadata["source"] for chunk in chunks)
    stats = IndexStats(
        document_count=len(documents),
        chunk_count=len(chunks),
        dimension=dimension,
        documents=[doc.metadata["source"] for doc in documents],
        chunks_per_document=dict(sorted(counts.items())),
        metadata_entries=count_metadata_entries(settings),
        elapsed_seconds=round(time.perf_counter() - started, 2),
        collection=settings.chroma_collection,
        chroma_dir=str(settings.chroma_dir),
    )
    return store, stats


def load_index(settings: Settings, embeddings: Embeddings) -> VectorStore:
    """打开持久化 Chroma collection，并检查它是否已有客服知识库索引。"""
    if not settings.chroma_db_path.exists():
        raise FileNotFoundError(
            f"尚未构建向量库：{settings.chroma_db_path}\n"
            "请先执行：python scripts/build_index.py"
        )
    store = open_vector_store(settings, embeddings, reset=False)
    if not store.get_by_ids(["cs-001"]):
        raise RuntimeError(
            "向量库中没有找到客服知识库索引（缺少 cs-001）。"
            "请执行：python scripts/build_index.py"
        )
    return store


def count_metadata_entries(settings: Settings) -> int:
    """压缩文件仍可打开的 Chroma SQLite 中 embedding_metadata 的行数。"""
    import sqlite3

    if not settings.chroma_db_path.exists():
        return 0
    try:
        with sqlite3.connect(settings.chroma_db_path.as_uri() + "?mode=ro", uri=True) as conn:
            return int(conn.execute("SELECT COUNT(*) FROM embedding_metadata").fetchone()[0])
    except sqlite3.Error:
        return 0


def describe_knowledge_base(settings: Settings) -> dict[str, Any]:
    """不加载模型即可快速得到知识库文档数、分块数和分类信息。"""
    documents = load_documents(settings.knowledge_dir)
    chunks = split_documents(documents, settings)
    counts = Counter(chunk.metadata["source"] for chunk in chunks)
    docs: list[dict[str, Any]] = []
    for document in documents:
        source = document.metadata["source"]
        raw = (settings.knowledge_dir / source).read_text(encoding="utf-8")
        title = raw.splitlines()[0].lstrip("# ").strip() if raw else source
        docs.append(
            {
                "source": source,
                "title": title,
                "category": CATEGORY_MAP.get(source, "客服知识"),
                "chunks": counts.get(source, 0),
                "md5": document.metadata["doc_md5"][:10],
                "characters": len(raw),
            }
        )
    return {
        "document_count": len(documents),
        "chunk_count": len(chunks),
        "dimension": 512,
        "documents": docs,
    }
