"""构建 / 重建星河优选智能客服的 Chroma 向量知识库。

用法（在项目根目录）：
    python scripts/build_index.py
"""
from __future__ import annotations

import argparse
import json
import sys
from dataclasses import asdict
from datetime import datetime, timezone, timedelta
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from customer_service.config import Settings  # noqa: E402
from customer_service.indexer import build_index  # noqa: E402
from customer_service.llm import create_embeddings  # noqa: E402


def main() -> None:
    parser = argparse.ArgumentParser(description="构建星河优选智能客服向量知识库")
    parser.add_argument(
        "--manifest",
        type=Path,
        default=ROOT / "data" / "index_manifest.json",
        help="索引清单输出路径",
    )
    args = parser.parse_args()
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")

    settings = Settings.from_env()
    print("=" * 74)
    print("星河优选 · 智能客服 RAG 向量知识库构建")
    print("=" * 74)
    print(f"[模型] {settings.embedding_model}")
    print(f"[设备] {settings.resolve_device()}（{settings.device}）")
    print(f"[知识库] {settings.knowledge_dir}")
    print(f"[Chroma] {settings.chroma_dir}  ·  collection={settings.chroma_collection}")
    print("[1/3] 加载文档并切割（保留来源、标题、章节等元数据）...")
    embeddings = create_embeddings(settings)
    print("[2/3] 正在向量化并重建 collection（不会影响对话记录）...")
    store, stats = build_index(settings, embeddings)
    print("[3/3] 写入完成，正在生成索引清单...")
    manifest = {
        "project": "星河优选智能客服",
        "generated_at": datetime.now(timezone(timedelta(hours=8))).strftime(
            "%Y-%m-%d %H:%M:%S"
        ),
        "embedding_model": settings.embedding_model.name,
        "chroma_collection": settings.chroma_collection,
        "chunk_size": settings.chunk_size,
        "chunk_overlap": settings.chunk_overlap,
        **asdict(stats),
    }
    args.manifest.parent.mkdir(parents=True, exist_ok=True)
    args.manifest.write_text(
        json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    print("-" * 74)
    print(f"知识文档：{stats.document_count} 篇")
    print(f"文本块　：{stats.chunk_count} 个")
    print(f"向量维度：{stats.dimension}")
    print(f"元数据　：{stats.metadata_entries} 行 embedding_metadata")
    print(f"耗时　　：{stats.elapsed_seconds} 秒")
    per_doc = "  ".join(
        f"{name}={count}" for name, count in stats.chunks_per_document.items()
    )
    print(f"每篇块数：{per_doc}")
    print(f"索引清单：{args.manifest}")
    print(f"SQLite　：{settings.chroma_db_path}")
    print("[完成] 可以使用 Streamlit 启动智能客服：streamlit run app.py")


if __name__ == "__main__":
    main()
