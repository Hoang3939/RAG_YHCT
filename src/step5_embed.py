"""
Bước 5: Embedding & Lưu trữ ChromaDB
Biến chunks thành vectors bằng Qwen3-Embedding-0.6B và lưu vào ChromaDB.

Output: data/chroma_db/                      (ChromaDB persistent storage)
        data/chunks/embedding_report.md       (báo cáo để người dùng kiểm tra)
"""
import gc
import json
import logging
from pathlib import Path

import torch

logger = logging.getLogger(__name__)


def _load_embedding_model(model_name: str):
    """Tải Qwen3-Embedding-0.6B."""
    from sentence_transformers import SentenceTransformer

    logger.info(f"🔄 Đang tải embedding model: {model_name}")
    model = SentenceTransformer(model_name)
    logger.info(f"✅ Embedding model đã tải xong")
    return model


def embed(chunks: list[dict], config: dict, chroma_dir: str, chunks_dir: str) -> dict:
    """
    Embed tất cả chunks và lưu vào ChromaDB.
    
    Args:
        chunks: Danh sách chunks từ step4
        config: Config cho embedding
        chroma_dir: Thư mục ChromaDB
        chunks_dir: Thư mục chunks (để lưu report)
    
    Returns:
        Dict với thống kê
    """
    import chromadb

    if not chunks:
        logger.warning("⚠️  Không có chunks nào để embed!")
        return {"total": 0, "embedded": 0}

    model_name = config.get("model_name", "Qwen/Qwen3-Embedding-0.6B")
    collection_name = config.get("collection_name", "yhct_bai_thuoc")
    batch_size = config.get("batch_size", 32)

    # Tải model
    model = _load_embedding_model(model_name)

    # Tạo ChromaDB client
    chroma_path = Path(chroma_dir)
    chroma_path.mkdir(parents=True, exist_ok=True)
    client = chromadb.PersistentClient(path=str(chroma_path))

    collection = client.get_or_create_collection(
        name=collection_name,
        metadata={"hnsw:space": "cosine"},
    )

    # Embed theo batch
    total = len(chunks)
    embedded = 0

    for batch_start in range(0, total, batch_size):
        batch_end = min(batch_start + batch_size, total)
        batch = chunks[batch_start:batch_end]

        texts = [c["text"] for c in batch]
        ids = [c["id"] for c in batch]
        metadatas = [c["metadata"] for c in batch]

        logger.info(f"🔢 Embedding batch {batch_start + 1}-{batch_end}/{total}")

        # Encode
        embeddings = model.encode(texts, show_progress_bar=False).tolist()

        # Upsert vào ChromaDB
        collection.upsert(
            documents=texts,
            embeddings=embeddings,
            metadatas=metadatas,
            ids=ids,
        )

        embedded += len(batch)

    # Giải phóng VRAM
    del model
    gc.collect()
    torch.cuda.empty_cache()
    logger.info("🗑️  Đã giải phóng VRAM (embedding model)")

    # Kiểm tra collection
    count = collection.count()
    
    # Tạo report
    report = _generate_report(chunks, collection, collection_name, model_name, chroma_dir)
    report_path = Path(chunks_dir) / "embedding_report.md"
    report_path.write_text(report, encoding="utf-8")

    # --- Summary ---
    logger.info(f"\n{'='*50}")
    logger.info(f"📋 KẾT QUẢ BƯỚC 5 (Embedding & ChromaDB)")
    logger.info(f"   Embedded: {embedded}/{total} chunks")
    logger.info(f"   Collection: {collection_name} ({count} documents)")
    logger.info(f"   ChromaDB: {chroma_dir}")
    logger.info(f"   📊 Report: {report_path}")
    logger.info(f"   👉 Xem report để kiểm tra kết quả!")
    logger.info(f"{'='*50}\n")

    return {
        "total": total,
        "embedded": embedded,
        "collection_count": count,
        "report_path": str(report_path),
    }


def _generate_report(
    chunks: list[dict], collection, collection_name: str, model_name: str, chroma_dir: str
) -> str:
    """Tạo báo cáo embedding để người dùng kiểm tra."""
    lines = [
        "# 📊 Báo cáo Embedding",
        "",
        "## Thống kê",
        f"- **Model**: {model_name}",
        f"- **Collection**: {collection_name}",
        f"- **Tổng chunks**: {len(chunks)}",
        f"- **Documents trong DB**: {collection.count()}",
        f"- **ChromaDB path**: {chroma_dir}",
        "",
        "## Danh sách chunks đã embed",
        "",
        "| # | ID | Tiêu đề | Nguồn | Phương pháp |",
        "|---|-------|---------|-------|-------------|",
    ]

    for i, c in enumerate(chunks):
        meta = c["metadata"]
        title = meta.get("title", "N/A")[:50]
        source = meta.get("source", "N/A")
        method = meta.get("method", "N/A")
        lines.append(f"| {i+1} | {c['id']} | {title} | {source} | {method} |")

    # Test query mẫu
    lines.extend([
        "",
        "## 🔍 Test tìm kiếm mẫu",
        "",
    ])

    test_queries = [
        "bài thuốc chữa đau đầu",
        "thành phần dược liệu",
        "cách sắc thuốc",
    ]

    for query in test_queries:
        try:
            results = collection.query(query_texts=[query], n_results=3)
            lines.append(f"### Query: *\"{query}\"*")
            lines.append("")
            if results["documents"] and results["documents"][0]:
                for j, (doc, meta, dist) in enumerate(zip(
                    results["documents"][0],
                    results["metadatas"][0],
                    results["distances"][0],
                )):
                    title = meta.get("title", "N/A")
                    preview = doc[:150].replace("\n", " ")
                    lines.append(f"**{j+1}.** [{title}] (distance: {dist:.4f})")
                    lines.append(f"> {preview}...")
                    lines.append("")
            else:
                lines.append("*Không có kết quả*\n")
        except Exception as e:
            lines.append(f"*Lỗi query: {e}*\n")

    return "\n".join(lines)
