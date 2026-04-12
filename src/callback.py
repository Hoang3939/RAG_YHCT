"""
Callback: Upload EPUB lên Supabase Storage và cập nhật pipeline status.

Sau khi tạo file .epub thành công, module này:
1. Upload file .epub lên Supabase Storage (bucket: secure-documents, folder: ebooks/)
2. Gọi API pipeline-service (NestJS) để cập nhật storagePath và status

Requires:
  - SUPABASE_URL, SUPABASE_SERVICE_KEY (env vars)
  - PIPELINE_API_URL (env var, default: http://localhost:3006)
"""
import logging
import os
from pathlib import Path

import requests

logger = logging.getLogger(__name__)


def _get_supabase_client():
    """Tạo Supabase client từ env vars."""
    try:
        from supabase import create_client
    except ImportError:
        logger.error("❌ Chưa cài supabase-py! Chạy: pip install supabase")
        return None

    url = os.getenv("SUPABASE_URL")
    key = os.getenv("SUPABASE_SERVICE_KEY")

    if not url or not key:
        logger.error("❌ Thiếu SUPABASE_URL hoặc SUPABASE_SERVICE_KEY trong .env")
        return None

    return create_client(url, key)


def upload_epub_to_supabase(epub_path: Path, ebook_id: str) -> str | None:
    """
    Upload file .epub lên Supabase Storage.

    Args:
        epub_path: Đường dẫn file .epub local
        ebook_id: UUID của ebook trong SQL Server

    Returns:
        Storage path (ví dụ: "ebooks/1712345678-abc123.epub") hoặc None nếu lỗi
    """
    client = _get_supabase_client()
    if client is None:
        return None

    if not epub_path.exists():
        logger.error(f"❌ File EPUB không tồn tại: {epub_path}")
        return None

    # Tạo tên file unique trên Storage
    import time
    import random
    import string
    random_str = ''.join(random.choices(string.ascii_lowercase + string.digits, k=8))
    storage_filename = f"{int(time.time())}-{random_str}.epub"
    object_path = f"ebooks/{storage_filename}"

    try:
        with open(epub_path, "rb") as f:
            file_data = f.read()

        result = client.storage.from_("secure-documents").upload(
            path=object_path,
            file=file_data,
            file_options={"content-type": "application/epub+zip", "upsert": "false"},
        )

        logger.info(f"   ✅ Upload Supabase thành công: {object_path}")
        logger.info(f"   📦 Kích thước: {len(file_data) / 1024:.1f} KB")

        return object_path

    except Exception as e:
        logger.error(f"   ❌ Upload Supabase thất bại: {e}")
        return None


def update_pipeline_complete(
    job_id: str,
    storage_path: str,
    total_chunks: int = 0,
) -> bool:
    """
    Gọi API pipeline-service để cập nhật trạng thái hoàn tất.

    Args:
        job_id: UUID của pipeline job
        storage_path: Đường dẫn file trên Supabase Storage
        total_chunks: Số chunks đã embed (từ step 5)

    Returns:
        True nếu thành công
    """
    api_url = os.getenv("PIPELINE_API_URL", "http://localhost:3006")
    endpoint = f"{api_url}/pipelines/{job_id}/complete"

    payload = {
        "storagePath": storage_path,
        "status": "completed",
        "totalChunks": total_chunks,
    }

    try:
        response = requests.patch(endpoint, json=payload, timeout=10)

        if response.status_code in (200, 204):
            logger.info(f"   ✅ Pipeline {job_id} đã cập nhật: completed")
            return True
        else:
            logger.error(f"   ❌ API trả về {response.status_code}: {response.text}")
            return False

    except requests.ConnectionError:
        logger.error(f"   ❌ Không kết nối được tới pipeline-service: {api_url}")
        return False
    except Exception as e:
        logger.error(f"   ❌ Lỗi gọi API callback: {e}")
        return False


def update_pipeline_failed(job_id: str, error_message: str) -> bool:
    """
    Gọi API pipeline-service để cập nhật trạng thái thất bại.

    Args:
        job_id: UUID của pipeline job
        error_message: Thông báo lỗi

    Returns:
        True nếu thành công
    """
    api_url = os.getenv("PIPELINE_API_URL", "http://localhost:3006")
    endpoint = f"{api_url}/pipelines/{job_id}/complete"

    payload = {
        "status": "failed",
        "errorMessage": error_message[:500],  # Giới hạn độ dài
    }

    try:
        response = requests.patch(endpoint, json=payload, timeout=10)
        if response.status_code in (200, 204):
            logger.info(f"   ⚠️  Pipeline {job_id} đã cập nhật: failed")
            return True
        return False
    except Exception as e:
        logger.error(f"   ❌ Lỗi gọi API callback (failed): {e}")
        return False


def run_callback(
    epub_results: list[dict],
    ebook_id: str | None,
    job_id: str | None,
) -> dict:
    """
    Chạy callback cho tất cả EPUB đã tạo.

    Args:
        epub_results: Kết quả từ step3b
        ebook_id: UUID ebook (từ CLI hoặc env)
        job_id: UUID pipeline job (từ CLI hoặc env)

    Returns:
        Dict thống kê
    """
    if not ebook_id:
        ebook_id = os.getenv("EBOOK_ID")
    if not job_id:
        job_id = os.getenv("JOB_ID")

    stats = {"uploaded": 0, "failed": 0, "storage_paths": []}

    for result in epub_results:
        epub_path = result.get("epub_path")
        if epub_path is None:
            stats["failed"] += 1
            continue

        epub_path = Path(epub_path)

        if ebook_id:
            storage_path = upload_epub_to_supabase(epub_path, ebook_id)
            if storage_path:
                stats["uploaded"] += 1
                stats["storage_paths"].append(storage_path)
            else:
                stats["failed"] += 1
        else:
            logger.warning("   ⚠️  Không có EBOOK_ID, bỏ qua upload Supabase")

    # Cập nhật pipeline status
    if job_id and stats["uploaded"] > 0:
        storage_path = stats["storage_paths"][0]  # Lấy path đầu tiên
        update_pipeline_complete(job_id, storage_path)
    elif job_id and stats["failed"] > 0:
        update_pipeline_failed(job_id, "EPUB generation or upload failed")

    logger.info(f"\n{'='*50}")
    logger.info(f"📋 KẾT QUẢ CALLBACK")
    logger.info(f"   Upload thành công: {stats['uploaded']}")
    logger.info(f"   Thất bại: {stats['failed']}")
    if stats["storage_paths"]:
        logger.info(f"   Storage paths: {stats['storage_paths']}")
    logger.info(f"{'='*50}\n")

    return stats
