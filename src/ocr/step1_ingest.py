"""
Bước 1: Thu thập & Validate file đầu vào
Quét thư mục data/raw/ để tìm PDF và ảnh hợp lệ.
"""
import os
import logging
from pathlib import Path

logger = logging.getLogger(__name__)

SUPPORTED_EXTENSIONS = {".pdf", ".png", ".jpg", ".jpeg", ".tiff", ".tif", ".bmp"}


def ingest(raw_dir: str) -> list[dict]:
    """
    Quét thư mục raw_dir, validate và trả về danh sách file hợp lệ.
    
    Returns:
        List of dicts: [{"path": Path, "name": str, "size_mb": float, "ext": str}, ...]
    """
    raw_path = Path(raw_dir)
    if not raw_path.exists():
        raise FileNotFoundError(f"Thư mục không tồn tại: {raw_dir}")

    files = []
    skipped = []

    for f in sorted(raw_path.iterdir()):
        if f.is_file() and f.suffix.lower() in SUPPORTED_EXTENSIONS:
            size_mb = f.stat().st_size / (1024 * 1024)
            
            # Bỏ qua file quá nhỏ (có thể bị hỏng)
            if size_mb < 0.001:
                skipped.append((f.name, "File quá nhỏ (<1KB)"))
                continue
            
            # Kiểm tra file có đọc được không
            try:
                with open(f, "rb") as fh:
                    fh.read(1024)  # Đọc thử 1KB
            except Exception as e:
                skipped.append((f.name, f"Không đọc được: {e}"))
                continue

            files.append({
                "path": f,
                "name": f.stem,
                "size_mb": round(size_mb, 2),
                "ext": f.suffix.lower(),
            })

    # --- Logging ---
    total_size = sum(f["size_mb"] for f in files)
    logger.info(f"📂 Thư mục: {raw_dir}")
    logger.info(f"✅ Tìm thấy {len(files)} file hợp lệ ({total_size:.1f} MB)")
    
    if skipped:
        logger.warning(f"⚠️  Bỏ qua {len(skipped)} file:")
        for name, reason in skipped:
            logger.warning(f"   - {name}: {reason}")
    
    if not files:
        logger.warning("⚠️  Không tìm thấy file nào! Hãy đặt PDF/ảnh vào data/raw/")

    return files
