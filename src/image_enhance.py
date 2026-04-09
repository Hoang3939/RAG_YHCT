"""
Image Enhancement: Làm nét ảnh trích xuất từ Marker OCR bằng OpenCV.
Sử dụng kỹ thuật Unsharp Mask để tăng độ sắc nét cho ảnh scan chất lượng thấp.

Gọi sau step2_digitize để cải thiện chất lượng ảnh trước khi:
  - Step 3 (Clean): Qwen so sánh ảnh với text
  - Step 3b (EPUB): Đóng gói ảnh vào file EPUB
"""
import logging
from pathlib import Path

import cv2
import numpy as np

logger = logging.getLogger(__name__)

# Supported image extensions
IMAGE_EXTENSIONS = {".png", ".jpg", ".jpeg", ".tiff", ".tif", ".bmp", ".webp"}


def unsharp_mask(
    image: np.ndarray,
    kernel_size: tuple[int, int] = (5, 5),
    sigma: float = 1.0,
    amount: float = 1.5,
    threshold: int = 0,
) -> np.ndarray:
    """
    Áp dụng Unsharp Mask lên ảnh.

    Args:
        image: Ảnh đầu vào (BGR hoặc grayscale)
        kernel_size: Kích thước kernel Gaussian blur
        sigma: Độ lệch chuẩn Gaussian
        amount: Cường độ sharpening (1.0 = bình thường, 2.0 = mạnh)
        threshold: Ngưỡng tối thiểu để áp dụng (0 = luôn áp dụng)

    Returns:
        Ảnh đã làm nét
    """
    blurred = cv2.GaussianBlur(image, kernel_size, sigma)

    if threshold == 0:
        sharpened = cv2.addWeighted(image, 1.0 + amount, blurred, -amount, 0)
    else:
        low_contrast_mask = np.abs(image.astype(np.float32) - blurred.astype(np.float32)) < threshold
        sharpened = cv2.addWeighted(image, 1.0 + amount, blurred, -amount, 0)
        # Giữ nguyên vùng có độ tương phản thấp
        np.copyto(sharpened, image, where=low_contrast_mask.astype(bool))

    return np.clip(sharpened, 0, 255).astype(np.uint8)


def enhance_single_image(
    image_path: Path,
    amount: float = 1.5,
    denoise: bool = True,
) -> bool:
    """
    Làm nét một ảnh đơn lẻ, ghi đè file gốc.

    Args:
        image_path: Đường dẫn ảnh
        amount: Cường độ sharpening
        denoise: Có khử nhiễu trước khi sharpen không

    Returns:
        True nếu xử lý thành công
    """
    try:
        img = cv2.imread(str(image_path), cv2.IMREAD_COLOR)
        if img is None:
            logger.warning(f"   ⚠️  Không đọc được ảnh: {image_path.name}")
            return False

        # Bước 1: Khử nhiễu (optional, hữu ích cho ảnh scan)
        if denoise:
            img = cv2.fastNlMeansDenoisingColored(img, None, h=6, hForColorComponents=6, templateWindowSize=7, searchWindowSize=21)

        # Bước 2: Unsharp Mask
        sharpened = unsharp_mask(img, kernel_size=(5, 5), sigma=1.0, amount=amount)

        # Ghi đè file gốc
        cv2.imwrite(str(image_path), sharpened)
        return True

    except Exception as e:
        logger.error(f"   ❌ Lỗi xử lý ảnh {image_path.name}: {e}")
        return False


def sharpen_images(
    image_dir: Path,
    amount: float = 1.5,
    denoise: bool = True,
) -> dict:
    """
    Quét và làm nét tất cả ảnh trong thư mục (bao gồm thư mục con).

    Args:
        image_dir: Thư mục chứa ảnh (ví dụ: data/markdown/ten_sach/)
        amount: Cường độ sharpening
        denoise: Có khử nhiễu trước không

    Returns:
        Dict thống kê: {"total": int, "success": int, "failed": int}
    """
    if not image_dir.exists():
        logger.warning(f"⚠️  Thư mục không tồn tại: {image_dir}")
        return {"total": 0, "success": 0, "failed": 0}

    # Thu thập tất cả file ảnh (đệ quy)
    image_files = []
    for ext in IMAGE_EXTENSIONS:
        image_files.extend(image_dir.rglob(f"*{ext}"))

    if not image_files:
        logger.info(f"   ℹ️  Không tìm thấy ảnh trong: {image_dir}")
        return {"total": 0, "success": 0, "failed": 0}

    logger.info(f"🖼️  Tìm thấy {len(image_files)} ảnh trong {image_dir}")

    success = 0
    failed = 0

    for i, img_path in enumerate(image_files, 1):
        if enhance_single_image(img_path, amount=amount, denoise=denoise):
            success += 1
        else:
            failed += 1

        if i % 10 == 0 or i == len(image_files):
            logger.info(f"   📸 Đã xử lý {i}/{len(image_files)} ảnh")

    logger.info(f"   ✅ Làm nét xong: {success}/{len(image_files)} thành công")

    return {"total": len(image_files), "success": success, "failed": failed}


def sharpen_all_books(markdown_dir: str, amount: float = 1.5, denoise: bool = True) -> dict:
    """
    Quét tất cả thư mục sách trong markdown_dir và làm nét ảnh.
    Marker OCR lưu ảnh vào thư mục con có cùng tên với file .md.

    Args:
        markdown_dir: Thư mục data/markdown/
        amount: Cường độ sharpening
        denoise: Có khử nhiễu trước không

    Returns:
        Dict thống kê tổng hợp
    """
    md_path = Path(markdown_dir)
    if not md_path.exists():
        logger.warning(f"⚠️  Thư mục markdown không tồn tại: {markdown_dir}")
        return {"total": 0, "success": 0, "failed": 0}

    total_stats = {"total": 0, "success": 0, "failed": 0}

    # Quét các thư mục con (mỗi thư mục = 1 cuốn sách)
    subdirs = [d for d in md_path.iterdir() if d.is_dir()]

    if not subdirs:
        logger.info(f"   ℹ️  Không có thư mục ảnh con trong {markdown_dir}")
        return total_stats

    logger.info(f"🖼️  Đang làm nét ảnh cho {len(subdirs)} cuốn sách...")

    for book_dir in subdirs:
        logger.info(f"   📚 Xử lý: {book_dir.name}")
        stats = sharpen_images(book_dir, amount=amount, denoise=denoise)
        total_stats["total"] += stats["total"]
        total_stats["success"] += stats["success"]
        total_stats["failed"] += stats["failed"]

    logger.info(f"\n{'='*50}")
    logger.info(f"📋 KẾT QUẢ LÀM NÉT ẢNH")
    logger.info(f"   Tổng ảnh: {total_stats['total']}")
    logger.info(f"   Thành công: {total_stats['success']}")
    logger.info(f"   Thất bại: {total_stats['failed']}")
    logger.info(f"{'='*50}\n")

    return total_stats
