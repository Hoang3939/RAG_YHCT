"""
Bước 3b: Đóng gói EPUB từ Markdown đã clean
Sử dụng Pandoc để chuyển file .md thành file .epub hoàn chỉnh.

Input:  data/cleaned/<tên_sách>.md + data/markdown/<tên_sách>/ (ảnh)
Output: data/epub/<tên_sách>.epub
"""
import logging
import shutil
import subprocess
from pathlib import Path

logger = logging.getLogger(__name__)


def _check_pandoc() -> bool:
    """Kiểm tra Pandoc đã cài đặt chưa."""
    return shutil.which("pandoc") is not None


def _extract_metadata_from_md(md_path: Path) -> dict:
    """
    Trích xuất metadata cơ bản từ file markdown.
    Lấy heading đầu tiên làm title.
    """
    text = md_path.read_text(encoding="utf-8")
    lines = text.strip().split("\n")

    title = md_path.stem.replace("-", " ").replace("_", " ").title()
    for line in lines:
        stripped = line.strip().lstrip("#").strip()
        if stripped:
            title = stripped[:200]
            break

    return {
        "title": title,
        "language": "vi",
    }


def build_single_epub(
    cleaned_md_path: Path,
    image_dir: Path | None,
    output_dir: Path,
    metadata: dict | None = None,
) -> Path | None:
    """
    Đóng gói 1 file markdown thành EPUB bằng Pandoc.

    Args:
        cleaned_md_path: File .md đã clean
        image_dir: Thư mục chứa ảnh trích xuất (từ step2)
        output_dir: Thư mục output EPUB
        metadata: Dict chứa title, author, language (optional)

    Returns:
        Path tới file .epub hoặc None nếu lỗi
    """
    output_dir.mkdir(parents=True, exist_ok=True)

    epub_filename = f"{cleaned_md_path.stem}.epub"
    epub_path = output_dir / epub_filename

    # Skip nếu đã có EPUB
    if epub_path.exists() and epub_path.stat().st_size > 0:
        logger.info(f"   ⏭️  EPUB đã tồn tại: {epub_filename}")
        return epub_path

    # Trích xuất metadata nếu không truyền vào
    if metadata is None:
        metadata = _extract_metadata_from_md(cleaned_md_path)

    # Xây dựng lệnh Pandoc
    cmd = [
        "pandoc",
        str(cleaned_md_path),
        "-o", str(epub_path),
        "--metadata", f"title={metadata.get('title', 'Untitled')}",
        "--metadata", f"lang={metadata.get('language', 'vi')}",
        "--toc",                        # Tạo mục lục tự động
        "--toc-depth=3",                # Mục lục đến heading cấp 3
        "--epub-chapter-level=2",       # Mỗi heading ## là 1 chapter
        "--wrap=none",                  # Không wrap text
    ]

    # Thêm author nếu có
    if metadata.get("author"):
        cmd.extend(["--metadata", f"author={metadata['author']}"])

    # Thêm resource path cho ảnh
    if image_dir and image_dir.exists():
        cmd.extend(["--resource-path", str(image_dir)])

    # Thêm CSS tùy chỉnh nếu có
    css_path = Path(__file__).parent / "epub_style.css"
    if css_path.exists():
        cmd.extend(["--css", str(css_path)])

    try:
        result = subprocess.run(
            cmd,
            capture_output=True,
            text=True,
            timeout=120,  # Timeout 2 phút
        )

        if result.returncode != 0:
            logger.error(f"   ❌ Pandoc lỗi: {result.stderr}")
            return None

        file_size_kb = epub_path.stat().st_size / 1024
        logger.info(f"   ✅ EPUB đã tạo: {epub_filename} ({file_size_kb:.1f} KB)")
        return epub_path

    except FileNotFoundError:
        logger.error("   ❌ Pandoc chưa được cài đặt! Cài bằng: choco install pandoc")
        return None
    except subprocess.TimeoutExpired:
        logger.error(f"   ❌ Pandoc timeout khi xử lý {cleaned_md_path.name}")
        return None
    except Exception as e:
        logger.error(f"   ❌ Lỗi tạo EPUB {cleaned_md_path.name}: {e}")
        return None


def build_epub(
    clean_results: list[dict],
    config: dict,
    output_dir: str,
    markdown_dir: str,
) -> list[dict]:
    """
    Đóng gói EPUB cho tất cả file đã clean.

    Args:
        clean_results: Kết quả từ step3
        config: Config section 'epub' từ config.yaml
        output_dir: Thư mục output (data/epub/)
        markdown_dir: Thư mục markdown (data/markdown/) chứa ảnh

    Returns:
        List of dicts: [{source, cleaned_path, epub_path}, ...]
    """
    if not _check_pandoc():
        logger.error("❌ Pandoc chưa được cài đặt! Bỏ qua bước tạo EPUB.")
        logger.error("   Cài đặt: choco install pandoc (Windows) hoặc apt install pandoc (Linux)")
        return []

    out_path = Path(output_dir)
    md_dir = Path(markdown_dir)
    out_path.mkdir(parents=True, exist_ok=True)

    results = []

    for i, result in enumerate(clean_results, 1):
        cleaned_path = result.get("cleaned_path")
        if cleaned_path is None:
            continue

        cleaned_path = Path(cleaned_path)
        logger.info(f"📘 [{i}/{len(clean_results)}] Đang tạo EPUB: {cleaned_path.name}")

        # Tìm thư mục ảnh tương ứng (cùng tên với file .md)
        image_dir = md_dir / cleaned_path.stem
        if not image_dir.exists():
            image_dir = None

        # Metadata từ config hoặc tự trích xuất
        metadata = {
            "title": config.get("default_title", None),
            "author": config.get("default_author", None),
            "language": config.get("language", "vi"),
        }
        # Nếu không có title trong config, trích xuất từ file
        if not metadata["title"]:
            auto_meta = _extract_metadata_from_md(cleaned_path)
            metadata["title"] = auto_meta["title"]

        epub_path = build_single_epub(cleaned_path, image_dir, out_path, metadata)

        results.append({
            "source": result.get("source"),
            "cleaned_path": cleaned_path,
            "epub_path": epub_path,
        })

    # --- Summary ---
    success = sum(1 for r in results if r.get("epub_path"))
    logger.info(f"\n{'='*50}")
    logger.info(f"📋 KẾT QUẢ BƯỚC 3b (EPUB Generation)")
    logger.info(f"   Thành công: {success}/{len(clean_results)}")
    logger.info(f"   Output: {out_path}")
    logger.info(f"   👉 Mở file .epub bằng Calibre hoặc trình đọc EPUB để kiểm tra!")
    logger.info(f"{'='*50}\n")

    return results
