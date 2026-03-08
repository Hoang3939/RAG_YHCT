# RAG_YHCT

Dự án RAG cho miền **Y học cổ truyền (YHCT)** với 2 pha rõ ràng:

- **Pha Offline**: OCR + làm sạch + chunk + embedding + lưu Vector DB.
- **Pha Online**: truy vấn/đối thoại dựa trên dữ liệu đã index.

---

## Chạy nhanh (copy-paste)

```bash
python src/cli.py offline
python src/cli.py offline --step 2 --step 3
python src/cli.py offline --config src/config.yaml

python src/cli.py online
```

---

## 1) Cấu trúc thư mục

```text
RAG_YHCT/
├─ src/
│  ├─ ocr/                 # Pha Offline
│  │  ├─ pipeline.py       # Pipeline tổng (step 1 -> 5)
│  │  ├─ run_single.py     # Chạy offline cho 1 file
│  │  ├─ run_batch.py      # Resume xử lý hàng loạt
│  │  ├─ step1_ingest.py
│  │  ├─ step2_digitize.py
│  │  ├─ step3_clean.py
│  │  ├─ step4_chunk.py
│  │  └─ step5_embed.py
│  ├─ rag/                 # Pha Online
│  │  └─ app.py            # Chat/query từ ChromaDB
│  ├─ data/
│  │  ├─ raw/              # Dữ liệu đầu vào (PDF/ảnh)
│  │  ├─ markdown/         # OCR output
│  │  ├─ cleaned/          # Văn bản sau làm sạch
│  │  ├─ chunks/           # Chunks + preview + report
│  │  └─ chroma_db/        # Vector DB (Chroma)
│  ├─ logs/                # Log runtime
│  ├─ cli.py               # Entrypoint CLI cho offline/online
│  └─ config.yaml          # Cấu hình chung
└─ README.md
```

---

## 2) Yêu cầu môi trường

- Python 3.10+ (khuyến nghị dùng virtualenv)
- GPU CUDA (khuyến nghị cho bước clean/embed; có thể chạy CPU nhưng chậm)
- Cài dependency theo từng pha:
  - `src/ocr/requirements.txt`
  - `src/rag/requirements.txt`

Ví dụ nhanh:

```bash
pip install -r src/ocr/requirements.txt
pip install -r src/rag/requirements.txt
```

---

## 3) Cấu hình

File cấu hình chính: `src/config.yaml`

Các path trong config là tương đối theo `src/`, ví dụ:

- `data/raw`
- `data/markdown`
- `data/cleaned`
- `data/chunks`
- `data/chroma_db`

---

## 4) Cách chạy

### 4.1 Pha Offline (OCR + Clean + Chunk + Embed)

Chạy toàn bộ pipeline:

```bash
python src/cli.py offline
```

Chạy từng bước cụ thể:

```bash
python src/cli.py offline --step 2 --step 3
```

Chỉ định config khác:

```bash
python src/cli.py offline --config src/config.yaml
```

#### Ý nghĩa các bước offline

1. `step1_ingest`: quét và validate file trong `src/data/raw/`
2. `step2_digitize`: OCR ra markdown (`src/data/markdown/`)
3. `step3_clean`: làm sạch/chuẩn hóa văn bản (`src/data/cleaned/`)
4. `step4_chunk`: phân mảnh + preview (`src/data/chunks/`)
5. `step5_embed`: embedding + lưu ChromaDB (`src/data/chroma_db/`)

---

### 4.2 Pha Online (Chat/Query RAG)

Sau khi đã có dữ liệu trong `src/data/chroma_db/`, chạy:

```bash
python src/cli.py online
```

Ứng dụng sẽ:
- nạp embedding model,
- truy vấn top-k context từ ChromaDB,
- sinh câu trả lời bằng LLM.

---

## 5) Luồng dữ liệu

```text
raw (PDF/ảnh)
  -> markdown (OCR)
  -> cleaned (chuẩn hóa)
  -> chunks (đoạn tri thức)
  -> chroma_db (vector index)
  -> online query (retrieve + generate)
```

---

## 6) Lưu ý quan trọng

- Nếu chạy online mà báo không thấy DB, hãy chạy offline step 5 trước.
- Dữ liệu trong `src/data/*` và `src/logs/*` thường lớn và thay đổi liên tục.
- Dự án hiện tách đúng 2 miền xử lý:
  - `src/ocr`: xây kho tri thức (offline)
  - `src/rag`: khai thác kho tri thức (online)

---

## 7) Lệnh tiện ích

Chạy script offline đơn lẻ (nâng cao):

```bash
python src/ocr/run_single.py
python src/ocr/run_batch.py
```

Nhưng khuyến nghị dùng CLI thống nhất:

```bash
python src/cli.py offline
python src/cli.py online
```
