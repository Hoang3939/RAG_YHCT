import os
import re
import tempfile
from typing import Optional

import chromadb
from fastapi import FastAPI, File, Form, HTTPException, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from google import genai
from google.genai import types
from pydantic import BaseModel
from pypdf import PdfReader
from sentence_transformers import SentenceTransformer

# ==========================================
# CẤU HÌNH HỆ THỐNG RAG ONLINE
# ==========================================
CHROMA_DB_DIR = r"C:\Users\Admin\Desktop\YHCT\RAG_YHCT\data\chroma_db"
COLLECTION_NAME = "yhct_bai_thuoc"

EMBEDDING_MODEL_NAME = "Qwen/Qwen3-Embedding-0.6B"
LLM_MODEL_NAME = "gemini-2.5-flash"
MAX_CONTEXT_CHARS = 7000
ATTACHMENT_TOP_K = 4

app = FastAPI()

app.add_middleware(
    CORSMiddleware,
    allow_origins=["http://localhost:3000"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


class ChatRequest(BaseModel):
    message: str


class ChatResponse(BaseModel):
    reply: str


class HealthResponse(BaseModel):
    status: str


class ExtractFactsResponse(BaseModel):
    facts: list[str]


_pipeline: Optional['RAGPipeline'] = None


def get_pipeline() -> 'RAGPipeline':
    global _pipeline
    if _pipeline is None:
        _pipeline = RAGPipeline()
    return _pipeline


@app.get("/health", response_model=HealthResponse)
async def health_check():
    return {"status": "ok"}


def _safe_decode_bytes(raw: bytes) -> str:
    for encoding in ("utf-8", "utf-16", "latin-1"):
        try:
            return raw.decode(encoding)
        except UnicodeDecodeError:
            continue
    return raw.decode("utf-8", errors="ignore")


def extract_attachment_text(filename: str, raw: bytes) -> str:
    ext = os.path.splitext(filename.lower())[1]

    if ext == ".pdf":
        with tempfile.NamedTemporaryFile(delete=False, suffix=".pdf") as tmp:
            tmp.write(raw)
            tmp_path = tmp.name

        try:
            reader = PdfReader(tmp_path)
            pages = [page.extract_text() or "" for page in reader.pages]
            return "\n".join(pages).strip()
        finally:
            try:
                os.remove(tmp_path)
            except OSError:
                pass

    if ext in {".docx", ".doc"}:
        try:
            import docx2txt

            with tempfile.NamedTemporaryFile(delete=False, suffix=ext) as tmp:
                tmp.write(raw)
                tmp_path = tmp.name

            try:
                return (docx2txt.process(tmp_path) or "").strip()
            finally:
                try:
                    os.remove(tmp_path)
                except OSError:
                    pass
        except Exception:
            # fallback (có thể không đẹp với .doc cũ) để tránh fail toàn bộ request
            return _safe_decode_bytes(raw)

    raise ValueError(f"Định dạng file không hỗ trợ: {ext}")


def chunk_text(text: str, chunk_size: int = 900, overlap: int = 150) -> list[str]:
    cleaned = re.sub(r"\s+", " ", text).strip()
    if not cleaned:
        return []

    chunks: list[str] = []
    start = 0
    while start < len(cleaned):
        end = min(start + chunk_size, len(cleaned))
        chunks.append(cleaned[start:end])
        if end == len(cleaned):
            break
        start = max(end - overlap, start + 1)
    return chunks


def rank_chunks(query: str, chunks: list[str], top_k: int = ATTACHMENT_TOP_K) -> list[str]:
    tokens = [t for t in re.findall(r"\w+", query.lower()) if len(t) > 1]
    if not tokens:
        return chunks[:top_k]

    scored = []
    for chunk in chunks:
        c_lower = chunk.lower()
        score = sum(c_lower.count(token) for token in tokens)
        scored.append((score, chunk))

    scored.sort(key=lambda x: x[0], reverse=True)
    ranked = [c for s, c in scored if s > 0]
    if ranked:
        return ranked[:top_k]
    return chunks[:top_k]


@app.post("/chat", response_model=ChatResponse)
async def chat(
    message: Optional[str] = Form(None),
    conversation_id: Optional[str] = Form(None),
    custom_instructions: Optional[str] = Form(None),
    history: Optional[str] = Form(None),
    long_term_memory: Optional[str] = Form(None),
    attachments: Optional[list[UploadFile]] = File(None),
):
    if not message or not message.strip():
        raise HTTPException(status_code=400, detail="message is required")

    pipeline = get_pipeline()

    attachment_contexts: list[str] = []
    attachment_errors: list[str] = []

    if attachments:
        for file in attachments:
            filename = file.filename or "uploaded_file"
            ext = os.path.splitext(filename.lower())[1]
            if ext not in {".pdf", ".doc", ".docx"}:
                attachment_errors.append(f"{filename}: định dạng không hỗ trợ")
                continue

            raw = await file.read()
            if not raw:
                attachment_errors.append(f"{filename}: file rỗng")
                continue

            try:
                text = extract_attachment_text(filename, raw)
            except Exception as exc:
                attachment_errors.append(f"{filename}: không đọc được nội dung ({exc})")
                continue

            if not text:
                attachment_errors.append(f"{filename}: không trích xuất được văn bản")
                continue

            chunks = chunk_text(text)
            best_chunks = rank_chunks(message, chunks, top_k=ATTACHMENT_TOP_K)
            attachment_contexts.extend([f"[FILE: {filename}] {c}" for c in best_chunks])

    contexts = pipeline.retrieve(message, top_k=3, attachment_contexts=attachment_contexts)
    reply = pipeline.generate(message, contexts, custom_instructions, conversation_id, history, long_term_memory)

    if attachment_errors:
        error_note = "\n\n[Lưu ý file đính kèm]\n" + "\n".join(f"- {err}" for err in attachment_errors)
        reply = f"{reply}{error_note}"

    return {"reply": reply}


@app.post("/extract-facts", response_model=ExtractFactsResponse)
async def extract_facts(
    user_turn: Optional[str] = Form(None),
    ai_turn: Optional[str] = Form(None),
):
    """Extract key health facts from a single conversation turn for long-term memory storage."""
    if not user_turn and not ai_turn:
        return {"facts": []}

    pipeline = get_pipeline()

    extraction_prompt = f"""Bạn là hệ thống phân tích cuộc trò chuyện y tế. 
Hãy trích xuất các thông tin sức khỏe QUAN TRỌNG, CÁ NHÂN mà người dùng đã tiết lộ trong đoạn hội thoại sau.
Chỉ lấy các thông tin như: dị ứng, bệnh nền, thuốc đang dùng, sở thích y tế cá nhân.
KHÔNG lấy câu hỏi chung, câu trả lời của AI, hay thông tin không liên quan đến cá nhân người dùng.
Trả về danh sách JSON thuần túy (không có markdown), ví dụ: ["Dị ứng với cam thảo", "Bị tiểu đường type 2"]
Nếu không có thông tin cá nhân quan trọng, trả về: []

Đoạn hội thoại:
Người dùng: {user_turn or ''}
AI: {ai_turn or ''}

Danh sách thông tin cá nhân (JSON array):"""

    try:
        response = pipeline.llm_client.models.generate_content(
            model=LLM_MODEL_NAME,
            contents=extraction_prompt,
            config=types.GenerateContentConfig(temperature=0.1),
        )
        raw = (response.text or "").strip()
        # Strip markdown code fences if present
        raw = re.sub(r"^```[a-z]*\n?", "", raw).strip()
        raw = re.sub(r"\n?```$", "", raw).strip()
        import json
        facts = json.loads(raw)
        if not isinstance(facts, list):
            facts = []
        # Only keep string entries
        facts = [f for f in facts if isinstance(f, str) and f.strip()]
    except Exception:
        facts = []

    return {"facts": facts}


class RAGPipeline:
    def __init__(self):
        print("1. Dang ket noi toi Co so du lieu Vector (ChromaDB)...")
        if not os.path.exists(CHROMA_DB_DIR):
            raise FileNotFoundError(f"Không tìm thấy thư mục ChromaDB tại: {CHROMA_DB_DIR}")

        self.chroma_client = chromadb.PersistentClient(path=CHROMA_DB_DIR)
        self.collection = self.chroma_client.get_collection(name=COLLECTION_NAME)

        print("2. Dang tai mo hinh Embedding de nhung cau hoi...")
        self.embedding_model = SentenceTransformer(EMBEDDING_MODEL_NAME)

        print(f"3. Dang cau hinh mo hinh LLM {LLM_MODEL_NAME} de sinh cau tra loi...")
        api_key = "AIzaSyAWBnVyW_pelJp-fn6MCAngfu9tx0arjpc"
        self.llm_client = genai.Client(api_key=api_key)
        self.chat_sessions = {}

        print("\n=> He thong da khoi dong thanh cong!")

    def retrieve(self, query: str, top_k: int = 10, attachment_contexts: Optional[list[str]] = None):
        query_embedding = self.embedding_model.encode([query]).tolist()
        results = self.collection.query(query_embeddings=query_embedding, n_results=top_k)

        contexts = []
        if results["documents"] and results["documents"][0]:
            contexts = results["documents"][0]

        if attachment_contexts:
            contexts = [*attachment_contexts, *contexts]

        trimmed_contexts: list[str] = []
        total = 0
        for ctx in contexts:
            if total >= MAX_CONTEXT_CHARS:
                break
            remaining = MAX_CONTEXT_CHARS - total
            trimmed = ctx[:remaining]
            if trimmed:
                trimmed_contexts.append(trimmed)
                total += len(trimmed)

        return trimmed_contexts

    def generate(self, query: str, contexts: list, custom_instructions: Optional[str] = None, conversation_id: Optional[str] = None, history: Optional[str] = None, long_term_memory: Optional[str] = None):
        if not contexts:
            return "Xin lỗi, không có thông tin trong cơ sở dữ liệu liên quan đến câu hỏi này."

        context_str = "\n\n---\n\n".join(contexts)

        system_instruction = """Bạn là chuyên gia Y học cổ truyền thận trọng và uyên bác. 
Nhiệm vụ của bạn là trích xuất thông tin từ [NGỮ CẢNH TÌM ĐƯỢC] để trả lời câu hỏi của người dùng. Hãy nhớ cả lịch sử trò chuyện nếu người dùng hỏi tiếp các câu phụ.

QUY ĐỊNH AN TOÀN VÀ TƯ VẤN (TUYỆT ĐỐI TUÂN THỦ):
1. NẾU người dùng hỏi tìm một BÀI THUỐC hoặc CÁCH CHỮA một bệnh cụ thể, BẠN PHẢI DỪNG LẠI và hỏi họ: "Bạn có đang mắc các bệnh nền (như huyết áp, dạ dày, tiểu đường...) hay dị ứng với bất kỳ thành phần thuốc nào không?" trước khi cung cấp bài thuốc. Khi nào họ trả lời xong, bạn mới đưa ra bài thuốc.
2. Không khẳng định mình luôn đúng. Luôn thêm lời khuyên: "Thông tin này chỉ mang tính tham khảo. Bạn cần hỏi ý kiến bác sĩ chuyên khoa y học cổ truyền trước khi sử dụng, tuyệt đối không tự ý bốc thuốc."

QUY TẮC ĐỊNH DẠNG VĂN BẢN (TỐI QUAN TRỌNG):
- CHỈ dùng văn bản thuần, ngoại trừ các tài liệu tham khảo thì BẮT BUỘC dùng định dạng hyper-link Markdown: [Tên hiển thị](URL).
- TUYỆT ĐỐI CẤM dùng các ký tự Markdown khác như: *, #, _, **. 
- Sử dụng phím Enter để xuống dòng. Không dùng bất kỳ ký tự đặc biệt nào để trang trí.
- Nếu có nhiều bài thuốc, hãy đánh số 1, 2, 3...

CẤU TRÚC TRÌNH BÀY MẪU (BẮT CHƯỚC ĐÚNG NHƯ SAU):

Bài thuốc 1: [Tên Bài Thuốc](https://vi.wikipedia.org/w/index.php?search=Tên_Bài_Thuốc)
- Tác dụng: Nội dung tác dụng
- Thành phần: 
  + [Tên vị thuốc 1](https://vi.wikipedia.org/w/index.php?search=Tên_vị_thuốc_1)
  + [Tên vị thuốc 2](https://vi.wikipedia.org/w/index.php?search=Tên_vị_thuốc_2)
- Cách dùng: Nội dung cách dùng

(Sau đó là lời hỏi về bệnh nền và lời khuyên bác sĩ)"""

        user_prompt = f"[NGỮ CẢNH TÌM ĐƯỢC MỚI NHẤT TỪ TÀI LIỆU]:\n{context_str}\n\n"

        # Long-term memory: key health facts from past conversations
        if long_term_memory and long_term_memory.strip():
            user_prompt += f"[KÝ ỨC DÀI HẠN CỦA NGƯỜI DÙNG - BẮT BUỘC GHI NHỚ KHI TƯ VẤN]:\n{long_term_memory.strip()}\n\n"

        # Short-term history: messages from same conversation
        if history and history.strip():
            user_prompt += f"[LỊCH SỬ TRÒ CHUYỆN TRƯỚC ĐÓ - HÃY GHI NHỚ CÁC THÔNG TIN NÀY]:\n{history.strip()}\n\n"

        user_prompt += f"[CÂU HỎI HIỆN TẠI CỦA NGƯỜI DÙNG]: {query}"

        if custom_instructions and custom_instructions.strip():
            user_prompt += f"\n\n[HƯỚNG DẪN TÙY CHỈNH TỪ NGƯỜI DÙNG BẮT BUỘC TUÂN THỦ]: {custom_instructions.strip()}"

        session_key = conversation_id if conversation_id else "temp_session"

        if session_key not in self.chat_sessions:
            self.chat_sessions[session_key] = self.llm_client.chats.create(
                model=LLM_MODEL_NAME,
                config=types.GenerateContentConfig(
                    system_instruction=system_instruction,
                    temperature=0.3,
                ),
            )

        try:
            response = self.chat_sessions[session_key].send_message(user_prompt)
            if session_key == "temp_session":
                del self.chat_sessions[session_key]
            return response.text
        except Exception as e:
            return f"[Lỗi từ Gemini API]: {e}"


def main():
    print("=" * 70)
    print(" HỆ THỐNG TRUY VẤN Y HỌC CỔ TRUYỀN (RAG ONLINE PHASE) ")
    print(" LLM Generator: Gemini 2.5 Flash ")
    print("=" * 70)
    try:
        pipeline = RAGPipeline()
    except Exception as e:
        print(f"\n[Lỗi Khởi tạo]: {e}")
        return

    while True:
        query = input("\nBạn hỏi gì (gõ 'exit' để thoát): ")
        if query.strip().lower() in ['exit', 'quit', 'thoát', 'q']:
            print("Đang thoát chương trình...")
            break

        if not query.strip():
            continue

        print(f"DEBUG INPUT QUERY: {repr(query)}")

        print("🔍 Đang lục tìm tài liệu tương đồng...")
        contexts = pipeline.retrieve(query, top_k=3)

        print(f"📚 Tìm thấy {len(contexts)} đoạn tài liệu liên quan. Đang nhờ AI đúc kết...")
        answer = pipeline.generate(query, contexts)

        print("\n" + "▼" * 30 + " AI TRẢ LỜI " + "▼" * 30)

        formatted_answer = re.sub(r'\[([^\]]+)\]\(([^)]+)\)', r'\033]8;;\2\033\\\1\033]8;;\033\\', answer)
        print(formatted_answer)

        print("▲" * 72)


if __name__ == "__main__":
    main()
