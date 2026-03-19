import os
import re
from typing import Optional

from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel
import chromadb
from sentence_transformers import SentenceTransformer
from google import genai
from google.genai import types

# ==========================================
# CẤU HÌNH HỆ THỐNG RAG ONLINE
# ==========================================
# Đường dẫn trỏ thẳng về thư mục ChromaDB đã sinh ra từ Phase Offline
CHROMA_DB_DIR = r"C:\Users\Admin\Desktop\YHCT\RAG_YHCT\data\chroma_db"
COLLECTION_NAME = "yhct_bai_thuoc"

# Cấu hình Mô hình
EMBEDDING_MODEL_NAME = "Qwen/Qwen3-Embedding-0.6B" # Phải khớp với model lúc tạo db
LLM_MODEL_NAME = "gemini-2.5-flash"        # Mô hình LLM trả lời (Generation)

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

_pipeline: Optional['RAGPipeline'] = None


def get_pipeline() -> 'RAGPipeline':
    global _pipeline
    if _pipeline is None:
        _pipeline = RAGPipeline()
    return _pipeline


@app.get("/health", response_model=HealthResponse)
async def health_check():
    return {"status": "ok"}


@app.post("/chat", response_model=ChatResponse)
async def chat(request: ChatRequest):
    pipeline = get_pipeline()
    contexts = pipeline.retrieve(request.message, top_k=3)
    reply = pipeline.generate(request.message, contexts)
    return {"reply": reply}

class RAGPipeline:
    def __init__(self):
        print("1. Đang kết nối tới Cơ sở dữ liệu Vector (ChromaDB)...")
        if not os.path.exists(CHROMA_DB_DIR):
            raise FileNotFoundError(f"Không tìm thấy thư mục ChromaDB tại: {CHROMA_DB_DIR}")

        self.chroma_client = chromadb.PersistentClient(path=CHROMA_DB_DIR)
        self.collection = self.chroma_client.get_collection(name=COLLECTION_NAME)

        print("2. Đang tải mô hình Embedding để nhúng câu hỏi...")
        # Cảnh báo: Tải lần đầu sẽ mất thời gian down weights
        self.embedding_model = SentenceTransformer(EMBEDDING_MODEL_NAME)

        print(f"3. Đang cấu hình mô hình LLM {LLM_MODEL_NAME} để sinh câu trả lời...")
        api_key = "AIzaSyARGWi6eaKEyGWF3ce1YStoLSKsBTjJ81w"
        self.llm_client = genai.Client(api_key=api_key)

        print("\n=> Hệ thống đã khởi động thành công!")

    def retrieve(self, query: str, top_k: int = 10):
        """Bước 1: Tìm kiếm tài liệu tương đồng."""
        # Biến text câu hỏi -> Vector
        query_embedding = self.embedding_model.encode([query]).tolist()

        # So khớp vector với DB
        results = self.collection.query(
            query_embeddings=query_embedding,
            n_results=top_k
        )

        contexts = []
        if results["documents"] and results["documents"][0]:
            contexts = results["documents"][0]

        return contexts

    def generate(self, query: str, contexts: list):
        """Bước 2: Ráp Prompt và gọi LLM trả lời."""
        if not contexts:
            return "Xin lỗi, không có thông tin trong cơ sở dữ liệu liên quan đến câu hỏi này."

        # Nối các tài liệu tìm được thành 1 chuỗi văn bản dài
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

        # Mãnh ghép Context ẩn
        user_prompt = f"[NGỮ CẢNH TÌM ĐƯỢC MỚI NHẤT TỪ TÀI LIỆU]:\n{context_str}\n\n[CÂU HỎI HIỆN TẠI CỦA NGƯỜI DÙNG]: {query}"

        # Khởi tạo Chat Session nếu chưa có
        if not hasattr(self, 'chat_session'):
            self.chat_session = self.llm_client.chats.create(
                model=LLM_MODEL_NAME,
                config=types.GenerateContentConfig(
                    system_instruction=system_instruction,
                    temperature=0.3,
                )
            )

        try:
            # Gửi tin nhắn vào phiên Chat đã có sẵn bộ nhớ
            response = self.chat_session.send_message(user_prompt)
            return response.text
        except Exception as e:
            return f"[Lỗi từ Gemini API]: {e}"


@app.post("/chat", response_model=ChatResponse)
async def chat(payload: ChatRequest):
    pipeline = get_pipeline()
    contexts = pipeline.retrieve(payload.message, top_k=3)
    reply = pipeline.generate(payload.message, contexts)
    return ChatResponse(reply=reply)


def main():
    print("="*70)
    print(" HỆ THỐNG TRUY VẤN Y HỌC CỔ TRUYỀN (RAG ONLINE PHASE) ")
    print(" LLM Generator: Gemini 2.5 Flash ")
    print("="*70)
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
        
        print("\n" + "▼"*30 + " AI TRẢ LỜI " + "▼"*30)
        
        # Hàm hiển thị link dạng clickable text trong terminal (hỗ trợ OSC 8 trên VS Code/Windows Terminal)
        formatted_answer = re.sub(r'\[([^\]]+)\]\(([^)]+)\)', r'\033]8;;\2\033\\\1\033]8;;\033\\', answer)
        print(formatted_answer)
        
        print("▲"*72)

if __name__ == "__main__":
    main()