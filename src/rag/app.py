import os
from pathlib import Path

import chromadb
import torch
from sentence_transformers import SentenceTransformer
from transformers import AutoModelForCausalLM, AutoTokenizer

# ==========================================
# CẤU HÌNH HỆ THỐNG RAG ONLINE
# ==========================================
SRC_DIR = Path(__file__).resolve().parents[1]
CHROMA_DB_DIR = SRC_DIR / "data" / "chroma_db"
COLLECTION_NAME = "yhct_bai_thuoc"

EMBEDDING_MODEL_NAME = "Qwen/Qwen3-Embedding-0.6B"
LLM_MODEL_NAME = "Qwen/Qwen2.5-3B-Instruct"


class RAGPipeline:
    def __init__(self):
        print("1. Đang kết nối tới Cơ sở dữ liệu Vector (ChromaDB)...")
        if not CHROMA_DB_DIR.exists():
            raise FileNotFoundError(f"Không tìm thấy thư mục ChromaDB tại: {CHROMA_DB_DIR}")

        self.chroma_client = chromadb.PersistentClient(path=str(CHROMA_DB_DIR))
        self.collection = self.chroma_client.get_collection(name=COLLECTION_NAME)

        print("2. Đang tải mô hình Embedding để nhúng câu hỏi...")
        self.embedding_model = SentenceTransformer(EMBEDDING_MODEL_NAME)

        print(f"3. Đang tải mô hình LLM {LLM_MODEL_NAME} để sinh câu trả lời...")
        self.device = "cuda" if torch.cuda.is_available() else "cpu"
        self.tokenizer = AutoTokenizer.from_pretrained(LLM_MODEL_NAME)
        self.llm_model = AutoModelForCausalLM.from_pretrained(
            LLM_MODEL_NAME,
            torch_dtype=torch.float16 if torch.cuda.is_available() else torch.float32,
            device_map="auto",
        )
        print("\n=> Hệ thống đã khởi động thành công!")

    def retrieve(self, query: str, top_k: int = 10):
        query_embedding = self.embedding_model.encode([query]).tolist()
        results = self.collection.query(query_embeddings=query_embedding, n_results=top_k)
        if results.get("documents") and results["documents"][0]:
            return results["documents"][0]
        return []

    def generate(self, query: str, contexts: list):
        if not contexts:
            return "Xin lỗi, không có thông tin trong cơ sở dữ liệu liên quan đến câu hỏi này."

        context_str = "\n\n---\n\n".join(contexts)
        prompt = f"""Bạn là một chuyên gia uyên bác về Y học cổ truyền Việt Nam.
Hãy đọc các [NGỮ CẢNH] được trích xuất từ sách cổ dưới đây và trả lời [CÂU HỎI] của người dùng một cách chính xác, súc tích.
Nếu trong [NGỮ CẢNH] không chứa thông tin để trả lời, hãy nói: "Tài liệu hiện hành không đề cập đến thông tin này", tuyệt đối không tự bịa đặt kiến thức.

[NGỮ CẢNH]:
{context_str}

[CÂU HỎI]: 
{query}

TRẢ LỜI:"""

        messages = [{"role": "user", "content": prompt}]
        text = self.tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
        model_inputs = self.tokenizer([text], return_tensors="pt").to(self.device)

        generated_ids = self.llm_model.generate(
            **model_inputs,
            max_new_tokens=512,
            temperature=0.3,
            repetition_penalty=1.1,
        )

        generated_ids = [
            output_ids[len(input_ids):]
            for input_ids, output_ids in zip(model_inputs.input_ids, generated_ids)
        ]

        return self.tokenizer.batch_decode(generated_ids, skip_special_tokens=True)[0]


def main():
    print("=" * 70)
    print(" HỆ THỐNG TRUY VẤN Y HỌC CỔ TRUYỀN (RAG ONLINE PHASE) ")
    print(" LLM Generator: Qwen-2.5-3B-Instruct ")
    print("=" * 70)

    try:
        pipeline = RAGPipeline()
    except Exception as e:
        print(f"\n[Lỗi Khởi tạo]: {e}")
        return

    while True:
        query = input("\nBạn hỏi gì (gõ 'exit' để thoát): ")
        if query.strip().lower() in ["exit", "quit", "thoát", "q"]:
            print("Đang thoát chương trình...")
            break

        if not query.strip():
            continue

        print("Đang tìm tài liệu tương đồng...")
        contexts = pipeline.retrieve(query, top_k=3)

        print(f"Tìm thấy {len(contexts)} đoạn tài liệu liên quan. Đang tổng hợp câu trả lời...")
        answer = pipeline.generate(query, contexts)

        print("\n" + "▼" * 30 + " AI TRẢ LỜI " + "▼" * 30)
        print(answer)
        print("▲" * 72)


if __name__ == "__main__":
    main()
