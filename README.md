# Chewy Chewy AI Chatbot

Chatbot tư vấn bánh (sinh nhật, quà tặng, sự kiện) cho tiệm bánh Chewy Chewy, sử dụng kiến trúc **RAG (Retrieval-Augmented Generation)** kết hợp **semantic router** để trả lời khách hàng bằng tiếng Việt tự nhiên, có căn cứ trên dữ liệu sản phẩm thật được crawl từ website.

## Demo

![Chewy Chewy AI Chatbot demo](docs/demo.png)

## Kiến trúc

```
Người dùng (chat.html)
        │
        ▼
   Flask API (flask_serve.py)
        │
        ▼
  Semantic Router  ──► phân loại intent (menu / price / recommend /
  (rule-based +          order / delivery / store / storage / support /
   embedding-based)      chitchat / fallback)
        │
        ▼
   Scope Guard  ──► chặn câu hỏi ngoài phạm vi bakery, chặn thông tin
                     chatbot chưa có dữ liệu chắc chắn (khuyến mãi, tồn kho)
        │
        ▼
   Hybrid RAG (rag/core.py)
        │
        ├─ Query rewriting theo domain (sinh nhật, quà tặng, giá rẻ...)
        ├─ Truy vấn đa biến thể (raw / rewritten / cleaned) × nhiều collection
        ├─ Fusion bằng Weighted Reciprocal Rank (RRF)
        └─ Product Guard: kiểm tra sản phẩm có thực sự tồn tại trong DB,
           tránh chatbot bịa thông tin
        │
        ▼
   LLM sinh câu trả lời (Ollama, local — qwen2.5:0.5b)
        │
        ▼
   Response Builder ──► trả lời + product card (ảnh, giá, link)
        │
        ▼
   Reflection ──► lưu lịch sử hội thoại + semantic cache (ChromaDB)
```

### Pipeline dữ liệu

```
extract_urls.py  ──► lấy toàn bộ URL sản phẩm/collection từ sitemap
        │
        ▼
chewy_chewy_crawler.py  ──► crawl chi tiết từng sản phẩm (giá, ảnh, mô tả, category)
crawl_stores.py         ──► crawl danh sách cửa hàng/chi nhánh
        │
        ▼
data_store.ipynb  ──► xử lý, chuẩn hoá dữ liệu, tạo embedding
        │
        ▼
   ChromaDB (VECTOR_STORE/)  ──► lưu trữ vector cho hybrid search
```

## Tính năng nổi bật

- **Semantic Router lai (hybrid)**: kết hợp rule-based matching (khớp từ khóa/regex cho các intent chắc chắn: order, support, delivery...) với embedding-based classification (`vietnamese-sbert`) cho các câu hỏi mở — vừa nhanh, vừa chính xác hơn dùng embedding thuần.
- **Hybrid RAG với Reciprocal Rank Fusion**: mỗi câu hỏi được truy vấn dưới nhiều biến thể (gốc / viết lại theo domain / đã làm sạch) trên nhiều collection, sau đó fuse kết quả bằng thuật toán Weighted RRF để tăng độ chính xác truy xuất.
- **Guardrails chống hallucination**:
  - `scope_guard.py` — chặn câu hỏi ngoài phạm vi bakery.
  - `product_guard.py` — xác minh sản phẩm chatbot nhắc tới thực sự tồn tại trong dữ liệu, tránh bịa thông tin/giá.
- **Order flow theo state machine**: thu thập thông tin đặt hàng (tên, SĐT, địa chỉ, giờ nhận) qua nhiều lượt hội thoại, lưu theo session.
- **Semantic cache**: các câu hỏi tương tự trước đó được cache lại để giảm độ trễ.
- **LLM chạy local qua Ollama** — không cần API key trả phí.

## Tech stack

| Thành phần | Công nghệ |
|---|---|
| Backend API | Flask, Flask-CORS |
| Embedding | `keepitreal/vietnamese-sbert` (sentence-transformers) |
| Vector DB | ChromaDB |
| LLM | Ollama (local, model `qwen2.5:0.5b`) |
| Router | Custom hybrid semantic router (rule-based + cosine similarity) |
| Crawling | BeautifulSoup, Requests |
| Frontend demo | HTML/CSS/JS thuần |

## Cài đặt & chạy thử

### 1. Yêu cầu
- Python 3.11+
- [Ollama](https://ollama.com) đã cài đặt trên máy

### 2. Cài Ollama và tải model
```bash
# Cài Ollama theo hướng dẫn tại https://ollama.com/download
ollama pull qwen2.5:0.5b
```

### 3. Cài đặt project
```bash
git clone https://github.com/<tên-tài-khoản-của-bạn>/chewy-chewy-ai-chatbot.git
cd chewy-chewy-ai-chatbot

python -m venv venv
source venv/bin/activate      # Windows: venv\Scripts\activate

pip install -r requirements.txt

cp .env.example .env          # chỉnh sửa nếu cần
```

### 4. Chạy backend
```bash
python flask_serve.py
```
Server chạy tại `http://localhost:5001`.

### 5. Chạy demo frontend
Mở một terminal khác:
```bash
python -m http.server 8000
```
Truy cập `http://localhost:8000/chat.html` để chat thử.

> **Lưu ý**: nên mở `chat.html` qua `http://` (như trên) thay vì mở trực tiếp file (`file://`), vì trình duyệt có thể chặn kết nối tới `localhost` khi mở theo cách double-click.

## Cấu trúc thư mục

```
├── flask_serve.py            # API chính, điều phối toàn bộ luồng xử lý
├── chat.html                 # Frontend demo
├── semantic_router/          # Router phân loại intent (rule-based + embedding)
├── rag/                      # Hybrid RAG core (RRF fusion, query rewriting)
├── guards/                   # Scope guard & product guard (chống hallucination)
├── reflection/                # Quản lý session, lịch sử hội thoại, semantic cache
├── response_builder/         # Build product card cho câu trả lời
├── embedding_model/          # Wrapper cho model embedding
├── ollama_client.py          # Client gọi LLM local qua Ollama
├── extract_urls.py           # Crawl URL sản phẩm từ sitemap
├── chewy_chewy_crawler.py    # Crawl chi tiết sản phẩm
├── crawl_stores.py           # Crawl danh sách cửa hàng
├── data_store.ipynb          # Xử lý dữ liệu & tạo embedding
└── evaluation/                # Test bộ câu hỏi cho router
```

## Giới hạn hiện tại

- `debug=False` và `CORS(app)` đang mở toàn bộ origin — phù hợp cho demo cá nhân, cần cấu hình chặt hơn nếu triển khai thực tế.
- LLM local (`qwen2.5:0.5b`) là model nhỏ, tốc độ nhanh nhưng chất lượng sinh văn bản còn hạn chế so với các model lớn hơn.
- Dữ liệu sản phẩm được crawl thủ công theo chu kỳ, chưa có cơ chế đồng bộ tự động khi website nguồn thay đổi.
- Chưa có test coverage đầy đủ cho toàn bộ pipeline RAG (mới có test cho semantic router).

## Hướng phát triển tiếp theo

- Thêm test tự động cho `rag/core.py` và `guards/`.
- Container hoá bằng Docker để dễ triển khai.
- Thay Ollama local bằng API LLM có khả năng mở rộng tốt hơn khi lưu lượng tăng.
