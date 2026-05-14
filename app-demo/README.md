# LLaMA Fact-Check Demo (Django)

Demo này nhận claim, chạy pipeline tìm kiếm trong `scripts/search_information.ipynb`, rồi mới gọi mô hình LLaMA đã fine-tune trong thư mục `models`.

## Yêu cầu

- Python 3.10+
- Các thư viện trong `requirements.txt`
- (Tuỳ chọn) GPU + `bitsandbytes` nếu muốn chạy chế độ 4-bit

## Cấu hình môi trường

Các biến môi trường tuỳ chọn:

- `LLAMA_BASE_MODEL`: override base model (mặc định đọc từ `models/last/adapter_config.json`)
- `LLAMA_ADAPTER_DIR`: thư mục adapter (mặc định `models/last`)
- `LLAMA_LOAD_IN_4BIT`: đặt `1` để ưu tiên 4-bit (nếu có `bitsandbytes`)
- `HF_HOME`: cache của Hugging Face (mặc định `models/huggingface_tokenizers_cache`)

## Chạy demo

1. Cài dependencies theo `requirements.txt`.
2. Khởi động server:
   - `python app-demo/manage.py migrate`
   - `python app-demo/manage.py runserver`
3. Mở trình duyệt tại `http://127.0.0.1:8000/`.

## API

POST `/api/verify/`

```json
{
  "claim": "The Eiffel Tower is located in Paris."
}
```

Trả về JSON gồm `evidence`, `sources`, và câu trả lời từ LLaMA.
