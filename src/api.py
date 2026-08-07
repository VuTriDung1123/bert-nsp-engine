import os
import torch
from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel
from transformers import BertTokenizer, BertForNextSentencePrediction

app = FastAPI(title="BERT NSP Engine API", version="1.0.0")

# Cấu hình CORS để Frontend (React) có thể gọi được API
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],  # Trong thực tế nên giới hạn domain
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Biến toàn cục lưu trữ mô hình
tokenizer = None
model = None

# Định nghĩa dữ liệu đầu vào
class NSPRequest(BaseModel):
    sentence_a: str
    sentence_b: str

@app.on_event("startup")
async def load_model():
    global tokenizer, model
    # Lấy đường dẫn tuyệt đối của thư mục chứa api.py
    current_dir = os.path.dirname(os.path.abspath(__file__))
    # Trỏ ra thư mục gốc rồi vào models/bert-nsp-vi-v1
    model_path = os.path.abspath(os.path.join(current_dir, "..", "models", "bert-nsp-vi-v1"))
    
    print(f"Đang nạp mô hình từ: {model_path}")
    if not os.path.exists(model_path):
        print("Lỗi: Không tìm thấy thư mục mô hình. Vui lòng kiểm tra lại quá trình huấn luyện.")
        return

    try:
        tokenizer = BertTokenizer.from_pretrained(model_path)
        model = BertForNextSentencePrediction.from_pretrained(model_path)
        model.eval()
        print("Đã nạp mô hình thành công!")
    except Exception as e:
        print(f"Lỗi khi nạp mô hình: {str(e)}")

@app.post("/api/predict")
async def predict(request: NSPRequest):
    if not model or not tokenizer:
        raise HTTPException(status_code=503, detail="Mô hình chưa được nạp hoặc bị lỗi.")
        
    sent_a = request.sentence_a.strip()
    sent_b = request.sentence_b.strip()
    
    if not sent_a or not sent_b:
        raise HTTPException(status_code=400, detail="Vui lòng cung cấp đầy đủ cả hai câu.")
        
    # Mã hóa dữ liệu đầu vào
    encoding = tokenizer(
        sent_a, sent_b, return_tensors="pt", truncation=True, max_length=128
    )

    # Dự đoán
    with torch.no_grad():
        outputs = model(**encoding)
        logits = outputs.logits
        probs = torch.softmax(logits, dim=1).squeeze()

    prob_not_next = probs[0].item()
    prob_is_next = probs[1].item()

    return {
        "is_next_prob": prob_is_next,
        "not_next_prob": prob_not_next
    }

if __name__ == "__main__":
    import uvicorn
    uvicorn.run("api:app", host="127.0.0.1", port=8000, reload=True)
