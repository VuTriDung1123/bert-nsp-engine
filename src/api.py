import os
import torch
import csv
from io import StringIO
from functools import lru_cache
from fastapi import FastAPI, HTTPException, UploadFile, File
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel
from transformers import BertTokenizer, BertForNextSentencePrediction
from starlette.concurrency import run_in_threadpool

app = FastAPI(title="BERT NSP Engine API (Enterprise)", version="2.0.0")

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

tokenizer = None
model = None

class NSPRequest(BaseModel):
    sentence_a: str
    sentence_b: str

@app.on_event("startup")
async def load_model():
    global tokenizer, model
    current_dir = os.path.dirname(os.path.abspath(__file__))
    model_path = os.path.abspath(os.path.join(current_dir, "..", "models", "bert-nsp-vi-v1"))
    
    print(f"Đang nạp mô hình từ: {model_path}")
    if not os.path.exists(model_path):
        print("Lỗi: Không tìm thấy thư mục mô hình.")
        return

    try:
        tokenizer = BertTokenizer.from_pretrained(model_path)
        model = BertForNextSentencePrediction.from_pretrained(model_path)
        model.eval()
        print("Đã nạp mô hình thành công!")
    except Exception as e:
        print(f"Lỗi khi nạp mô hình: {str(e)}")

def _predict_single(sent_a: str, sent_b: str):
    """Core prediction logic executed in threadpool"""
    encoding = tokenizer(
        sent_a, sent_b, return_tensors="pt", truncation=True, max_length=128
    )
    with torch.no_grad():
        outputs = model(**encoding)
        logits = outputs.logits
        probs = torch.softmax(logits, dim=1).squeeze()

    return {
        "is_next_prob": probs[1].item(),
        "not_next_prob": probs[0].item()
    }

@lru_cache(maxsize=10000)
def cached_predict(sent_a: str, sent_b: str):
    """Sử dụng lru_cache để nhớ kết quả (RAM)"""
    return _predict_single(sent_a, sent_b)

@app.post("/api/predict")
async def predict(request: NSPRequest):
    if not model or not tokenizer:
        raise HTTPException(status_code=503, detail="Mô hình chưa sẵn sàng.")
        
    sent_a = request.sentence_a.strip()
    sent_b = request.sentence_b.strip()
    
    if not sent_a or not sent_b:
        raise HTTPException(status_code=400, detail="Vui lòng cung cấp 2 câu.")
        
    # Chạy inference trong threadpool để tránh block event loop, sử dụng cache
    result = await run_in_threadpool(cached_predict, sent_a, sent_b)
    return result

@app.post("/api/predict/batch")
async def predict_batch(file: UploadFile = File(...)):
    if not model or not tokenizer:
        raise HTTPException(status_code=503, detail="Mô hình chưa sẵn sàng.")
        
    if not file.filename.endswith(('.csv', '.txt')):
        raise HTTPException(status_code=400, detail="Chỉ hỗ trợ file .csv hoặc .txt")

    content = await file.read()
    text = content.decode('utf-8')
    
    def process_batch(text_data):
        # Kiểm tra xem file dùng tab hay phẩy
        delimiter = '\t' if '\t' in text_data else ','
        reader = csv.reader(StringIO(text_data), delimiter=delimiter)
        batch_results = []
        for idx, row in enumerate(reader):
            # Bỏ qua dòng trống
            if not row or len(row) < 2:
                continue
            
            sent_a = row[0].strip()
            sent_b = row[1].strip()
            if sent_a and sent_b:
                pred = cached_predict(sent_a, sent_b)
                batch_results.append({
                    "id": idx + 1,
                    "sentence_a": sent_a,
                    "sentence_b": sent_b,
                    "is_next_prob": pred["is_next_prob"],
                    "not_next_prob": pred["not_next_prob"]
                })
        return batch_results

    results = await run_in_threadpool(process_batch, text)
    
    if not results:
        raise HTTPException(status_code=400, detail="Không tìm thấy cặp câu nào hợp lệ trong file. Vui lòng kiểm tra lại định dạng (mỗi dòng phải chứa 2 câu ngăn cách bằng dấu phẩy hoặc tab).")
    
    return {"total": len(results), "results": results}

if __name__ == "__main__":
    import uvicorn
    uvicorn.run("api:app", host="127.0.0.1", port=8000, reload=True)
