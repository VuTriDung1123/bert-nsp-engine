import os
import torch
import gradio as gr
from transformers import BertTokenizer, BertForNextSentencePrediction

def load_model():
    # Trỏ tới thư mục chứa mô hình Tiếng Việt (Multilingual)
    model_path = os.path.join("..", "models", "bert-nsp-vi-v1")
    
    if not os.path.exists(model_path):
        return None, None

    tokenizer = BertTokenizer.from_pretrained(model_path)
    model = BertForNextSentencePrediction.from_pretrained(model_path)
    model.eval()
    return tokenizer, model

tokenizer, model = load_model()

def predict(sentence_a, sentence_b):
    if not model or not tokenizer:
        return "Lỗi: Không tìm thấy mô hình. Hãy kiểm tra lại thư mục models/bert-nsp-vi-v1."
    
    if not sentence_a.strip() or not sentence_b.strip():
        return "Vui lòng nhập cả hai câu."

    encoding = tokenizer(
        sentence_a, sentence_b, return_tensors="pt", truncation=True, max_length=128
    )

    with torch.no_grad():
        outputs = model(**encoding)
        logits = outputs.logits
        probs = torch.softmax(logits, dim=1).squeeze()

    prob_not_next = probs[0].item() * 100
    prob_is_next = probs[1].item() * 100

    return {
        "Hợp logic (IsNext)": prob_is_next / 100,
        "Không liên quan (NotNext)": prob_not_next / 100
    }

# Thiết kế giao diện Gradio
with gr.Blocks(title="BERT NSP Engine (Tiếng Việt)", theme=gr.themes.Soft()) as demo:
    gr.Markdown("# 🧠 Mô hình Next Sentence Prediction (Tiếng Việt)")
    gr.Markdown("Nhập vào 2 câu để AI đánh giá xem câu 2 có phải là sự tiếp nối hợp logic của câu 1 hay không.")
    
    with gr.Row():
        with gr.Column():
            sent_a = gr.Textbox(label="Câu 1 (Câu trước)", placeholder="Nhập câu thứ nhất vào đây...", lines=3)
            sent_b = gr.Textbox(label="Câu 2 (Câu sau)", placeholder="Nhập câu thứ hai vào đây...", lines=3)
            btn_predict = gr.Button("Dự đoán 🚀", variant="primary")
        
        with gr.Column():
            output_label = gr.Label(label="Kết quả dự đoán (Tỉ lệ %)")
            
    btn_predict.click(fn=predict, inputs=[sent_a, sent_b], outputs=output_label)
    
    gr.Examples(
        examples=[
            [
                "Cơn bão số 3 đổ bộ vào đất liền mang theo mưa lớn và gió giật mạnh.",
                "Nhiều cây xanh trên đường phố đã bị gãy đổ khiến giao thông ùn tắc."
            ],
            [
                "Cơn bão số 3 đổ bộ vào đất liền mang theo mưa lớn và gió giật mạnh.",
                "Món phở bò truyền thống của Việt Nam thường được ăn kèm với quẩy."
            ]
        ],
        inputs=[sent_a, sent_b]
    )

if __name__ == "__main__":
    if not model:
        print("Cảnh báo: Không tìm thấy mô hình. Giao diện vẫn sẽ chạy nhưng tính năng dự đoán sẽ báo lỗi.")
    print("Khởi động Web UI trên trình duyệt...")
    demo.launch(server_name="127.0.0.1", server_port=7860, share=False)
