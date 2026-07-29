import os
import torch
from transformers import BertTokenizer, BertForNextSentencePrediction


def load_model():
    # Trỏ tới thư mục chứa mô hình bạn vừa train xong
    model_path = os.path.join("..", "models", "bert-nsp-v1")

    if not os.path.exists(model_path):
        print("Lỗi: Không tìm thấy mô hình. Bạn đã train xong chưa?")
        return None, None

    print("Đang nạp mô hình từ bộ nhớ lên...")
    tokenizer = BertTokenizer.from_pretrained(model_path)
    model = BertForNextSentencePrediction.from_pretrained(model_path)

    # Chuyển mô hình sang chế độ đánh giá (không cập nhật trọng số nữa)
    model.eval()
    return tokenizer, model


def check_sentences(tokenizer, model, sentence_a, sentence_b):
    # Mã hóa 2 câu y hệt như lúc train
    encoding = tokenizer(
        sentence_a, sentence_b, return_tensors="pt", truncation=True, max_length=128
    )

    # Tắt tính toán gradient để tiết kiệm RAM và tăng tốc độ
    with torch.no_grad():
        outputs = model(**encoding)
        logits = outputs.logits

        # Dùng Softmax để chuyển đổi kết quả thô thành xác suất %
        probs = torch.softmax(logits, dim=1).squeeze()

    # Lưu ý: Theo file data_loader.py lúc trước chúng ta quy định:
    # Nhãn 0 là NotNext (Sai)
    # Nhãn 1 là IsNext (Đúng)
    prob_not_next = probs[0].item() * 100
    prob_is_next = probs[1].item() * 100

    print("\n" + "=" * 50)
    print(f"Câu 1: {sentence_a}")
    print(f"Câu 2: {sentence_b}")
    print("-" * 50)
    print(f"Đánh giá của AI:")
    print(f"  -> Xác suất nối tiếp nhau (IsNext)   : {prob_is_next:.2f}%")
    print(f"  -> Xác suất KHÔNG liên quan (NotNext): {prob_not_next:.2f}%")
    print("=" * 50)


if __name__ == "__main__":
    tokenizer, model = load_model()

    if model:
        # Trường hợp 1: Hai câu hợp logic
        check_sentences(
            tokenizer,
            model,
            sentence_a="The Apollo 11 spacecraft launched from the Kennedy Space Center.",
            sentence_b="It successfully landed on the moon a few days later.",
        )

        # Trường hợp 2: Hai câu không liên quan
        check_sentences(
            tokenizer,
            model,
            sentence_a="The Apollo 11 spacecraft launched from the Kennedy Space Center.",
            sentence_b="Making a chocolate cake requires flour, sugar, and cocoa powder.",
        )
