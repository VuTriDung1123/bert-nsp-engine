import os
import torch
from transformers import BertTokenizer, BertForNextSentencePrediction


def load_model():
    # Trỏ tới thư mục chứa mô hình Tiếng Việt (Multilingual)
    model_path = os.path.join("..", "models", "bert-nsp-vi-v1")

    if not os.path.exists(model_path):
        print("Lỗi: Không tìm thấy mô hình. Bạn đã chạy train_vi.py xong chưa?")
        return None, None

    print("Đang nạp bộ não AI Tiếng Việt lên bộ nhớ...")
    tokenizer = BertTokenizer.from_pretrained(model_path)
    model = BertForNextSentencePrediction.from_pretrained(model_path)

    model.eval()
    return tokenizer, model


def check_sentences(tokenizer, model, sentence_a, sentence_b):
    encoding = tokenizer(
        sentence_a, sentence_b, return_tensors="pt", truncation=True, max_length=128
    )

    with torch.no_grad():
        outputs = model(**encoding)
        logits = outputs.logits
        probs = torch.softmax(logits, dim=1).squeeze()

    prob_not_next = probs[0].item() * 100
    prob_is_next = probs[1].item() * 100

    print("\n" + "=" * 60)
    print(f"Câu 1: {sentence_a}")
    print(f"Câu 2: {sentence_b}")
    print("-" * 60)
    print(f"Đánh giá của AI:")
    print(f"  -> Mức độ hợp lý ngữ cảnh (IsNext)   : {prob_is_next:.2f}%")
    print(f"  -> Mức độ KHÔNG liên quan (NotNext)  : {prob_not_next:.2f}%")
    print("=" * 60)


if __name__ == "__main__":
    tokenizer, model = load_model()

    if model:
        # Trường hợp 1: Hai câu có tính nhân quả, hợp logic
        check_sentences(
            tokenizer,
            model,
            sentence_a="Cơn bão số 3 đổ bộ vào đất liền mang theo mưa lớn và gió giật mạnh.",
            sentence_b="Nhiều cây xanh trên đường phố đã bị gãy đổ khiến giao thông ùn tắc.",
        )

        # Trường hợp 2: Hai câu không liên quan
        check_sentences(
            tokenizer,
            model,
            sentence_a="Cơn bão số 3 đổ bộ vào đất liền mang theo mưa lớn và gió giật mạnh.",
            sentence_b="Món phở bò truyền thống của Việt Nam thường được ăn kèm với quẩy.",
        )
