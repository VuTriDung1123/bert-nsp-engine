import os
import json
import torch
from torch.utils.data import Dataset, DataLoader
from transformers import BertTokenizer, BertForNextSentencePrediction
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    confusion_matrix,
)
from tqdm import tqdm


# Đưa class Dataset vào để file này có thể chạy độc lập
class NSPChunkDataset(Dataset):
    def __init__(self, chunk_file, tokenizer, max_length=128):
        self.tokenizer = tokenizer
        self.max_length = max_length
        self.data = []

        with open(chunk_file, "r", encoding="utf-8") as f:
            for line in f:
                self.data.append(json.loads(line))

    def __len__(self):
        return len(self.data)

    def __getitem__(self, idx):
        item = self.data[idx]
        encoding = self.tokenizer(
            item["sentence_a"],
            item["sentence_b"],
            return_tensors="pt",
            max_length=self.max_length,
            padding="max_length",
            truncation=True,
        )
        return {
            "input_ids": encoding["input_ids"].flatten(),
            "attention_mask": encoding["attention_mask"].flatten(),
            "token_type_ids": encoding["token_type_ids"].flatten(),
            "labels": torch.tensor(item["label"], dtype=torch.long),
        }


def evaluate_model():
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model_path = os.path.join("..", "models", "bert-nsp-v1")

    if not os.path.exists(model_path):
        print("Lỗi: Không tìm thấy mô hình. Hãy chắc chắn bạn đã train xong.")
        return

    print(f"Đang thiết lập đánh giá trên {device.type.upper()}...")
    tokenizer = BertTokenizer.from_pretrained(model_path)
    model = BertForNextSentencePrediction.from_pretrained(model_path)
    model.to(device)

    # CHÚ Ý: Phải chuyển mô hình sang chế độ eval() để khóa trọng số, không cho học thêm
    model.eval()

    processed_dir = os.path.join("..", "data", "processed")
    # Lấy danh sách các file chunk và sắp xếp theo tên
    chunk_files = sorted([f for f in os.listdir(processed_dir) if f.endswith(".jsonl")])

    if len(chunk_files) < 2:
        print("Lỗi: Không đủ file data. Cần ít nhất 2 file chunk (1 train, 1 test).")
        return

    # Lấy file chunk thứ 2 (chunk_002) làm tập Test (tập kiểm thử)
    test_file = os.path.join(processed_dir, chunk_files[1])
    print(f"Bắt đầu đánh giá độ chính xác trên tập dữ liệu LẠ: {chunk_files[1]}\n")

    dataset = NSPChunkDataset(test_file, tokenizer)

    # Để tiết kiệm thời gian chờ đợi, chúng ta sẽ test ngẫu nhiên trên 2000 cặp câu thay vì 50.000
    subset_indices = range(min(2000, len(dataset)))
    test_subset = torch.utils.data.Subset(dataset, subset_indices)
    dataloader = DataLoader(test_subset, batch_size=16, shuffle=False)

    all_preds = []
    all_labels = []

    print("Đang chấm điểm các cặp câu (Inference)...")
    # Tắt hoàn toàn tính toán gradient (giảm 50% RAM và tăng gấp đôi tốc độ)
    with torch.no_grad():
        for batch in tqdm(dataloader, desc="Evaluating"):
            input_ids = batch["input_ids"].to(device)
            attention_mask = batch["attention_mask"].to(device)
            token_type_ids = batch["token_type_ids"].to(device)
            labels = batch["labels"].to(device)

            outputs = model(
                input_ids=input_ids,
                attention_mask=attention_mask,
                token_type_ids=token_type_ids,
            )

            # Lấy vị trí có xác suất cao nhất (0 = NotNext, 1 = IsNext)
            preds = torch.argmax(outputs.logits, dim=1)

            all_preds.extend(preds.cpu().numpy())
            all_labels.extend(labels.cpu().numpy())

    # --- TÍNH TOÁN CÁC CHỈ SỐ TOÁN HỌC ---
    acc = accuracy_score(all_labels, all_preds)
    prec = precision_score(all_labels, all_preds)
    rec = recall_score(all_labels, all_preds)
    f1 = f1_score(all_labels, all_preds)
    cm = confusion_matrix(all_labels, all_preds)

    # --- IN BÁO CÁO ---
    print("\n" + "=" * 50)
    print(" BÁO CÁO ĐÁNH GIÁ MÔ HÌNH (EVALUATION REPORT)")
    print("=" * 50)
    print(f"Số lượng mẫu test : {len(all_labels):,} cặp câu")
    print(f"Accuracy  (Độ chính xác tổng thể) : {acc * 100:.2f}%")
    print(f"Precision (Độ chuẩn xác khi đoán IsNext) : {prec * 100:.2f}%")
    print(f"Recall    (Khả năng bắt trúng IsNext)    : {rec * 100:.2f}%")
    print(f"F1-Score  (Điểm trung bình điều hòa)     : {f1 * 100:.2f}%")
    print("-" * 50)
    print("MA TRẬN NHẦM LẪN (CONFUSION MATRIX):")
    print(f" - AI đoán đúng NotNext (True Negative) : {cm[0][0]}")
    print(
        f" - AI bị ảo giác, đoán sai NotNext thành IsNext (False Positive): {cm[0][1]}"
    )
    print(f" - AI bỏ sót, đoán sai IsNext thành NotNext (False Negative) : {cm[1][0]}")
    print(f" - AI đoán đúng IsNext (True Positive)  : {cm[1][1]}")
    print("=" * 50)


if __name__ == "__main__":
    evaluate_model()
