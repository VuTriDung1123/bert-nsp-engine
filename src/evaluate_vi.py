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
    # Trỏ tới mô hình Tiếng Việt
    model_path = os.path.join("..", "models", "bert-nsp-vi-v1")

    if not os.path.exists(model_path):
        print("Lỗi: Không tìm thấy mô hình. Hãy chắc chắn bạn đã train xong.")
        return

    print(f"Đang thiết lập đánh giá trên {device.type.upper()}...")
    tokenizer = BertTokenizer.from_pretrained(model_path)
    model = BertForNextSentencePrediction.from_pretrained(model_path)
    model.to(device)
    model.eval()

    # Trỏ tới thư mục chứa dữ liệu Tiếng Việt
    processed_dir = os.path.join("..", "data", "processed_vi")
    chunk_files = sorted([f for f in os.listdir(processed_dir) if f.endswith(".jsonl")])

    if len(chunk_files) < 2:
        print(
            "Lỗi: Không đủ file data Tiếng Việt. Cần ít nhất 2 file chunk (1 train, 1 test)."
        )
        return

    # Lấy file chunk thứ 2 làm tập test
    test_file = os.path.join(processed_dir, chunk_files[1])
    print(f"Bắt đầu đánh giá độ chính xác trên tập dữ liệu LẠ: {chunk_files[1]}\n")

    dataset = NSPChunkDataset(test_file, tokenizer)

    # Test trên 2000 mẫu để tiết kiệm thời gian
    subset_indices = range(min(2000, len(dataset)))
    test_subset = torch.utils.data.Subset(dataset, subset_indices)
    dataloader = DataLoader(test_subset, batch_size=16, shuffle=False)

    all_preds = []
    all_labels = []

    print("Đang chấm điểm các cặp câu Tiếng Việt (Inference)...")
    with torch.no_grad():
        for batch in tqdm(dataloader, desc="Evaluating VI"):
            input_ids = batch["input_ids"].to(device)
            attention_mask = batch["attention_mask"].to(device)
            token_type_ids = batch["token_type_ids"].to(device)
            labels = batch["labels"].to(device)

            outputs = model(
                input_ids=input_ids,
                attention_mask=attention_mask,
                token_type_ids=token_type_ids,
            )

            preds = torch.argmax(outputs.logits, dim=1)

            all_preds.extend(preds.cpu().numpy())
            all_labels.extend(labels.cpu().numpy())

    acc = accuracy_score(all_labels, all_preds)
    prec = precision_score(all_labels, all_preds)
    rec = recall_score(all_labels, all_preds)
    f1 = f1_score(all_labels, all_preds)
    cm = confusion_matrix(all_labels, all_preds)

    print("\n" + "=" * 55)
    print(" BÁO CÁO ĐÁNH GIÁ MÔ HÌNH TIẾNG VIỆT (EVALUATION REPORT)")
    print("=" * 55)
    print(f"Số lượng mẫu test : {len(all_labels):,} cặp câu")
    print(f"Accuracy  (Độ chính xác)         : {acc * 100:.2f}%")
    print(f"Precision (Độ chuẩn xác IsNext)  : {prec * 100:.2f}%")
    print(f"Recall    (Khả năng bắt IsNext)  : {rec * 100:.2f}%")
    print(f"F1-Score  (Trung bình điều hòa)  : {f1 * 100:.2f}%")
    print("-" * 55)
    print("MA TRẬN NHẦM LẪN (CONFUSION MATRIX):")
    print(f" - AI đoán đúng NotNext (True Negative) : {cm[0][0]}")
    print(f" - Bị ảo giác, đoán sai thành IsNext    : {cm[0][1]}")
    print(f" - Bỏ sót, đoán sai thành NotNext       : {cm[1][0]}")
    print(f" - AI đoán đúng IsNext (True Positive)  : {cm[1][1]}")
    print("=" * 55)


if __name__ == "__main__":
    evaluate_model()
