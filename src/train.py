import os
import json
import torch
from torch.utils.data import Dataset, DataLoader
from transformers import BertTokenizer, BertForNextSentencePrediction
from torch.optim import AdamW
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


def train_model():
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Đang sử dụng thiết bị tính toán: {device}")

    # Thư mục lưu mô hình
    save_path = os.path.join("..", "models", "bert-nsp-v1")

    # LOGIC LOAD CHECKPOINT: Kiểm tra xem có mô hình train dở không
    if os.path.exists(save_path) and os.listdir(save_path):
        print(f"Phát hiện bản lưu trước đó tại '{save_path}'. Đang load để học tiếp...")
        tokenizer = BertTokenizer.from_pretrained(save_path)
        model = BertForNextSentencePrediction.from_pretrained(save_path)
    else:
        print("Không tìm thấy checkpoint cũ. Đang tải mô hình BERT gốc từ đầu...")
        tokenizer = BertTokenizer.from_pretrained("bert-base-uncased")
        model = BertForNextSentencePrediction.from_pretrained("bert-base-uncased")

    model.to(device)

    batch_size = 16
    optimizer = AdamW(model.parameters(), lr=2e-5)

    processed_dir = os.path.join("..", "data", "processed")
    chunk_files = [f for f in os.listdir(processed_dir) if f.endswith(".jsonl")]

    if not chunk_files:
        print("Không tìm thấy file dữ liệu nào.")
        return

    first_chunk = os.path.join(processed_dir, chunk_files[0])
    print(f"\nBắt đầu huấn luyện trên file: {chunk_files[0]}")

    dataset = NSPChunkDataset(first_chunk, tokenizer)
    dataloader = DataLoader(dataset, batch_size=batch_size, shuffle=True)

    model.train()
    total_loss = 0
    progress_bar = tqdm(dataloader, desc="Training")

    # LOGIC BẮT SỰ KIỆN CTRL + C
    try:
        for batch in progress_bar:
            input_ids = batch["input_ids"].to(device)
            attention_mask = batch["attention_mask"].to(device)
            token_type_ids = batch["token_type_ids"].to(device)
            labels = batch["labels"].to(device)

            optimizer.zero_grad()

            outputs = model(
                input_ids=input_ids,
                attention_mask=attention_mask,
                token_type_ids=token_type_ids,
                labels=labels,
            )

            loss = outputs.loss
            loss.backward()
            optimizer.step()

            total_loss += loss.item()
            progress_bar.set_postfix({"loss": loss.item()})

        avg_loss = total_loss / len(dataloader)
        print(
            f"\nHoàn tất huấn luyện file {chunk_files[0]}! Loss trung bình: {avg_loss:.4f}"
        )

        # Lưu lại khi hoàn thành trọn vẹn
        os.makedirs(save_path, exist_ok=True)
        model.save_pretrained(save_path)
        tokenizer.save_pretrained(save_path)
        print(f"Đã lưu mô hình hoàn chỉnh tại: {save_path}")

    except KeyboardInterrupt:
        # Chạy vào đây nếu bạn bấm Ctrl + C
        print("\n\n[CẢNH BÁO] Hệ thống nhận được lệnh dừng đột ngột (Ctrl + C)!")
        print(
            "Đang tiến hành lưu lại trọng số hiện tại (Checkpoint) để không mất dữ liệu..."
        )

        os.makedirs(save_path, exist_ok=True)
        model.save_pretrained(save_path)
        tokenizer.save_pretrained(save_path)

        print(
            f"Đã lưu thành công tại: {save_path}. Lần sau chạy 'python train.py', mô hình sẽ tự động load từ đây để học tiếp."
        )


if __name__ == "__main__":
    train_model()
