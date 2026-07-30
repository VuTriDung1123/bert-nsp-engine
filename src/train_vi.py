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
    print(f"Thiết bị: {device}")

    # Đổi tên thư mục lưu mô hình để không đè lên bản tiếng Anh
    save_path = os.path.join("..", "models", "bert-nsp-vi-v1")

    if os.path.exists(save_path) and os.listdir(save_path):
        print("Đang load Checkpoint Tiếng Việt cũ...")
        tokenizer = BertTokenizer.from_pretrained(save_path)
        model = BertForNextSentencePrediction.from_pretrained(save_path)
    else:
        print("Đang tải mô hình Multilingual BERT (hỗ trợ Tiếng Việt)...")
        # ĐÂY LÀ ĐIỂM KHÁC BIỆT CỐT LÕI MANG LẠI SỨC MẠNH ĐA NGỮ
        model_name = "bert-base-multilingual-cased"
        tokenizer = BertTokenizer.from_pretrained(model_name)
        model = BertForNextSentencePrediction.from_pretrained(model_name)

    model.to(device)
    optimizer = AdamW(model.parameters(), lr=2e-5)

    # Trỏ vào thư mục chứa dữ liệu tiếng Việt
    processed_dir = os.path.join("..", "data", "processed_vi")
    chunk_files = [f for f in os.listdir(processed_dir) if f.endswith(".jsonl")]

    if not chunk_files:
        print("Không tìm thấy file data. Hãy chạy data_loader_vi.py trước.")
        return

    first_chunk = os.path.join(processed_dir, chunk_files[0])
    print(f"\nHuấn luyện trên file: {chunk_files[0]}")

    dataset = NSPChunkDataset(first_chunk, tokenizer)
    dataloader = DataLoader(dataset, batch_size=16, shuffle=True)

    model.train()
    total_loss = 0
    progress_bar = tqdm(dataloader, desc="Training VI")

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

        print(f"\nHoàn tất! Loss: {total_loss / len(dataloader):.4f}")
        os.makedirs(save_path, exist_ok=True)
        model.save_pretrained(save_path)
        tokenizer.save_pretrained(save_path)

    except KeyboardInterrupt:
        print("\n[LƯU Ý] Đã dừng. Đang lưu Checkpoint...")
        os.makedirs(save_path, exist_ok=True)
        model.save_pretrained(save_path)
        tokenizer.save_pretrained(save_path)


if __name__ == "__main__":
    train_model()
