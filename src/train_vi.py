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

    save_path = os.path.join("..", "models", "bert-nsp-vi-v1")
    state_file = os.path.join(save_path, "training_state.json")

    # Đọc danh sách các chunk đã hoàn thành (nếu có)
    completed_chunks = []
    if os.path.exists(state_file):
        with open(state_file, "r") as f:
            state_data = json.load(f)
            completed_chunks = state_data.get("completed_chunks", [])
            print(
                f"Đã đọc sổ tay: Phát hiện {len(completed_chunks)} file chunk đã học xong từ trước."
            )

    if os.path.exists(save_path) and [
        f
        for f in os.listdir(save_path)
        if f.endswith(".bin") or f.endswith(".safetensors")
    ]:
        print("Đang load trọng số (Checkpoint) Tiếng Việt cũ...")
        tokenizer = BertTokenizer.from_pretrained(save_path)
        model = BertForNextSentencePrediction.from_pretrained(save_path)
    else:
        print("Đang tải mô hình Multilingual BERT gốc...")
        model_name = "bert-base-multilingual-cased"
        tokenizer = BertTokenizer.from_pretrained(model_name)
        model = BertForNextSentencePrediction.from_pretrained(model_name)

    model.to(device)
    optimizer = AdamW(model.parameters(), lr=2e-5)

    processed_dir = os.path.join("..", "data", "processed_vi")
    chunk_files = sorted([f for f in os.listdir(processed_dir) if f.endswith(".jsonl")])

    if not chunk_files:
        print("Không tìm thấy file data.")
        return

    num_chunks_to_train = min(10, len(chunk_files))
    target_chunks = chunk_files[:num_chunks_to_train]

    model.train()

    try:
        for idx, chunk_file in enumerate(target_chunks, 1):
            # LOGIC BỎ QUA CÁC CHUNK ĐÃ HỌC
            if chunk_file in completed_chunks:
                print(f"\n[BỎ QUA] File {chunk_file} đã được học xong từ lần trước.")
                continue

            print(f"\n[{idx}/{num_chunks_to_train}] Đang huấn luyện file: {chunk_file}")
            chunk_path = os.path.join(processed_dir, chunk_file)

            dataset = NSPChunkDataset(chunk_path, tokenizer)
            dataloader = DataLoader(dataset, batch_size=16, shuffle=True)

            total_loss = 0
            progress_bar = tqdm(dataloader, desc=f"Training {chunk_file}")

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

            print(
                f"Hoàn tất file {chunk_file}! Loss trung bình: {total_loss / len(dataloader):.4f}"
            )

            # Lưu Mô hình
            os.makedirs(save_path, exist_ok=True)
            model.save_pretrained(save_path)
            tokenizer.save_pretrained(save_path)

            # Cập nhật vào sổ tay là đã học xong chunk này
            completed_chunks.append(chunk_file)
            with open(state_file, "w") as f:
                json.dump({"completed_chunks": completed_chunks}, f)

            print(
                f"-> Đã ghi sổ và lưu Checkpoint thành công. Chuyển sang chunk tiếp theo..."
            )

    except KeyboardInterrupt:
        print("\n[LƯU Ý] Đã nhận lệnh dừng đột ngột (Ctrl + C).")
        print(
            "Mô hình sẽ bảo lưu toàn bộ tiến độ của các chunk ĐÃ HOÀN THÀNH 100%. Lần sau chạy sẽ tự động bỏ qua chúng."
        )


if __name__ == "__main__":
    train_model()
