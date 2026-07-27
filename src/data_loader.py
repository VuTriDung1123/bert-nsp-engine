import os
import json
import random
import nltk

# Tải bộ quy tắc tách câu của NLTK (chỉ chạy lần đầu)
nltk.download("punkt_tab", quiet=True)


def prepare_nsp_data(input_file, output_folder, max_pairs_per_chunk=50000):
    """
    Đọc file text dung lượng lớn theo luồng (stream),
    tạo cặp câu NSP và chia nhỏ thành nhiều file gọn nhẹ.
    """
    if not os.path.exists(input_file):
        print(f"Lỗi: Không tìm thấy file {input_file}. Hãy chắc chắn đường dẫn đúng.")
        return

    os.makedirs(output_folder, exist_ok=True)
    print(f"Đang đọc file gốc: {input_file}...")

    all_sentences = []
    current_chunk_data = []
    chunk_index = 1

    # BƯỚC 1: Quét một vòng để lấy khoảng 100.000 câu làm kho chứa NotNext
    # (Chỉ lấy một lượng nhất định để không làm tràn RAM)
    with open(input_file, "r", encoding="utf-8") as f:
        for line in f:
            text = line.strip()
            if len(text) > 50 and not text.startswith("="):
                sents = nltk.sent_tokenize(text)
                all_sentences.extend(sents)
                if len(all_sentences) > 100000:
                    break

    print("Đã nạp xong bộ đệm câu ngẫu nhiên. Bắt đầu sinh nhãn và chia file...")

    # BƯỚC 2: Đọc file từng dòng để sinh cặp câu và lưu ra các file nhỏ
    with open(input_file, "r", encoding="utf-8") as f:
        for line in f:
            text = line.strip()

            # Bỏ qua dòng trống hoặc tiêu đề mục (đặc trưng của wikitext)
            if len(text) < 50 or text.startswith("="):
                continue

            sents = nltk.sent_tokenize(text)

            # Bỏ qua các đoạn quá ngắn không đủ để nối tiếp
            if len(sents) < 2:
                continue

            # Tạo cặp câu từ đoạn văn
            for i in range(len(sents) - 1):
                sentence_a = sents[i]

                # Trộn xác suất: 50% câu đúng (IsNext), 50% câu sai (NotNext)
                if random.random() > 0.5:
                    sentence_b = sents[i + 1]
                    label = 1
                else:
                    sentence_b = random.choice(all_sentences)
                    label = 0

                current_chunk_data.append(
                    {"sentence_a": sentence_a, "sentence_b": sentence_b, "label": label}
                )

                # Nếu đạt đủ số lượng của 1 chunk, tiến hành ghi ra file
                if len(current_chunk_data) >= max_pairs_per_chunk:
                    save_chunk(current_chunk_data, output_folder, chunk_index)
                    current_chunk_data = []  # Làm trống RAM ngay lập tức
                    chunk_index += 1

        # Ghi phần dữ liệu còn sót lại (nếu chưa đủ 50k nhưng file gốc đã hết)
        if current_chunk_data:
            save_chunk(current_chunk_data, output_folder, chunk_index)

    print(
        f"\nHoàn tất! Đã chia dữ liệu thành {chunk_index} file nhỏ trong thư mục '{output_folder}'."
    )


def save_chunk(data, output_folder, index):
    """Lưu dữ liệu ra file định dạng JSON Lines (.jsonl)."""
    file_path = os.path.join(output_folder, f"chunk_{index:03d}.jsonl")
    with open(file_path, "w", encoding="utf-8") as f:
        for item in data:
            # jsonl (JSON Lines) rất nhẹ vì mỗi dòng là một object độc lập
            f.write(json.dumps(item, ensure_ascii=False) + "\n")
    print(f"  -> Đã tạo thành công file: {file_path} ({len(data)} cặp câu)")


if __name__ == "__main__":
    # Thêm ".." để lùi ra thư mục cha, sau đó mới chui vào thư mục "data"
    INPUT_FILE = os.path.join("..", "data", "wiki.train.tokens")

    # Tương tự cho thư mục đầu ra
    OUTPUT_FOLDER = os.path.join("..", "data", "processed")

    # Bắt đầu chạy xử lý
    prepare_nsp_data(INPUT_FILE, OUTPUT_FOLDER, max_pairs_per_chunk=50000)
