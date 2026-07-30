import os
import json
import random
import nltk

nltk.download("punkt_tab", quiet=True)


def extract_text_from_json(item):
    """Hàm dò tìm nội dung văn bản bên trong object JSON"""
    if not isinstance(item, dict):
        return None
    # Các file JSON dataset thường dùng các từ khóa này để lưu nội dung bài báo
    for key in ["content", "text", "article", "body"]:
        if key in item and isinstance(item[key], str) and len(item[key]) > 100:
            return item[key]
    return None


def prepare_vn_data(input_file, output_folder, max_pairs_per_chunk=50000):
    os.makedirs(output_folder, exist_ok=True)
    print(f"Đang phân tích file JSON Tiếng Việt: {input_file}...")

    all_sentences = []
    current_chunk_data = []
    chunk_index = 1

    # BƯỚC 1: Đọc thông minh file JSON
    texts = []
    print("Đang nạp dữ liệu từ file 600MB (có thể mất vài phút)...")
    try:
        # Thử đọc theo kiểu JSON Array chuẩn (Ví dụ: [{"title": "..", "content": "..."}])
        with open(input_file, "r", encoding="utf-8") as f:
            data = json.load(f)
            if isinstance(data, list):
                for item in data:
                    text = extract_text_from_json(item)
                    if text:
                        texts.append(text)
    except json.JSONDecodeError:
        # Nếu lỗi, có thể file này là JSON Lines (mỗi dòng là 1 object JSON độc lập)
        print("Định dạng JSON Lines phát hiện. Đang đọc từng dòng...")
        with open(input_file, "r", encoding="utf-8") as f:
            for line in f:
                if line.strip():
                    item = json.loads(line)
                    text = extract_text_from_json(item)
                    if text:
                        texts.append(text)

    print(f"Đã trích xuất thành công {len(texts)} bài báo. Bắt đầu tạo cặp câu...")

    # BƯỚC 2: Quét trước 100.000 câu để làm kho trộn (NotNext)
    for text in texts:
        sents = nltk.sent_tokenize(text)
        all_sentences.extend(sents)
        if len(all_sentences) > 100000:
            break

    # BƯỚC 3: Sinh cặp nhãn và lưu ra file chunk
    for text in texts:
        sents = nltk.sent_tokenize(text)
        if len(sents) < 2:
            continue

        for i in range(len(sents) - 1):
            sentence_a = sents[i]

            if random.random() > 0.5:
                sentence_b = sents[i + 1]
                label = 1
            else:
                sentence_b = random.choice(all_sentences)
                label = 0

            current_chunk_data.append(
                {"sentence_a": sentence_a, "sentence_b": sentence_b, "label": label}
            )

            if len(current_chunk_data) >= max_pairs_per_chunk:
                save_chunk(current_chunk_data, output_folder, chunk_index)
                current_chunk_data = []
                chunk_index += 1

    if current_chunk_data:
        save_chunk(current_chunk_data, output_folder, chunk_index)
    print(
        f"Hoàn tất! Đã chia dữ liệu thành {chunk_index} file nhỏ trong '{output_folder}'."
    )


def save_chunk(data, output_folder, index):
    file_path = os.path.join(output_folder, f"chunk_vi_{index:03d}.jsonl")
    with open(file_path, "w", encoding="utf-8") as f:
        for item in data:
            f.write(json.dumps(item, ensure_ascii=False) + "\n")
    print(f"  -> Đã tạo: {file_path}")


if __name__ == "__main__":
    # Trỏ đến file 600MB của bạn
    INPUT_FILE = os.path.join("..", "data", "news_dataset.json")
    # Tạo thư mục output riêng biệt cho tiếng Việt
    OUTPUT_FOLDER = os.path.join("..", "data", "processed_vi")

    prepare_vn_data(INPUT_FILE, OUTPUT_FOLDER)
