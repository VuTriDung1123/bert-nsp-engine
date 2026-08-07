<div align="center">
  <h1>🧠 BERT Next Sentence Prediction (NSP) Engine</h1>
  <p><b>Hệ thống Trí tuệ Nhân tạo Phân tích Ngữ cảnh & Logic Tiếng Việt</b></p>
  <p> ĐÂY LÀ CHỈ ĐỒ ÁN CÁ NHÂN, NẾU CÓ LÀ SAI SÓT THÌ THÔNG CẢM ;-; <p> 
  <p>
    <img src="https://img.shields.io/badge/Python-3.8+-blue.svg" alt="Python">
    <img src="https://img.shields.io/badge/PyTorch-2.0+-EE4C2C.svg" alt="PyTorch">
    <img src="https://img.shields.io/badge/FastAPI-0.100+-009688.svg" alt="FastAPI">
    <img src="https://img.shields.io/badge/React-18.0+-61DAFB.svg" alt="React">
  </p>
</div>

---

## 📖 1. Giới thiệu chung (Introduction)

Trong lĩnh vực Xử lý Ngôn ngữ Tự nhiên (NLP), **Next Sentence Prediction (NSP)** là một trong những bài toán cốt lõi giúp máy tính "hiểu" được tính mạch lạc và mối liên kết nhân quả giữa các câu văn. 

Dự án này triển khai một mô hình AI dựa trên kiến trúc **Transformer (BERT Multilingual)** đã được Fine-tune chuyên sâu cho Tiếng Việt. Cụ thể, khi nhận đầu vào là 2 câu (Câu A và Câu B), hệ thống sẽ tính toán và trả về xác suất phần trăm (Probability) xem Câu B có phải là sự tiếp nối hợp logic của Câu A trong cùng một đoạn văn hay không.

Không chỉ dừng lại ở thuật toán, dự án đã được nâng cấp thành một **Sản phẩm Web Full-stack (Enterprise-grade)** với Frontend React UI cực kỳ hiện đại và Backend FastAPI hiệu năng cao, sẵn sàng tích hợp vào các hệ thống Chatbot, phân tích tài liệu, hoặc kiểm tra tính logic của văn bản quy mô lớn.

---

## ✨ 2. Các Tính năng Nổi bật (Key Features)

### 🤖 Về mặt Trí tuệ Nhân tạo (AI & NLP)
- **Tự động sinh tập dữ liệu (Data Pipeline)**: Mã nguồn hỗ trợ tự động đọc file text thô, tách câu, và ghép cặp (50% câu đúng, 50% câu sai) để làm dữ liệu huấn luyện.
- **Xử lý Tokenization Chuẩn**: Sử dụng `BertTokenizer` gắn thẻ đặc biệt `[CLS]`, `[SEP]`, kết hợp Attention Mask và Padding động (`max_length=128`).
- **Tối ưu hóa Hàm Mất mát**: Sử dụng Binary Cross-Entropy (BCE) và thuật toán tối ưu `AdamW` chuyên dụng cho kiến trúc Transformer.

### ⚡ Về mặt Backend (FastAPI)
- **Hiệu năng Caching Cực cao**: Tích hợp `@lru_cache`, lưu trữ kết quả của 10.000 cặp câu gần nhất vào RAM. Trả kết quả tức thì (0ms) cho các câu hỏi trùng lặp mà không cần gọi lại GPU/CPU.
- **Async ThreadPool Processing**: Tách riêng tác vụ xử lý AI nặng nề vào các luồng ngầm (background threads) bằng `run_in_threadpool`, giúp Server FastAPI không bao giờ bị "đơ" hay nghẽn cổ chai khi có hàng trăm request cùng lúc.
- **Xử lý Hàng loạt (Batch Processing)**: Cung cấp API chuyên biệt để đọc file `.csv` hoặc `.txt`, tự động phân tích hàng trăm cặp câu trong một lần chạy. Hỗ trợ nhận diện dấu phẩy (`,`) và dấu Tab (`\t`). Cảnh báo lỗi thông minh nếu file sai định dạng.

### 🎨 Về mặt Frontend (React Dashboard)
- **Thiết kế Sang trọng**: Giao diện thiết kế theo triết lý **Dark Mode** & **Glassmorphism** (Hiệu ứng kính mờ), kết hợp với bộ icon `lucide-react`.
- **Quản lý Lịch sử Tự động**: Lưu trữ lịch sử dự đoán của người dùng thông qua `localStorage` trên trình duyệt.
- **Hệ thống Tabs Trực quan**: Tách biệt rõ ràng tính năng *Phân tích Đơn* (Single Prediction) và *Phân tích Hàng loạt* (Batch Prediction).
- **Kéo Thả File & Biểu đồ Analytics**: Giao diện Upload File chuyên nghiệp. Sau khi AI chấm điểm, ứng dụng sẽ vẽ **Biểu đồ Tròn (Pie Chart)** bằng `recharts` để thống kê trực quan tỉ lệ Logic/Rác.
- **Xuất Báo cáo (Export Data)**: Cho phép xuất toàn bộ kết quả phân tích AI ra file `.csv` để mở bằng Excel chỉ với một cú click chuột.

---

## 🛠️ 3. Công nghệ Sử dụng (Tech Stack)

| Lớp (Layer) | Công nghệ / Thư viện | Vai trò |
| :--- | :--- | :--- |
| **Mô hình AI** | `PyTorch`, `Transformers` (Hugging Face) | Xây dựng kiến trúc Deep Learning, Tokenizer và Fine-tuning BERT. |
| **Backend API** | `FastAPI`, `Uvicorn`, `python-multipart` | Cung cấp Web Server tốc độ cao, xử lý luồng Async và Upload file. |
| **Frontend Web** | `React`, `Vite`, `Vanilla CSS` | Dựng Giao diện Dashboard tương tác người dùng (SPA). |
| **Data Viz** | `recharts`, `lucide-react` | Vẽ biểu đồ thống kê dữ liệu và cung cấp kho Icon chuẩn mực. |

---

## 📂 4. Cấu trúc Thư mục Dự án

```text
bert-nsp-engine/
├── data/                         # Thư mục chứa tập dữ liệu văn bản thô (txt, csv) để train.
├── models/
│   └── bert-nsp-vi-v1/           # Thư mục chứa trọng số mô hình BERT sau khi huấn luyện xong.
├── src/                          # MÃ NGUỒN CỐT LÕI (AI & BACKEND)
│   ├── api.py                    # Server FastAPI (CORS, ThreadPool, Caching, Batch Endpoints).
│   ├── data_loader_vi.py         # Kịch bản tự động xử lý chuỗi, chia câu và gán nhãn 0/1.
│   ├── train_vi.py               # Vòng lặp huấn luyện AI (Tính toán Loss, Gradient, AdamW).
│   ├── evaluate_vi.py            # Hàm đánh giá hiệu suất mô hình (Precision, Recall, F1).
│   └── predict_vi.py             # Script kiểm thử mô hình trên Terminal bằng tay.
├── web-ui/                       # MÃ NGUỒN GIAO DIỆN (FRONTEND)
│   ├── package.json              # Khai báo thư viện React (recharts, lucide-react).
│   └── src/
│       ├── App.jsx               # Logic điều phối giao diện chính (Tabs, File Upload, Chart).
│       ├── index.css             # Mã CSS cấu hình giao diện Glassmorphism.
│       └── main.jsx              # Điểm nạp (Entry point) của React Vite.
├── requirements.txt              # Danh sách thư viện Python cần cài đặt.
├── sample_data.csv               # File mẫu dùng để test tính năng Phân tích Hàng loạt.
└── README.md                     # Tài liệu hướng dẫn sử dụng (File bạn đang đọc).
```

---

## 🚀 5. Hướng dẫn Cài đặt (Installation Guide)

### Yêu cầu tiên quyết
- Máy tính đã cài đặt **Python** (phiên bản 3.8 trở lên).
- Đã cài đặt **Node.js** và **npm** (để chạy Frontend).

### Bước 1: Khởi tạo môi trường Python (Backend)
Mở Terminal (Command Prompt hoặc PowerShell) tại thư mục gốc của dự án:
```powershell
# 1. Tạo môi trường ảo (Virtual Environment)
python -m venv venv

# 2. Kích hoạt môi trường (Windows)
# Lưu ý: Nếu gặp lỗi Execution Policy, hãy chạy lệnh: Set-ExecutionPolicy -ExecutionPolicy Bypass -Scope Process
.\venv\Scripts\activate

# (Dành cho MacOS/Linux)
# source venv/bin/activate

# 3. Cài đặt toàn bộ thư viện yêu cầu
pip install -r requirements.txt
```

### Bước 2: Cài đặt môi trường React (Frontend)
Mở một cửa sổ Terminal khác:
```powershell
# 1. Di chuyển vào thư mục web-ui
cd web-ui

# 2. Cài đặt các gói thư viện Node.js
npm install
```

---

## 💻 6. Hướng dẫn Khởi chạy và Sử dụng

### A. Huấn luyện Mô hình AI (Training) - Tùy chọn
Nếu bạn chỉ muốn dùng web thì có thể bỏ qua bước này (giả định thư mục `models/` đã có dữ liệu). Nếu bạn muốn tự huấn luyện AI trên tập dữ liệu của riêng bạn:
```powershell
# Hãy đảm bảo bạn đang ở môi trường ảo (venv) và đứng ở thư mục gốc
python src/train_vi.py
```
Sau khi Train xong, bạn có thể chạy file đánh giá để xem chỉ số F1-Score:
```powershell
python src/evaluate_vi.py
```

### B. Khởi chạy Ứng dụng Web
Để hệ thống hoạt động, bạn cần **chạy song song Backend và Frontend**.

**Terminal 1: Khởi chạy Backend (FastAPI)**
```powershell
.\venv\Scripts\activate
uvicorn src.api:app --reload
```
👉 Server sẽ khởi động tại `http://127.0.0.1:8000`.

**Terminal 2: Khởi chạy Frontend (React)**
```powershell
cd web-ui
npm run dev
```
👉 Truy cập vào giao diện tại `http://localhost:5173`.

### C. Cách test Tính năng Hàng loạt (Batch Upload)
1. Trên giao diện Web, chọn Tab **"Phân tích Hàng loạt"**.
2. Bấm vào khu vực tải file và chọn file **`sample_data.csv`** nằm sẵn ở thư mục gốc của dự án.
3. Bấm **Bắt đầu xử lý ⚡**.
4. Biểu đồ thống kê và Bảng chi tiết sẽ hiện ra. Bạn có thể bấm nút **"Tải về CSV"** để lấy kết quả.

---

## 📐 7. Cơ sở Toán học & Kiến trúc Thuật toán

### 7.1. Định dạng Đầu vào (Tokenization)
Khi nhận 2 câu A và B, mô hình sẽ gắn thẻ như sau:
`[CLS] Câu A [SEP] Câu B [SEP] [PAD] [PAD] ...`
- Chiều dài tối đa (Max Length) được giới hạn ở `128 tokens` để cân bằng giữa tốc độ và độ chính xác.
- Vectơ nhúng (Embedding Vector) ở vị trí của token `[CLS]` sẽ được dùng để đại diện cho toàn bộ ngữ nghĩa của cả 2 câu cộng lại.

### 7.2. Hàm Mục Tiêu (Loss Function)
Vì đây là bài toán phân loại nhị phân (0 - Không liên quan, 1 - Hợp logic), dự án sử dụng hàm **Binary Cross-Entropy (BCE)**:
$$L = - \frac{1}{N} \sum_{i=1}^{N} [y_i \log(\hat{y}_i) + (1 - y_i) \log(1 - \hat{y}_i)]$$
Trong đó $y_i$ là nhãn thực tế từ Data Pipeline và $\hat{y}_i$ là xác suất dự đoán của mô hình.

---

## 🤝 8. Đóng góp & Phát triển

Dự án này là mã nguồn mở. Các hướng phát triển trong tương lai có thể bao gồm:
1. Nâng cấp bộ nhớ Cache từ RAM cục bộ sang hệ thống **Redis Cluster**.
2. Thay thế `run_in_threadpool` bằng hệ thống Queue chuyên nghiệp như **Celery** để xử lý các file CSV khổng lồ (hàng trăm MB).
3. Đổi lõi kiến trúc sang `XLM-RoBERTa` để tăng cường khả năng đọc hiểu ngữ cảnh phức tạp hơn.

Nếu bạn gặp bất kỳ vấn đề gì trong quá trình cài đặt, hãy tạo một *Issue* hoặc *Pull Request* nhé! Chúc bạn có những trải nghiệm tuyệt vời với BERT NSP Engine! 🎉
