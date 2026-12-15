# Hướng Dẫn Đóng Gói & Chạy Dự Án (Local)

Để gửi project này cho người khác (giáo viên, bạn bè) chạy thử trên máy của họ một cách trơn tru nhất, hãy làm theo hướng dẫn sau.

---

## PHẦN 1: DÀNH CHO BẠN (CÁCH ĐÓNG GÓI - ZIP FILE)

Để tránh file quá nặng và gây lỗi môi trường, bạn **KHÔNG NÊN** nén (zip) toàn bộ thư mục một cách bừa bãi. Hãy chỉ chọn và nén các thành phần cốt lõi sau:

**1. Code chạy chính:**
- `06_a_App.py` (Giao diện)
- `06_b_Worker.py` (Quét nền)
- `run_all.bat` (Script khởi động nhanh)
- `requirements.txt` (Danh sách thư viện)

**2. Các file Mô hình (Bắt buộc phải có để dự đoán):**
- Thư mục `saved_model_layer2_distilbert/`
- Các file `.pkl`: `layer1_pa_model.pkl`, `layer2_label_encoder.pkl`, `tfidf_vectorizer.pkl`

**3. Khác (Tùy chọn):**
- `email_database.db`: Nếu muốn người nhận xem sẵn các mail bạn đã test. (Nếu xoá đi, hệ thống sẽ tự tạo lại một file DB trắng tinh mới).

❌ **TUYỆT ĐỐI BỎ QUA:**
- Thư mục môi trường ảo (`venv`, `env`, `.venv`) - Rất nặng và bị lỗi khi mang sang máy khác.
- Thư mục `__pycache__`
- Các thư mục chứa raw data (`data/`, `multiclassData/`) hoặc các file `.csv` khổng lồ nếu người nhận chỉ cần chạy test App chứ không cần Train lại model.

👉 Sau khi chọn xong, gom tất cả vào 1 file Zip (VD: `Email_Classification_Project.zip`).

---

## PHẦN 2: DÀNH CHO NGƯỜI NHẬN (CÁCH CHẠY APP)

Sau khi gửi file Zip cho người nhận, bạn hãy gửi kèm hướng dẫn này cho họ.

**Bước 1: Chuẩn bị**
- Đảm bảo máy tính đã cài đặt Python (Nên dùng bản 3.9 đến 3.11).

**Bước 2: Cài đặt thư viện (Chỉ làm lần đầu)**
- Giải nén file Zip.
- Mở Command Prompt (cmd) ngay tại thư mục vừa giải nén.
- Chạy lệnh sau để cài đặt toàn bộ môi trường:
```bash
pip install -r requirements.txt
```

**Bước 3: Khởi động hệ thống cực nhanh**
- Nhấp đúp chuột (Double-click) vào file **`run_all.bat`**.
- File này sẽ tự động làm 2 việc:
  1. Bật cửa sổ Command Line thứ nhất để chạy `Worker` (chờ kéo mail).
  2. Bật cửa sổ Command Line thứ hai để mở giao diện `Streamlit` trên trình duyệt web.

**Bước 4: Cấu hình Đăng nhập**
- Lần đầu tiên mở web (thường ở link `http://localhost:8501`), giao diện sẽ yêu cầu nhập cấu hình.
- Điền các thông tin:
  - **Tài khoản Gmail**
  - **Mật khẩu ứng dụng (App Password)** (Nếu không biết lấy App Password, vui lòng tra Google "Cách tạo mật khẩu ứng dụng Gmail").
  - **Telegram Chat ID** (Tùy chọn)
- Bấm **"Lưu Cấu Hình & Bắt Đầu"**. Worker sẽ lập tức nhận lệnh và quét mail. Giao diện Inbox sẽ hiện ra.
