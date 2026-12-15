# TÓM TẮT DỰ ÁN: HỆ THỐNG PHÂN LOẠI EMAIL 2 LỚP (CASCADE V6 PURE)

---

## CHƯƠNG 1: TỔNG QUAN VÀ MÔ TẢ BÀI TOÁN

### 1.1. Bối cảnh
Trong thời đại AI tạo sinh, các email lừa đảo (Phishing), thư rác (Spam) hay tấn công lừa đảo mục tiêu (Spear-phishing) ngày càng tinh vi. Các mô hình Machine Learning truyền thống dựa trên từ khóa không còn đủ sức chống đỡ những email mô phỏng hoàn hảo văn phong công việc. Việc ứng dụng Deep Learning là tất yếu, nhưng Deep Learning lại tiêu tốn quá nhiều tài nguyên nếu chạy trên 100% lượng email đổ về.

### 1.2. Mục tiêu dự án
Xây dựng một hệ thống phân loại Email thông minh với triết lý **"Bảo vệ 2 lớp, Tiện ích trọn vẹn"**.
Hệ thống chia làm 2 nhánh nối tiếp:
- **Nhánh 1 (Security - Bảo vệ):** Nhiệm vụ rà quét độc hại. Tối ưu hóa **Tốc độ** và kiểm soát chặt **False Positive Rate (FPR < 3%)** để tránh đưa nhầm thư công việc quan trọng vào hòm thư rác.
- **Nhánh 2 (Routing - Phân loại):** Nhận các email "sạch" từ Nhánh 1, tiến hành dán nhãn các Tab (Promotions, Social Media, Updates) để tăng tiện ích cho người dùng.

---

## CHƯƠNG 2: THU THẬP VÀ TIỀN XỬ LÝ DỮ LIỆU

### 2.1. Thách thức Dữ liệu và Phương pháp Chia tách Tập dữ liệu
Các bộ dữ liệu hàn lâm nổi tiếng như Enron hay SpamAssassin (SA) đã quá cũ (hơn 20 năm), không chứa các mẫu mã độc/link lừa đảo hiện đại. Tuy nhiên, chúng lại chứa kho tàng ngữ vựng "công việc" cực kỳ chuẩn mực.
Để khắc phục mà không làm sai lệch luồng xử lý, hệ thống rẽ nhánh dữ liệu cho 2 lớp hoàn toàn khác biệt:
- **Tập Dữ Liệu Layer 1 (Bảo vệ cơ bản):** Sử dụng Enron (Ham) + SpamAssassin (Spam) + **Các email Ham hiện đại (Nhanh2_Wild, Multiclass Graymail)**.
  - *Mục đích:* Dạy L1 biết mặt Spam cổ điển, ĐỒNG THỜI dạy L1 làm quen với email công việc/marketing hiện đại để **tuyệt đối không nhận diện nhầm Ham thành Spam**. Hoàn toàn không đưa AI-Gen/Phishing vào L1 để tránh làm mô hình truyền thống bị "loạn".
- **Tập Dữ Liệu Layer 2 (The Ultimate Master Dataset):** Kế thừa dữ liệu L1 và nạp bổ sung toàn bộ Phishing V2, AI-Generated Spam, Nigerian Fraud. Đặc biệt, trích xuất "Vùng xám" (Hard Negatives) từ Layer 1 đem vào nhân bản (Oversampling) để dạy L2 xử lý lừa đảo tinh vi.
### 2.2. Tiền xử lý dữ liệu (Preprocessing)
Do hệ thống có 2 lớp mô hình sử dụng công nghệ khác nhau (Truyền thống vs Deep Learning), luồng dữ liệu cũng được xử lý tách biệt:
- **Luồng xử lý cho Layer 1 (Truyền thống - SVM):** Tạo cột `clean_text`.
  - Sử dụng Regex xóa bỏ toàn bộ thẻ HTML.
  - Mã hóa (Mask) các đường link thành từ khóa `httplink`.
  - Mã hóa các số liệu, năm tháng thành `numtoken`, `yeartoken`.
  - Chuẩn hóa text về chữ thường, loại bỏ dấu câu (Punctuation).
- **Luồng xử lý cho Layer 2 (Deep Learning - DistilBERT):** Giữ nguyên `raw_text` (văn bản thô).
  - Vì Transformer/BERT sử dụng cơ chế Attention, việc giữ nguyên văn bản thô giúp mô hình học được văn cảnh, sắc thái biểu cảm, và cấu trúc câu (vốn là điểm đặc trưng của AI-gen phishing).

---

## CHƯƠNG 3 & 4: KHẢO SÁT, ĐÁNH GIÁ VÀ CẢI TIẾN MÔ HÌNH (8 KIẾN TRÚC)

Trong quá trình phát triển, dự án đã thử nghiệm và tinh chỉnh liên tục qua **8 kiến trúc/cấu hình mô hình** khác nhau để đi từ Baseline cơ bản đến hệ thống Cascade hoàn chỉnh.

### BẢNG CHI TIẾT CÁC MÔ HÌNH SỬ DỤNG

| STT | Tên Mô hình | Kiến trúc cơ bản | Mô tả Cải tiến / Siêu tham số (Hyperparameters) | Kết quả / Chú giải |
| :---: | :--- | :--- | :--- | :--- |
| **1** | **Layer 1: Baseline** | Linear SVM (Base) | SVM mặc định (`C=1.0`), TF-IDF mặc định. Tại sao lại chọn SVM? Vì thực nghiệm trên 9 thuật toán cho thấy SVM là "sát thủ" bắt được nhiều Spam cơ bản nhất mà **FPR vẫn duy trì dưới 3%** (Không giết nhầm Ham vô tội). | Mô hình khởi điểm. Độ trễ thấp (<0.01s). |
| **2** | **Layer 1: Ver 2 (Feature Expansion)** | Linear SVM | Tăng từ vựng `max_features` của TF-IDF lên 15000 để bắt được các từ lóng spam mới. | Bắt đầu nhận diện được Phishing. |
| **3** | **Layer 1: Ver 3 (N-Gram Injection)** | Linear SVM | Chỉnh `ngram_range=(1,2)` để học các cụm 2 từ (VD: "click here", "urgent update"). | Giảm thiểu nhận diện sai văn cảnh. |
| **4** | **Layer 1: Ver 4 (Regularization Tuning)** | Linear SVM | Giảm `C=0.5`, thêm `class_weight='balanced'` để ép mô hình học cách tôn trọng nhóm dữ liệu nhỏ. | Mượt mà hơn, hạn chế Overfitting. |
| **5** | **Layer 1: Ver 5 (Tối ưu - Base chốt)** | Linear SVM | Tối ưu hóa hàm Loss (`squared_hinge`), chốt siêu tham số. Cắt ngưỡng xác suất làm 3 vùng (Xanh, Xám, Đỏ). | **FPR < 3%**. Hoàn thành nhiệm vụ L1 (Lọc rác sơ bộ và lọc nhầm thấp nhất). |
| **6** | **Layer 2: V5 (Data Fusion)** | DistilBERT Sequence Classification | Nạp trực tiếp dữ liệu Fusion hiện đại vào huấn luyện Transformer (AdamW, lr=2e-5). | **LỖI:** Bị ảo tưởng sức mạnh (F1=99.7%) do Data Leakage (Oversample trước khi split). |
| **7** | **Layer 2: V6 (Data Vaccine)** | DistilBERT Sequence Classification | **Kiến trúc Tối thượng:** Trích xuất "Vùng xám" từ Layer 1. Oversample nhóm Hard Negatives này lên 3 lần, kết hợp với tập AI-Gen/Phishing để ép L2 sinh "Kháng thể". Fix lỗi Leakage bằng cách tách Validation Unique trước. | **F1 = 99.47%**. Bóc trần hoàn toàn phishing ẩn danh dưới dạng mail công việc. |
| **8** | **Inbox Sorter (Routing)** | Logistic Regression | Dùng thuật toán nhẹ Logistic + TF-IDF để phân loại đa lớp (Social Media, Updates, Promotions) trên tập thư Ham. | Xử lý chớp nhoáng các email lọt qua 2 lớp bảo vệ. |

---

## CHƯƠNG 5: ĐÓNG GÓI MÔ HÌNH VÀ ỨNG DỤNG THỰC TẾ

Hệ thống được đóng gói với triết lý phân tách Frontend (Giao diện) và Backend (Worker xử lý AI), đảm bảo hiệu năng và tính thực tiễn cao:

### 5.1. Kiến trúc Đóng gói (Microservices-like)
- **11_App_Streamlit.py (Frontend):** Giao diện tương tác với người dùng. Không load model nặng để đảm bảo thời gian khởi động < 2 giây. Trực quan hóa luồng Cascade (Email đi qua Trạm 1 -> Trạm 2 -> Trạm 3).
- **12_Worker.py (Backend AI):** Chạy ngầm vô thời hạn (infinite loop). Load toàn bộ 3 mô hình (SVM, DistilBERT, Logistic). Liên tục quét qua giao thức IMAP của Gmail để lấy thư mới.
- **SQLite Database:** Đóng vai trò là "Cầu nối" (Message Queue) giữa App và Worker.

### 5.2. Tính năng Human-in-the-Loop (Con người huấn luyện AI)
Hệ thống ứng dụng tư duy thiết kế doanh nghiệp (Enterprise Design) bằng cơ chế tương tác thời gian thực:
- **Nút "Ép chạy Layer 2" (Force L2):** Mặc định, Layer 1 xử lý 80% email sạch và bỏ qua Layer 2 để tiết kiệm chi phí tính toán. Nếu người dùng nghi ngờ một email Ham lọt lưới L1 thực chất là Phishing, họ có thể bấm nút. Worker sẽ nhận lệnh từ Database và "bế" email đó ném vào DistilBERT để dò xét ngữ nghĩa sâu.
- **Cơ chế đính chính:** Người dùng dán lại nhãn đúng trên App, hệ thống sẽ log lại phản hồi vào `v6_pure_feedback_log.csv` để chuẩn bị dữ liệu train cho Version tiếp theo.
- **Bot Telegram:** Cảnh báo tức thì về điện thoại mỗi khi bắt được thư rác hoặc có cập nhật trạng thái "Human-in-the-loop".
