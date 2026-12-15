# Tái cấu trúc luồng Notebook (Chuẩn hóa V6)

Dựa trên phát hiện mới nhất về sức mạnh của tập dữ liệu "Đại Hợp Nhất" và mô hình **Linear SVM**, chúng ta cần chuẩn hóa lại thứ tự các file Notebook để mạch Báo Cáo logic và chuyên nghiệp nhất. Việc thêm `Data Prep Layer 1` là một bước đi cực kỳ chuẩn xác để làm rõ luồng dữ liệu.

## Đề xuất đánh số Pipeline mới (V6 Standard)

Thay vì để các file lộn xộn, chúng ta sẽ đổi tên và đánh số lại thành một Pipeline hoàn hảo từ 00 đến 09:

### [Giữ nguyên] Xử lý thô & Layer 0
- **`00_Data_Prep_Enron.ipynb`**
- **`01_Layer0_Regex.ipynb`**
- **`02_Layer0_Heuristic_Rules.ipynb`** (Đầu ra: `train_passed_layer0.csv`)

### [MỚI] Layer 1 - Tiền xử lý & Huấn luyện
- **`03_Data_Prep_Layer1.ipynb`** 
  - **Nhiệm vụ:** Lấy `train_passed_layer0.csv` (chứa Enron/SA) ghép với Data Ham Hiện Đại (`trainmulticlass.csv`) để tạo ra tập Đại Hợp Nhất.
  - **Đầu ra:** `v6_layer1_train.csv`
- **`04_Train_Layer1_TFIDF_Explore.ipynb`** (Đổi tên từ `03_v6_...`)
  - **Nhiệm vụ:** Chạy nghiệm thu 9 kiến trúc ML (với siêu tham số mặc định/cơ bản) trên tập V6.
  - **Kết luận:** Chọn ra Linear SVM là model tốt nhất.
- **`05_Layer1_SVM_Tune.ipynb`**
  - **Nhiệm vụ:** Dùng `GridSearchCV` hoặc `RandomizedSearchCV` đào sâu tinh chỉnh tối đa siêu tham số cho Linear SVM (thử các mức `C`, `loss`, `max_features` của TF-IDF) để tìm ra "Chân ái".
  - **Đầu ra:** `models/v6_layer1_model_tuned.pkl`

### [MỚI] Layer 2 - Hard Negative Mining & Huấn luyện DistilBERT
- **`06_System_Evaluation_L0L1.ipynb`**
  - **Nhiệm vụ:** Đánh giá luồng L0 + L1. Chạy Linear SVM đã Tune trên tập Train để lấy ra các ca `Vùng Xám` (Hard Negatives).
  - **Đầu ra:** `processed_data/gray_zone_emails.csv`
- **`07_Data_Prep_Layer2.ipynb`**
  - **Nhiệm vụ:** Tạo ra "The Ultimate Master Dataset" cho Layer 2 bằng cách kết hợp tất cả các nguồn tinh túy:
    1. Kế thừa V2 (Phishing, Nigerian, AI Gen).
    2. Nạp Hard Ham & Hard Spam từ file `06` (Oversampling 3x để nhấn mạnh các ca khó).
    3. Ghép Multiclass Graymail & CEAS (như file 05 cũ).
    4. Ghép `nhanh2_wild.json` (tách 80/20 như logic v6_01).
    5. Cân bằng Tỷ lệ 50:50 tuyệt đối (Oversampling tự động) giống hệt bước 3 của `v6_01`.
  - **Đầu ra:** `v6_layer2_train.csv` (Chuẩn mực tối thượng cho DistilBERT).
- **`08_Train_Layer2_DistilBERT.ipynb`**
  - **Nhiệm vụ:** Fine-tune DistilBERT trên tập L2.

### [Giữ nguyên] Phân loại & App
- **`09_Inbox_Sorter_ML.ipynb`** (Nhánh 2)
- **`10_Full_System_Evaluation.ipynb`**
- **`11_App_Streamlit.py`**

> [!IMPORTANT]  
> Mạch Pipeline này sẽ giải quyết TRIỆT ĐỂ câu hỏi "Con gà và quả trứng" của thầy cô (Data vùng xám ở đâu ra?). Chúng ta làm rõ ràng: Train Layer 1 xong -> Dùng chính nó để dự đoán trên tập Train -> Lấy ra Vùng Xám -> Làm Data Train cho Layer 2.

## Open Questions
Bạn có đồng ý với cách đánh số và cấu trúc lại các file Notebook thành một đường thẳng chuẩn chỉnh từ `00` đến `10` như trên không? Nếu OK, tôi sẽ:
1. Tạo file `03_Data_Prep_Layer1.ipynb` trước.
2. Đổi tên và thêm `GridSearchCV` (cho Linear SVM) vào file `04_Train_Layer1_TFIDF.ipynb`.
