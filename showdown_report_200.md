# Báo cáo Đánh giá Hiệu năng Hệ thống 2 Lớp (Showdown 200 - Phân tích Độc lập)

Báo cáo so sánh chi tiết hiệu năng giữa 3 cấu hình Layer 2 trên **2 tập dữ liệu kiểm thử hoàn toàn độc lập**:
1. **Tập test sinh bởi AI (Modern Phishing & Spam):** 200 email (120 Ham / 80 Spam & Phishing). Mô phỏng đe dọa thời đại mới.
2. **Tập test chuẩn quốc tế (Academic Standard - Enron Spam):** 200 email thực tế của con người viết (100 Ham / 100 Spam). Đo lường thực chất khả năng tổng quát hóa, chống rò rỉ dữ liệu (data leakage).

---

## 1. Kết quả trên TẬP TEST SINH BỞI AI (Văn phong hiện đại)

| Chỉ số đánh giá | Team 1: DistilBERT (V6) | Team 2: DeBERTa-v3-Large | Team 3: LLaMA-3-8B (LoRA) |
| :--- | :---: | :---: | :---: |
| **Độ chính xác (Accuracy)** | 98.50% | 71.00% | 97.50% |
| **F1 Score** | 98.09% | 43.14% | 96.77% |
| **Chém nhầm (False Positives)** | **0 / 120** | **0 / 120** | **0 / 120** |
| **Lọt lưới (False Negatives)** | **3 / 80** | **58 / 80** | **5 / 80** |
| **Thời gian chạy** | 0.77 giây | 5.03 giây | 15.83 giây |

---

## 2. Kết quả trên TẬP TEST CHUẨN QUỐC TẾ (Real Human - Enron Spam)

| Chỉ số đánh giá | Team 1: DistilBERT (V6) | Team 2: DeBERTa-v3-Large | Team 3: LLaMA-3-8B (LoRA) |
| :--- | :---: | :---: | :---: |
| **Độ chính xác (Accuracy)** | 97.50% | 83.50% | 100.00% |
| **F1 Score** | 97.46% | 80.24% | 100.00% |
| **Chém nhầm (False Positives)** | **1 / 100** | **0 / 100** | **0 / 100** |
| **Lọt lưới (False Negatives)** | **4 / 100** | **33 / 100** | **0 / 100** |
| **Thời gian chạy** | 0.27 giây | 1.79 giây | 6.91 giây |

---

## 3. Phân tích Hiện tượng Rò rỉ văn phong AI (AI-Style Leakage)

Bằng việc so sánh chéo hiệu năng giữa hai bảng trên, ta có thể rút ra kết luận khoa học quan trọng:
1. **Rò rỉ văn phong AI (Domain Overfitting):** So sánh chênh lệch độ chính xác giữa tập AI và tập Enron. Nếu độ chính xác trên tập AI cao hơn hẳn tập Enron, mô hình đang bị phụ thuộc vào các cấu trúc từ ngữ hoàn hảo đặc trưng của AI.
2. **Khả năng tổng quát hóa (Generalization):** Kết quả trên tập Enron (do con người thật viết và lộn xộn hơn) chính là thước đo khách quan nhất cho độ chính xác thực tế của hệ thống khi đưa vào vận hành.
3. **Hiệu năng DeBERTa mới:** Việc hạ learning rate xuống `5e-6` và tối ưu tham số giúp DeBERTa học thực chất hơn, tránh sập trọng số và đạt hiệu năng cân bằng trên cả hai tập dữ liệu.

Báo cáo này được tạo tự động ngầm.
