# 🔬 Chẩn Đoán Pipeline Notebook 00–03: Tại Sao Kết Quả "Ngược Lý Thuyết"?

## TL;DR — Kết Luận Nhanh

> [!IMPORTANT]
> **Kết quả KHÔNG sai.** Pipeline xử lý data đúng, không overfitting, không data leakage nghiêm trọng.
> Nguyên nhân thật sự là **Out-of-Distribution (OOD) — Sai lệch miền dữ liệu** giữa tập train (Enron spam 2000–2004) và tập test (phishing hiện đại 2020s).

---

## 1. Kết Quả Chẩn Đoán

### ✅ Data Leakage Check — PASS
```
Training samples (unique clean texts): 30,121
Wild test samples (unique clean texts):  22,359
OVERLAP (leakage):                           13  ← Chỉ 0.04%, không đáng kể
```
> [!TIP]
> 13 mẫu trùng trên 30K+22K = **0.04%**. Con số này không ảnh hưởng gì đến kết quả. Data KHÔNG bị leak.

---

### ⚠️ Domain Mismatch — ĐÂY LÀ VẤN ĐỀ CHÍNH

| Nguồn dữ liệu | Mean Length | Median Length | Count |
|---|---|---|---|
| **Train** enron_spam | 1,305 | 649 | 12,896 |
| **Train** enron_ham | 1,719 | 855 | 13,239 |
| **Train** sa_spam | 4,469 | 2,268 | 1,272 |
| **Train** sa_ham | 3,184 | 992 | 2,715 |
| **Wild** phish | 1,882 | 1,785 | 19,800 |
| **Wild** sa_spam | 4,317 | 2,297 | 501 |
| **Wild** ham | 432 | 432 | 2,105 |

> [!WARNING]
> **Phân bố văn bản khác biệt rất lớn:**
> - Wild ham ngắn hơn train ham ~4 lần (432 vs 1719 ký tự)
> - Wild phish có cấu trúc hoàn toàn khác Enron spam (spam thuốc, quảng cáo vs phishing giả mạo ngân hàng)
> - Đây chính xác là bài toán **Out-of-Distribution Generalization**

---

### ⚠️ Vocabulary Overlap — Chỉ 51.4%

```
Train spam top-2000 vocab:  2,000
Wild phish top-2000 vocab:  2,000
Shared words:               1,028  (51.4% overlap)
Only in train spam:           972  ← Mô hình biết nhưng test không có
Only in wild phish:           972  ← Test có nhưng mô hình chưa từng thấy
```

> [!CAUTION]
> **Gần 50% từ vựng của phishing email là hoàn toàn MỚI** mà mô hình chưa bao giờ được train.
> Ví dụ: Enron spam chứa "viagra, enlargement, casino" — phishing chứa "verify your account, security alert, update payment".

---

### ⚠️ TF-IDF Feature Coverage — Chỉ 17.5%

```
TF-IDF vocabulary size:           5,000
Unique words in wild phish:      24,022
Phish words covered by TF-IDF:   4,195  (17.5%)
OOV words (model can't see):    19,827  (82.5%)
```

```
Avg non-zero features per email:
  Wild phish:  111.1 / 5000  ← Mô hình chỉ "thấy" 111 đặc trưng
  Wild sa_spam: 104.0 / 5000
  Wild ham:      39.2 / 5000  ← Ham càng ít đặc trưng hơn
```

> [!CAUTION]
> **Mô hình "mù" 82.5% nội dung phishing email!** Nó chỉ có thể dựa vào 17.5% từ trùng khớp để phán đoán. Đây là lý do tại sao TẤT CẢ mô hình đều kém trên wild phish — không phải do thuật toán sai, mà do dữ liệu khác miền.

---

## 2. TẠI SAO Naive Bayes LẠI THẮNG ở Ngưỡng Cao? (Câu hỏi chính)

### Phân bố xác suất — Bằng chứng quyết định

```
                         NB (Naive Bayes)      LR (Logistic Regression)
─────────────────────────────────────────────────────────────────────────
Wild Phish (should be high spam probability):
  Mean probability         0.5575                0.5136
  Median                   0.6031                0.5413
  > 0.50 (bắt được)       57.3%                 53.1%
  > 0.80                   33.9%                 24.5%
  > 0.95                   15.5%                  2.8%    ← Gap lớn!
  > 0.98                    8.1%                  0.1%    ← NB gấp 81 lần!

Wild Ham (should be low — must NOT exceed 0.5% FPR):
  > 0.50 (bắt nhầm)       19.6%                 25.8%
  > 0.95                    2.9%                  0.2%
  > 0.98                    0.3%                  0.0%
```

### Giải thích cơ chế:

```mermaid
graph TD
    A["Email phishing mới<br/>(82.5% từ mới)"] --> B{"Mô hình xử lý<br/>17.5% từ đã biết"}
    B --> C["Naive Bayes"]
    B --> D["Logistic Regression"]
    
    C --> E["Giả định Independence<br/>→ Nhân xác suất từng từ<br/>→ Phân bố RỘNG<br/>(có email đạt 0.99)"]
    D --> F["Regularized weights<br/>→ Tổng hợp cân bằng<br/>→ Phân bố HẸP<br/>(tập trung quanh 0.5)"]
    
    E --> G["Tại threshold 0.98:<br/>✅ Bắt 8.1% phish<br/>❌ Nhầm 0.3% ham"]
    F --> H["Tại threshold 0.98:<br/>✅ Bắt 0.1% phish<br/>✅ Nhầm 0.0% ham"]
    
    style G fill:#4CAF50,color:white
    style H fill:#FF9800,color:white
```

### Tóm gọn bằng 1 câu:

> **Naive Bayes "tự tin thái quá" (overconfident)** khi thấy vài từ spam quen thuộc → đẩy xác suất lên rất cao (>0.98). Logistic Regression "cẩn thận hơn" (well-calibrated) → giữ xác suất quanh 0.5 khi gặp dữ liệu lạ. **Ở ngưỡng an toàn cao (0.98), sự "tự tin thái quá" của NB lại trở thành lợi thế.**

---

## 3. Tại Sao LR + Char N-Grams KHÔNG Thắng? (Trái Lý Thuyết)

### Lý thuyết nói gì:
- Character N-Grams (3-5 ký tự) giúp chống **lỗi chính tả** và **biến thể từ** (ví dụ: "v1agra" → ngram "v1a", "1ag", "agr")
- Trong nghiên cứu (papers), LR + Char N-Grams thường tốt nhất cho text classification

### Thực tế trong project này:
- Vấn đề **KHÔNG PHẢI** lỗi chính tả — mà là **hoàn toàn khác domain**
- Phishing email 2020s nói về "verify account", "security update" — Enron spam 2000s nói về "viagra", "casino"  
- Char N-Grams KHÔNG thể bridge gap giữa 2 domain khác nhau
- Thêm vào đó, LR vẫn bị "quá cẩn thận" ở ngưỡng cao → chỉ 0.1% phish vượt 0.98

> [!NOTE]
> **Lý thuyết đúng TRONG CÙNG DOMAIN.** Nếu train và test đều là phishing email cùng thời kỳ, LR + Char N-Grams sẽ thắng. Nhưng khi test trên OOD data, lợi thế của char n-grams biến mất.

---

## 4. Nếu Thầy Hỏi — Script Trả Lời

### Q: "Tại sao Naive Bayes lại thắng Logistic Regression?"

> **A:** "Trên tập test nội bộ (Enron split), LR thắng NB (98% vs 96%). Kết quả này đúng lý thuyết. Nhưng khi đánh giá trên tập wild test với phishing hiện đại — một bài toán Out-of-Distribution — NB lại có lợi thế do đặc tính toán học:
> 
> NB nhân xác suất độc lập từng feature, nên khi thấy vài từ spam quen thuộc, nó cho xác suất rất cao. LR dùng tổng có trọng số và regularization, nên bảo thủ hơn với dữ liệu lạ.
> 
> Ở ngưỡng an toàn 0.98 (để FPR < 0.5%), NB bắt được 8.1% phishing trong khi LR chỉ bắt 0.1%. **Sự 'overconfident' của NB trở thành lợi thế trong bài toán OOD detection.**"

### Q: "Có gì chắc chắn là số liệu không ảo do data sai lệch?"

> **A:** "Em đã kiểm chứng bằng 3 cách:
> 1. **Data Leakage Check**: Chỉ 13/52K mẫu trùng (0.04%) — không ảnh hưởng.
> 2. **Vocabulary Overlap**: Chỉ 51.4% từ vựng chung giữa train spam và wild phish — xác nhận đây là bài toán OOD, giải thích tại sao MỌI mô hình đều kém.
> 3. **Probability Distribution**: NB có phân bố xác suất rộng hơn LR trên OOD data — giải thích chính xác tại sao NB thắng ở ngưỡng cao."

### Q: "Vậy kết quả này có đáng tin không?"

> **A:** "Kết quả phản ánh đúng thực tế: khi deploy mô hình ML truyền thống trên dữ liệu khác domain, **KHÔNG MÔ HÌNH NÀO** đạt hiệu suất cao. NB tại threshold 0.98 là lựa chọn **an toàn nhất** (0.24% FPR) trong số 9 kiến trúc.
> 
> Đây cũng chính là lý do project cần Layer 2 (Deep Learning / DistilBERT) — để xử lý những email mà Layer 1 không đủ tự tin phân loại."

---

## 5. Tóm Tắt: Pipeline CÓ vấn đề gì không?

| Tiêu chí | Kết quả | Trạng thái |
|---|---|---|
| Data Leakage | 13/52K (0.04%) | ✅ OK |
| Train/Test Split | 80/20 stratified random | ✅ OK |
| Text Preprocessing | clean_text giống nhau train & test | ✅ OK |
| Overfitting? | Test acc ~96-98% trên Enron split | ✅ Không overfitting |
| Domain Mismatch | 51% vocab overlap, 17.5% TF-IDF coverage | ⚠️ Đây là giới hạn |
| NB > LR ở ngưỡng cao | Do probability calibration khác nhau | ✅ Giải thích được |

> [!IMPORTANT]
> **Kết luận cuối:** Pipeline xử lý ĐÚNG. Kết quả "ngược lý thuyết" là do bài toán OOD, không phải do lỗi code hay data. Naive Bayes @ 0.98 là lựa chọn tối ưu cho Layer 1 dưới ràng buộc an toàn FPR < 0.5%.
