# 📊 Báo cáo EDA: Khảo sát "Lời nguyền Cấu trúc" trên tập 1M

Chào mừng bạn đến với chuyên mục phân tích sự "lười biếng" của AI. Dưới đây là 3 biểu đồ phân phối (Histogram) của các đặc trưng cốt lõi để kiểm chứng xem liệu tập 1M do AI sinh ra có để lại "hố đen" nào khiến XGBoost học vẹt hay không.

````carousel
![Phân phối số lượng URL (num_urls)](/C:/Users/Admin/.gemini/antigravity-ide/brain/9be09789-0eb6-401e-a5c8-0f0fc5d3dc72/eda_num_urls.png)
<!-- slide -->
![Phân phối độ dài email (body_length)](/C:/Users/Admin/.gemini/antigravity-ide/brain/9be09789-0eb6-401e-a5c8-0f0fc5d3dc72/eda_body_length.png)
<!-- slide -->
![Phân phối tỷ lệ viết hoa (uppercase_ratio)](/C:/Users/Admin/.gemini/antigravity-ide/brain/9be09789-0eb6-401e-a5c8-0f0fc5d3dc72/eda_uppercase_ratio.png)
````

### 🔍 Phân tích từng đặc trưng:

1. **Phân phối Số lượng URL (`num_urls`)**
   - **Thực trạng:** Bạn có thể thấy rõ ràng AI đã mắc bẫy cấu trúc! Hầu hết các email Ham (màu xanh dương) đều tịt ngóm ở mức 0 URL. Trong khi đó, phần lớn các email Spam (màu cam) lại rải đều từ 1 đến 5 URL.
   - **Hiểm họa:** Việc thiếu Ham có chứa URL trong tập 1M khiến mô hình lầm tưởng rằng "Có URL = Spam". Đây chính là lý do vì sao khi ra Wild Test, những email công sở (Ham) chứa link họp Zoom hay link báo cáo lập tức bị gán mác Spam!
   - **Kết luận:** *Structural Artifact* là có thật và rất nguy hiểm ở cột này.

2. **Phân phối Độ dài Email (`body_length`)**
   - **Thực trạng:** Cột này lại làm rất tốt. Cả Ham và Spam đều có chung một kiểu phân phối tập trung ở các email có độ dài từ 100 đến 400 ký tự (có sự giao thoa - overlap rất đẹp).
   - **Hiểm họa:** Rất may là AI không quá lười đến mức tạo Spam chỉ dài 50 ký tự và Ham dài 1000 ký tự. Biến số này là một biến an toàn để mô hình học tập mà không sợ học vẹt.

3. **Phân phối Tỷ lệ Viết hoa (`uppercase_ratio`)**
   - **Thực trạng:** Tương tự như độ dài, tỷ lệ viết hoa giữa Ham và Spam có sự giao thoa rất mạnh, phần lớn tập trung ở tỷ lệ 0.02 - 0.04 (chiếm 2% - 4% tổng số ký tự). Mặc dù Spam có dải đuôi dài hơn (một số email Spam viết hoa hét vào mặt người dùng), nhưng nhìn chung XGBoost sẽ không thể dùng duy nhất biến này để chém bừa.

### 💡 Kế hoạch hành động tiếp theo
Chính sự tách biệt lố bịch ở **Biểu đồ 1 (`num_urls`)** là thứ đang ép chết Wild Test (kéo FPR lên 3.37%). 

Để triệt tiêu lỗi này, chúng ta cần tung ra **tuyệt chiêu số 3: Ép ngưỡng (Threshold Tuning)**. Chúng ta sẽ thay `.predict()` bằng `.predict_proba() > 0.85`. Khi đó, dù thấy một email có 1-2 URL, mô hình cũng chỉ dám "nghi ngờ" 60-70% là Spam (vì chưa đủ đặc trưng khác ủng hộ) và sẽ thả lỏng qua Layer 2, thay vì chém mù quáng ở mức 50%.

Bạn đã sẵn sàng để tôi viết đoạn code áp dụng `predict_proba` vào Wild Test để ép FPR về gần 0 chưa?
