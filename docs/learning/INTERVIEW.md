# Trình bày dự án và câu hỏi phỏng vấn

## Pitch khoảng hai phút

Em xây dựng một chính sách lái cao tốc có điều kiện theo chỉ dẫn tiếng Anh. Mô hình nhận năm khung động học có cấu trúc rồi dự đoán mười waypoint trong hệ tọa độ xe chủ. Một bộ điều khiển pure pursuit và PID biến waypoint thành góc lái và gia tốc. Toàn bộ kết quả đến từ HighwayEnv. Một hệ VLA đầy đủ còn cần đầu vào thị giác và đánh giá trên dữ liệu thực.

Em thu 264 episode bằng IDM/MOBIL, chia theo episode và chỉ khớp thống kê chuẩn hóa trên train. Transformer đưa ADE test từ 0,1739 m của MLP xuống 0,1332 m. Khi tự lái, kết quả phụ thuộc mật độ. DAgger vòng cuối giảm va chạm ở normal từ 32,33% xuống 28,33% và tăng ở dense từ 68,33% lên 78,67%. Các GIF cho thấy cả va chạm khi waypoint được chấp nhận lẫn trường hợp phanh dự phòng đến khi xe dừng. [Open-loop](../../results/open_loop_v1.md) · [DAgger](../../results/dagger_v1.md) · [Các đoạn phát lại](../../results/gifs/README.md)

Với ngôn ngữ, lệnh khớp hành vi chuyên gia giảm ADE trên nhóm thao tác. Trong closed-loop 2 s, lệnh đúng và lệnh ngẫu nhiên cùng đạt 12/80 thao tác; khi nới cửa sổ lên 4 s (`EXP-19`), lệnh đúng tăng lên 33/80 so với 13/80 (McNemar p = 1,9 × 10⁻⁶). Em đóng gói hai Transformer fp32, thêm xác thực lệnh và đo toàn bộ `predict` đến action. p95 của BC trên CPU một luồng là 1,982 ms. Bước tiếp theo là kiểm tra vùng chiếm chỗ, cải thiện hành vi dưới mật độ cao và thử nhiều lệnh từ bên ngoài hơn. [Ablation 2 s](../../results/language_v1.md) · [Ablation 4 s](../../results/language_v1_r4.md) · [Đo độ trễ](../../results/latency_v1.md#đo-lại-hai-gói-phát-hành-v10)

## 15 câu hỏi phỏng vấn

### 1. Mô hình học từ đâu và dự đoán gì?

Em thu 264 episode, mỗi episode 150 khung, từ chuyên gia quy tắc IDM/MOBIL. Đầu vào lấy lịch sử 5 khung đến thời điểm hiện tại. Nhãn là 10 waypoint tương lai trong hệ tọa độ xe chủ. [Thống kê v1](../../results/data_v1_stats.md)

### 2. Vì sao phải chia theo episode?

Hai cửa sổ liên tiếp dùng chung phần lớn lịch sử. Chia ngẫu nhiên theo khung có thể đưa cùng một quỹ đạo vào train lẫn test. Phân chia theo episode cho 25.160 cửa sổ train, 5.440 val và 5.304 test. Thống kê z-score chỉ được khớp trên train. [Các tập dữ liệu](../../results/language_v1_labels.md)

### 3. ADE và FDE đo gì?

ADE lấy trung bình khoảng cách Euclid trên mọi waypoint, còn FDE lấy riêng sai số tại điểm cuối. Mốc vận tốc không đổi đạt 0,2199 m ADE và 0,4967 m FDE trên test v1. [Bảng open-loop](../../results/open_loop_v1.md)

### 4. Transformer mang lại lợi ích gì so với MLP?

Transformer dùng mặt nạ nhân quả trên lịch sử năm khung. MLP đọc khung cuối. ADE test giảm từ 0,1739 ± 0,0020 m xuống 0,1332 ± 0,0121 m qua ba seed. Số tham số tương ứng là 20.756 và 72.340. [Bảng mô hình](../../results/open_loop_v1.md)

### 5. ADE thấp có đảm bảo ít va chạm không?

ADE được đo tại trạng thái chuyên gia đã đi qua. Khi chạy vòng kín, model tự tạo quan sát ở bước kế tiếp và có thể tích lũy sai số. Transformer BC va chạm 32,33 ± 27,65% ở normal và 68,33 ± 19,50% ở dense. [Closed-loop](../../results/closed_loop_v1.md)

### 6. DAgger thay đổi dữ liệu thế nào?

Chạy chính sách trên các trạng thái do chính nó đi tới, gán lại waypoint bằng Expert trên bản sao bộ mô phỏng, rồi gộp cửa sổ vào train. Ba vòng dùng hệ số beta 0,5, 0,25 và 0,125. Tổng số cửa sổ train tăng từ 25.160 lên 30.332. [Kết quả theo vòng](../../results/dagger_v1.md)

### 7. DAgger có giúp trong giao thông đông không?

Ở vòng cuối, normal giảm từ 32,33% xuống 28,33% va chạm, còn dense tăng từ 68,33% lên 78,67%. Với dense seed huấn luyện 0, vòng 1 và 2 tăng từ 79/100 lên 97/100 va chạm dù ADE val giảm từ 0,1323 xuống 0,1269 m. Phân tích theo seed và quỹ đạo lỗi là bước tiếp theo. [So sánh ghép cặp](../../results/dagger_v1.md)

### 8. Vì sao waypoint hợp lệ vẫn có thể tông đuôi?

Kiểm tra động học của ego chưa xét xe phía trước. Ở normal seed `100000`, Transformer vẫn nhận `OK` trước khi va chạm ở bước 15. Khoảng cách dọc giữa hai tâm xe lúc đó là 6,03 m, trong khi tốc độ thu hẹp là 6,00 m/s. [Clip va chạm](../../results/gifs/README.md)

### 9. Tỷ lệ va chạm có đủ để đánh giá phanh dự phòng không?

Ở dense seed `100001`, MLP chạy đủ 150 bước mà không va chạm, nhưng phanh dự phòng 135 lần và đi 229,40 m. Expert đi 555,97 m ở cùng seed. Vì vậy báo cáo phải đọc cùng quãng đường, tốc độ và số lần phanh. [Clip standstill](../../results/gifs/README.md)

### 10. Em xử lý mất cân bằng chỉ dẫn ra sao?

`KEEP_LANE` chiếm 23.441 trong 25.160 cửa sổ train, tương đương 93,17%. Em dùng lấy mẫu theo nghịch đảo căn bậc hai của tần suất lớp trên train và giữ nguyên phân bố của val/test để vẫn đo được độ khó thực tế. [Phân bố nhãn](../../results/language_v1_labels.md)

### 11. Vì sao gọi kết quả open-loop ngôn ngữ là oracle-conditioned?

Lệnh đúng được suy từ tương lai của chuyên gia nên mang thông tin về thao tác sắp xảy ra. Với 414 cửa sổ thao tác, lệnh đúng đạt ADE 0,5921 ± 0,0115 m, lệnh ngẫu nhiên đạt 1,5791 ± 0,0478 m. Kết quả đo độ khớp quỹ đạo khi có lệnh đúng, cần thêm closed-loop để đánh giá tuân thủ. [Ablation open-loop](../../results/language_v1.md#open-loop-oracle-conditioned)

### 12. Trong closed-loop, chỉ dẫn có tác dụng đến đâu?

Ở cửa sổ phản hồi 2 s (`EXP-13`), lệnh đúng đạt 32/100, lệnh ngẫu nhiên 31/100 và prefix rỗng 24/100; trong nhóm thao tác, lệnh đúng và ngẫu nhiên đều đạt 12/80 (sang phải và tăng tốc đều 0 với checkpoint seed 0). Khi nới cửa sổ phản hồi lên 4 s trên cùng checkpoint (`EXP-19`), lệnh đúng tăng lên 33/80 so với 13/80 của lệnh ngẫu nhiên (McNemar p = 1,9 × 10⁻⁶) và 4/80 của prefix rỗng, chứng tỏ cửa sổ 2 s là nút thắt chính, dù sang phải (`3/20`) và tăng tốc (`2/25`) vẫn yếu. [Ablation 2 s](../../results/language_v1.md#closed-loop) · [Ablation 4 s](../../results/language_v1_r4.md)

### 13. Tách xác thực lệnh khỏi kiểm tra waypoint để làm gì?

Bộ kiểm tra lệnh xét làn đích, tốc độ, từ vựng và ngữ cảnh trước khi mô hình chạy. Phase 7 có năm tình huống không hợp lệ, mỗi tình huống ghi một mã từ chối. Khi chạy gói v1.0, lệnh sai trả mã từ chối và lệnh dự phòng. Lệnh đã qua kiểm tra vẫn cần SafetyLayer xác thực waypoint mô hình vừa sinh. [Thử nghiệm từ chối](../../results/language_v1.md#closed-loop)

### 14. Em đo độ trễ thế nào?

Đo batch 1, một luồng, làm nóng 100 lần rồi lấy 1.000 mẫu. Tách forward trên tensor đã chuẩn bị khỏi toàn bộ `predict` đến action. BC đạt p50/p95 là 1,162/1,982 ms cho `predict`. Gói ngôn ngữ chạy prefix rỗng đạt 1,237/2,062 ms. Báo cáo lưu cả tuổi quan sát và tải máy lấy trước/sau lượt đo. [Phép đo cuối](../../results/latency_v1.md#đo-lại-hai-gói-phát-hành-v10)

### 15. Vì sao phát hành fp32 thay vì qint8?

Ở lượt Linux trên một luồng, p95 `predict` của Transformer tăng từ 1,599 lên 2,602 ms khi lượng tử hóa. ADE của seed 0 tăng từ 0,145830 lên 0,233916 m. Gói qint8 còn phụ thuộc backend khi xuất và khi nạp. Với các số đo đó, v1.0 chọn fp32. [So sánh lượng tử hóa](../../results/latency_v1.md)

## Giới hạn và bước tiếp theo

Mô phỏng đường thẳng dùng chuyên gia quy tắc và trạng thái động học sạch. Khi mở rộng, em sẽ ưu tiên tình huống giao thông đông và khung quan sát bị trễ, rồi kiểm tra vùng chiếm chỗ và thời gian đến va chạm trước khi phát action. Với ngôn ngữ, cần tập lệnh do người dùng tạo, thêm lượt chạy qua nhiều checkpoint và đo riêng chi phí gắn điều kiện. Trước khi chuyển sang dữ liệu xe thật, cần bổ sung đầu vào thị giác, xử lý bất định cảm biến và đánh giá theo quy trình an toàn độc lập.
