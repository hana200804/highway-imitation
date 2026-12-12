# Chuẩn bị phỏng vấn Phenikaa-X

**Machine Learning Engineer E2E Driving and VLA** · [Mô tả vị trí](https://portal.phenikaa-x.com/jobs/machine-learning-engineer-e2e-driving-and-vla/)

## Giới thiệu trong 60 giây

> Em xây dựng một chính sách lái cao tốc trong `highway-env`, từ dữ liệu chuyên gia IDM/MOBIL đến huấn luyện PyTorch, đánh giá vòng kín và đóng gói suy luận CPU. Mô hình dự đoán 10 waypoint trong hệ tọa độ ego từ năm khung quan sát. Bộ điều khiển dùng waypoint đã qua kiểm tra để tính gia tốc và góc lái. Em so sánh Behavior Cloning với DAgger trên cùng kịch bản và thấy kết quả phụ thuộc mật độ giao thông. Với ảnh xám mô phỏng, tốc độ ego và lệnh được chuẩn hóa theo luật, em đo được tín hiệu làm theo lệnh nhưng vẫn gặp lỗi ở thao tác sang phải và tăng tốc. Em có thể trình bày cách tái lập kết quả, kiểm tra rò rỉ dữ liệu và lần theo một ca lỗi từ đầu vào đến lệnh điều khiển.

## Dữ liệu và mô hình

### Một mẫu được căn chỉnh theo thời gian thế nào?

Lấy quan sát ở `t − 0,8`, `t − 0,6`, `t − 0,4`, `t − 0,2` và `t` giây. Mục tiêu là 10 vị trí ở `t + 0,2` đến `t + 2,0` giây. Toàn bộ lịch sử và waypoint đích cùng quy chiếu về tư thế ego tại `t`. Trong tích hợp, kiểm tra thứ tự timestamp, bước thời gian, đơn vị và miền đồng hồ giữa quan sát với `now`. [Định dạng dữ liệu](../data-format.md) · [Hợp đồng suy luận](../io-contract.md)

### Causal attention làm gì? Vì sao vẫn cần kiểm tra leakage?

Mask chặn truy vấn ở token `i` nhìn khóa ở `j > i`. Token cuối đọc toàn bộ lịch sử quan sát và head dự đoán cả 10 điểm trong một lượt. Biến thể ngôn ngữ đặt token chỉ dẫn trước token khung và che padding. Mask chỉ kiểm soát đường truyền giữa token. Chính quy trình tạo mẫu quyết định dữ liệu nào có mặt tại thời điểm ra quyết định `t`. Chia theo episode trước khi tạo các cửa sổ chồng lấn, tính thống kê trên train, giữ seed đánh giá từ `100000` trở lên ngoài tập thu thập và kiểm thử bằng cách sửa dữ liệu sau `t` để xác nhận đầu vào giữ nguyên. [Mã Transformer](../../src/hwil/models.py) · [Định dạng dữ liệu](../data-format.md) · [Tóm tắt portfolio](../portfolio.md)

### Kết quả nào có điều kiện oracle?

Ở open-loop ngôn ngữ, lệnh đúng được gán từ chuyển động tương lai của chuyên gia. ADE khi có lệnh đó đo khả năng khớp quỹ đạo với thông tin oracle. Ở closed-loop, benchmark phát yêu cầu khả thi theo trạng thái hiện tại, rồi chạy và chấm hành vi trong cửa sổ phản hồi. Ghi rõ nguồn của chỉ dẫn khi trình bày hai phép đo. [Đánh giá kinematics](../../results/language_v1.md) · [Đánh giá EXP-24](../../results/language_pixels_v2.md)

### DAgger xử lý dịch phân phối thế nào và kết quả ra sao?

Behavior Cloning học trên trạng thái chuyên gia gặp. Khi rollout, lỗi của chính sách tích lũy và đưa xe sang trạng thái ít gặp trong dữ liệu train. DAgger sao chép trạng thái mô phỏng đang gặp, cho chuyên gia IDM/MOBIL chạy trên bản sao để gán quỹ đạo, rồi bổ sung nhãn vào tập huấn luyện. Khi thu thập, xác suất dùng action chuyên gia ở mỗi bước giảm qua ba vòng `0,5 → 0,25 → 0,125`. So với BC, va chạm normal trung bình giảm `32,33% → 28,33%`, còn dense tăng `68,33% → 78,67%`, với độ lệch chuẩn lớn qua ba seed huấn luyện. [Cách triển khai DAgger](../dagger.md) · [Kết quả DAgger](../../results/dagger_v1.md)

## Tích hợp điều khiển và đánh giá

### Đi từ tọa độ thế giới đến lệnh chấp hành ra sao?

Trừ vị trí ego tại `t` rồi xoay theo góc `−yaw` để đổi vị trí world sang ego. Với vector vận tốc, chỉ xoay. Trục `+x` hướng tới trước, `+y` sang phải. Waypoint `(10, 2)` tính bằng mét mô tả vị trí tương lai. Pure Pursuit chọn điểm nhìn trước để tính góc lái, còn PID tính gia tốc từ chênh lệch giữa tốc độ đích suy ra từ quỹ đạo và tốc độ đo. Adapter chuẩn hóa hai lệnh vật lý sang `[-1, 1]` theo thứ tự gia tốc, góc lái. Đầu vào cũ hoặc waypoint bất khả thi có thể kích hoạt phanh dự phòng. Một waypoint qua kiểm tra động học vẫn có thể dẫn tới va chạm, như replay tông đuôi ở bước 15. [Hệ tọa độ](../coordinate-frames.md) · [Controller và SafetyLayer](../controller-safety.md) · [Replay](../../results/gifs/README.md)

### Bàn giao mô hình và giải thích độ trễ thế nào?

Gói CPU gồm trọng số, cấu hình, thống kê train và tokenizer nếu có. Manifest lưu SHA-256 để kiểm tra hiện vật khi nạp. Trong v1.0, BC Transformer fp32 với `return_command=True` đo `predict` p50/p95 `1,162/1,982 ms`, batch 1, một luồng trên Windows với i5-11400H. Tuổi quan sát là thời gian từ lúc ghi nhận khung cuối đến lúc bắt đầu xử lý. Độ trễ `predict` đo từ lúc bắt đầu xử lý đến khi có kết quả API. Tích hợp với hệ khác cần đo riêng đường đi từ cảm biến tới lệnh thực tế. [Gói phát hành](../../release/README.md) · [Hợp đồng suy luận](../io-contract.md) · [Đo độ trễ](../../results/latency_v1.md)

### Thiết kế phép thử ghép cặp và đọc kết quả EXP-24 thế nào?

Giữ seed môi trường và thao tác được yêu cầu, đổi chế độ chỉ dẫn rồi đo hoàn tất theo cùng cửa sổ 4 giây. Với checkpoint seed huấn luyện 0 và mật độ normal, lệnh đúng đạt `32/80`, ngẫu nhiên `19/80`, rỗng `21/80`. McNemar chính xác hai phía dùng số cặp bất đồng. Lệnh đúng thắng/thua `13/0` so với ngẫu nhiên (`p = 0,0002441`) và `11/0` so với rỗng (`p = 0,0009766`). Xem tỷ lệ hoàn tất theo từng thao tác cùng với va chạm, quãng đường, jerk và tỷ lệ fallback. Seed môi trường dùng để ghép tình huống, còn nhiều seed huấn luyện cho thấy biến động giữa các checkpoint. Ở seed 0, sang phải đạt `0/20`, tăng tốc `0/25`. Bộ quy tắc ánh xạ paraphrase về lệnh chuẩn. [Bảng ghép cặp EXP-24](../../results/language_pixels_v2.md)

## Ba câu hỏi về kết quả khó diễn giải

### EXP-26. Bổ sung dữ liệu tăng tốc có hiệu quả ổn định không?

Tập train ban đầu thiếu mẫu `SPEED_UP` gần tốc độ phát lệnh đánh giá 25 m/s. Bổ sung 303 cửa sổ ở 24–26 m/s cho `17/75` so với `0/75` lần đầu, nhưng cả 17 lượt đến từ seed huấn luyện 2. Trong phép lặp lại đăng ký trước trên seed 3–5, cả hai nhánh đều `0/75` và `0/3` seed đạt tiêu chí. Dữ liệu đã phủ khoảng trống tốc độ nhưng hiệu ứng quan sát ban đầu không lặp lại. [Thiết kế và kết quả EXP-26](../speedup-data.md)

### EXP-27. Vì sao tăng tỷ lệ đổi làn chưa đủ để đánh giá cấu hình điều khiển?

Giữ checkpoint và đổi hệ số nhìn trước Pure Pursuit từ 0,5 s lên 0,9 s. Chọn cấu hình trên seed `200000–200099`, rồi đo riêng trên `100000–100099`. Hoàn tất đổi làn tăng `39/105 → 90/105`, đồng thời fallback trong nhóm đổi làn tăng `46,39% → 66,43%` và tổng va chạm tăng `23/300 → 24/300`. Riêng seed 2, sang phải giảm `18/20 → 13/20`. Đây là thay đổi ở controller và hiệu quả khác nhau theo seed, thao tác và chỉ số. [Thiết kế và kết quả EXP-27](../lane-lookahead.md)

### EXP-28. Vì sao SigLIP text đạt ngưỡng mà bằng chứng hiểu lệnh vẫn hạn chế?

Nhánh text cố định nhận câu nguyên văn và đạt `27/80` với lệnh đúng, `20/80` với ngẫu nhiên và `7/80` với rỗng. Tuy nhiên, lệnh đúng kích hoạt fallback ở `2.040/2.400` bước kiểm tra (85%). Phanh dự phòng tự đáp ứng tiêu chí `SLOW_DOWN` và chiếm 13 trong 20 cặp thắng trước lệnh rỗng. Tín hiệu ít bị nhiễu hơn tập trung ở `LANE_LEFT`, `7/15` so với `0/15` của lệnh ngẫu nhiên. Nhánh vision không qua ngưỡng ADE, nên dừng trước closed-loop của nhánh đó và trước khi ghép vision với text. Phạm vi chứng cứ là thử nghiệm encoder cố định và chính sách trong mô phỏng. [Thiết kế và kết quả EXP-28](../pretrained-encoders.md)
