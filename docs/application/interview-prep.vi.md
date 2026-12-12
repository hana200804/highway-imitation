# Chuẩn bị phỏng vấn Phenikaa-X

**Kỹ sư học máy về lái xe tự động và mô hình thị giác – ngôn ngữ – hành động (VLA)** · [Mô tả vị trí](https://portal.phenikaa-x.com/jobs/machine-learning-engineer-e2e-driving-and-vla/)

## Giới thiệu trong 60 giây

> Em xây dựng một mô hình lái xe trên cao tốc trong `highway-env`, từ dữ liệu chuyên gia IDM/MOBIL đến huấn luyện PyTorch, đánh giá vòng kín và đóng gói suy luận CPU. Mô hình dự đoán 10 điểm trên quỹ đạo trong hệ tọa độ xe từ năm khung quan sát. Bộ điều khiển dùng điểm trên quỹ đạo đã qua kiểm tra để tính gia tốc và góc lái. Em so sánh Behavior Cloning với DAgger trên cùng kịch bản và thấy kết quả phụ thuộc mật độ giao thông. Với ảnh xám mô phỏng, tốc độ xe và lệnh được chuẩn hóa theo luật, em thấy xe phản ứng với chỉ dẫn nhưng vẫn gặp lỗi ở thao tác sang phải và tăng tốc. Chẳng hạn, trong 80 tình huống, xe hoàn thành 32 thao tác khi nhận lệnh đúng và 19 khi nhận lệnh ngẫu nhiên.

## Dữ liệu và mô hình

### Một mẫu được căn chỉnh theo thời gian thế nào?

Lấy quan sát ở `t − 0,8`, `t − 0,6`, `t − 0,4`, `t − 0,2` và `t` giây. Mục tiêu là 10 vị trí ở `t + 0,2` đến `t + 2,0` giây. Toàn bộ lịch sử và điểm trên quỹ đạo đích cùng quy chiếu về vị trí và hướng của xe tại `t`. Trong tích hợp, kiểm tra thứ tự mốc thời gian, bước thời gian, đơn vị và hệ quy chiếu thời gian giữa quan sát với `now`. [Định dạng dữ liệu](../data-format.md) · [Hợp đồng suy luận](../io-contract.md)

### Vì sao vẫn phải kiểm tra rò rỉ dữ liệu khi mô hình đã dùng cơ chế chú ý nhân quả?

Mặt nạ nhân quả ngăn vị trí `i` đọc thông tin từ các vị trí sau nó (`j > i`). Mô hình dùng biểu diễn ở vị trí cuối để dự đoán cả 10 điểm trong một lượt. Với phiên bản có chỉ dẫn, mô hình đọc lệnh trước các khung quan sát và bỏ qua phần đệm.

Mặt nạ chỉ kiểm soát cách mô hình đọc dữ liệu đã nhận. Em kiểm tra quy trình tạo mẫu để bảo đảm đầu vào chỉ dùng thông tin sẵn có tại thời điểm `t`. Em chia theo lượt mô phỏng trước khi tạo cửa sổ chồng lấn, chỉ tính thống kê chuẩn hóa trên tập huấn luyện, dành các giá trị khởi tạo từ `100000` trở lên cho đánh giá và sửa dữ liệu sau `t` trong kiểm thử để xác nhận đầu vào giữ nguyên. [Mã Transformer](../../src/hwil/models.py) · [Định dạng dữ liệu](../data-format.md) · [Tóm tắt dự án](../portfolio.md)

### Khi nào chỉ dẫn chứa thông tin từ tương lai?

Khi đánh giá trên dữ liệu ghi sẵn, lệnh đúng được gán từ chuyển động tương lai của chuyên gia. Sai số vị trí trung bình (ADE) khi đó phản ánh khả năng dự đoán quỹ đạo khi đã biết trước ý định của chuyên gia. Khi đánh giá vòng kín, hệ thống phát yêu cầu khả thi theo trạng thái hiện tại, rồi chạy và chấm hành vi trong cửa sổ phản hồi. Ghi rõ nguồn của chỉ dẫn khi trình bày hai phép đo. [Đánh giá từ dữ liệu chuyển động](../../results/language_v1.md) · [Đánh giá EXP-24](../../results/language_pixels_v2.md)

### DAgger xử lý sự khác biệt giữa dữ liệu huấn luyện và tình huống xe tự lái thế nào và kết quả ra sao?

Khi học bắt chước trực tiếp (Behavior Cloning, viết tắt là BC), mô hình chỉ học từ những tình huống chuyên gia đã gặp. Khi xe tự lái, lỗi của chính sách tích lũy và đưa xe sang trạng thái ít gặp trong dữ liệu huấn luyện. DAgger sao chép trạng thái mô phỏng đang gặp, cho chuyên gia IDM/MOBIL chạy trên bản sao để gán quỹ đạo, rồi bổ sung nhãn vào tập huấn luyện. Khi thu thập, xác suất dùng lệnh điều khiển của chuyên gia ở mỗi bước giảm qua ba vòng `0,5 → 0,25 → 0,125`. So với BC, tỷ lệ va chạm trung bình ở mật độ bình thường giảm `32,33% → 28,33%`, còn ở mật độ cao, tỷ lệ này tăng `68,33% → 78,67%`, với độ lệch chuẩn lớn qua ba giá trị khởi tạo huấn luyện. [Cách triển khai DAgger](../dagger.md) · [Kết quả DAgger](../../results/dagger_v1.md)

## Tích hợp điều khiển và đánh giá

### Đi từ tọa độ thế giới đến lệnh chấp hành ra sao?

Để đổi tọa độ toàn cục sang hệ tọa độ của xe, em trừ vị trí xe tại `t` rồi xoay theo góc `−yaw`. Với vectơ vận tốc, chỉ xoay. Trục `+x` hướng tới trước, `+y` sang phải. Ma trận `(10, 2)` tính bằng mét mô tả vị trí tương lai. Pure Pursuit chọn điểm nhìn trước để tính góc lái, còn PID tính gia tốc từ chênh lệch giữa tốc độ đích suy ra từ quỹ đạo và tốc độ đo. Bộ chuyển đổi chuẩn hóa hai lệnh vật lý sang `[-1, 1]` theo thứ tự gia tốc, góc lái. Đầu vào cũ hoặc điểm trên quỹ đạo bất khả thi có thể kích hoạt phanh dự phòng. Một quỹ đạo vượt qua kiểm tra động học vẫn có thể dẫn tới va chạm, như tình huống đâm vào đuôi xe trước ở bước 15. [Hệ tọa độ](../coordinate-frames.md) · [Bộ điều khiển và bộ lọc an toàn](../controller-safety.md) · [Xem lại tình huống](../../results/gifs/README.md)

### Bàn giao mô hình và giải thích độ trễ thế nào?

Gói CPU gồm trọng số, cấu hình, thống kê tập huấn luyện và bộ tách từ nếu có. Tệp kê khai lưu mã SHA-256 để kiểm tra tính toàn vẹn của từng tệp khi nạp. Trong v1.0, BC Transformer fp32 với `return_command=True` đo `predict` p50/p95 `1,162/1,982 ms`, mỗi lượt một mẫu, một luồng trên Windows với i5-11400H. Tuổi quan sát là thời gian từ lúc ghi nhận khung cuối đến lúc bắt đầu xử lý. Độ trễ `predict` đo từ lúc bắt đầu xử lý đến khi có kết quả API. Tích hợp với hệ khác cần đo riêng đường đi từ cảm biến tới lệnh thực tế. [Gói phát hành](../../release/README.md) · [Hợp đồng suy luận](../io-contract.md) · [Đo độ trễ](../../results/latency_v1.md)

### Trong EXP-24, em ghép cặp theo biến nào và đọc kết quả cùng những chỉ số nào?

Em giữ giá trị khởi tạo môi trường và thao tác được yêu cầu, đổi chế độ chỉ dẫn rồi chấm hoàn tất trong cùng cửa sổ 4 giây. Ở mật độ bình thường, mô hình huấn luyện với giá trị khởi tạo 0 đạt `32/80` với lệnh đúng, `19/80` với lệnh ngẫu nhiên và `21/80` khi để trống. McNemar chính xác hai phía dùng số cặp bất đồng. Lệnh đúng thắng/thua `13/0` trước lệnh ngẫu nhiên (`p = 0,0002441`) và `11/0` trước lệnh rỗng (`p = 0,0009766`).

Em xem tỷ lệ hoàn tất theo từng thao tác cùng với va chạm, quãng đường, tốc độ thay đổi gia tốc và tỷ lệ phanh dự phòng. Với lệnh đúng, sang phải đạt `0/20` và tăng tốc `0/25`. Bộ phân tích theo luật quy các cách diễn đạt hợp lệ về lệnh chuẩn. Nhiều giá trị khởi tạo môi trường giúp ghép cặp qua nhiều tình huống. Muốn đo độ biến động giữa các bộ trọng số, cần lặp phép đo qua các giá trị khởi tạo huấn luyện. [Bảng ghép cặp EXP-24](../../results/language_pixels_v2.md)

## Ba câu hỏi về kết quả khó diễn giải

### EXP-26. Bổ sung dữ liệu tăng tốc có hiệu quả ổn định không?

Tập huấn luyện ban đầu thiếu mẫu `SPEED_UP` gần tốc độ phát lệnh đánh giá 25 m/s. Bổ sung 303 cửa sổ ở 24–26 m/s cho `17/75` so với `0/75` lần đầu, nhưng cả 17 lượt đến từ giá trị khởi tạo huấn luyện 2. Trong phép lặp lại đăng ký trước trên các giá trị khởi tạo 3–5, cả hai nhánh đều `0/75` và `0/3` lần chạy đạt tiêu chí. Dữ liệu đã phủ khoảng trống tốc độ nhưng hiệu ứng quan sát ban đầu không lặp lại. [Thiết kế và kết quả EXP-26](../speedup-data.md)

### EXP-27. Cùng một mô hình đổi làn tốt hơn sau khi chỉnh bộ điều khiển. Em kết luận được gì?

EXP-27 giữ nguyên bộ trọng số và tăng hệ số nhìn trước Pure Pursuit từ 0,5 s lên 0,9 s. Cấu hình được chọn trên nhóm tình huống `200000–200099` rồi đánh giá trên tập riêng `100000–100099`.

Thay đổi ở bộ điều khiển nâng số lượt hoàn tất đổi làn từ `39/105` lên `90/105`. Tỷ lệ phanh dự phòng trong nhóm đổi làn tăng từ `46,39%` lên `66,43%` và tổng va chạm tăng từ `23/300` lên `24/300`. Riêng lần huấn luyện với giá trị khởi tạo 2, sang phải giảm từ `18/20` xuống `13/20`. Em sẽ báo cáo hiệu quả ở cấp hệ thống cùng với số lần phanh dự phòng và kết quả theo từng thao tác, từng lần huấn luyện. [Thiết kế và kết quả EXP-27](../lane-lookahead.md)

### EXP-28. Làm sao phân biệt mô hình làm theo lệnh với phanh dự phòng tình cờ đạt tiêu chí?

Em đối chiếu kết quả từng cặp với thao tác được yêu cầu và các bước kích hoạt phanh dự phòng. Nhánh dùng bộ mã hóa văn bản SigLIP với trọng số cố định nhận câu nguyên văn và đạt ngưỡng đăng ký trước với `27/80` ở lệnh đúng, `20/80` ở lệnh ngẫu nhiên và `7/80` ở lệnh rỗng. Ở chế độ lệnh đúng, hệ thống kích hoạt phanh dự phòng ở `2.040/2.400` bước kiểm tra (85%). Phanh dự phòng tự đáp ứng tiêu chí `SLOW_DOWN` và giải thích 13 trong 20 cặp thắng trước lệnh rỗng. Tín hiệu ít nhiễu hơn tập trung ở `LANE_LEFT`, `7/15` so với `0/15` ở lệnh ngẫu nhiên.

Nhánh xử lý ảnh dừng ở bước sàng lọc ADE, trước đánh giá vòng kín và trước khi kết hợp ảnh với văn bản (`V+T`). Kết quả vòng kín trên đây chỉ áp dụng cho nhánh văn bản với mô hình mô phỏng. [Thiết kế và kết quả EXP-28](../pretrained-encoders.md)
