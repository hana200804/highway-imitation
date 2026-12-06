# Giai đoạn 8 — Từ checkpoint đến gói suy luận CPU

Giai đoạn này ghép checkpoint, tiền xử lý, SafetyLayer và controller vào giao diện `Predictor`. Hai Transformer seed 0 có trong gói v1.0, gồm Behavior Cloning Phase 4 và mô hình ngôn ngữ Phase 7. Notebook Colab mở gói phát hành để minh họa đường suy luận và có đường huấn luyện ngắn để kiểm tra quy trình.

## Đóng gói một đường suy luận có thể kiểm tra

Manifest lưu phiên bản hợp đồng, hash của split, commit huấn luyện và SHA-256 từng tệp. Gói còn lưu cấu hình mô hình, thống kê chuẩn hóa từ tập train và cấu hình controller đã giải quyết phần kế thừa. Công cụ xuất ghi đủ thành phần trong thư mục tạm rồi đổi tên thư mục. Thư mục đích đã có nội dung bị từ chối để tránh làm hỏng gói cũ khi lần xuất mới gặp lỗi. [Cấu trúc gói và lệnh xuất](../../release/README.md)

Tiền xử lý nhận năm khung, kiểm tra shape, kiểu, giá trị hữu hạn và mốc thời gian. Xe chủ ở khung cuối làm mốc tọa độ. Transformer dự đoán mười waypoint cho 2 s sau đó. `Predictor` đưa điểm dự đoán về mét, kiểm tra lại bằng SafetyLayer và chỉ tính action từ waypoint khi qua các ngưỡng. Khi bị từ chối, kết quả có mã lý do, waypoint bằng `None` và lệnh dự phòng. [Hợp đồng vào/ra](../io-contract.md)

Gói ngôn ngữ đóng kèm tokenizer `word-v1`. Chỉ dẫn tiếng Anh được xác thực với chỉ số làn, tốc độ xe chủ tại khung cuối và trạng thái làn. Lệnh bị từ chối trả mã từ `InstructionValidator` trước khi mô hình chạy. Không truyền lệnh sẽ tạo prefix rỗng. Gói ngôn ngữ dùng PyTorch eager vì chiều dài prefix thay đổi theo câu. [Hợp đồng lệnh và mã lý do](../language.md#kiểm-tra-chỉ-dẫn-tại-thời-điểm-chạy)

## Đọc độ trễ

- `Forward` bắt đầu với tensor đã chuẩn bị. `predict` bao gồm kiểm tra đầu vào, biến đổi tọa độ, chuẩn hóa, forward và kiểm tra waypoint. Lượt cuối thêm controller và chuẩn hóa action.
- Tuổi quan sát đo từ khi đóng dấu thời gian của khung phát lại đến lúc API đọc đồng hồ. Trên Windows, cả hai gói có p50 và p95 bằng 0 ms vì đồng hồ thường trả cùng mốc ở hai lần đọc.
- Trên Windows với batch 1 và một luồng, BC có p50/p95 `predict` là 1,162/1,982 ms. Gói ngôn ngữ với prefix rỗng đạt 1,237/2,062 ms. Mỗi gói phát lại lịch sử được chấp nhận đầu tiên của chính nó. So sánh chi phí riêng của tokenizer và validator cần một phép đo dùng cùng lịch sử và phát lệnh thực.
- Trong lượt Linux Phase 8A với một luồng, qint8 làm p95 `predict` của Transformer tăng từ 1,599 lên 2,602 ms và ADE test tăng từ 0,145830 lên 0,233916 m. Backend phải khớp với manifest nếu nạp qint8. Gói v1.0 chọn fp32. [Bảng độ trễ, tải máy và ADE](../../results/latency_v1.md)

## Phân tích lỗi qua GIF

Ở seed `100000` normal, Transformer seed 1 va chạm ở bước 15 dù quỹ đạo qua kiểm tra. Trước va chạm, hai tâm xe cách 6,03 m dọc đường, tốc độ thu hẹp là 6,00 m/s và mô hình điều khiển phanh khoảng −0,26 m/s². Trong clip dense seed `100001`, MLP seed 1 dùng 135 lệnh dự phòng và đi 229,40 m. Expert cùng mật độ và seed đi 555,97 m. [Các đoạn phát lại và nguồn số liệu](../../results/gifs/README.md)

## Giới hạn và bước tiếp theo

SafetyLayer hiện kiểm tra động học của ego và giới hạn tuổi quan sát. Các GIF đặt ra hai việc kiểm tra tiếp theo, gồm xem trước vùng chiếm chỗ và thử khôi phục tiến độ sau khi xe dừng. Đối với phần ngôn ngữ, nên thử nhiều checkpoint với lệnh từ bên ngoài và báo cáo từng nhóm thao tác. Một phép đo phần cứng tiếp theo cần lặp lại với tải nền được lấy mẫu trong cả lượt, dùng cùng cửa sổ cho hai gói và thử cả lệnh hợp lệ lẫn lệnh bị từ chối. [Pitch và câu hỏi phỏng vấn](INTERVIEW.md)
