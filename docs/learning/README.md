# Tài liệu học tập theo từng giai đoạn (`docs/learning/`)

Thư mục này lưu hệ thống ghi chú kỹ thuật tiếng Việt đi kèm 8 giai đoạn phát triển dự án **Language-Conditioned Imitation Learning for Highway Driving: from Behavior Cloning to DAgger**. Mỗi tài liệu giải thích trực quan nền tảng lý thuyết, lý do thiết kế trong mã nguồn `src/hwil/`, các lỗi thường gặp trong bài toán lái tự hành học bắt chước và câu hỏi tự kiểm tra hiểu bài.

## Danh mục tài liệu

- [`phase-01.md`](phase-01.md) — Khảo sát API thực tế của `highway-env`/`gymnasium`, tổ chức package Python chuẩn với `uv` (CPU PyTorch), quản lý cấu hình YAML, cố định `seed` và thiết lập CI (`ruff`, `pytest`).
- [`phase-02.md`](phase-02.md) — Cơ chế hoạt động của chuyên gia quy tắc `IDM`/`MOBIL`, thiết kế quy trình thu thập dữ liệu theo từng `episode`, lọc bỏ quỹ đạo lỗi/va chạm và quản lý phiên bản dữ liệu `v1`.
- [`phase-03.md`](phase-03.md) — Phép biến đổi tọa độ giữa hệ quy chiếu mặt đất và `ego frame`, xây dựng mẫu chuỗi thời gian ($K=5$ quá khứ $\rightarrow N=10$ `waypoint` tương lai), chia tập 70/15/15 theo `episode` và chuẩn hóa chống rò rỉ dữ liệu (*data leakage*).
- [`phase-04.md`](phase-04.md) — Đối sánh kiến trúc `MLP` một khung hình với `Causal Transformer` đa khung hình trong **Behavior Cloning**, mặt nạ nhân quả (*causal attention mask*), hàm mất mát L1 và ý nghĩa của `ADE`/`FDE` open-loop.
- [`phase-05.md`](phase-05.md) — Khoảng cách giữa đánh giá open-loop và closed-loop, bộ điều khiển bám quỹ đạo `pure-pursuit`/`PID`, thiết kế `safety layer` kèm cơ chế phanh dự phòng (`fallback`) và kiểm thử lệch phân phối ở mật độ giao thông cao.
- [`phase-06.md`](phase-06.md) — Nguyên nhân sai số tích lũy (*compounding errors* / *covariate shift*) của **Behavior Cloning** và cách thuật toán học tương tác **DAgger** với lịch giảm hệ số $\beta$ cải thiện độ an toàn closed-loop.
- [`phase-07.md`](phase-07.md) — Tự động gán nhãn hành vi lái, xây dựng `word-level tokenizer`, ghép câu lệnh ngôn ngữ vào `Causal Transformer`, cơ chế từ chối lệnh không hợp lệ/OOV và thiết kế thí nghiệm cắt bỏ (*ablation study*).
- [`phase-08.md`](phase-08.md) — Phân tích các tình huống thất bại đặc trưng, đo độ trễ suy luận thời gian thực trên CPU (`p50`/`p95`, `observation age`), lượng tử hóa động (*dynamic quantization*) và đóng gói hàm `predict()` độc lập.
- [`INTERVIEW.md`](INTERVIEW.md) — Tổng hợp câu hỏi và gợi ý trả lời phỏng vấn vị trí **Machine Learning Engineer – E2E Driving & VLA**, kết nối trực tiếp các quyết định kỹ thuật và kết quả thực nghiệm của dự án với hệ thống tự hành thực tế.

*Ghi chú:* Từng tệp `phase-0X.md` sẽ được biên soạn chi tiết song song với quá trình triển khai giai đoạn tương ứng và cập nhật dần vào `INTERVIEW.md`.
