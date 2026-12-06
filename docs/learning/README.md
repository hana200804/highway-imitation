# Tài liệu học tập theo từng giai đoạn (`docs/learning/`)

Thư mục này lưu hệ thống ghi chú kỹ thuật tiếng Việt đi kèm 8 giai đoạn phát triển dự án **Language-Conditioned Imitation Learning for Highway Driving: from Behavior Cloning to DAgger**. Mỗi tài liệu giải thích trực quan nền tảng lý thuyết, lý do thiết kế trong mã nguồn `src/hwil/`, các lỗi thường gặp trong bài toán lái tự hành học bắt chước và câu hỏi tự kiểm tra hiểu bài.

## Danh mục tài liệu

- [`phase-01.md`](phase-01.md) — Thiết lập nền tảng Phase 1: khảo sát API thực tế của `highway-env`/`gymnasium`, cơ chế chuyên gia `IDM`/`MOBIL`, tần số `15 Hz`/`5 Hz` (`dt = 0.2 s`), quản lý cấu hình YAML kèm Git provenance (`commit` + `dirty`), cố định `seed`, cô lập wheel CPU PyTorch với `uv`, CI (`ruff`, `pytest`), các lỗi thực tế đã sửa và 5 câu hỏi phỏng vấn kèm số liệu thật.
- [`phase-02.md`](phase-02.md) — Thu thập dữ liệu chuyên gia Phase 2: quy trình xuất quỹ đạo `IDM`/`MOBIL` ở `world frame` (`dt = 0.2 s`), lược đồ tệp `.npz` nén kèm `metadata.json` và xuất bản nguyên tử phiên bản `v1` (`264` episode, `39.600` frame, `35.904` cửa sổ), đệm `M = 8` xe lân cận + `neighbor_mask`, tách dải `seed` đánh giá (`>= 100000`), lý do thay bản thử nghiệm `8 s` bằng `30 s`, sửa lỗi đồng hồ dấu phẩy động (`4e5354c`), giới hạn `0` va chạm và 5 câu hỏi phỏng vấn kèm số liệu thật.
- `phase-03.md` *(Phase 3)* — Phép biến đổi tọa độ giữa hệ quy chiếu mặt đất và `ego frame`, xây dựng mẫu chuỗi thời gian ($K=5$ quá khứ $\rightarrow N=10$ `waypoint` tương lai), chia tập 70/15/15 theo `episode` và chuẩn hóa chống rò rỉ dữ liệu (*data leakage*).
- `phase-04.md` *(Phase 4)* — Đối sánh kiến trúc `MLP` một khung hình với `Causal Transformer` đa khung hình trong **Behavior Cloning**, mặt nạ nhân quả (*causal attention mask*), hàm mất mát L1 và ý nghĩa của `ADE`/`FDE` open-loop.
- `phase-05.md` *(Phase 5)* — Khoảng cách giữa đánh giá open-loop và closed-loop, bộ điều khiển bám quỹ đạo `pure-pursuit`/`PID`, thiết kế `safety layer` kèm cơ chế phanh dự phòng (`fallback`) và kiểm thử lệch phân phối ở mật độ giao thông cao.
- `phase-06.md` *(Phase 6)* — Nguyên nhân sai số tích lũy (*compounding errors* / *covariate shift*) của **Behavior Cloning** và cách thuật toán học tương tác **DAgger** với lịch giảm hệ số $\beta$ cải thiện độ an toàn closed-loop.
- `phase-07.md` *(Phase 7)* — Tự động gán nhãn hành vi lái, xây dựng `word-level tokenizer`, ghép câu lệnh ngôn ngữ vào `Causal Transformer`, cơ chế từ chối lệnh không hợp lệ/OOV và thiết kế thí nghiệm cắt bỏ (*ablation study*).
- `phase-08.md` *(Phase 8)* — Phân tích các tình huống thất bại đặc trưng, đo độ trễ suy luận thời gian thực trên CPU (`p50`/`p95`, `observation age`), lượng tử hóa động (*dynamic quantization*) và đóng gói hàm `predict()` độc lập.
- `INTERVIEW.md` *(tổng hợp)* — Tổng hợp câu hỏi và gợi ý trả lời phỏng vấn vị trí **Machine Learning Engineer – E2E Driving & VLA**, kết nối trực tiếp các quyết định kỹ thuật và kết quả thực nghiệm của dự án với hệ thống tự hành thực tế.

*Ghi chú:* Từng tệp `phase-0X.md` sẽ được biên soạn chi tiết và gắn liên kết ngay khi giai đoạn tương ứng hoàn thành, đồng thời cập nhật dần vào `INTERVIEW.md`.
