# Tài liệu học tập theo từng giai đoạn (`docs/learning/`)

Thư mục này lưu hệ thống ghi chú kỹ thuật tiếng Việt đi kèm các giai đoạn phát triển dự án **Language-Conditioned Imitation Learning for Highway Driving: from Behavior Cloning to DAgger**. Mỗi tài liệu giải thích trực quan nền tảng lý thuyết, lý do thiết kế trong mã nguồn `src/hwil/`, các lỗi thường gặp trong bài toán lái tự hành học bắt chước và câu hỏi tự kiểm tra hiểu bài.

## Danh mục tài liệu

- [`phase-01.md`](phase-01.md) — Thiết lập nền tảng Phase 1: khảo sát API thực tế của `highway-env`/`gymnasium`, cơ chế chuyên gia `IDM`/`MOBIL`, tần số `15 Hz`/`5 Hz` (`dt = 0,2 s`), quản lý cấu hình YAML kèm Git provenance (`commit` + `dirty`), cố định `seed`, cô lập wheel CPU PyTorch với `uv`, CI (`ruff`, `pytest`), các lỗi thực tế đã sửa và 5 câu hỏi phỏng vấn kèm số liệu thật.
- [`phase-02.md`](phase-02.md) — Thu thập dữ liệu chuyên gia Phase 2: quy trình xuất quỹ đạo `IDM`/`MOBIL` ở `world frame` (`dt = 0,2 s`), lược đồ tệp `.npz` nén kèm `metadata.json` và xuất bản nguyên tử phiên bản `v1` (`264` episode, `39.600` frame, `35.904` cửa sổ), đệm `M = 8` xe lân cận + `neighbor_mask`, tách dải `seed` đánh giá (`>= 100000`), lý do thay bản thử nghiệm `8 s` bằng `30 s`, sửa lỗi đồng hồ dấu phẩy động (`4e5354c`), giới hạn `0` va chạm và 5 câu hỏi phỏng vấn kèm số liệu thật.
- [`phase-03.md`](phase-03.md) — Biến đổi tọa độ và xây dựng Dataset Phase 3: hệ quy chiếu `world` vs `ego` (FRD, `float64`), cửa sổ trượt `K = 5` (`0,8 s`) $\rightarrow$ `N = 10` (`2,0 s`), mã hóa `cos/sin(heading)`, neo tại tư thế hiện tại `t`, chặn rò rỉ thời gian (*poison test*) và rò rỉ tập, chia `70/15/15` theo `episode` bằng Hamilton rounding (`185/40/39` tập, `25.160/5.440/5.304` cửa sổ trong `0,60 s`), chuẩn hóa z-score `train-only` kèm `std_floor = 0,01`, mặt nạ `nbr_mask`, `WindowDataset`/`DataLoader` tất định và 5 câu hỏi phỏng vấn kèm giải thích hình `sample_window.png`.
- [`phase-04.md`](phase-04.md) — Behavior Cloning với MLP một khung và Transformer nhân quả năm khung, từ mặt nạ chú ý và L1 đến kết quả ADE/FDE thật qua ba seed, giới hạn của open-loop và 5 câu hỏi phỏng vấn.
- [`phase-05.md`](phase-05.md) — Điều khiển bám quỹ đạo bằng pure pursuit và PID, kiểm tra an toàn, tiền xử lý dùng chung khi huấn luyện và suy luận, kết quả closed-loop ở hai mật độ, ba tình huống thất bại và năm câu hỏi phỏng vấn.
- [`phase-06.md`](phase-06.md) — Lệch phân phối khi tự lái, lịch beta, gán nhãn IDM/MOBIL trên bản sao, kết quả ghép cặp ở hai mật độ và năm câu hỏi phỏng vấn.
- [`phase-07.md`](phase-07.md) — Gán nhãn hành vi lái, tokenizer theo từ, prefix ngôn ngữ trong Transformer nhân quả, mất cân bằng lớp, xác thực lệnh, ablation trên v1 và năm câu hỏi phỏng vấn.
- [`phase-08.md`](phase-08.md) — Gói CPU fp32, xác thực chỉ dẫn và waypoint, đo độ trễ, lượng tử hóa và phân tích lỗi qua GIF.
- [`phase-10.md`](phase-10.md) — Quan sát ảnh xám từ trên xuống (`160×64`), `PixelHistoryEncoder` CNN, bẫy render không màn hình trên Linux/Windows, kết quả `EXP-20`–`EXP-24` và năm câu hỏi phỏng vấn.
- [`INTERVIEW.md`](INTERVIEW.md) — Pitch khoảng hai phút, 15 câu hỏi phỏng vấn có số liệu, giới hạn của mô phỏng và các bước tiếp theo.
