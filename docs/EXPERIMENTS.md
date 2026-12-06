# Nhật ký thí nghiệm (`EXPERIMENTS.md`)

Tài liệu này ghi nhận toàn bộ các lần chạy thực nghiệm trong dự án `highway-imitation` từ giai đoạn tạo dữ liệu, huấn luyện mô hình **Behavior Cloning** (`MLP`, `Causal Transformer`), đánh giá **closed-loop**, vòng lặp **DAgger**, điều kiện hóa ngôn ngữ cho tới tối ưu độ trễ suy luận.

## Nguyên tắc ghi chép

1. **Chỉ ghi số liệu thực tế:** Mọi con số (`ADE`, `FDE`, tỷ lệ va chạm, quãng đường, `jerk`, thời gian chạy trên CPU, độ trễ `p50`/`p95`...) phải xuất phát từ lần chạy thật. Tuyệt đối không ước lượng, không làm tròn đẹp và không điền số giả định.
2. **Đủ thông tin để tái lập 100%:** Mỗi mục bắt buộc chỉ rõ đường dẫn tệp cấu hình `configs/*.yaml` (kèm mã `git commit` tương ứng), phiên bản tập dữ liệu trong `$HWIL_DATA_ROOT`, các `seed` đã dùng và câu lệnh CLI chính xác.
3. **Giữ lại toàn bộ thí nghiệm thất bại:** Các giả thuyết bị bác bỏ, mô hình không hội tụ, siêu tham số làm giảm chất lượng closed-loop hoặc gây tăng tỷ lệ va chạm **vẫn phải được giữ nguyên trong nhật ký** kèm phân tích nguyên nhân. Kết quả âm tính là bằng chứng kỹ thuật quan trọng giúp tránh lặp lại sai lầm và giải thích lý do lựa chọn thiết kế cuối cùng.

## Định dạng chuẩn cho mỗi thí nghiệm

Khi thêm một thí nghiệm mới vào phần **Nhật ký chi tiết** bên dưới, sao chép mẫu sau và điền đầy đủ các trường:

````markdown
### EXP-XX — <Tên ngắn gọn của thí nghiệm>

| Trường | Nội dung |
|---|---|
| **Ngày** | YYYY-MM-DD |
| **Giả thuyết** | Thay đổi X sẽ giúp cải thiện Y vì lý do Z |
| **Config** | `configs/<ten_config>.yaml` (commit `<short_sha>`, seeds: `...`) |
| **Phiên bản dữ liệu** | `<ví dụ: v1 / v1-dagger1>` |
| **Lệnh chạy** | `uv run python scripts/<script>.py --config configs/<ten_config>.yaml` |
| **Kết quả** | Số liệu thực tế (`mean ± std` nếu chạy nhiều seed) và thời gian chạy thực trên CPU |
| **Kết luận** | Giả thuyết đúng / sai / một phần; nguyên nhân và quyết định cho bước tiếp theo |
````

## Bảng tổng hợp các lần chạy

| Mã | Ngày | Giả thuyết | Config | Phiên bản dữ liệu | Lệnh chạy | Kết quả | Kết luận |
|---|---|---|---|---|---|---|---|
| EXP-01 | 2026-12-06 | Đo chi phí thu thập với thời lượng 8 s. | `configs/data_v1.yaml` (`574e9ea`) | `v1` thử nghiệm | `python scripts/collect_expert.py --config configs/data_v1.yaml` | Thu và giữ 240, loại 0, có 9.600 khung trong 169,0 s. | Đã thay thế vì tập chạy ngắn và số mẫu có thể tạo còn ít. |
| EXP-02 | 2026-12-06 | Thu vài trăm tập chạy 30 s trong 15 phút trên CPU. | `configs/data_v1.yaml` (`4e9298a`) | `v1` | `python scripts/collect_expert.py --config configs/data_v1.yaml` | Giữ 264/264 tập chạy, 39.600 khung trong 594,3 s. | Dùng v1 để tạo cửa sổ lịch sử và waypoint. |
| EXP-03 | 2026-12-06 | Chia 70/15/15 theo episode và khớp chuẩn hóa chỉ trên tập train mà không rò rỉ dữ liệu. | `configs/dataset_v1.yaml` (`2c4ea0f`, seed 42) | `v1` | `python scripts/build_splits.py --config configs/dataset_v1.yaml` | Train/val/test: 185/40/39 tập (25.160/5.440/5.304 cửa sổ) trong 0,60 s. | Tách biệt hoàn toàn ở mức episode và cửa sổ; sẵn sàng huấn luyện Phase 4. |

## Nhật ký chi tiết

### EXP-01 — Thử nghiệm thu thập 8 giây, đã thay thế

| Trường | Nội dung |
|---|---|
| **Ngày** | 2026-12-06 |
| **Giả thuyết** | Có thể thu vài trăm tập chạy IDM/MOBIL trong 15 phút trên CPU với thời lượng 8 s mỗi tập. |
| **Config** | `configs/data_v1.yaml` tại commit `574e9ea` sau rebase (metadata của lượt chạy ghi commit gốc `105fc6d`), seed 0–239, 4 tiến trình CPU. |
| **Phiên bản dữ liệu** | Bản thử nghiệm từng nằm ở `$HWIL_DATA_ROOT/datasets/v1/` và đã được thay thế bằng bản 30 s. |
| **Lệnh chạy** | `python scripts/collect_expert.py --config configs/data_v1.yaml` trong môi trường `.venv` đã kích hoạt và có biến `HWIL_DATA_ROOT`. |
| **Kết quả** | Thu và giữ 240 tập chạy, loại 0. Có 9.600 khung và 189 lần đổi làn trong 169,0 s trên CPU. Với 40 khung mỗi tập và cấu hình K=5, N=10, dữ liệu cho phép tạo 26 cửa sổ mỗi tập, tổng cộng 6.240 cửa sổ. |
| **Kết luận** | Thời gian thu thập đạt mục tiêu. Thay bản thử nghiệm vì 8 s chỉ ghi lại giai đoạn đầu sau khi khởi tạo xe, tạo ít cửa sổ mỗi tập và chênh lệch với thời lượng đánh giá closed-loop dự kiến. |

### EXP-02 — Thu thập dữ liệu chuyên gia v1

| Trường | Nội dung |
|---|---|
| **Ngày** | 2026-12-06 |
| **Giả thuyết** | Các tập chạy 30 s cung cấp nhiều cửa sổ lịch sử và waypoint hơn bản 8 s, đồng thời vẫn có thể thu vài trăm tập trong 15 phút trên CPU. |
| **Config** | `configs/data_v1.yaml` (commit `4e9298a`, seed 0–263, 4 tiến trình CPU). Lượt đo 16 tập với cùng thời lượng và số tiến trình mất 50,1 s. |
| **Phiên bản dữ liệu** | `v1`, tại `$HWIL_DATA_ROOT/datasets/v1/`. |
| **Lệnh chạy** | `python scripts/collect_expert.py --config configs/data_v1.yaml` trong môi trường `.venv` đã kích hoạt và có biến `HWIL_DATA_ROOT`. |
| **Kết quả** | Thu 264, giữ 264, loại 0 và không ghi nhận va chạm của ego. Có 39.600 khung và 35.904 cửa sổ có thể tạo với K=5, N=10 trước khi chia tập. Thời gian thu thập trên CPU là 594,3 s. [Thống kê v1](../results/data_v1_stats.md) |
| **Kết luận** | Đạt mục tiêu thời gian thu thập. Dùng bản 30 s để tạo mẫu ở bước tiếp theo và dành seed từ 100000 trở lên cho đánh giá closed-loop. |

### EXP-03 — Chia tập theo episode và chuẩn hóa trên tập huấn luyện

| Trường | Nội dung |
|---|---|
| **Ngày** | 2026-12-06 |
| **Giả thuyết** | Chia 264 tập chạy v1 theo tỷ lệ 70/15/15 ở mức episode và khớp thống kê `mean`/`std` chỉ trên các cửa sổ của tập `train` (riêng xe lân cận chỉ tính trên các ô có xe thật, kèm `std_floor = 0.01`) sẽ loại bỏ rò rỉ giữa các tập và giữ đặc trưng `cos(heading)` ổn định số học. |
| **Config** | `configs/dataset_v1.yaml` (commit `2c4ea0f`, `split_seed: 42`, `loader_seed: 42`, `K = 5`, `N = 10`, `M = 8`, `std_floor: 0.01`, `batch_size: 64`). |
| **Phiên bản dữ liệu** | `v1`, đọc từ `$HWIL_DATA_ROOT/datasets/v1/` và ghi tệp dẫn xuất vào `$HWIL_DATA_ROOT/datasets/v1/splits/` (`split.json` có SHA-256 `ef438cd2e03cd157...`, `normalizer.json`). |
| **Lệnh chạy** | `HWIL_DATA_ROOT=/home/hau/orca/workspaces/highway-imitation/hwil-data .venv/bin/python scripts/build_splits.py --config configs/dataset_v1.yaml` |
| **Kết quả** | Hoàn tất toàn bộ kiểm tra chống rò rỉ và khớp thống kê trong **0,597 s** trên CPU. Số tập chạy theo phân chia Hamilton: `train = 185`, `val = 40`, `test = 39` (tổng 264 tập). Số cửa sổ tương ứng (136 cửa sổ/tập): `train = 25.160`, `val = 5.440`, `test = 5.304` (tổng 35.904 cửa sổ). Trên tập `train`, `target` có trung bình `(24,068; 0,003)` m và độ lệch chuẩn `(12,650; 0,626)` m; thành phần `cos(heading)` của `ego` và `nbr` đều chạm ngưỡng dưới `std_floor = 0,010`, tránh phóng đại nhiễu góc nhỏ. Minh họa một cửa sổ đổi làn: [sample_window.png](../results/figures/sample_window.png). |
| **Kết luận** | Giả thuyết đúng: dữ liệu `train/val/test` tách rời tuyệt đối ở cả mức episode lẫn cửa sổ, tệp `normalizer.json` gắn chặt với băm SHA-256 của `split.json`, sẵn sàng cho huấn luyện `MLP` và `Causal Transformer` ở Phase 4. |
