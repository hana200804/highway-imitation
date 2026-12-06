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
| EXP-04 | 2026-12-06 | MLP dùng khung hiện tại sẽ dự đoán chính xác hơn mốc vận tốc không đổi. | `configs/model_mlp.yaml` (`b1e8199`, seed 0–2) | `v1` | Ba lệnh trong mục EXP-04 bên dưới. | ADE/FDE kiểm thử là 0,1739 ± 0,0020 / 0,3525 ± 0,0067 m. | Giảm ADE 20,9% và FDE 29,0% so với mốc vận tốc không đổi. |
| EXP-05 | 2026-12-06 | Transformer nhân quả dùng 5 khung sẽ giảm sai số so với MLP. | `configs/model_transformer.yaml` (`b1e8199`, seed 0–2) | `v1` | Ba lệnh trong mục EXP-05 bên dưới. | ADE/FDE kiểm thử là 0,1332 ± 0,0121 / 0,2801 ± 0,0281 m. | Giảm ADE 23,4% và FDE 20,6% so với MLP, với thời gian huấn luyện trung bình cao hơn. |
| EXP-06 | 2026-12-06 | Sai số tích lũy khi hai mô hình tự lái trên giao thông normal. | `configs/eval_closed_loop.yaml` (`148590d`) | `v1` | Lệnh trong mục EXP-06. | Va chạm Expert 0,00%, MLP 45,33 ± 23,03%, Transformer 32,33 ± 27,65%. | ADE thấp vẫn đi kèm va chạm closed-loop. |
| EXP-07 | 2026-12-06 | Mật độ 1,5 làm tăng độ khó closed-loop. | `configs/eval_closed_loop.yaml` (`148590d`, dense) | `v1` | Cùng lệnh EXP-06. | Va chạm Expert 0,00%, MLP 56,67 ± 1,53%, Transformer 68,33 ± 19,50%. | So sánh cả khả năng đi tiếp và tỷ lệ va chạm. |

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
| **Lệnh chạy** | `HWIL_DATA_ROOT=$PWD/data .venv/bin/python scripts/build_splits.py --config configs/dataset_v1.yaml` |
| **Kết quả** | Hoàn tất toàn bộ kiểm tra chống rò rỉ và khớp thống kê trong **0,597 s** trên CPU. Số tập chạy theo phân chia Hamilton: `train = 185`, `val = 40`, `test = 39` (tổng 264 tập). Số cửa sổ tương ứng (136 cửa sổ/tập): `train = 25.160`, `val = 5.440`, `test = 5.304` (tổng 35.904 cửa sổ). Trên tập `train`, `target` có trung bình `(24,068; 0,003)` m và độ lệch chuẩn `(12,650; 0,626)` m; thành phần `cos(heading)` của `ego` và `nbr` đều chạm ngưỡng dưới `std_floor = 0,010`, tránh phóng đại nhiễu góc nhỏ. Minh họa một cửa sổ đổi làn: [sample_window.png](../results/figures/sample_window.png). |
| **Kết luận** | Giả thuyết đúng: dữ liệu `train/val/test` tách rời tuyệt đối ở cả mức episode lẫn cửa sổ, tệp `normalizer.json` gắn chặt với băm SHA-256 của `split.json`, sẵn sàng cho huấn luyện `MLP` và `Causal Transformer` ở Phase 4. |

### EXP-04 — MLP dự đoán điểm đường đi từ khung hiện tại

| Trường | Nội dung |
|---|---|
| **Ngày** | 2026-12-06 |
| **Giả thuyết** | Đặc trưng xe lân cận trong khung hiện tại giúp MLP dự đoán điểm đường đi với ADE và FDE thấp hơn mốc ngoại suy vận tốc hiện tại của xe chủ. |
| **Config** | `configs/model_mlp.yaml`, commit sạch `b1e8199`, seed `0`, `1`, `2` cho khởi tạo trọng số và xáo trộn mẫu. Hai lớp ẩn rộng 128, tốc độ học 0,001, batch 128, tối đa 60 epoch, dừng sớm sau 8 epoch liên tiếp mà ADE xác thực không cải thiện. Mỗi lượt dùng 2 luồng PyTorch trên Intel Core i5-11400H. |
| **Phiên bản dữ liệu** | `v1`, dùng phân chia theo episode và chuẩn hóa từ EXP-03. Có 25.160 cửa sổ huấn luyện, 5.440 cửa sổ xác thực và 5.304 cửa sổ kiểm thử. |
| **Lệnh chạy** | Đặt `HWIL_DATA_ROOT` tới thư mục chứa `datasets/v1` và chạy từ thư mục gốc của dự án.<br>`.venv/bin/python scripts/train.py --config configs/model_mlp.yaml --seed 0`<br>`.venv/bin/python scripts/train.py --config configs/model_mlp.yaml --seed 1`<br>`.venv/bin/python scripts/train.py --config configs/model_mlp.yaml --seed 2` |
| **Kết quả** | ADE/FDE xác thực đạt 0,1538 ± 0,0018 / 0,2987 ± 0,0039 m. ADE/FDE kiểm thử đạt 0,1739 ± 0,0020 / 0,3525 ± 0,0067 m. Theo thứ tự seed `0`, `1`, `2`, mất 15,67 / 26,71 / 22,18 s, dừng ở epoch 17 / 28 / 24 và chọn checkpoint ở epoch 9 / 20 / 16. [Bảng kết quả](../results/open_loop_v1.md) |
| **Kết luận** | Kết quả ủng hộ giả thuyết. MLP giảm ADE kiểm thử 20,9% và FDE kiểm thử 29,0% so với mốc vận tốc không đổi (0,2199 m ADE và 0,4967 m FDE). |

### EXP-05 — Transformer nhân quả với lịch sử 5 khung

| Trường | Nội dung |
|---|---|
| **Ngày** | 2026-12-06 |
| **Giả thuyết** | Lịch sử 5 khung giúp mô hình nhận biết biến động của xe chủ và xe lân cận, từ đó giảm ADE và FDE kiểm thử so với MLP một khung. |
| **Config** | `configs/model_transformer.yaml`, commit sạch `b1e8199`, seed `0`, `1`, `2`. Hai lớp encoder với `d_model = 64` và 4 đầu chú ý mỗi lớp, tốc độ học 0,0005. Batch 128, tối đa 60 epoch, patience 8, và 2 luồng PyTorch mỗi lượt như EXP-04. |
| **Phiên bản dữ liệu** | `v1`, dùng cùng phân chia episode và thống kê chuẩn hóa với EXP-04. |
| **Lệnh chạy** | `.venv/bin/python scripts/train.py --config configs/model_transformer.yaml --seed 0`<br>`.venv/bin/python scripts/train.py --config configs/model_transformer.yaml --seed 1`<br>`.venv/bin/python scripts/train.py --config configs/model_transformer.yaml --seed 2` |
| **Kết quả** | ADE/FDE xác thực đạt 0,1225 ± 0,0098 / 0,2512 ± 0,0242 m. ADE/FDE kiểm thử đạt 0,1332 ± 0,0121 / 0,2801 ± 0,0281 m. Theo thứ tự seed `0`, `1`, `2`, mất 203,76 / 297,42 / 266,05 s, kết thúc ở epoch 36 / 60 / 51 và chọn checkpoint ở epoch 28 / 54 / 43. [Đường cong ADE](../results/figures/open_loop_curves.png) |
| **Kết luận** | Kết quả ủng hộ giả thuyết so sánh. Transformer giảm ADE kiểm thử 23,4% và FDE kiểm thử 20,6% so với MLP. Thời gian trung bình là 255,74 s mỗi lượt, gấp khoảng 11,9 lần MLP, và độ lệch chuẩn giữa các seed cao hơn. |

Ba seed chạy song song trên cùng CPU. Trong mỗi seed, MLP chạy trước Transformer. Các giá trị `±` là độ lệch chuẩn mẫu. Thời gian mỗi lượt đo từ lúc bắt đầu vòng huấn luyện đến khi vòng lặp kết thúc, gồm đánh giá xác thực và ghi checkpoint. Các lượt huấn luyện dùng nguyên giới hạn 60 epoch và batch 128 từ cấu hình Phase 4A.

Chạy lại đánh giá từ checkpoint, ví dụ với Transformer seed 0.

```sh
.venv/bin/python scripts/eval_open_loop.py --checkpoint "$HWIL_DATA_ROOT/runs/transformer/seed0/best.pt"
```

Tạo lại bảng Markdown, CSV và biểu đồ từ sáu thư mục chạy.

```sh
.venv/bin/python scripts/aggregate_open_loop.py
```

### EXP-06 — Đánh giá closed-loop ở mật độ thường

| Trường | Nội dung |
|---|---|
| **Ngày** | 2026-12-06 |
| **Giả thuyết** | MLP và Transformer có thể tích lũy sai số khi tự lái, dù ADE kiểm thử đều dưới 0,18 m. Expert IDM/MOBIL là mốc đối chiếu. |
| **Config** | `configs/eval_closed_loop.yaml` tại commit sạch `148590d`. Mỗi lượt chạy 100 seed môi trường từ `100000` đến `100099`, mỗi mô hình dùng ba seed huấn luyện `0–2`. Giao thông như v1 với 50 xe nền, mật độ 1,0, giới hạn 30 s và tần số chính sách 5 Hz. |
| **Phiên bản dữ liệu** | `v1`. Checkpoint `best.pt` và thống kê chuẩn hóa của EXP-04/05, với mã SHA-256 của split và checkpoint lưu trong cấu hình lần chạy. Các seed đánh giá tách biệt với 264 seed thu thập. |
| **Lệnh chạy** | Với `HWIL_DATA_ROOT` trỏ vào thư mục dữ liệu, chạy `OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 .venv/bin/python scripts/eval_closed_loop.py --config configs/eval_closed_loop.yaml`. |
| **Kết quả** | 700 episode normal. Expert đạt 0,00% va chạm và 657,75 m. MLP đạt 45,33 ± 23,03% và 493,22 ± 14,82 m. Transformer đạt 32,33 ± 27,65% và 521,89 ± 63,04 m. Tổng 1.400 episode ở cả hai mật độ mất 2365,65 s trên Intel Core i5-11400H với 6 tiến trình, mỗi tiến trình dùng 1 luồng PyTorch. Thời gian tính cả lúc nối lại tiến trình bị dừng và chạy các checkpoint dense còn thiếu. [Bảng đầy đủ](../results/closed_loop_v1.md) |
| **Kết luận** | Cả hai mô hình gặp va chạm trong vòng lặp dù sai số waypoint nhỏ trên dữ liệu chuyên gia. Các va chạm với xe phía trước và trường hợp trôi gần nửa bề rộng làn có thể xảy ra khi bộ lọc vẫn chấp nhận quỹ đạo. [Ví dụ kèm seed](learning/phase-05.md#ba-tình-huống-thất-bại-có-thể-tái-hiện) |

### EXP-07 — Đánh giá closed-loop ở mật độ cao

| Trường | Nội dung |
|---|---|
| **Ngày** | 2026-12-06 |
| **Giả thuyết** | Tăng mật độ khiến xe thường gặp các khoảng trống nhỏ hơn, có thể làm tăng va chạm hoặc giảm quãng đường đi được. |
| **Config** | Cùng commit, checkpoint và seed môi trường như EXP-06. Giữ 50 xe nền và tăng `vehicles_density` từ 1,0 lên 1,5. HighwayEnv 1.12.2 tạo xe nền với tham số khoảng cách bằng `1 / vehicles_density`. |
| **Phiên bản dữ liệu** | `v1`, dùng nguyên checkpoint và chuẩn hóa của EXP-06. |
| **Lệnh chạy** | Cùng lệnh với EXP-06. Cấu hình chạy cả hai mật độ trong một lần. |
| **Kết quả** | 700 episode dense. Expert đạt 0,00% va chạm và 591,96 m. MLP đạt 56,67 ± 1,53% và 211,80 ± 9,54 m, với tỷ lệ từ chối 49,66 ± 6,63%. Transformer đạt 68,33 ± 19,50% và 315,86 ± 80,81 m. Thời gian chung là 2365,65 s. [Bảng đầy đủ](../results/closed_loop_v1.md) |
| **Kết luận** | So cùng checkpoint, tỷ lệ va chạm của MLP seed 1 đổi từ 51,00% sang 58,00% và Transformer seed 2 từ 13,00% sang 49,00%. Quãng đường đổi từ 493,79 sang 212,24 m với MLP và từ 594,37 sang 403,74 m với Transformer. [Ba lần phát lại định tính](learning/phase-05.md#ba-tình-huống-thất-bại-có-thể-tái-hiện) |

CSV từng episode, cấu hình hiệu lực và thời gian chạy nằm trong `$HWIL_DATA_ROOT/eval/closed_loop_v1_<mốc_UTC>/`. Bảng tổng hợp đo tỷ lệ va chạm trên mỗi episode và độ phân tán qua seed huấn luyện. Nhóm Expert chạy một lượt cho mỗi mật độ. Các chính sách học máy có ba lượt tại mỗi mật độ.

### EXP-09 — Độ trễ suy luận và lượng tử hóa động trên CPU

| Trường | Nội dung |
|---|---|
| **Ngày** | 2026-12-06 |
| **Giả thuyết** | Một luồng có thể giảm độ trễ đuôi ở batch 1. Lượng tử hóa động qint8 có thể giảm thời gian chạy mô hình với mức thay đổi ADE nhỏ. |
| **Config** | MLP và Transformer seed 0 từ Phase 4, checkpoint huấn luyện tại commit `b1e8199`. Bộ đo tại commit `938a68d`. i5-11400H, PyTorch 2.10.0+cpu, 1 và 6 luồng, batch 1, 100 lượt làm nóng, 1.000 lượt đo cho mỗi cấu hình và phép đo. Bản qint8 lượng tử hóa lớp tuyến tính, với các lớp bên trong encoder Transformer giữ ở fp32. |
| **Phiên bản dữ liệu** | `v1`, 5.304 cửa sổ test thuộc 39 episode từ phân chia EXP-03. Đo thời gian với một cửa sổ phát lại. |
| **Lệnh chạy** | Tạo bốn gói với `scripts/export_release.py` rồi chạy `scripts/bench_latency.py` với các đường dẫn `--release`. [Lệnh đầy đủ](../release/README.md#tái-tạo-phép-đo-v1) |
| **Kết quả** | Với fp32 và 1 luồng, p95 của `predict` là 0,918 ms cho MLP và 1,599 ms cho Transformer. Với 6 luồng mặc định, các giá trị này là 1,573 ms và 11,121 ms. ADE test từ fp32 sang qint8 tăng từ 0,176051 lên 0,249139 m cho MLP và từ 0,145830 lên 0,233916 m cho Transformer. [Bảng p50/p95/p99](../results/latency_v1.md) · [CSV](../results/latency_v1.csv) |
| **Kết luận** | Ưu tiên fp32 với 1 luồng trên máy đo. Ở 1 luồng, qint8 tăng cả độ trễ p95 và ADE của hai mô hình. Với 6 luồng, qint8 giảm p95 toàn bộ `predict` của Transformer trong lượt này, nhưng p95 của riêng forward và ADE tăng. |

Lượt lặp lại cho cùng ADE ở cả bốn gói. Độ trễ tuyệt đối thay đổi đáng kể giữa hai lượt. P95 của `predict` fp32 ở 1 luồng là 1,133 ms cho MLP và 2,882 ms cho Transformer trong lượt hai. Ở 6 luồng, các giá trị tương ứng là 5,386 và 34,596 ms. Bảng Markdown và CSV lưu số liệu của lượt đầu.

### Đo bổ sung Phase 8C với SafetyLayer và controller

| Trường | Nội dung |
|---|---|
| **Ngày** | 2026-12-07 |
| **Giả thuyết** | Có thể đo độ trễ của toàn bộ đường suy luận đến action cho một lịch sử được SafetyLayer chấp nhận. |
| **Config** | Transformer fp32 seed 0 từ EXP-09, `configs/controller.yaml`, Windows, một luồng, batch 1, 100 lượt làm nóng và 1.000 lượt đo. |
| **Phiên bản dữ liệu** | `v1`. ADE dùng 5.304 cửa sổ test. Độ trễ đo lặp lại trên lịch sử được chấp nhận đầu tiên trong tập test. |
| **Lệnh chạy** | `scripts/bench_latency.py --threads 1 --return-command` với gói Transformer fp32. [Lệnh đầy đủ](../release/README.md#tái-tạo-phép-đo-v1) |
| **Kết quả** | Lượt thử đầu dừng với `INFEASIBLE_ACCEL` tại lịch sử đầu tiên. Lượt sau đo trên lịch sử được chấp nhận đầu tiên, với p50/p95 của `predict` là 3,56095 / 10,753215 ms. Lệnh đo mất 19,33 s. Các tiến trình Python chạy sẵn dùng khoảng 105,67 s CPU giữa hai lần đọc bộ đếm tải. [Kết quả và tải máy](../results/latency_v1.md) |
| **Kết luận** | Đã đo đường suy luận đến action với tải nền thực tế. Cần đo cùng hệ điều hành, tải nền và lịch sử để tách chi phí riêng của SafetyLayer và controller. |
