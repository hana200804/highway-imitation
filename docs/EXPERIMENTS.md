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
| [EXP-01](#exp-01--thử-nghiệm-thu-thập-8-giây-đã-thay-thế) | 2026-12-06 | Đo chi phí thu thập với thời lượng 8 s. | `configs/data_v1.yaml` (`574e9ea`) | `v1` thử nghiệm | `python scripts/collect_expert.py --config configs/data_v1.yaml` | Thu và giữ 240, loại 0, có 9.600 khung trong 169,0 s. | Đã thay thế vì tập chạy ngắn và số mẫu có thể tạo còn ít. |
| [EXP-02](#exp-02--thu-thập-dữ-liệu-chuyên-gia-v1) | 2026-12-06 | Thu vài trăm tập chạy 30 s trong 15 phút trên CPU. | `configs/data_v1.yaml` (`4e9298a`) | `v1` | `python scripts/collect_expert.py --config configs/data_v1.yaml` | Giữ 264/264 tập chạy, 39.600 khung trong 594,3 s. | Dùng v1 để tạo cửa sổ lịch sử và waypoint. |
| [EXP-03](#exp-03--chia-tập-theo-episode-và-chuẩn-hóa-trên-tập-huấn-luyện) | 2026-12-06 | Chia 70/15/15 theo episode và khớp chuẩn hóa chỉ trên tập train mà không rò rỉ dữ liệu. | `configs/dataset_v1.yaml` (`2c4ea0f`, seed 42) | `v1` | `python scripts/build_splits.py --config configs/dataset_v1.yaml` | Train/val/test: 185/40/39 tập (25.160/5.440/5.304 cửa sổ) trong 0,60 s. | Tách biệt hoàn toàn ở mức episode và cửa sổ; sẵn sàng huấn luyện Phase 4. |
| [EXP-04](#exp-04--mlp-dự-đoán-điểm-đường-đi-từ-khung-hiện-tại) | 2026-12-06 | MLP dùng khung hiện tại sẽ dự đoán chính xác hơn mốc vận tốc không đổi. | `configs/model_mlp.yaml` (`b1e8199`, seed 0–2) | `v1` | [Mục EXP-04](#exp-04--mlp-dự-đoán-điểm-đường-đi-từ-khung-hiện-tại) | ADE/FDE kiểm thử là 0,1739 ± 0,0020 / 0,3525 ± 0,0067 m. | Giảm ADE 20,9% và FDE 29,0% so với mốc vận tốc không đổi. |
| [EXP-05](#exp-05--transformer-nhân-quả-với-lịch-sử-5-khung) | 2026-12-06 | Transformer nhân quả dùng 5 khung sẽ giảm sai số so với MLP. | `configs/model_transformer.yaml` (`b1e8199`, seed 0–2) | `v1` | [Mục EXP-05](#exp-05--transformer-nhân-quả-với-lịch-sử-5-khung) | ADE/FDE kiểm thử là 0,1332 ± 0,0121 / 0,2801 ± 0,0281 m. | Giảm ADE 23,4% và FDE 20,6% so với MLP, với thời gian huấn luyện trung bình cao hơn. |
| [EXP-06](#exp-06--đánh-giá-closed-loop-ở-mật-độ-thường) | 2026-12-06 | Sai số tích lũy khi hai mô hình tự lái trên giao thông normal. | `configs/eval_closed_loop.yaml` (`148590d`) | `v1` | [Mục EXP-06](#exp-06--đánh-giá-closed-loop-ở-mật-độ-thường) | Va chạm Expert 0,00%, MLP 45,33 ± 23,03%, Transformer 32,33 ± 27,65%. | ADE thấp vẫn đi kèm va chạm closed-loop. |
| [EXP-07](#exp-07--đánh-giá-closed-loop-ở-mật-độ-cao) | 2026-12-06 | Mật độ 1,5 làm tăng độ khó closed-loop. | `configs/eval_closed_loop.yaml` (`148590d`, dense) | `v1` | Cùng lệnh [EXP-06](#exp-06--đánh-giá-closed-loop-ở-mật-độ-thường) | Va chạm Expert 0,00%, MLP 56,67 ± 1,53%, Transformer 68,33 ± 19,50%. | So sánh cả khả năng đi tiếp và tỷ lệ va chạm. |
| [EXP-08](#exp-08--lượt-dagger-vòng-1-dừng-giữa-đánh-giá) | 2026-12-06 | Kiểm tra vòng thu thập và huấn luyện DAgger đầu tiên. | `configs/dagger.yaml` (`3e37b14`) | `v1-dagger1` | `scripts/run_dagger.py --config configs/dagger.yaml --through-iteration 1` | 39/200 episode đánh giá được ghi. | Dừng giữa đánh giá. |
| [EXP-09](#exp-09--ba-vòng-dagger-và-so-sánh-ghép-cặp-với-behavior-cloning) | 2026-12-07 | DAgger giảm va chạm khi đổi mật độ. | `configs/dagger.yaml` (`3e37b14`) | `v1-dagger1`–`v1-dagger3` | [Mục EXP-09](#exp-09--ba-vòng-dagger-và-so-sánh-ghép-cặp-với-behavior-cloning) | Vòng cuối đạt 28,33 ± 20,50% normal và 78,67 ± 21,22% dense. | Va chạm tăng ở dense so với BC. |
| [EXP-10](#exp-10--gán-nhãn-chỉ-dẫn-cho-dữ-liệu-v1) | 2026-12-06 | Gán nhãn toàn bộ cửa sổ theo quỹ đạo chuyên gia. | `configs/language.yaml` (`da2e083`) | `v1` | [Mục EXP-10](#exp-10--gán-nhãn-chỉ-dẫn-cho-dữ-liệu-v1) | 35.904 cửa sổ được gán nhãn trong 0,502 s. | `KEEP_LANE` chiếm 93,17% tập train. |
| [EXP-11](#exp-11--chạy-thử-chi-phí-huấn-luyện-ngôn-ngữ-trên-cpu) | 2026-12-07 | Ước lượng chi phí huấn luyện với prefix 12 vị trí và hai luồng. | `configs/model_transformer_language.yaml` (`a252546`, seed 0) | `v1` | [Mục EXP-11](#exp-11--chạy-thử-chi-phí-huấn-luyện-ngôn-ngữ-trên-cpu) | Dừng sau 10 epoch với tổng thời gian các epoch là 411,80 s. | Rút gọn phần đệm chung và dùng một luồng mỗi tiến trình cho lần chạy chính. |
| [EXP-12](#exp-12--huấn-luyện-ba-seed-và-ablation-open-loop-oracle-conditioned) | 2026-12-07 | Lệnh đúng giúp giảm sai số trên các cửa sổ thao tác. | `configs/model_transformer_language.yaml` (`4ab0b56`, seed 0–2) | `v1` | [Mục EXP-12](#exp-12--huấn-luyện-ba-seed-và-ablation-open-loop-oracle-conditioned) | ADE trên nhóm thao tác là 0,5921 m với lệnh đúng và 1,5791 m với lệnh ngẫu nhiên. | Lợi ích tập trung ở nhóm thao tác trong đánh giá oracle-conditioned. |
| [EXP-13](#exp-13--ablation-closed-loop-theo-lệnh-từ-trạng-thái-hiện-tại) | 2026-12-07 | Lệnh đúng tăng mức tuân thủ thao tác trong closed-loop. | `configs/eval_language.yaml`, checkpoint seed 0 | `v1` | [Mục EXP-13](#exp-13--ablation-closed-loop-theo-lệnh-từ-trạng-thái-hiện-tại) | Lệnh đúng và ngẫu nhiên cùng đạt 12/80 thao tác. Năm tình huống thử từ chối đều chuyển sang `KEEP_LANE`. | Ưu thế ADE open-loop chưa chuyển thành chênh lệch tuân thủ thao tác so với lệnh ngẫu nhiên. |
| [EXP-14](#exp-14--độ-trễ-suy-luận-và-lượng-tử-hóa-động-trên-cpu) | 2026-12-06 | Một luồng giảm độ trễ đuôi batch 1; lượng tử hóa động qint8 giảm thời gian chạy với mức đổi ADE nhỏ. | MLP & Transformer seed 0 (`b1e8199`), bộ đo `938a68d`, 1 và 6 luồng | `v1` | [Lệnh chạy](../release/README.md#tái-tạo-phép-đo-v1) | fp32 1 luồng: `predict` p95 là 0,918 ms (MLP) và 1,599 ms (Transformer). qint8 tăng ADE (0,176051 → 0,249139 m; 0,145830 → 0,233916 m). | Ưu tiên fp32 1 luồng; qint8 tăng cả p95 ở 1 luồng lẫn ADE. |
| [EXP-15](#exp-15--đo-bổ-sung-phase-8c-với-safetylayer-và-controller) | 2026-12-07 | Đo toàn bộ đường suy luận đến action cho một lịch sử được SafetyLayer chấp nhận. | Transformer fp32 seed 0, `configs/controller.yaml`, Windows, 1 luồng | `v1` | [Lệnh chạy](../release/README.md#tái-tạo-phép-đo-v1) | `predict` p50/p95 là 3,56095 / 10,753215 ms dưới tải nền thực tế (19,33 s). | Đã đo đường suy luận đến action; cần cùng HĐH, tải nền và lịch sử để tách chi phí. |
| [EXP-16](#exp-16--phát-lại-các-tình-huống-thất-bại-closed-loop) | 2026-12-07 | Phát lại cùng seed và checkpoint Phase 5 để đối chiếu waypoint mô hình với Expert. | `configs/eval_closed_loop.yaml` (`26718f5`), GIF 5 fps | `v1` | [Lệnh chạy](../results/gifs/README.md#tạo-lại-gif) | Transformer va chạm ở bước 15 và 131 (normal); MLP fallback 135 lần và đi 229,40 m (dense); Expert đi 664,11 m không va chạm. | Bộ lọc chấp nhận quỹ đạo ở cả hai vụ va chạm; phanh dự phòng lặp lại làm MLP mất khả năng tiến tiếp. |
| [EXP-17](#exp-17--độ-trễ-của-hai-gói-fp32-v10) | 2026-12-07 | Đo batch 1 từ quan sát đến action cho cả hai gói fp32 v1.0 trên CPU 1 luồng. | Hai gói fp32 seed 0 (Windows 11, i5-11400H, 1 luồng, `--return-command`) | `v1` | [Lệnh chạy](../release/README.md#tạo-và-đo-hai-gói-v10) | `predict` p50/p95: 1,162 / 1,982 ms (BC) và 1,237 / 2,062 ms (ngôn ngữ, prefix rỗng). | Cả hai hàng gồm SafetyLayer và controller; khung phát lại khác nhau và prefix rỗng bỏ qua kiểm tra câu lệnh. |
| [EXP-18](#exp-18--huấn-luyện-mô-hình-ngôn-ngữ-tối-đa-60-epoch-trên-colab) | 2026-12-09 | Cho phép tới 60 epoch giúp mô hình ngôn ngữ, vốn chọn epoch 30/30 ở hai seed, theo lệnh tốt hơn. | `configs/model_transformer_language_e60.yaml` (`16c3a85`, seed 0–2), Colab CPU | `v1` | [Mục EXP-18](#exp-18--huấn-luyện-mô-hình-ngôn-ngữ-tối-đa-60-epoch-trên-colab) | Early stopping dừng ở 28 / 42 / 36 epoch. ADE thao tác với lệnh đúng 0,5894 ± 0,0307 m. Closed-loop thao tác: lệnh đúng 18/80, ngẫu nhiên 16/80. | Huấn luyện dài hơn không tạo khác biệt rõ giữa lệnh đúng và lệnh ngẫu nhiên. |
| [EXP-19](#exp-19--cửa-sổ-phản-hồi-4-s-trong-closed-loop) | 2026-12-09 | Cửa sổ phản hồi 2 s quá ngắn nên lệnh đúng không vượt lệnh ngẫu nhiên trong closed-loop. | `configs/eval_language_r4.yaml` (`e288827`), checkpoint seed 0 của EXP-12, Colab CPU | `v1` | [Mục EXP-19](#exp-19--cửa-sổ-phản-hồi-4-s-trong-closed-loop) | Thao tác: lệnh đúng 33/80, ngẫu nhiên 13/80, prefix rỗng 4/80, Phase 4 1/80. McNemar p = 1,9 × 10⁻⁶. | Cửa sổ 2 s là nguyên nhân chính của khoảng cách open-loop/closed-loop ở EXP-13. |
| [EXP-20](#exp-20--dự-đoán-waypoint-từ-lịch-sử-ảnh-xám) | 2026-12-09 | Lịch sử ảnh xám góc nhìn từ trên xuống đủ để vượt mốc vận tốc không đổi. | `configs/model_pixels.yaml`, `configs/eval_closed_loop_pixels.yaml` (`54c55ee`, seed 0–2), Colab CPU | `v1-pixels` | [Lệnh chạy](../results/pixels_v1.md#nguồn-số-liệu-và-thời-gian-chạy) | ADE test 0,3879 ± 0,0312 m. Va chạm normal 22,33 ± 4,73%, dense 67,67 ± 11,15%. | Âm tính. ADE kém mốc 0,2199 m. Ở normal, quãng đường ngắn và fallback thường xuyên đi kèm tỷ lệ va chạm thấp hơn Transformer. |
| [EXP-21](#exp-21--pixel-cnn-có-tốc-độ-ego) | 2026-12-09 | Tốc độ xe chủ tại khung hiện tại giúp CNN vượt mốc vận tốc không đổi. | `configs/model_pixels_speed.yaml`, `configs/eval_closed_loop_pixels_speed.yaml` (`3d0add3`, seed 0–2), Colab CPU | `v1-pixels` | [Lệnh chạy](colab-phase10.md#exp-21--thêm-tốc-độ-hiện-tại-của-ego) | ADE test 0,1710 ± 0,0040 m. Va chạm normal 35,33 ± 18,15%, dense 77,00 ± 12,17%. | Vượt mốc 0,2199 m. Tốc độ là tín hiệu thiếu quan trọng nhất trong hai thay đổi đã thử. Va chạm closed-loop vẫn cao. [Báo cáo](../results/pixels_speed_v1.md) |
| [EXP-22](#exp-22--kiểm-tra-ảnh-hưởng-của-quy-mô-dữ-liệu-ảnh) | 2026-12-09 | Tăng số episode giúp CNN chỉ dùng ảnh vượt mốc vận tốc không đổi. | `configs/model_pixels_v2.yaml`, `configs/eval_closed_loop_pixels_v2.yaml` (`3d0add3`, seed 0–2), Colab CPU | Train `v2-pixels`, so sánh trên test `v1-pixels`. | [Lệnh chạy](colab-phase10.md#exp-22--tăng-số-episode-huấn-luyện) | ADE 0,2888 ± 0,0158 m trên test v1 và 0,2609 ± 0,0131 m trên test v2. Va chạm normal 19,67 ± 4,16%, dense 60,67 ± 8,39%. | Tăng dữ liệu giúp ít hơn bổ sung tốc độ trên cùng test v1. Mô hình chưa vượt mốc 0,2199 m. [Báo cáo](../results/pixels_v2.md) |
| [EXP-23](#exp-23--tốc-độ-ego-với-dữ-liệu-ảnh-v2) | 2026-12-09 | Kết hợp tốc độ ego hiện tại và tập ảnh lớn hơn giúp CNN vượt Transformer Phase 4 về ADE test. | `configs/model_pixels_speed_v2.yaml`, `configs/eval_closed_loop_pixels_speed_v2.yaml` (`3758522`, seed 0–2), Colab CPU | Train `v2-pixels`, báo test v2 và so sánh trên test `v1-pixels`. | [Lệnh chạy](colab-phase10.md#exp-23--kết-hợp-tốc-độ-ego-và-dữ-liệu-v2) | ADE 0,16076 ± 0,00049 m trên test v1 và 0,14161 ± 0,00099 m trên test v2. Va chạm normal 41,00 ± 19,08%, dense 80,00 ± 18,03%. | Âm tính theo mốc 0,1332 m trên test v1. ADE cải thiện so với EXP-21. Va chạm closed-loop vẫn cao. [Báo cáo](../results/pixels_speed_v2.md) |
| [EXP-24](#exp-24--điều-kiện-hóa-pixel-cnn-bằng-chỉ-dẫn) | 2026-12-09 | CNN có ảnh, tốc độ ego và chỉ dẫn đi theo lệnh đúng thường xuyên hơn khi đổi làn hoặc đổi tốc độ. | `configs/model_pixels_speed_language.yaml`, `configs/eval_language_pixels_v2.yaml` (`6c891f4`, open-loop seed 0–2, closed-loop seed 0), Colab CPU | `v2-pixels` với nhãn theo cửa sổ từ Phase 7. | [Lệnh chạy](colab-phase10.md#exp-24--điều-kiện-hóa-policy-ảnh-bằng-chỉ-dẫn) | Lệnh đúng đạt 32/80 thao tác, ngẫu nhiên 19/80, rỗng 21/80. McNemar p < 0,05 trong cả hai phép so. | Đạt tiêu chí trên checkpoint seed 0. Tuân thủ thao tác với lệnh đúng là 40%. Bộ phân tích dựa trên luật xử lý cách diễn đạt. [Báo cáo](../results/language_pixels_v2.md) |
| [EXP-25](#exp-25--tăng-trọng-số-lấy-mẫu-cho-sang-phải-và-tăng-tốc) | 2026-12-10 | Trọng số lấy mẫu gấp bốn cho `LANE_RIGHT` và `SPEED_UP` tăng tỷ lệ hoàn tất closed-loop. | Baseline EXP-24 và fine-tune ghép cặp `matched`/`targeted` (seed 0–2, Windows CPU) | `v2-pixels` (128 episode train) | [Quy trình tái lập](maneuver-ablation.md#các-lệnh-powershell-đã-chạy) | Matched và targeted cùng đạt 28/60 `LANE_RIGHT` (5 thắng / 5 thua) và 0/75 `SPEED_UP`; va chạm 25/300 vs 21/300. | Âm tính. Toàn bộ 1.960 cửa sổ train `SPEED_UP` có tốc độ đầu ≤ 22,78 m/s trong khi đánh giá phát lệnh ở 25 m/s. |
| [EXP-26](#exp-26--bổ-sung-cửa-sổ-tăng-tốc-gần-25-ms) | 2026-12-10 | Bổ sung cửa sổ `SPEED_UP` neo ở 24–26 m/s giúp tăng tỷ lệ hoàn tất tăng tốc. | Fine-tune 128 bước arm A/B từ checkpoint EXP-24 (seed 0–2; lặp lại seed 3–5, Colab CPU) | `v2-pixels` + 303 cửa sổ từ 81 episode train `v2-pixels-speedup` | [Lệnh chạy](speedup-data.md) | Lượt đầu: B đạt 0/25, 0/25, 17/25 (A: 0/75). Lặp lại seed 3–5: cả A và B đạt 0/75 (0/3 seed vượt A, p = 1). | Âm tính khi lặp lại đăng ký trước (0/3 vs ngưỡng 2/3); tín hiệu 17/75 ở lượt đầu chỉ nằm ở riêng seed 2. |
| [EXP-27](#exp-27--tăng-tầm-nhìn-trước-của-pure-pursuit-khi-đổi-làn) | 2026-12-10 | Tăng tầm nhìn trước giúp Pure Pursuit bám phần lệch ngang của waypoint và hoàn tất nhiều lượt đổi làn hơn. | Checkpoint EXP-24 seed 0–2, sàng lọc 0,5/0,7/0,9 s trên `200000–200099`, xác nhận 0,9 s trên `100000–100099` (`23bc55f`, Colab CPU) | `v2-pixels` | [Lệnh chạy](lane-lookahead.md) | Đổi làn tăng 39/105 → 90/105 (p = 5,645556938604912 × 10⁻¹²); fallback đổi làn tăng 46,39% → 66,43%; va chạm 23/300 → 24/300 (tăng ở 2/3 seed). | Đánh đổi rõ rệt, không phải cải thiện miễn phí; cần kiểm tra replay tương tác giữa Pure Pursuit 0,9 s và `SafetyLayer`. |
| [EXP-28](#exp-28--encoder-siglip-cố-định-cho-ảnh-và-chỉ-dẫn) | 2026-12-11 | V đạt test ADE ≤ EXP-23; T dùng câu nguyên văn hoàn tất nhiều thao tác hơn ngẫu nhiên và rỗng (p < 0,05). | `configs/model_siglip_{vision,text}.yaml`, `configs/eval_siglip.yaml` (`a7346a4`, Colab T4) | `v2-pixels` + cache SigLIP cố định | [Lệnh chạy](pretrained-encoders.md) | V: test ADE 0,18393 ± 0,02191 m (> 0,14160644024513125 m). T: 27/80 vs 20/80 (p = 0,015625) và 7/80 (p = 0,0000019073486328125), nhưng fallback 2.040/2.400 (85,00%). | V không đạt ngưỡng ADE (bỏ V+T). T chỉ đạt tiêu chí về mặt kỹ thuật, bị nhiễu nặng bởi phanh dự phòng `SafetyLayer`; tín hiệu sạch chỉ ở `LANE_LEFT` 7/15 vs 0/15. |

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
| **Kết quả** | 700 episode normal. Expert đạt 0,00% va chạm và 657,75 m. MLP đạt 45,33 ± 23,03% và 493,22 ± 14,82 m. Transformer đạt 32,33 ± 27,65% và 521,89 ± 63,04 m. Tổng 1.400 episode ở cả hai mật độ mất 2.365,65 s trên Intel Core i5-11400H với 6 tiến trình, mỗi tiến trình dùng 1 luồng PyTorch. Thời gian tính cả lúc nối lại tiến trình bị dừng và chạy các checkpoint dense còn thiếu. [Bảng đầy đủ](../results/closed_loop_v1.md) |
| **Kết luận** | Cả hai mô hình gặp va chạm trong vòng lặp dù sai số waypoint nhỏ trên dữ liệu chuyên gia. Các va chạm với xe phía trước và trường hợp trôi gần nửa bề rộng làn có thể xảy ra khi bộ lọc vẫn chấp nhận quỹ đạo. [Ví dụ kèm seed](learning/phase-05.md#ba-tình-huống-thất-bại-có-thể-tái-hiện) |

### EXP-07 — Đánh giá closed-loop ở mật độ cao

| Trường | Nội dung |
|---|---|
| **Ngày** | 2026-12-06 |
| **Giả thuyết** | Tăng mật độ khiến xe thường gặp các khoảng trống nhỏ hơn, có thể làm tăng va chạm hoặc giảm quãng đường đi được. |
| **Config** | Cùng commit, checkpoint và seed môi trường như EXP-06. Giữ 50 xe nền và tăng `vehicles_density` từ 1,0 lên 1,5. HighwayEnv 1.12.2 tạo xe nền với tham số khoảng cách bằng `1 / vehicles_density`. |
| **Phiên bản dữ liệu** | `v1`, dùng nguyên checkpoint và chuẩn hóa của EXP-06. |
| **Lệnh chạy** | Cùng lệnh với EXP-06. Cấu hình chạy cả hai mật độ trong một lần. |
| **Kết quả** | 700 episode dense. Expert đạt 0,00% va chạm và 591,96 m. MLP đạt 56,67 ± 1,53% và 211,80 ± 9,54 m, với tỷ lệ từ chối 49,66 ± 6,63%. Transformer đạt 68,33 ± 19,50% và 315,86 ± 80,81 m. Thời gian chung là 2.365,65 s. [Bảng đầy đủ](../results/closed_loop_v1.md) |
| **Kết luận** | So cùng checkpoint, tỷ lệ va chạm của MLP seed 1 đổi từ 51,00% sang 58,00% và Transformer seed 2 từ 13,00% sang 49,00%. Quãng đường đổi từ 493,79 sang 212,24 m với MLP và từ 594,37 sang 403,74 m với Transformer. [Ba lần phát lại định tính](learning/phase-05.md#ba-tình-huống-thất-bại-có-thể-tái-hiện) |

CSV từng episode, cấu hình hiệu lực và thời gian chạy nằm trong `$HWIL_DATA_ROOT/eval/closed_loop_v1_<mốc_UTC>/`. Bảng tổng hợp đo tỷ lệ va chạm trên mỗi episode và độ phân tán qua seed huấn luyện. Nhóm Expert chạy một lượt cho mỗi mật độ. Các chính sách học máy có ba lượt tại mỗi mật độ.

### EXP-08 — Lượt DAgger vòng 1 dừng giữa đánh giá

| Trường | Nội dung |
|---|---|
| **Ngày** | 2026-12-06 |
| **Giả thuyết** | Vòng đầu tiên có thể thu thập và huấn luyện lại Transformer trên các trạng thái đã đi qua trong mô phỏng. |
| **Config** | `configs/dagger.yaml`, commit sạch `3e37b14`, seed thu thập 1000–1023, seed huấn luyện 0. |
| **Phiên bản dữ liệu** | `v1` + `v1-dagger1` của lượt Linux trong gói bàn giao. |
| **Lệnh chạy** | `.venv/bin/python scripts/run_dagger.py --config configs/dagger.yaml --through-iteration 1` |
| **Kết quả** | Thu thập mất 109,96 s. Huấn luyện mất 137,97 s và đạt ADE val 0,1311 m ở epoch 31. Có 39/200 bản ghi đánh giá và chưa có tổng kết vòng. |
| **Kết luận** | Đã tạo dữ liệu và checkpoint. Đánh giá dở dang nên chưa có tỷ lệ va chạm cho cả vòng. |

### EXP-09 — Ba vòng DAgger và so sánh ghép cặp với Behavior Cloning

| Trường | Nội dung |
|---|---|
| **Ngày** | 2026-12-07 |
| **Giả thuyết** | Dữ liệu trạng thái mà chính sách đã đi qua giúp giảm va chạm closed-loop, đặc biệt ở mật độ cao. |
| **Config** | `configs/dagger.yaml`, commit sạch `3e37b14`. Seed thu thập 1000–1071, 24 episode/vòng. Vòng 1 và 2 huấn luyện seed 0. Vòng 3 huấn luyện seed 0–2. Mỗi mật độ đánh giá 100 seed từ 100000 đến 100099. |
| **Phiên bản dữ liệu** | Train gộp `v1` qua `v1-dagger3`, val/test giữ nguyên từ `v1`, mốc BC lấy từ EXP-06/07. |
| **Lệnh chạy** | Với `HWIL_DATA_ROOT` chứa v1, các checkpoint BC và CSV từng episode Phase 5, chạy `.venv/Scripts/python.exe scripts/run_dagger.py --config configs/dagger.yaml --results-dir "$env:HWIL_DAGGER_RESULTS"`. Đặt `HWIL_DAGGER_RESULTS` tới thư mục xuất báo cáo và đặt `OPENBLAS_NUM_THREADS=1`, `OMP_NUM_THREADS=1`. |
| **Kết quả** | Tạo 72 episode, gồm 9 tập va chạm ở vòng cuối, và thêm 5.172 cửa sổ train. Tổng thời gian lệnh là 4.251,06 s. Ở vòng cuối, tỷ lệ va chạm normal là 28,33 ± 20,50% và dense là 78,67 ± 21,22%. Năm lượt huấn luyện mất 325,05 / 440,16 / 413,63 / 200,51 / 159,94 s theo thứ tự chạy. [Bảng theo vòng và danh sách seed ghép cặp](../results/dagger_v1.md) |
| **Kết luận** | So với BC, vòng 3 giảm trung bình 4,00 điểm phần trăm ở mật độ thường và tăng 10,33 điểm phần trăm ở mật độ cao. Với seed huấn luyện 0, số va chạm dense tăng từ 79/100 lên 97/100 giữa vòng 1 và 2 dù ADE val giảm. Giả thuyết giảm va chạm ở mật độ cao bị bác bỏ trong lượt chạy này. |

Lượt DAgger chạy trên Windows 11 và CPU Intel Core i5-11400H. Các hàng BC dùng kết quả Linux đã đo và cùng seed môi trường, cấu hình mô phỏng và phiên bản thư viện. Báo cáo lưu thời gian từng vòng, còn checkpoint và `runs/dagger_v1/run.json` lưu số liệu và nguồn gốc cấu hình.

### EXP-10 — Gán nhãn chỉ dẫn cho dữ liệu v1

| Trường | Nội dung |
|---|---|
| **Ngày** | 2026-12-06 |
| **Giả thuyết** | Gán được nhãn cho toàn bộ cửa sổ của phân chia v1. `KEEP_LANE` sẽ chiếm đa số vì phần lớn cửa sổ ít đổi làn và có thay đổi tốc độ nhỏ. |
| **Config** | `configs/language.yaml` tại commit `da2e083`, seed 42, ngưỡng tăng và giảm tốc đều 1 m/s, độ dài token tối đa 12. Cửa sổ dùng K=5 và N=10 từ `configs/dataset_v1.yaml`. |
| **Phiên bản dữ liệu** | `v1`, dùng phân chia theo episode từ EXP-03. |
| **Lệnh chạy** | Đặt `HWIL_DATA_ROOT` tới thư mục chứa `datasets/v1` rồi chạy `.venv/bin/python scripts/label_instructions.py --config configs/language.yaml`. |
| **Kết quả** | Gán nhãn 35.904 cửa sổ trong 0,502 s. Có 25.160 cửa sổ train, 5.440 val và 5.304 test. `KEEP_LANE` chiếm lần lượt 93,17%, 93,11% và 92,19%. Từ vựng có 31 mục, gồm hai token đặc biệt. [Bảng phân bố theo lớp](../results/language_v1_labels.md) |
| **Kết luận** | Cả năm nhãn đều xuất hiện trong từng tập, với tỷ lệ giữ làn vượt 92%. Ở Phase 7B, thử lấy mẫu theo trọng số nghịch đảo căn bậc hai của tần suất trên train, giữ phân bố val/test và đo mức tuân thủ theo từng lớp. |

### EXP-11 — Chạy thử chi phí huấn luyện ngôn ngữ trên CPU

| Trường | Nội dung |
|---|---|
| **Ngày** | 2026-12-07 |
| **Giả thuyết** | Cấu hình prefix đủ 12 vị trí và hai luồng hoàn thành 30 epoch trong khoảng 20 phút. |
| **Config** | `configs/model_transformer_language.yaml` tại commit sạch `a252546`, seed 0, hai luồng PyTorch. |
| **Phiên bản dữ liệu** | `v1`, quỹ đạo chuyên gia IDM/MOBIL. |
| **Lệnh chạy** | `python scripts/train.py --config configs/model_transformer_language.yaml --seed 0 --runs-dir $pilotRuns`, với `$pilotRuns` là thư mục đầu ra mới. |
| **Kết quả** | Dừng sau epoch 10. Tổng thời gian ghi cho 10 epoch là 411,80 s. Mỗi epoch mất 23,28–63,79 s. ADE val tốt nhất đến lúc dừng là 0,1046 m. |
| **Kết luận** | Tốc độ những epoch cuối khiến bản chạy thử có nguy cơ vượt ngân sách. Lần chạy chính giảm xuống một luồng mỗi tiến trình và cắt phần đệm cuối chung của batch. Hai thay đổi cùng điều kiện tải CPU khiến số thời gian chỉ có giá trị mô tả. |

### EXP-12 — Huấn luyện ba seed và ablation open-loop oracle-conditioned

| Trường | Nội dung |
|---|---|
| **Ngày** | 2026-12-07 |
| **Giả thuyết** | Lệnh khớp hành vi chuyên gia giảm sai số trên các cửa sổ đổi làn hoặc đổi tốc độ so với lệnh khác ngẫu nhiên. |
| **Config** | `configs/model_transformer_language.yaml` tại commit sạch `4ab0b56`, seed 0–2, lấy mẫu train theo nghịch đảo căn bậc hai của số cửa sổ mỗi lớp. `configs/eval_language.yaml` tại commit sạch `e35fa49` cho open-loop. |
| **Phiên bản dữ liệu** | `v1`, dùng cùng split và thống kê chuẩn hóa với Transformer Phase 4. |
| **Lệnh chạy** | Dùng vòng lặp ba seed và `scripts/eval_language.py --section open` theo cấu hình tái lập. [Lệnh đầy đủ](language.md#huấn-luyện-và-đánh-giá-phase-7b) |
| **Kết quả** | Seed 0–2 mất 495,46 / 494,62 / 457,01 s huấn luyện. Epoch tốt nhất là 30 / 30 / 24. Open-loop mất 18,58 s. Trên 414 cửa sổ thao tác test, ADE là 0,5921 ± 0,0115 m với lệnh đúng và 1,5791 ± 0,0478 m với lệnh ngẫu nhiên. Prefix rỗng đạt 1,0721 ± 0,0305 m và đối chứng đạt 1,0650 ± 0,0490 m. Độ lệch chuẩn mẫu tính qua ba seed. [Bảng ADE/FDE](../results/language_v1.md#open-loop-oracle-conditioned) |
| **Kết luận** | Lệnh đúng giúp dự đoán tốt hơn ở nhóm thao tác. Trên toàn bộ test, ADE là 0,1388 ± 0,0514 m với lệnh đúng và 0,1332 ± 0,0121 m với Phase 4. Open-loop dùng nhãn từ tương lai chuyên gia, nên kết quả này đo mức bắt chước có điều kiện oracle. |

### EXP-13 — Ablation closed-loop theo lệnh từ trạng thái hiện tại

| Trường | Nội dung |
|---|---|
| **Ngày** | 2026-12-07 |
| **Giả thuyết** | Lệnh đúng giúp chính sách thực hiện thao tác được yêu cầu thường xuyên hơn lệnh khác ngẫu nhiên. |
| **Config** | `configs/eval_language.yaml` ở hai commit sạch `4ab0b56` và `e35fa49`. Checkpoint seed 0 được chọn trước. 100 seed môi trường ghép cặp, mật độ v1, 6 s mỗi episode, 2 s phản hồi và ngưỡng tốc độ 1 m/s. |
| **Phiên bản dữ liệu** | `v1`, checkpoint Behavior Cloning ngôn ngữ và Transformer Phase 4 từ cùng split. |
| **Lệnh chạy** | `scripts/eval_language.py --section closed` theo cấu hình tái lập. Lượt đầu giữ seed `100000`–`100049`, lượt sau hoàn tất seed `100050`–`100099`, rồi gộp bằng `scripts/report_language.py --closed-tail`. [Lệnh đầy đủ](language.md#huấn-luyện-và-đánh-giá-phase-7b) |
| **Kết quả** | 400 episode và 5 tình huống thử từ chối trong 1.326,78 s tính từ lúc bắt đầu phần đầu tới lúc hoàn tất phần sau. Theo thứ tự lệnh đúng, lệnh ngẫu nhiên, prefix rỗng và đối chứng Phase 4, tỷ lệ tuân thủ là 32%, 31%, 24%, 21% và tỷ lệ va chạm là 9%, 12%, 9%, 11%. Cả năm lệnh thử không hợp lệ đều bị từ chối và thay bằng `KEEP_LANE`. [Bảng theo lớp](../results/language_v1.md#closed-loop) |
| **Kết luận** | Trên nhóm thao tác, lệnh đúng và ngẫu nhiên cùng đạt 12/80. Lệnh đúng có 4/15 lượt sang làn trái và 8/20 lượt giảm tốc thành công. Sang làn phải và tăng tốc đều đạt 0. Một checkpoint và cửa sổ phản hồi 2 s giới hạn phạm vi diễn giải kết quả. |

### EXP-14 — Độ trễ suy luận và lượng tử hóa động trên CPU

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

### EXP-15 — Đo bổ sung Phase 8C với SafetyLayer và controller

| Trường | Nội dung |
|---|---|
| **Ngày** | 2026-12-07 |
| **Giả thuyết** | Có thể đo độ trễ của toàn bộ đường suy luận đến action cho một lịch sử được SafetyLayer chấp nhận. |
| **Config** | Transformer fp32 seed 0 từ EXP-14, `configs/controller.yaml`, Windows, một luồng, batch 1, 100 lượt làm nóng và 1.000 lượt đo. |
| **Phiên bản dữ liệu** | `v1`. ADE dùng 5.304 cửa sổ test. Độ trễ đo lặp lại trên lịch sử được chấp nhận đầu tiên trong tập test. |
| **Lệnh chạy** | `scripts/bench_latency.py --threads 1 --return-command` với gói Transformer fp32. [Lệnh đầy đủ](../release/README.md#tái-tạo-phép-đo-v1) |
| **Kết quả** | Lượt thử đầu dừng với `INFEASIBLE_ACCEL` tại lịch sử đầu tiên. Lượt sau đo trên lịch sử được chấp nhận đầu tiên, với p50/p95 của `predict` là 3,56095 / 10,753215 ms. Lệnh đo mất 19,33 s. Các tiến trình Python chạy sẵn dùng khoảng 105,67 s CPU giữa hai lần đọc bộ đếm tải. [Kết quả và tải máy](../results/latency_v1.md) |
| **Kết luận** | Đã đo đường suy luận đến action với tải nền thực tế. Cần đo cùng hệ điều hành, tải nền và lịch sử để tách chi phí riêng của SafetyLayer và controller. |

### EXP-16 — Phát lại các tình huống thất bại closed-loop

| Trường | Nội dung |
|---|---|
| **Ngày** | 2026-12-07 |
| **Giả thuyết** | Phát lại cùng seed và checkpoint của Phase 5 sẽ tái hiện hai vụ va chạm của Transformer và tình huống MLP dừng do phanh dự phòng. Quỹ đạo Expert từ cùng trạng thái giúp đối chiếu các waypoint. |
| **Config** | `configs/eval_closed_loop.yaml` tại commit `26718f5`. GIF ghi 5 khung mỗi giây, với 1 khung cho mỗi bước được chọn. |
| **Phiên bản dữ liệu** | Checkpoint và thống kê chuẩn hóa từ v1, như EXP-06 và EXP-07. |
| **Lệnh chạy** | Bốn lệnh `scripts/render_episode.py` trong [hướng dẫn tạo GIF](../results/gifs/README.md#tạo-lại-gif). |
| **Kết quả** | Transformer va chạm ở bước 15 và 131 trong hai tập normal. MLP chạy đủ 150 bước trong dense, đi 229,40 m và kích hoạt phanh dự phòng 135 lần. Expert chạy đủ 150 bước trên cùng seed normal với ca tông đuôi và đi 664,11 m. [Bốn đoạn phát lại](../results/gifs/README.md) |
| **Kết luận** | Bộ lọc waypoint chấp nhận các dự đoán ở cả hai vụ va chạm. Tập MLP cho thấy số lần phanh đáng kể đi kèm mất khả năng tiến về phía trước dù xe tránh được va chạm. |

Bốn GIF có tổng dung lượng 1.153.068 byte. Trong lượt xuất trên Windows, thời gian phát lại và ghi ảnh cho từng GIF theo thứ tự các lệnh là 33,39 s, 88,15 s, 81,30 s và 52,20 s. Các lượt chạy tuần tự với một luồng PyTorch.

### EXP-17 — Độ trễ của hai gói fp32 v1.0

| Trường | Nội dung |
|---|---|
| **Ngày** | 2026-12-07 |
| **Giả thuyết** | Có thể đo batch 1 từ quan sát đến action cho cả hai gói cuối trên CPU một luồng. |
| **Config** | Intel Core i5-11400H, Windows 11 build 26300, PyTorch 2.10.0+cpu, một luồng, batch 1, 100 lượt làm nóng và 1.000 lượt đo mỗi gói. Bản ngôn ngữ dùng prefix rỗng. Hai checkpoint seed 0 lấy từ Phase 4 và lượt huấn luyện chính Phase 7. |
| **Phiên bản dữ liệu** | `v1`, 5.304 cửa sổ test mỗi gói. Cửa sổ đo độ trễ là lịch sử đầu tiên qua SafetyLayer của từng gói. |
| **Lệnh chạy** | `scripts/bench_latency.py --threads 1 --warmup 100 --calls 1000 --return-command` với hai gói fp32. [Các lệnh đầy đủ](../release/README.md#tạo-và-đo-hai-gói-v10) |
| **Kết quả** | p50 / p95 của `predict` là 1,162 / 1,982 ms cho BC và 1,237 / 2,062 ms cho gói ngôn ngữ. Lệnh mất 8,17 s, với CPU toàn máy 21% trước và 43% sau lệnh. [Bảng và CSV](../results/latency_v1.md#đo-lại-hai-gói-phát-hành-v10) |
| **Kết luận** | Cả hai hàng bao gồm SafetyLayer và controller. Khung phát lại khác nhau giữa hai gói và phép đo prefix rỗng bỏ qua kiểm tra câu lệnh, nên số đo chỉ mô tả các đường chạy đã đo. |

### EXP-18 — Huấn luyện mô hình ngôn ngữ tối đa 60 epoch trên Colab

| Trường | Nội dung |
|---|---|
| **Ngày** | 2026-12-09 |
| **Giả thuyết** | Ở EXP-12, seed 0 và 1 chọn checkpoint ở epoch cuối 30/30, nên mô hình có thể chưa hội tụ. Cho phép tới 60 epoch sẽ giảm ADE thao tác và tăng khoảng cách tuân thủ giữa lệnh đúng và lệnh ngẫu nhiên trong closed-loop. |
| **Config** | `configs/model_transformer_language_e60.yaml` tại commit `16c3a85`, chỉ khác cấu hình chính ở `epochs: 60`, seed 0–2. `configs/eval_language.yaml` giữ nguyên như EXP-12/13. Chạy trên Google Colab, runtime CPU High-RAM 8 vCPU, Python 3.12, PyTorch 2.10.0+cpu, mỗi tiến trình một luồng. Phần cứng khác i5-11400H của EXP-12/13. |
| **Phiên bản dữ liệu** | `v1`, cùng split, nhãn lệnh và thống kê chuẩn hóa với EXP-12. Checkpoint lưu ở `$HWIL_DATA_ROOT/runs/phase7c-e60-colab/`. |
| **Lệnh chạy** | Với `HWIL_DATA_ROOT` trỏ tới bản sao dữ liệu, `OMP_NUM_THREADS=1` và `MPLBACKEND=Agg`: chạy song song `python scripts/train.py --config configs/model_transformer_language_e60.yaml --seed $s --runs-dir $HWIL_DATA_ROOT/runs/phase7c-e60-colab` cho `s` = 0, 1, 2. Sau đó chạy `python scripts/eval_language.py --config configs/eval_language.yaml --runs-dir $HWIL_DATA_ROOT/runs/phase7c-e60-colab --section open`, cùng lệnh với `--section closed`, rồi `python scripts/report_language.py --open-run <thư mục open> --closed-run <thư mục closed>`. |
| **Kết quả** | Huấn luyện mất 198 / 292 / 256 s tính cả khởi động. Early stopping dừng ở 28 / 42 / 36 epoch, với epoch tốt nhất 21 / 35 / 29 theo báo cáo. Open-loop mất 7,92 s và closed-loop mất 690,67 s. Trên 414 cửa sổ thao tác test, ADE là 0,5894 ± 0,0307 m với lệnh đúng và 1,5972 ± 0,0281 m với lệnh ngẫu nhiên, so với 0,5921 ± 0,0115 và 1,5791 ± 0,0478 m ở EXP-12. Trong closed-loop, theo thứ tự lệnh đúng, lệnh ngẫu nhiên, prefix rỗng và Phase 4, số thao tác thành công là 18/80, 16/80, 10/80 và 1/80. Tỷ lệ va chạm toàn bộ là 7%, 7%, 9% và 11%. Lệnh đúng đạt 18/20 lượt giảm tốc và 0/15 sang làn trái, so với 8/20 và 4/15 ở EXP-13. Năm lệnh thử không hợp lệ đều bị từ chối. [Bảng đầy đủ và so sánh](../results/language_v1_e60.md) |
| **Kết luận** | Giả thuyết không được ủng hộ. Mô hình không còn bị cắt ở giới hạn epoch, nhưng ADE thao tác gần như không đổi. Lệnh đúng chỉ hơn lệnh ngẫu nhiên 2/80 thao tác, quá nhỏ để coi là khác biệt với một checkpoint và 100 seed môi trường. Phase 4 giữ nguyên 21/100 trên phần cứng mới, cho thấy pipeline đánh giá ổn định. Mô hình học giảm tốc nhưng vẫn không đổi làn hay tăng tốc theo lệnh, nên số epoch không phải nút thắt chính. Nguyên nhân có thể là dữ liệu thao tác hiếm hoặc cửa sổ phản hồi 2 s, nhưng chưa được kiểm chứng. Giữ checkpoint 30 epoch cho bản phát hành v1.0. |

### EXP-19 — Cửa sổ phản hồi 4 s trong closed-loop

| Trường | Nội dung |
|---|---|
| **Ngày** | 2026-12-09 |
| **Giả thuyết** | Ở EXP-13, lệnh đúng và lệnh ngẫu nhiên cùng đạt 12/80 thao tác vì cửa sổ 2 s không đủ để hoàn tất đổi làn hoặc đổi tốc độ. Nếu cho 4 s, lệnh đúng sẽ vượt lệnh ngẫu nhiên. |
| **Config** | `configs/eval_language_r4.yaml` tại commit `e288827`, chỉ khác `configs/eval_language.yaml` ở `response_steps: 20`. Lệnh đến ở bước 5 và cửa sổ kết thúc ở 4,8 s trong giới hạn 6 s. Cùng checkpoint seed 0 với EXP-12/13 (`runs/phase7b-windows-compact`, SHA-256 `7482d4b5…`), cùng 100 seed môi trường `100000`–`100099`. Chạy trên Google Colab, CPU High-RAM 8 vCPU, một luồng mỗi tiến trình. |
| **Phiên bản dữ liệu** | `v1`, cùng split với EXP-12/13. |
| **Lệnh chạy** | `python scripts/eval_language.py --config configs/eval_language_r4.yaml --runs-dir $HWIL_DATA_ROOT/runs/phase7b-windows-compact --section closed`, rồi `python scripts/report_language.py --open-run <lượt open-loop của EXP-12> --closed-run <thư mục closed mới>`. |
| **Kết quả** | Closed-loop mất 699,01 s. Trên 80 episode thao tác, lệnh đúng đạt 33/80, lệnh ngẫu nhiên 13/80, prefix rỗng 4/80 và Phase 4 1/80, so với 12/80, 12/80, 4/80 và 1/80 ở EXP-13. McNemar chính xác hai phía: lệnh đúng hơn lệnh ngẫu nhiên ở 20 cặp và kém ở 0 cặp (p = 1,9 × 10⁻⁶); so với prefix rỗng là 29 và 0 cặp (p = 3,7 × 10⁻⁹). Theo lớp, lệnh đúng đạt 8/15 sang trái, 3/20 sang phải, 2/25 tăng tốc, 20/20 giảm tốc và 18/20 giữ làn. Tỷ lệ va chạm toàn bộ là 6% với lệnh đúng và 10% với lệnh ngẫu nhiên. [Bảng đầy đủ](../results/language_v1_r4.md) |
| **Kết luận** | Giả thuyết được ủng hộ. Mô hình có dùng chỉ dẫn trong closed-loop, nhưng cần hơn 2 s để hoàn tất thao tác, nên EXP-13 đã đánh giá thấp nó. Sang phải và tăng tốc vẫn yếu (3/20 và 2/25), nên dữ liệu thao tác hiếm vẫn là giới hạn tiếp theo. Kết quả chỉ dựa trên một checkpoint. Lượt chạy đầu tiên của thí nghiệm này bị loại vì lệnh trỏ nhầm tới `runs/transformer_language_v1`, nơi chứa checkpoint chạy thử 4 epoch của EXP-11 (SHA-256 `776cf946…`). `scripts/report_language.py` từ chối tạo báo cáo vì mã checkpoint không khớp lượt open-loop. Kết quả lượt đó được lưu riêng ở `$HWIL_DATA_ROOT/eval/phase9-r4-invalid/` và không dùng để so sánh. |

### EXP-20 — Dự đoán waypoint từ lịch sử ảnh xám

| Trường | Nội dung |
|---|---|
| **Ngày** | 2026-12-09 |
| **Giả thuyết** | CNN có thể khai thác hình học và chuyển động từ 5 khung ảnh xám 160×64 để dự đoán waypoint chính xác hơn mốc vận tốc không đổi và lái ổn định trong closed-loop. |
| **Config** | `configs/data_pixels_v1.yaml`, `configs/dataset_pixels_v1.yaml`, `configs/model_pixels.yaml`, `configs/eval_closed_loop_pixels.yaml` tại `54c55ee`. Seed huấn luyện 0–2. Colab CPU High-RAM 8 vCPU, Linux, `SDL_VIDEODRIVER=offscreen`. |
| **Phiên bản dữ liệu** | `v1-pixels`, 264 episode, cùng split với Phase 4 (`ef438cd2…`). |
| **Lệnh chạy** | [Lệnh thu thập, chia tập, huấn luyện và đánh giá](../results/pixels_v1.md#nguồn-số-liệu-và-thời-gian-chạy) |
| **Kết quả** | ADE/FDE test 0,3879 ± 0,0312 / 0,7335 ± 0,0648 m. Normal có va chạm 22,33 ± 4,73%, quãng đường 411,67 ± 52,70 m, fallback 41,76 ± 11,76% và từ chối 43,95 ± 12,23%. Dense có va chạm 67,67 ± 11,15%, quãng đường 246,39 ± 13,07 m. Closed-loop chạy 800 episode trong 1.371,18 s với 6 tiến trình. [Bảng đầy đủ và SHA-256 checkpoint](../results/pixels_v1.md) |
| **Kết luận** | Kết quả âm tính. ADE test cao hơn cả mốc vận tốc không đổi (0,2199 m) và Transformer Phase 4 (0,1332 ± 0,0121 m). Va chạm normal thấp hơn Transformer (32,33 ± 27,65%) đi kèm quãng đường ngắn hơn (Transformer đi được 521,89 ± 63,04 m). Tần suất fallback cho thấy lớp an toàn đã đảm nhận phần đáng kể việc điều khiển xe. |

### EXP-21 — Pixel CNN có tốc độ ego

| Trường | Nội dung |
|---|---|
| **Ngày** | 2026-12-09 |
| **Giả thuyết** | Ảnh 160×64 bám theo ego và một làn rộng khoảng 6 pixel. CNN có thể khó suy ra tốc độ tuyệt đối từ chuyển động của vạch đường. Bổ sung tốc độ hiện tại, tương ứng tín hiệu đồng hồ tốc độ trên xe thật, có thể giúp dự đoán waypoint chính xác hơn. |
| **Config** | `configs/model_pixels_speed.yaml` và `configs/eval_closed_loop_pixels_speed.yaml`, seed 0–2, Colab CPU tại commit `3d0add3`. Một giá trị tốc độ tại khung neo được chuẩn hóa bằng thống kê train rồi ghép vào embedding CNN. |
| **Phiên bản dữ liệu** | Tái sử dụng episode NPZ và split `v1-pixels` của EXP-20. |
| **Lệnh chạy** | [Lệnh huấn luyện và đánh giá trên Colab](colab-phase10.md#exp-21--thêm-tốc-độ-hiện-tại-của-ego) |
| **Kết quả** | ADE/FDE test 0,1710 ± 0,0040 / 0,3690 ± 0,0075 m. Quãng đường 472,09 ± 9,36 m ở normal và 272,59 ± 24,47 m ở dense. Va chạm lần lượt 35,33 ± 18,15% và 77,00 ± 12,17%. [Bảng đầy đủ](../results/pixels_speed_v1.md) |
| **Kết luận** | Đạt tiêu chí ADE < 0,2199 m. So với EXP-20, tốc độ ego giúp giảm ADE và fallback đáng kể. Tỷ lệ va chạm vẫn cao ở cả hai mật độ. |

### EXP-22 — Kiểm tra ảnh hưởng của quy mô dữ liệu ảnh

| Trường | Nội dung |
|---|---|
| **Ngày** | 2026-12-09 |
| **Giả thuyết** | Số episode của EXP-20 có thể quá ít để huấn luyện CNN từ đầu. Tăng số episode với cùng kiến trúc và siêu tham số sẽ giảm ADE dù mô hình vẫn chỉ nhận ảnh. |
| **Config** | `configs/data_pixels_v2.yaml`, `configs/dataset_pixels_v2.yaml`, `configs/model_pixels_v2.yaml` và `configs/eval_closed_loop_pixels_v2.yaml`. Seed huấn luyện 0–2, Colab CPU High-RAM 8 vCPU tại commit `3d0add3`. |
| **Phiên bản dữ liệu** | `v2-pixels` giữ đủ 1.000 episode, với 700/150/150 episode train/val/test. Các episode chung giữ nguyên phân nhóm của v1. Dùng tập test gốc của `v1-pixels` để so cùng EXP-20/21 và báo riêng tập test v2. |
| **Lệnh chạy** | [Lệnh thu thập, chia tập, huấn luyện và đánh giá trên Colab](colab-phase10.md#exp-22--tăng-số-episode-huấn-luyện) |
| **Kết quả** | ADE/FDE test v1 0,2888 ± 0,0158 / 0,5592 ± 0,0316 m. ADE/FDE test v2 0,2609 ± 0,0131 / 0,5014 ± 0,0252 m. Colab thu hồi runtime ở lượt closed-loop đầu. Lượt chạy lại đủ 800 episode với cùng commit và checkpoint cho va chạm 19,67 ± 4,16% ở normal và 60,67 ± 8,39% ở dense. [Bảng đầy đủ](../results/pixels_v2.md) |
| **Kết luận** | ADE giảm so với EXP-20 và còn cao hơn mốc 0,2199 m trên test v1. Đối chiếu EXP-21 cho thấy tốc độ ego là tín hiệu thiếu quan trọng hơn quy mô dữ liệu trong cấu hình đã thử. Closed-loop còn va chạm thường xuyên ở mật độ cao. |

### EXP-23 — Tốc độ ego với dữ liệu ảnh v2

| Trường | Nội dung |
|---|---|
| **Ngày** | 2026-12-09 |
| **Giả thuyết** | Kết hợp tốc độ hiện tại của ego với tập ảnh lớn hơn cho ADE trung bình trên test v1 nhỏ hơn 0,1332 m của Transformer Phase 4. |
| **Config** | `configs/model_pixels_speed_v2.yaml` và `configs/eval_closed_loop_pixels_speed_v2.yaml`, seed 0–2, Colab CPU tại `3758522`. |
| **Phiên bản dữ liệu** | Huấn luyện trên `v2-pixels` và đo cả test v2 lẫn test gốc của `v1-pixels`. |
| **Lệnh chạy** | [Lệnh huấn luyện và đánh giá trên Colab](colab-phase10.md#exp-23--kết-hợp-tốc-độ-ego-và-dữ-liệu-v2) |
| **Kết quả** | ADE/FDE test v1 0,16076 ± 0,00049 / 0,35095 ± 0,00367 m. ADE/FDE test v2 0,14161 ± 0,00099 / 0,30795 ± 0,00466 m. Va chạm 41,00 ± 19,08% ở normal và 80,00 ± 18,03% ở dense. `p10c.log` ghi 3.754 s train, 63 s open-loop và 1.151 s closed-loop. [Bảng đầy đủ](../results/pixels_speed_v2.md) |
| **Kết luận** | Chưa đạt mốc 0,1332 m. Tăng dữ liệu cho CNN có tốc độ làm giảm ADE trên cùng test v1 so với EXP-21. Quãng đường trung bình giảm và tỷ lệ va chạm trung bình tăng ở cả hai mật độ. |

### EXP-24 — Điều kiện hóa Pixel CNN bằng chỉ dẫn

| Trường | Nội dung |
|---|---|
| **Ngày** | 2026-12-09 |
| **Giả thuyết** | Với cùng checkpoint, lệnh đúng giúp policy hoàn tất nhiều thao tác hơn lệnh ngẫu nhiên và lệnh rỗng trong closed-loop, với McNemar chính xác hai phía p < 0,05 ở cả hai phép so sánh. |
| **Config** | `configs/language_pixels_v2.yaml`, `configs/model_pixels_speed_language.yaml` và `configs/eval_language_pixels_v2.yaml` tại `6c891f4`. Open-loop dùng seed 0–2. Closed-loop dùng checkpoint seed 0 với cửa sổ phản hồi 4 s. |
| **Phiên bản dữ liệu** | `v2-pixels` với nhãn theo cửa sổ từ Phase 7. `KEEP_LANE` chiếm 88.421/95.200 cửa sổ train và 19.064/20.400 cửa sổ test. |
| **Lệnh chạy** | [Lệnh gắn nhãn, huấn luyện và đánh giá trên Colab](colab-phase10.md#exp-24--điều-kiện-hóa-policy-ảnh-bằng-chỉ-dẫn) |
| **Kết quả** | ADE test trên nhóm thao tác là 0,5896 ± 0,0077 m với lệnh đúng, 1,7740 ± 0,0060 m với lệnh ngẫu nhiên và 1,1408 ± 0,0170 m với lệnh rỗng. Closed-loop lần lượt đạt 32/80, 19/80 và 21/80 thao tác, so với 14/80 của EXP-23. Hai phép McNemar có p = 0,000244140625 và p = 0,0009765625. Không có chỉ dẫn nào bị từ chối trong lượt đo chính. Lớp an toàn từ chối 559/2.394 dự đoán waypoint ở chế độ lệnh đúng. [Bảng đầy đủ](../results/language_pixels_v2.md) |
| **Kết luận** | Đạt tiêu chí. Lệnh đúng hoàn tất nhiều thao tác hơn cả hai đối chứng ablation, với p < 0,05. Tuân thủ thao tác là 40% trên một checkpoint ở mật độ `normal`. Bộ phân tích dựa trên luật xử lý các cách diễn đạt và cung cấp lệnh chuẩn hóa cho mô hình. Lượt đầu `3758522` không hợp lệ do biểu diễn token thay đổi theo cách diễn đạt và đầu vào rỗng chưa có trong train. [PR #23 sửa pipeline](https://github.com/hana200804/highway-imitation/pull/23) |

### EXP-25 — Tăng trọng số lấy mẫu cho sang phải và tăng tốc

| Trường | Nội dung |
|---|---|
| **Ngày** | 2026-12-10 |
| **Giả thuyết** | Trọng số lấy mẫu gấp bốn cho hai lớp mục tiêu có thể tăng tỷ lệ hoàn tất closed-loop so với fine-tune giữ nguyên trọng số lớp. |
| **Config** | Baseline EXP-24 và hai lượt fine-tune ghép cặp từ cùng checkpoint của từng seed 0–2. Đánh giá trên 100 môi trường `normal` theo EXP-24. |
| **Phiên bản dữ liệu** | Bản sao Drive của `v2-pixels` với split gốc. Fine-tune trên cùng 128 episode train. |
| **Lệnh chạy** | [Quy trình tái lập](maneuver-ablation.md#các-lệnh-powershell-đã-chạy) |
| **Kết quả** | Matched và targeted cùng đạt 28/60 lượt sang phải và 0/75 lượt tăng tốc. Targeted thắng 5 cặp và thua 5 cặp ở sang phải. Va chạm là 25/300 với targeted và 21/300 với matched. [Bảng theo seed và lớp](../results/maneuver_ablation_v1.csv) |
| **Kết luận** | Phép thử chưa cho thấy lợi ích của tăng trọng số. Toàn bộ 1.960 cửa sổ train tăng tốc bắt đầu ở tốc độ không quá 22,78 m/s, còn bài đo phát lệnh ở 25 m/s. |

### EXP-26 — Bổ sung cửa sổ tăng tốc gần 25 m/s

| Trường | Nội dung |
|---|---|
| **Ngày** | 2026-12-10 |
| **Giả thuyết** | Bổ sung cửa sổ `SPEED_UP` neo ở 24–26 m/s giúp tăng tỷ lệ hoàn tất tăng tốc. Tiêu chí ban đầu dùng McNemar chính xác hai phía p < 0,05 trên cặp cộng gộp; phép thử lặp lại đăng ký trước yêu cầu B vượt A ở ít nhất 2/3 seed mới `3–5`. |
| **Config** | Cùng checkpoint EXP-24 theo seed 0–2, fine-tune 128 bước mỗi arm (và lặp lại độc lập trên seed 3–5 tại commit `60f71b5`). Đánh giá mỗi checkpoint trên 100 môi trường `normal`, giữ cửa sổ phản hồi 4 s. Chạy trên Colab CPU High-RAM. |
| **Phiên bản dữ liệu** | Arm A dùng tập train `v2-pixels` gốc. Arm B thêm 303 cửa sổ từ 81 episode train của `v2-pixels-speedup`, với cùng xác suất lấy mẫu mỗi lớp. |
| **Lệnh chạy** | [Phương pháp, lệnh tái lập và SHA-256 hiện vật](speedup-data.md) |
| **Kết quả** | **Lượt đầu (seed 0–2):** B hoàn tất `SPEED_UP` lần lượt 0/25, 0/25 và 17/25 ở seed 0, 1 và 2; A đạt 0/25 ở mỗi seed (McNemar cộng gộp p = 1,53 × 10⁻⁵, bằng p của riêng seed 2). Va chạm nhóm `SPEED_UP` giữ 7/75, còn fallback tăng từ 503/1.816 lên 528/1.808. `LANE_RIGHT` tăng từ 11/60 lên 30/60 dù không thêm cửa sổ đổi làn. Va chạm toàn bộ tăng từ 23/300 lên 25/300 ([Bảng theo seed và lớp](../results/speedup_data_v1.csv)). **Phép thử lặp lại (seed 3–5):** cả A và B hoàn tất 0/25 lượt `SPEED_UP` ở mỗi seed (0/75 tổng, McNemar p = 1). Va chạm trong nhóm tăng tốc giữ ở 6/75, còn tổng va chạm giảm 28/300 → 25/300. Colab CPU chạy tại `60f71b5` trong 8.027 s ([Phương pháp và SHA-256](speedup-data.md#kết-quả-phép-thử-lặp-lại) · [CSV theo seed và lớp](../results/speedup_data_replication_seeds_3_5.csv)). |
| **Kết luận** | Âm tính khi lặp lại đăng ký trước: ở lượt đầu, McNemar chính xác loại các cặp (0, 0) nên p = 1,53 × 10⁻⁵ chỉ phản ánh duy nhất seed 2, và các biến động ở nhiều chỉ số khác gợi ý kết quả nhạy với quỹ đạo huấn luyện. Trên ba seed mới 3–5, B vượt A ở 0/3 seed (dưới ngưỡng đăng ký trước 2/3), cho thấy bổ sung cửa sổ gần 25 m/s chưa tạo ra cải thiện lặp lại được cho `SPEED_UP`. |

### EXP-27 — Tăng tầm nhìn trước của Pure Pursuit khi đổi làn

| Trường | Nội dung |
|---|---|
| **Ngày** | 2026-12-10 |
| **Giả thuyết** | Tăng tầm nhìn trước giúp Pure Pursuit bám phần lệch ngang của chuỗi waypoint và hoàn tất nhiều lượt đổi làn hơn mà không làm suy giảm đáng kể độ an toàn hay các lớp lệnh khác. |
| **Config** | Ba checkpoint EXP-24, mật độ `normal`, `display_driver: offscreen`. Sàng lọc 0,5, 0,7 và 0,9 s trên seed môi trường `200000–200099`. So sánh 0,9 s với mặc định 0,5 s trên `100000–100099`. |
| **Phiên bản dữ liệu** | `v2-pixels` (split SHA-256 `d2de99db…`), checkpoint EXP-24 seed 0–2. Toàn bộ phép đo chạy trên Colab CPU tại commit `23bc55f` (`exp27-drive.zip`, 1.017 s). |
| **Lệnh chạy** | [Phân tích đánh đổi, nguồn gốc và lệnh tái lập](lane-lookahead.md) |
| **Kết quả** | Hoàn tất đổi làn tăng từ 39/105 lên 90/105 (56 thắng / 5 thua, McNemar cộng gộp p = 5,645556938604912 × 10⁻¹²; theo seed: seed 0 là 12/35 → 31/35 p = 3,814697265625 × 10⁻⁶, seed 1 là 9/35 → 33/35 p = 1,1920928955078125 × 10⁻⁷, seed 2 là 18/35 → 26/35 p = 0,09625244140625 với `LANE_RIGHT` giảm từ 18/20 xuống 13/20). `LANE_LEFT` tăng 12/45 → 43/45 nhưng fallback vọt từ 37,99% (419/1.103) lên 71,90% (742/1.032); fallback nhóm đổi làn tăng từ 46,39% (1.145/2.468) lên 66,43% (1.575/2.371) và quãng đường TB giảm từ 128,997 xuống 122,305 m. Toàn tập có tổng va chạm tăng ở 2/3 seed (seed 0: 8 → 9, seed 1: 7 → 9, seed 2: 8 → 6; tổng 23/300 → 24/300), fallback tăng 2.173/7.224 (30,08%) → 2.711/7.124 (38,05%) và giảm 100 lượt kiểm tra an toàn. Ở ba lớp không đổi làn (195 episode), hoàn tất giữ nguyên (`KEEP_LANE` 54/60, `SLOW_DOWN` 60/60, `SPEED_UP` 0/75), va chạm tăng từ 10/195 lên 12/195 (`SPEED_UP` 4 → 6) và fallback tăng từ 1.028/4.756 (21,61%) lên 1.136/4.753 (23,90%). [Tập chọn](../results/lane_lookahead_selection_v1.csv) · [Tập xác nhận](../results/lane_lookahead_test_v1.csv) |
| **Kết luận** | Đây là sự đánh đổi chứ không phải cải thiện miễn phí: hoàn tất đổi làn tăng mạnh nhưng `SafetyLayer` phanh fallback nhiều hơn đáng kể, quãng đường giảm, va chạm tăng trên 2/3 seed và trên các lớp không đổi làn, còn seed 2 `LANE_RIGHT` thoái lui. Cần phân tích tiếp replay từng bước để kiểm tra liệu policy và Pure Pursuit ở 0,9 s có đang đối kháng với lớp an toàn hay không. |

### EXP-28 — Encoder SigLIP cố định cho ảnh và chỉ dẫn

| Trường | Nội dung |
|---|---|
| **Ngày** | 2026-12-11 |
| **Giả thuyết** | V đạt test ADE ngang hoặc thấp hơn EXP-23. T dùng câu nguyên văn và hoàn tất nhiều thao tác hơn cả lệnh ngẫu nhiên lẫn lệnh rỗng, với McNemar chính xác hai phía p < 0,05 cho cả hai phép so. |
| **Config** | `configs/model_siglip_vision.yaml`, `configs/model_siglip_text.yaml` và `configs/eval_siglip.yaml`. Train seed 0–2, closed-loop T dùng checkpoint seed 0, mật độ `normal`, `SDL_VIDEODRIVER=offscreen`. Colab T4 tại `a7346a4`. |
| **Phiên bản dữ liệu** | Tập split `v2-pixels` và kho câu giữ lại của EXP-24. Encoder `google/siglip-base-patch16-224` cố định. Cache có SHA-256 và metadata nguồn được kiểm tra trước khi huấn luyện. |
| **Lệnh chạy** | [Quy trình Colab, phân tích nhiễu và thông tin hiện vật](pretrained-encoders.md) |
| **Kết quả** | V có test ADE 0,18393 ± 0,02191 m, vượt ngưỡng 0,14160644024513125 m của EXP-23. T hoàn tất 27/80, 20/80 và 7/80 với lệnh đúng, ngẫu nhiên và rỗng (p = 0,015625 và p = 0,0000019073486328125). Tuy nhiên ở lệnh đúng, `SafetyLayer` fallback 2.040/2.400 (85,00%, so với 559/2.394 ở EXP-24): 100% trên `KEEP_LANE` (500/500) và `SPEED_UP` (611/611), và 344/500 trên `SLOW_DOWN`. Phanh dự phòng `-2 m/s²` tự thỏa mãn `SLOW_DOWN`, chiếm 13/20 cặp thắng trước lệnh rỗng (20/20 vs 7/20, khi lệnh rỗng chỉ fallback 480/2.386). Open-loop lệnh đúng tăng khoảng 3× từ `val` (câu train) sang `test` (câu giữ lại): toàn tập 0,09977 → 0,30459 m và `KEEP_LANE` 0,06582 → 0,27043 m, giải thích tỷ lệ từ chối 85%. Tổng thời gian chạy 2.815 s. [CSV ảnh](../results/pretrained_vision_v1.csv) · [CSV văn bản](../results/pretrained_text_v1.csv) |
| **Kết luận** | Tiêu chí đăng ký trước của T chỉ đạt về mặt kỹ thuật và bị nhiễu nặng bởi phanh dự phòng của `SafetyLayer`; tổng quát hóa câu nguyên văn với SigLIP cố định chưa được giải quyết. Bằng chứng tổng quát hóa sạch hẹp hơn nhiều: `LANE_LEFT` 7/15 vs 0/15 trước lệnh ngẫu nhiên (p = 0,015625), và tổng hoàn tất vẫn thấp hơn 32/80 của EXP-24. V không đạt ngưỡng ADE nên dừng ở open-loop và bỏ qua V+T theo thiết kế. |
