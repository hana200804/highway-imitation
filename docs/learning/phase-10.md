# Phase 10 — Quan sát ảnh và bước tiến tới VLA

## Vì sao chuyển sang quan sát ảnh

Từ Phase 1 đến Phase 9, chính sách lái nhận trực tiếp trạng thái động học có cấu trúc do bộ mô phỏng cung cấp (`ego` và tối đa tám xe lân cận) cùng câu chỉ dẫn tiếng Anh ở Phase 7. Thay đầu vào động học bằng ảnh là bước đi tự nhiên tiếp theo trên lộ trình tiến tới mô hình Vision-Language-Action (VLA), khi chính sách phải tự trích xuất vị trí làn, hình học xe và chuyển động tương đối từ pixel thay vì đọc tọa độ có sẵn.

Phạm vi của Phase 10 vẫn được giữ rõ ràng và trung thực: đầu vào là chuỗi `K = 5` khung ảnh xám góc nhìn từ trên xuống (bird's-eye) được render từ `highway-env` ở độ phân giải `160×64`, **không phải** ảnh camera thật, LiDAR hay một hệ VLA hoàn chỉnh. Toàn bộ phần còn lại của pipeline được giữ nguyên — chuyên gia IDM/MOBIL, cách chia tập theo episode của `v1`, mục tiêu `N = 10` waypoint trong hệ tọa độ xe chủ, `SafetyLayer`, bộ điều khiển pure-pursuit/PID và quy trình đánh giá closed-loop — để tách bạch riêng tác động của việc đổi cảm biến đầu vào từ số sang ảnh.

```mermaid
flowchart LR
    A["5 khung ảnh xám (5, 160, 64) uint8"] --> B["Hoán vị (H, W) và chia 255"]
    B --> C["PixelHistoryEncoder (CNN)"]
    C --> D["Embedding (B, 64)"]
    D --> E["waypoint_head"]
    E --> F["10 waypoint (ego frame)"]
    F --> G["SafetyLayer và bộ điều khiển"]
```

## Xếp chồng khung GrayscaleObservation và bẫy gọi thêm observe()

Trong `highway-env==1.12.2`, `observation_factory` đăng ký `GrayscaleObservation` làm kiểu quan sát từ ảnh render (khác với `OccupancyGrid` là lưới trạng thái và `env.render()` với `render_mode="rgb_array"` trả ảnh RGB `(150, 600, 3)` nằm ngoài `observation_space`). Cấu hình trong [`configs/pixels.yaml`](../../configs/pixels.yaml) kế thừa `base.yaml`, giữ thời lượng `duration: 30` s và `offroad_terminal: true` của `data_v1.yaml`, đồng thời đặt các khóa quan sát ảnh: `observation_shape: [160, 64]` theo thứ tự `(width, height)`, `stack_size: 5`, `weights: [0.2989, 0.5870, 0.1140]` để đổi RGB sang mức xám, `scaling: 1.5` pixel/m và `centering_position: [0.3, 0.5]`. Hàm `load_pixel_config` trong [`src/hwil/pixels.py`](../../src/hwil/pixels.py) phân giải phần kế thừa, kiểm tra `stack_size == sequence.history_frames` và đổi `observation_shape` từ danh sách YAML sang `tuple` `(160, 64)` đúng như constructor của HighwayEnv yêu cầu. Với tỷ lệ này, mỗi khung bao quát vùng khoảng `106,7 × 42,7` m và một làn đường rộng `4` m tương ứng khoảng `6` pixel.

`GrayscaleObservation` trả mảng `uint8` dạng `(5, 160, 64)` có giá trị trong `[0, 255]`, xếp thứ tự từ cũ đến mới. Ngay sau `env.reset()`, bốn kênh đầu chứa toàn số `0` và chỉ kênh cuối chứa khung ảnh đầu tiên. Mỗi lần gọi `env.step()`, stack dịch sang trái một vị trí (`next_obs[:-1] == start[1:]`) và ghi khung mới vào kênh cuối. Khi chạy online ở tần số policy `5` Hz, cần đủ năm bước để lấp đầy năm khung thật nếu muốn khớp lịch sử `v1` (vốn bắt đầu ghi sau bước đầu tiên).

Một bẫy rất dễ mắc là **gọi thêm `observation_type.observe()` giữa các bước** (chẳng hạn để ghi log hay gỡ lỗi). Mỗi lần gọi `observe()` sẽ render lại trạng thái hiện tại, đẩy bản sao khung đó vào cuối stack và loại bỏ khung cũ nhất. Hành động này âm thầm phá hỏng khoảng cách thời gian `dt = 0,2` s giữa các kênh trong stack mà không phát sinh ngoại lệ nào.

## Lịch sử ảnh nhân quả và chống rò rỉ

Khi cắt cửa sổ offline từ mảng ảnh `(T, W, H)` kiểu `uint8` của từng episode, hàm `build_pixel_history(frames, t=..., history_frames=5)` trong [`src/hwil/pixels.py`](../../src/hwil/pixels.py) trả về lát cắt `frames[t - 4 : t + 1]`, chứa đúng năm khung `[t - 4, t]` theo thứ tự cũ đến mới. Hàm từ chối mảng sai số chiều hoặc sai kiểu `uint8`, `history_frames < 1` và mọi mốc `t` không đủ lịch sử (`t < 4`, số âm hoặc `t >= T`).

Tính chống rò rỉ được khóa chặt ở ba lớp:
- **Nhân quả theo thời gian:** kiểm thử đầu độc tương lai trong [`tests/test_pixels.py`](../../tests/test_pixels.py) ghi đè toàn bộ khung từ `t + 1` trở đi thành `255` và xác nhận đầu ra của `build_pixel_history` tại mốc `t` không thay đổi.
- **Chia tập theo episode:** tái sử dụng đúng phân chia `70/15/15` của `v1` (`185` train / `40` val / `39` test episode; `25.160` / `5.440` / `5.304` cửa sổ; `split.json` có SHA-256 `ef438cd2...`), không bao giờ tách ngẫu nhiên theo khung hình.
- **Chuẩn hóa không rò rỉ:** ảnh `uint8` được chia cho hằng số cố định `255,0` để đưa về `[0, 1]` thay vì khớp `mean`/`std` trên toàn tập; các thống kê chuẩn hóa đích (nếu dùng) tiếp tục chỉ khớp trên tập `train`.

## Thiết kế CNN mã hóa và kích thước tensor từng lớp

[`PixelHistoryEncoder`](../../src/hwil/models_pixels.py) ghép `K = 5` khung liên tiếp trực tiếp vào trục kênh đầu vào của mạng tích chập 2D thay vì dùng CNN 3D nặng hay mã hóa từng khung tách biệt. Cách hợp nhất sớm (early fusion) giúp lớp `Conv2d` đầu tiên so sánh trực tiếp độ lệch giữa các khung cách nhau `0,2` s để suy ra vận tốc tương đối, đồng thời giữ mô hình gọn và tất định. Do HighwayEnv trả ảnh theo thứ tự `(W, H) = (160, 64)` còn `nn.Conv2d` dùng `(C, H, W)`, bước `forward` kiểm tra đầu vào `uint8` dạng `(B, 5, W, H)`, hoán vị hai trục cuối bằng `transpose(-1, -2)` rồi chia `255,0`.

| Bước xử lý | Lớp / phép toán | Kích thước đầu ra | Ghi chú |
|---|---|---|---|
| Đầu vào | `frames` (`uint8`) | `(B, 5, 160, 64)` | Thứ tự `(B, K, W, H)` từ HighwayEnv |
| Tiền xử lý | `transpose(-1, -2)` và `/ 255.0` | `(B, 5, 64, 160)` | Đổi về `(B, K, H, W)`, miền `[0, 1]` |
| Tích chập 1 | `Conv2d(5, 16, k=5, s=4, p=2)` + `ReLU` | `(B, 16, 16, 40)` | Giảm 4 lần theo cả chiều cao và rộng |
| Tích chập 2 | `Conv2d(16, 32, k=3, s=2, p=1)` + `ReLU` | `(B, 32, 8, 20)` | Trích xuất đặc trưng không gian và chuyển động |
| Gộp thích ứng | `AdaptiveAvgPool2d((4, 8))` | `(B, 32, 4, 8)` | Cố định lưới đặc trưng bất kể kích thước ảnh |
| Trải phẳng | `Flatten()` | `(B, 1024)` | `32 × 4 × 8 = 1.024` đặc trưng |
| Chiếu tuyến tính | `Linear(1024, 64)` (`d_model=64`) | `(B, 64)` | Embedding khớp đầu vào của `waypoint_head` |
| Đầu dự đoán | `waypoint_head` (`Linear(64, 20)`) + `unflatten` | `(B, 10, 2)` | Dùng chung cấu trúc đầu ra với Phase 4 |

Riêng `PixelHistoryEncoder` có `72.256` tham số. Khi nối với `waypoint_head` (`1.300` tham số), tổng quy mô là `73.556` tham số, gần tương đương mốc `CausalTransformerPolicy` Phase 4 (`72.340` tham số). [Open-loop Phase 4](../../results/open_loop_v1.md)

## Bẫy render không màn hình và lý do chạy trên Colab

Dù khởi tạo môi trường với `render_mode=None`, `GrayscaleObservation` vẫn tự mở `EnvViewer` với `offscreen_rendering=True` thông qua `pygame.display`. Hai bẫy quan trọng đã được kiểm chứng trên cả Windows và Linux headless (WSL2, `pygame-ce==2.5.8`, SDL `2.32.10`) trong [`docs/pixel-observation.md`](../pixel-observation.md):
- **`SDL_VIDEODRIVER=dummy` trả ảnh toàn số 0:** khi đặt `dummy`, `EnvViewer` chuyển `enabled=False` và im lặng trả mảng đen hoàn toàn mà không báo lỗi. Ngoài ra, biến môi trường `OFFSCREEN_RENDERING` đã bị `AbstractEnv.configure()` bỏ qua ở phiên bản này.
- **Khác biệt giữa Windows và Linux headless:** trên Windows, phải để trống `SDL_VIDEODRIVER` để pygame dùng driver `windows` trên bề mặt bộ nhớ mà không mở cửa sổ (đặt `offscreen` trên Windows sẽ báo lỗi `offscreen not available`). Ngược lại, trên Linux không màn hình như WSL2 hay Google Colab (không có `DISPLAY`, `WAYLAND_DISPLAY`, `XDG_RUNTIME_DIR`), cần đặt `SDL_VIDEODRIVER=offscreen` **trước khi** khởi tạo SDL/pygame. Cả hai cách cấu hình đúng đều tạo khung ảnh thật với giá trị pixel trong khoảng `59–254`, thay đổi sau mỗi `step()`. Trước khi chạy dữ liệu lớn trên Colab, cần chạy đoạn probe kiểm tra `np.ptp(next_obs[-1]) > 0`, khung cuối thay đổi sau một bước và `next_obs[:-1] == start[1:]`.

Các lượt thu thập và huấn luyện chính của Phase 10 chạy trên Colab vì chi phí render và huấn luyện ảnh vượt ngân sách khoảng 20 phút mỗi lượt trên CPU cục bộ.
- Tập `v1` gồm `264` episode và `39.600` khung ([`results/data_v1_stats.md`](../../results/data_v1_stats.md)). Với thông lượng `GrayscaleObservation` `160×64` đo được là `10,31` bước/s trên Windows (`4,494` ms/observe) và `16,04` bước/s trên WSL2 (`2,635` ms/observe), riêng phần mô phỏng và render ước tính mất khoảng `41–64` phút với một worker (`21–32` phút nếu chạy song song hai worker giữ nguyên thông lượng), chưa tính thời gian `reset`, trích xuất trạng thái, nén và ghi đĩa.
- Lưu `39.600` khung `uint8` `160×64` cần khoảng `387` MiB pixel thô. Chọn `160×64` (`scaling=1.5`) thay vì `320×128` (`scaling=3.0`) giữ nguyên vùng quan sát `~106,7 × 42,7` m, giảm bốn lần dung lượng lưu trữ và giảm `1,023` ms thời gian `observe()` trên Windows (`4,494` so với `5,517` ms).
- Kết hợp thu thập dữ liệu ảnh, huấn luyện CNN qua ba seed trên `25.160` cửa sổ `(5, 64, 160)` và đánh giá closed-loop có render trên nhiều episode phù hợp với runtime nhiều vCPU/GPU trên Colab (tương tự `EXP-18` và `EXP-19` trong [`docs/EXPERIMENTS.md`](../EXPERIMENTS.md)).

## So sánh với mốc Phase 4 và tiêu chí đánh giá

Phase 10 so sánh trực tiếp policy ảnh với các mốc kinematics Phase 4 trên cùng tập chia episode `v1`, cùng ba seed huấn luyện `0–2` cho open-loop (ADE, FDE) và cùng `100` seed môi trường ghép cặp (`100000`–`100099`) ở hai mật độ `normal` (`1,0`) và `dense` (`1,5`) cho closed-loop (tỷ lệ va chạm, quãng đường, tỷ lệ ngoài đường, tỷ lệ fallback/từ chối và jerk).

| Chính sách (mốc hiện có từ Phase 4–5) | ADE test (m) | FDE test (m) | Va chạm normal (%) | Quãng đường normal (m) | Va chạm dense (%) | Quãng đường dense (m) | Nguồn |
|---|---:|---:|---:|---:|---:|---:|---|
| Expert IDM/MOBIL | — | — | 0,00 | 657,75 | 0,00 | 591,96 | [`closed_loop_v1.md`](../../results/closed_loop_v1.md) |
| Vận tốc không đổi | 0,2199 | 0,4967 | — | — | — | — | [`open_loop_v1.md`](../../results/open_loop_v1.md) |
| MLP 1 khung (kinematics) | 0,1739 ± 0,0020 | 0,3525 ± 0,0067 | 45,33 ± 23,03 | 493,22 ± 14,82 | 56,67 ± 1,53 | 211,80 ± 9,54 | `EXP-04`, `EXP-06`, `EXP-07` |
| Transformer 5 khung (kinematics) | 0,1332 ± 0,0121 | 0,2801 ± 0,0281 | 32,33 ± 27,65 | 521,89 ± 63,04 | 68,33 ± 19,50 | 315,86 ± 80,81 | `EXP-05`, `EXP-06`, `EXP-07` |

Vì kinematics cung cấp tọa độ và vận tốc chính xác tuyệt đối không nhiễu còn ảnh `160×64` chỉ dành `6` pixel cho một làn `4` m, câu hỏi thực nghiệm không phải là "ảnh có thắng tuyệt đối kinematics hay không", mà là **mức suy giảm (hoặc bảo toàn) độ chính xác và độ ổn định closed-loop lớn đến đâu** khi chuyển sang pixel:

- **Tiêu chí thành công:** (1) pipeline trên Colab chạy sạch với `SDL_VIDEODRIVER=offscreen`, vượt qua kiểm tra ảnh khác không và không rò rỉ thời gian/tập; (2) ADE/FDE open-loop thấp hơn rõ rệt mốc vận tốc không đổi (`0,2199` / `0,4967` m) và tiệm cận dải của các mô hình kinematics (`0,1739`–`0,1332` m), chứng tỏ CNN trích xuất được hình học và tốc độ tương đối từ stack 5 khung; (3) trong closed-loop, xe bám làn và tránh xe có chủ đích, không trượt khỏi đường liên tục hay kẹt phanh dự phòng, duy trì khoảng cách có thể phân tích được so với mốc Transformer Phase 4 (`32,33%` normal, `68,33%` dense).
- **Tiêu chí thất bại (vẫn ghi nhận đầy đủ trong `EXPERIMENTS.md`):** (1) lỗi render ngầm (màn đen do `dummy` hoặc lệch stack do gọi thêm `observe()`) dẫn tới dự đoán thoái hóa về quỹ đạo trung bình; (2) ADE/FDE không vượt được mốc vận tốc không đổi (`≥ 0,2199` m); hoặc (3) closed-loop sụp đổ (tỷ lệ va chạm tiệm cận `100%`, rời đường thường xuyên, hoặc liên tục kích hoạt phanh dự phòng làm xe dừng như tình huống MLP dense ở `EXP-16`), cho thấy độ phân giải `160×64` hoặc kiến trúc CNN nhỏ chưa đủ cho tự lái vòng lặp đóng và cần thử độ phân giải cao hơn (`320×128`) hoặc DAgger trên ảnh.

## Kết quả

EXP-20 chạy xong trên Colab CPU High-RAM với `SDL_VIDEODRIVER=offscreen`. Kiểm tra ảnh mất 10 s, thu thập mất 620 s và chia tập mất 3 s. `split.json` có cùng SHA-256 với Phase 4. Huấn luyện ba seed song song mất 1.080 s, đánh giá open-loop mất 18 s và harness closed-loop xử lý 800 episode trong 1.371,18 s với 6 tiến trình.

Kết quả chỉ dùng ảnh là âm tính. ADE/FDE kiểm thử qua ba seed là **0,3879 ± 0,0312 / 0,7335 ± 0,0648 m**, so với **0,2199 / 0,4967 m** của mốc vận tốc không đổi và **0,1332 ± 0,0121 / 0,2801 ± 0,0281 m** của Transformer Phase 4.

Ở `normal`, Pixel CNN có tỷ lệ va chạm 22,33 ± 4,73% và đi được 411,67 ± 52,70 m. Transformer đạt 32,33 ± 27,65% và 521,89 ± 63,04 m. Pixel CNN dùng fallback ở 41,76 ± 11,76% số bước và lớp an toàn từ chối 43,95 ± 12,23% số dự đoán. Lớp an toàn đã đảm nhận phần đáng kể việc điều khiển xe. Ở `dense`, CNN va chạm 67,67 ± 11,15% và đi được 246,39 ± 13,07 m, so với 68,33 ± 19,50% và 315,86 ± 80,81 m của Transformer. [Báo cáo và lệnh tái lập EXP-20](../../results/pixels_v1.md) · [Nhật ký thí nghiệm](../EXPERIMENTS.md)

EXP-21 bổ sung một giá trị tốc độ ego ở khung cuối. Trên cùng test v1, ADE giảm xuống **0,1710 ± 0,0040 m**, vượt mốc vận tốc không đổi. Fallback giảm xuống **7,66 ± 4,03%** ở `normal` và **6,27 ± 3,70%** ở `dense`. Va chạm vẫn cao, lần lượt **35,33 ± 18,15%** và **77,00 ± 12,17%**. [Báo cáo EXP-21](../../results/pixels_speed_v1.md)

EXP-22 tăng dữ liệu lên 1.000 episode và giữ đầu vào chỉ ảnh. ADE đạt **0,2888 ± 0,0158 m** trên test v1 và **0,2609 ± 0,0131 m** trên test v2. Kết quả trên cùng test v1 cho thấy tốc độ hiện tại của ego đem lại mức cải thiện lớn hơn tăng dữ liệu. Colab thu hồi runtime giữa lượt closed-loop đầu. Lượt đánh giá hoàn chỉnh chạy lại với cùng commit và checkpoint cho tỷ lệ va chạm **19,67 ± 4,16%** ở `normal` và **60,67 ± 8,39%** ở `dense`. [Báo cáo EXP-22](../../results/pixels_v2.md)

EXP-23 kết hợp tốc độ ego với tập v2. ADE của CNN giảm xuống **0,16076 ± 0,00049 m** trên test v1 và **0,14161 ± 0,00099 m** trên test v2. Mốc Transformer Phase 4 là **0,1332 m** trên test v1. Va chạm đạt **41,00 ± 19,08%** ở `normal` và **80,00 ± 18,03%** ở `dense`. Mức giảm ADE chưa đi kèm cải thiện closed-loop. [Báo cáo EXP-23](../../results/pixels_speed_v2.md)

Lượt chạy lại EXP-24 thêm bộ phân tích chỉ dẫn dựa trên luật và bỏ chỉ dẫn ngẫu nhiên trong train. ADE open-loop trên nhóm thao tác là **0,5896 ± 0,0077 m** với lệnh đúng, **1,7740 ± 0,0060 m** với lệnh ngẫu nhiên và **1,1408 ± 0,0170 m** với lệnh rỗng. Trong closed-loop, checkpoint seed 0 hoàn tất lần lượt **32/80**, **19/80** và **21/80** thao tác. Hai phép McNemar đều đạt p < 0,05. [Báo cáo EXP-24](../../results/language_pixels_v2.md)

## Kết luận Phase 10

Tốc độ ego là đầu vào mang lại mức giảm ADE lớn nhất trên cùng test v1. Tăng số episode với đầu vào chỉ ảnh giúp giảm sai số, song vẫn chưa vượt mốc vận tốc không đổi. Kết hợp tốc độ với tập lớn hơn cải thiện ADE thêm và vẫn còn khoảng cách với Transformer kinematics. Với EXP-24, bộ phân tích dựa trên luật xử lý các cách diễn đạt để CNN học điều khiển theo lệnh chuẩn hóa. Kết quả tuân thủ thao tác đạt 40% với lệnh đúng ở mật độ `normal` trên một checkpoint. Hai nhóm sang phải và tăng tốc vẫn chưa có lượt thành công.

**Hướng nghiên cứu tiếp theo.** Thử encoder thị giác và ngôn ngữ tiền huấn luyện như CLIP hoặc SigLIP, tái cân bằng nhãn huấn luyện và báo kết quả riêng cho từng thao tác hiếm. Theo dõi tỷ lệ waypoint khả thi và lý do fallback. Sau khi có policy ảnh tạo được waypoint khả thi ổn định, thử DAgger trên ảnh để bổ sung trạng thái do chính policy gặp trong closed-loop.

## Năm câu hỏi phỏng vấn

1. **Vì sao Phase 10 dùng ảnh xám góc nhìn từ trên xuống chưa phải là một hệ VLA đầy đủ?** Đầu vào mới là ảnh render phẳng `160×64` của bộ mô phỏng chứ chưa có camera thật hay LiDAR, chuyên gia vẫn là IDM/MOBIL theo luật, và bước này tách riêng ảnh để so công bằng với mốc kinematics Phase 4 trước khi ghép ngôn ngữ. Dù vậy, nó kiểm chứng được bước chuyển quan trọng từ trạng thái số có sẵn sang học đặc trưng thị giác đầu-cuối tới waypoint.
2. **Chuyện gì xảy ra nếu gọi thêm `observation_type.observe()` giữa các bước môi trường?** `GrayscaleObservation` tự dịch bộ đệm `5` khung mỗi khi `observe()` được gọi. Gọi thêm sẽ đẩy bản sao khung hiện tại vào cuối stack và đẩy khung cũ nhất ra ngoài, làm sai lệch bước thời gian `0,2` s giữa các kênh; tương tự, khi bắt đầu episode online cần đủ `5` bước policy để thay thế bốn kênh đệm `0` sau `reset()`.
3. **Vì sao `PixelHistoryEncoder` phải hoán vị hai trục cuối trước `Conv2d`, và kích thước tensor biến đổi thế nào?** HighwayEnv trả ảnh `(5, 160, 64)` theo thứ tự `(K, W, H)`, trong khi `nn.Conv2d` yêu cầu `(C, H, W)`, nên `transpose(-1, -2)` và chia `255,0` đưa tensor về `(B, 5, 64, 160)`. Sau hai lớp `Conv2d` (`(B, 16, 16, 40)` rồi `(B, 32, 8, 20)`), `AdaptiveAvgPool2d((4, 8))` và `Flatten` cho vector `(B, 1024)` đi qua `Linear(1024, 64)` để khớp đúng `waypoint_head` có sẵn (`(B, 10, 2)`).
4. **Dùng `SDL_VIDEODRIVER=dummy` khi chạy không màn hình trên Linux/Colab gây lỗi gì và phát hiện ra sao?** Trong `highway-env==1.12.2`, `dummy` khiến `EnvViewer` đặt `enabled=False` và im lặng trả ảnh toàn số `0`, còn biến `OFFSCREEN_RENDERING` bị bỏ qua. Cần đặt `SDL_VIDEODRIVER=offscreen` trước khi khởi tạo SDL và chạy kiểm tra nhanh xác nhận `np.ptp(next_obs[-1]) > 0`, khung cuối đổi sau `step()` và `next_obs[:-1] == start[1:]`.
5. **Tiêu chí nào xác định Phase 10 thành công hay thất bại khi so với mốc Phase 4?** So trên cùng split episode `v1` và `100` seed closed-loop ghép cặp (`100000`–`100099`): thành công nếu vượt rõ mốc vận tốc không đổi (`0,2199` m ADE), tiệm cận vùng kinematics (`0,1739`–`0,1332` m) và lái closed-loop ổn định thay vì va chạm gần hết hoặc kẹt phanh dự phòng. Thất bại nếu ảnh đen/lệch stack, không vượt mốc vận tốc không đổi, hoặc sụp đổ ở closed-loop — và mọi kết quả âm tính đều được ghi lại trung thực trong `EXPERIMENTS.md`.

[Chi tiết API và đo chi phí ảnh](../pixel-observation.md) · [Cấu hình pixels.yaml](../../configs/pixels.yaml) · [Nhật ký thí nghiệm](../EXPERIMENTS.md)
