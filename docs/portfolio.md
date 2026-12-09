# Tóm tắt Portfolio — `highway-imitation`

**Chính sách lái xe cao tốc học bắt chước có điều kiện ngôn ngữ: từ Behavior Cloning đến DAgger và thử nghiệm đầu vào ảnh**

> **Phạm vi trung thực:** Đây là một **chính sách lái xe có điều kiện theo ngôn ngữ** xây dựng trên môi trường mô phỏng `highway-env` với chuyên gia dựa trên luật (`IDM/MOBIL`) — **không phải** một hệ VLA đầy đủ có cảm biến camera/LiDAR thực tế. Dự án nhấn mạnh quy trình kỹ thuật ML tái lập được, đánh giá closed-loop, báo cáo trung thực cả kết quả âm tính và đóng gói suy luận độ trễ thấp trên CPU.

---

## 1. Bài toán & kiến trúc hệ thống

Trên đường cao tốc mô phỏng 4 làn có 50 xe nền (`highway-v0`, mô phỏng 15 Hz, ra quyết định 5 Hz, `dt = 0,2 s`), bài toán là học một chính sách dự đoán quỹ đạo tương lai từ lịch sử quan sát (kèm chỉ dẫn ngôn ngữ tùy chọn) để điều khiển xe an toàn trong vòng lặp kín (*closed-loop*).

### Luồng xử lý cốt lõi

```text
Lịch sử K=5 khung (0,8 s) [+ Chỉ dẫn tiếng Anh qua InstructionValidator]
  → Biến đổi về ego frame neo tại khung t + chuẩn hóa (chỉ khớp trên tập train)
    (hoặc 5 khung ảnh xám 160×64 qua CNN trong nhánh thử nghiệm Phase 10)
  → Mô hình chính sách (MLP / Causal Transformer / Pixel CNN)
  → N=10 waypoint trong ego frame (tầm nhìn 2,0 s)
  → SafetyLayer (tuổi quan sát, NaN/Inf, đi lùi, vận tốc, gia tốc, bước nhảy ngang)
      ├── Chấp nhận → Pure Pursuit + PID → ContinuousAction (gia tốc, góc lái)
      └── Từ chối   → Phanh dự phòng an toàn (fallback)
```

---

## 2. Tiến trình triển khai theo 10 giai đoạn

| Giai đoạn | Nội dung chính đã xây dựng |
|---|---|
| **Phase 1** | Khảo sát API `gymnasium`/`highway-env`, thiết lập Python 3.12 + PyTorch CPU bằng `uv`, nạp cấu hình YAML kế thừa kèm Git provenance (`commit`, `dirty`), cố định seed và CI (`ruff` + `pytest`). |
| **Phase 2** | Pipeline thu thập quỹ đạo chuyên gia `IDM/MOBIL` đa tiến trình, xuất bản nguyên tử bộ dữ liệu `v1` (264 episode 30 s, 39.600 khung, 0 va chạm), tách cứng dải seed đánh giá (`>= 100000`). |
| **Phase 3** | Biến đổi tọa độ `world -> ego` (`float64`), cắt cửa sổ `K=5 -> N=10`, chia tập `70/15/15` theo episode (Hamilton rounding: `185/40/39` episode; `25.160/5.440/5.304` cửa sổ), chuẩn hóa `train-only` (`std_floor = 0,01`) và kiểm thử chống rò rỉ. |
| **Phase 4** | Huấn luyện Behavior Cloning 3 seed cho `MLP` một khung (`20.756` tham số) và `Causal Transformer` 5 khung (`72.340` tham số); đối chiếu open-loop với mốc vận tốc không đổi. |
| **Phase 5** | Xây dựng `PurePursuitController` (Pure Pursuit + PID), `SafetyLayer` và harness đánh giá closed-loop 100 seed (`100000–100099`) ở hai mật độ `normal` (`1,0`) và `dense` (`1,5`). |
| **Phase 6** | Triển khai `DAgger` 3 vòng (lịch beta `0,5 -> 0,25 -> 0,125`, gán nhãn lại quỹ đạo chuyên gia `IDM/MOBIL` trên bản sao môi trường, bổ sung 72 episode / 5.172 cửa sổ train) và so sánh ghép cặp từng seed với BC. |
| **Phase 7** | Gán nhãn 5 lớp chỉ dẫn (`KEEP_LANE` chiếm 93,17% tập train), `WordTokenizer` (31 token), `InstructionValidator` chặn lệnh không hợp lệ/nguy hiểm về `KEEP_LANE`, `Causal Transformer` có prefix ngôn ngữ và ablation open-loop/closed-loop. |
| **Phase 8** | Đóng gói phát hành CPU (`export_release`, API `Predictor` + `manifest.json` SHA-256), benchmark độ trễ batch 1 (`fp32` vs `qint8`), xuất 4 GIF phân tích lỗi, CI hai hệ điều hành (Ubuntu + Windows) và notebook demo Colab. |
| **Phase 9** | Chẩn đoán khoảng cách open-loop/closed-loop ngôn ngữ trên Google Colab CPU: thử tăng giới hạn lên 60 epoch (`EXP-18`) và kiểm chứng giả thuyết cửa sổ phản hồi 4 s (`EXP-19`). |
| **Phase 10** | Bổ sung quan sát ảnh xám từ trên xuống (`GrayscaleObservation`, `160×64`, 5 khung) và `PixelHistoryEncoder` CNN trên `v1-pixels` cùng split Phase 4 (`EXP-20`), thiết kế hai thí nghiệm chẩn đoán `EXP-21` (+ tốc độ ego) và `EXP-22` (mở rộng `v2-pixels` 1.000 episode bảo toàn split v1). |

---

## 3. Kết quả thực nghiệm chính

Mọi số liệu dưới đây trích từ lần chạy thật lưu trong kho mã nguồn (trung bình ± độ lệch chuẩn mẫu qua 3 seed `0, 1, 2` trừ khi ghi rõ).

### Open-loop trên tập test `v1` / `v1-pixels` (39 episode, 5.304 cửa sổ)

| Mô hình | ADE test (m) | FDE test (m) | Nguồn |
|---|---:|---:|---|
| Vận tốc không đổi (baseline) | 0,2199 | 0,4967 | [`results/open_loop_v1.md`](../results/open_loop_v1.md) |
| MLP một khung (BC) | 0,1739 ± 0,0020 | 0,3525 ± 0,0067 | [`results/open_loop_v1.md`](../results/open_loop_v1.md) · [`EXP-04`](EXPERIMENTS.md) |
| Causal Transformer 5 khung (BC) | **0,1332 ± 0,0121** | **0,2801 ± 0,0281** | [`results/open_loop_v1.md`](../results/open_loop_v1.md) · [`EXP-05`](EXPERIMENTS.md) |
| Pixel CNN chỉ dùng ảnh (`EXP-20`) | 0,3879 ± 0,0312 | 0,7335 ± 0,0648 | [`results/pixels_v1.md`](../results/pixels_v1.md) · [`EXP-20`](EXPERIMENTS.md) |
| Pixel CNN + tốc độ ego (`EXP-21`) | đang cập nhật | đang cập nhật | [`EXP-21`](EXPERIMENTS.md) |
| Pixel CNN dữ liệu `v2-pixels` (`EXP-22`) | đang cập nhật | đang cập nhật | [`EXP-22`](EXPERIMENTS.md) |

### Closed-loop trên 100 seed ghép cặp (`100000–100099`) ở hai mật độ

| Chính sách | `normal`: Va chạm (%) | `normal`: Quãng đường (m) | `dense`: Va chạm (%) | `dense`: Quãng đường (m) | Nguồn |
|---|---:|---:|---:|---:|---|
| Expert IDM/MOBIL (1 lượt) | 0,00 | 657,75 | 0,00 | 591,96 | [`results/closed_loop_v1.md`](../results/closed_loop_v1.md) |
| MLP (BC) | 45,33 ± 23,03 | 493,22 ± 14,82 | 56,67 ± 1,53 | 211,80 ± 9,54 | [`results/closed_loop_v1.md`](../results/closed_loop_v1.md) · [`EXP-06/07`](EXPERIMENTS.md) |
| Transformer (BC) | 32,33 ± 27,65 | 521,89 ± 63,04 | 68,33 ± 19,50 | 315,86 ± 80,81 | [`results/closed_loop_v1.md`](../results/closed_loop_v1.md) · [`EXP-06/07`](EXPERIMENTS.md) |
| Transformer + DAgger vòng 3 | 28,33 ± 20,50 | 542,22 ± 55,51 | 78,67 ± 21,22 | 287,52 ± 85,84 | [`results/dagger_v1.md`](../results/dagger_v1.md) · [`EXP-09`](EXPERIMENTS.md) |
| Pixel CNN (`EXP-20`) | 22,33 ± 4,73* | 411,67 ± 52,70 | 67,67 ± 11,15 | 246,39 ± 13,07 | [`results/pixels_v1.md`](../results/pixels_v1.md) · [`EXP-20`](EXPERIMENTS.md) |
| Pixel CNN (`EXP-21` / `EXP-22`) | đang cập nhật | đang cập nhật | đang cập nhật | đang cập nhật | [`EXP-21/22`](EXPERIMENTS.md) |

*\*Ở `EXP-20`, tỷ lệ va chạm thấp hơn của Pixel CNN tại `normal` đi kèm quãng đường ngắn hơn và `fallback` tới **41,76 ± 11,76%** số bước (tỷ lệ từ chối **43,95 ± 12,23%**), cho thấy `SafetyLayer` đã đảm nhận phần lớn việc phanh/điều khiển; kết quả này được ghi nhận là **âm tính**.*

### Điều kiện hóa ngôn ngữ & chẩn đoán cửa sổ phản hồi

- **Open-loop (oracle-conditioned, 414 cửa sổ thao tác, 3 seed):** ADE đạt **0,5921 ± 0,0115 m** với lệnh đúng so với **1,5791 ± 0,0478 m** với lệnh khác ngẫu nhiên và **1,0721 ± 0,0305 m** với prefix rỗng ([`results/language_v1.md`](../results/language_v1.md), [`EXP-12`](EXPERIMENTS.md)).
- **Closed-loop (80 episode thao tác, checkpoint seed 0):** Ở cửa sổ phản hồi 2 s, lệnh đúng không tách biệt với lệnh ngẫu nhiên (`12/80` vs `12/80` ở `EXP-13`, [`results/language_v1.md`](../results/language_v1.md)); huấn luyện tới 60 epoch cũng không tạo khác biệt rõ (`18/80` vs `16/80` ở `EXP-18`, [`results/language_v1_e60.md`](../results/language_v1_e60.md)). Khi nới cửa sổ phản hồi lên **4 s** trên cùng checkpoint 30 epoch (`EXP-19`), lệnh đúng tăng lên **33/80** so với **13/80** của lệnh ngẫu nhiên (kiểm định McNemar hai phía: 20 thắng / 0 thua, **`p = 1,9 × 10⁻⁶`**) và **4/80** của prefix rỗng (`p = 3,7 × 10⁻⁹`), chứng minh mô hình thực sự dùng chỉ dẫn nhưng cần hơn 2 s để hoàn tất thao tác ([`results/language_v1_r4.md`](../results/language_v1_r4.md), [`EXP-19`](EXPERIMENTS.md)). Cả `5/5` lệnh thử không hợp lệ đều bị `InstructionValidator` từ chối và chuyển về `KEEP_LANE`.

### Độ trễ suy luận CPU gói phát hành `v1.0`

Đo trên Windows 11, Intel Core i5-11400H, PyTorch `2.10.0+cpu`, batch 1, 1 luồng, gồm toàn bộ đường suy luận đến action (`--return-command`: tiền xử lý + mô hình + `SafetyLayer` + controller), rất xa dưới ngân sách `200 ms` của chu kỳ 5 Hz ([`results/latency_v1.md`](../results/latency_v1.md), [`EXP-14/17`](EXPERIMENTS.md)):

- **Transformer BC (`fp32`, seed 0):** Forward p50/p95 = **0,460 / 0,745 ms**; `predict` p50/p95 = **1,162 / 1,982 ms**.
- **Transformer ngôn ngữ (`fp32`, seed 0, prefix rỗng):** Forward p50/p95 = **0,571 / 0,948 ms**; `predict` p50/p95 = **1,237 / 2,062 ms**.
- Thử nghiệm lượng tử hóa động `qint8` trên CPU 1 luồng làm tăng cả p95 lẫn ADE test (Transformer từ `0,145830 m` lên `0,233916 m`), nên bản phát hành giữ `fp32` 1 luồng ([`results/latency_v1.md`](../results/latency_v1.md)).

---

## 4. Thực hành kỹ thuật & độ tin cậy

- **Chống rò rỉ dữ liệu bằng mã và kiểm thử:** Chia tập nghiêm ngặt theo episode (kiểm tra trùng ID và alias/hard-link tệp), kiểm thử *poison test* đảm bảo khung `> t` không lọt vào đầu vào kinematics/pixels/ego speed, khớp thống kê chuẩn hóa duy nhất trên `train`, và cấm chồng lấn seed thu thập với dải đánh giá `>= 100000`.
- **Tái lập & truy xuất nguồn gốc (*provenance*):** Cố định seed cho NumPy/PyTorch/DataLoader; mỗi checkpoint và gói phát hành lưu đầy đủ cấu hình YAML đã phân giải, `git commit` + trạng thái `dirty`, thống kê `train` và mã SHA-256 của `split.json` cùng từng tệp gói. Cơ chế đối chiếu SHA-256 đã thực tế phát hiện và chặn một lượt đánh giá trỏ nhầm checkpoint chạy thử ở [`EXP-19`](EXPERIMENTS.md).
- **Kỷ luật thực nghiệm:** Toàn bộ 20 thí nghiệm (`EXP-01`–`EXP-20`)—bao gồm các kết quả âm tính (`EXP-09`, `EXP-13`, `EXP-18`, `EXP-20`) và lượt chạy lỗi—đều được ghi rõ giả thuyết, lệnh chạy và bài học trong [`docs/EXPERIMENTS.md`](EXPERIMENTS.md).
- **CI hai nền tảng & chạy thực nghiệm trên Colab:** Workflow [`.github/workflows/ci.yml`](../.github/workflows/ci.yml) chạy `ruff check`, `ruff format --check` và bộ kiểm thử `pytest -q` (27 module kiểm thử) trên cả `ubuntu-latest` và `windows-latest` bằng `uv`. Các thí nghiệm tốn CPU ở Phase 9–10 (`EXP-18/19/20`) chạy trên Google Colab CPU High-RAM (`SDL_VIDEODRIVER=offscreen`) và được kiểm chứng chéo độ ổn định (mốc đối chứng Transformer Phase 4 đạt cùng `21/100` trên cả máy cục bộ lẫn Colab).

---

## 5. Giới hạn hiện tại & hướng phát triển

1. **Môi trường mô phỏng đơn giản:** Đường thẳng 4 làn trên `highway-env`, không có cảm biến thực, nhiễu đo, người đi bộ hay động lực học lốp phức tạp; không thể ngoại suy trực tiếp ra xe thật.
2. **Chuyên gia dựa trên luật & mất cân bằng lớp:** Dữ liệu từ `IDM/MOBIL` chứ không phải tài xế thật; `KEEP_LANE` chiếm > 92% tập dữ liệu khiến các thao tác hiếm như sang phải (`3/20`) và tăng tốc (`2/25`) còn yếu ngay cả ở cửa sổ 4 s ([`results/language_v1_r4.md`](../results/language_v1_r4.md)).
3. **Chưa phải VLA hoàn chỉnh:** Các chính sách đạt kết quả tốt nhất hiện vẫn dùng trạng thái động học có cấu trúc của bộ mô phỏng. Nhánh pixel CNN ở Phase 10 (`EXP-20`) chưa vượt mốc vận tốc không đổi; `EXP-21` (+ tốc độ ego) và `EXP-22` (`v2-pixels` 1.000 episode) đang chờ số liệu để tách nguyên nhân giữa thiếu tín hiệu vận tốc và quy mô dữ liệu.
4. **Giới hạn của DAgger và SafetyLayer:** Ba vòng DAgger làm tăng va chạm ở mật độ `dense` (`68,33% -> 78,67%`), còn `SafetyLayer` hiện chỉ kiểm tra tính khả thi động học của waypoint (chưa kiểm tra vùng chiếm chỗ hay thời gian đến va chạm *TTC*), dẫn tới hai cực đoan: hoặc vẫn chấp nhận quỹ đạo tông đuôi, hoặc phanh dừng liên tục giữa đường ([`results/gifs/README.md`](../results/gifs/README.md)).
