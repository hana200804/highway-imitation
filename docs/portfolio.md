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
| **Phase 10** | Bổ sung quan sát ảnh xám từ trên xuống (`GrayscaleObservation`, `160×64`, 5 khung) và `PixelHistoryEncoder` CNN trên `v1-pixels` cùng split Phase 4 (`EXP-20`), thử thêm tốc độ ego (`EXP-21`), mở rộng `v2-pixels` 1.000 episode bảo toàn split v1 (`EXP-22`), kết hợp ảnh + tốc độ trên `v2-pixels` (`EXP-23`) và điều kiện hóa ngôn ngữ trên chính sách ảnh (`EXP-24`, sửa lỗi ở PR `#23` bằng chuẩn hóa chỉ dẫn + `10%` instruction dropout). |

---

## 3. Kết quả thực nghiệm chính

Mọi số liệu dưới đây trích từ lần chạy thật lưu trong kho mã nguồn (trung bình ± độ lệch chuẩn mẫu qua 3 seed `0, 1, 2` trừ khi ghi rõ).

### Open-loop trên tập test `v1` / `v1-pixels` (39 episode, 5.304 cửa sổ)

| Mô hình | ADE test (m) | FDE test (m) | Nguồn |
|---|---:|---:|---|
| Vận tốc không đổi (baseline) | 0,2199 | 0,4967 | [`results/open_loop_v1.md`](../results/open_loop_v1.md) |
| MLP một khung (BC) | 0,1739 ± 0,0020 | 0,3525 ± 0,0067 | [`results/open_loop_v1.md`](../results/open_loop_v1.md) · [`EXP-04`](EXPERIMENTS.md) |
| Causal Transformer 5 khung (BC) | **0,1332 ± 0,0121** | **0,2801 ± 0,0281** | [`results/open_loop_v1.md`](../results/open_loop_v1.md) · [`EXP-05`](EXPERIMENTS.md) |
| Pixel CNN chỉ dùng ảnh trên `v1-pixels` (`EXP-20`) | 0,3879 ± 0,0312 | 0,7335 ± 0,0648 | [`results/pixels_v1.md`](../results/pixels_v1.md) · [`EXP-20`](EXPERIMENTS.md) |
| Pixel CNN + tốc độ ego trên `v1-pixels` (`EXP-21`) | 0,1710 ± 0,0040 | 0,3690 ± 0,0075 | [`results/pixels_speed_v1.md`](../results/pixels_speed_v1.md) · [`EXP-21`](EXPERIMENTS.md) |
| Pixel CNN chỉ dùng ảnh trên `v2-pixels` (`EXP-22`) | 0,2888 ± 0,0158 | 0,5592 ± 0,0316 | [`results/pixels_v2.md`](../results/pixels_v2.md) · [`EXP-22`](EXPERIMENTS.md) |
| Pixel CNN + tốc độ ego trên `v2-pixels` (`EXP-23`) | 0,16076 ± 0,00049 | 0,35095 ± 0,00367 | [`results/pixels_speed_v2.md`](../results/pixels_speed_v2.md) · [`EXP-23`](EXPERIMENTS.md) |

*Trên tập test mở rộng `v2-pixels` (150 episode, 20.400 cửa sổ), `EXP-22` đạt ADE/FDE **0,2609 ± 0,0131 / 0,5014 ± 0,0252 m** ([`results/pixels_v2.md`](../results/pixels_v2.md)) và `EXP-23` đạt **0,14161 ± 0,00099 / 0,30795 ± 0,00466 m** ([`results/pixels_speed_v2.md`](../results/pixels_speed_v2.md)).*

### Closed-loop trên 100 seed ghép cặp (`100000–100099`) ở hai mật độ

| Chính sách | `normal`: Va chạm (%) | `normal`: Quãng đường (m) | `dense`: Va chạm (%) | `dense`: Quãng đường (m) | Nguồn |
|---|---:|---:|---:|---:|---|
| Expert IDM/MOBIL (1 lượt) | 0,00 | 657,75 | 0,00 | 591,96 | [`results/closed_loop_v1.md`](../results/closed_loop_v1.md) |
| MLP (BC) | 45,33 ± 23,03 | 493,22 ± 14,82 | 56,67 ± 1,53 | 211,80 ± 9,54 | [`results/closed_loop_v1.md`](../results/closed_loop_v1.md) · [`EXP-06/07`](EXPERIMENTS.md) |
| Transformer (BC) | 32,33 ± 27,65 | 521,89 ± 63,04 | 68,33 ± 19,50 | 315,86 ± 80,81 | [`results/closed_loop_v1.md`](../results/closed_loop_v1.md) · [`EXP-06/07`](EXPERIMENTS.md) |
| Transformer + DAgger vòng 3 | 28,33 ± 20,50 | 542,22 ± 55,51 | 78,67 ± 21,22 | 287,52 ± 85,84 | [`results/dagger_v1.md`](../results/dagger_v1.md) · [`EXP-09`](EXPERIMENTS.md) |
| Pixel CNN chỉ dùng ảnh trên `v1` (`EXP-20`) | 22,33 ± 4,73* | 411,67 ± 52,70 | 67,67 ± 11,15 | 246,39 ± 13,07 | [`results/pixels_v1.md`](../results/pixels_v1.md) · [`EXP-20`](EXPERIMENTS.md) |
| Pixel CNN + tốc độ ego trên `v1` (`EXP-21`) | 35,33 ± 18,15 | 472,09 ± 9,36 | 77,00 ± 12,17 | 272,59 ± 24,47 | [`results/pixels_speed_v1.md`](../results/pixels_speed_v1.md) · [`EXP-21`](EXPERIMENTS.md) |
| Pixel CNN chỉ dùng ảnh trên `v2` (`EXP-22`) | 19,67 ± 4,16* | 433,46 ± 46,44 | 60,67 ± 8,39 | 285,71 ± 16,51 | [`results/pixels_v2.md`](../results/pixels_v2.md) · [`EXP-22`](EXPERIMENTS.md) |
| Pixel CNN + tốc độ ego trên `v2` (`EXP-23`) | 41,00 ± 19,08 | 425,41 ± 111,00 | 80,00 ± 18,03 | 227,78 ± 37,01 | [`results/pixels_speed_v2.md`](../results/pixels_speed_v2.md) · [`EXP-23`](EXPERIMENTS.md) |

*\*Ở hai cấu hình chỉ dùng ảnh, tỷ lệ va chạm thấp hơn tại `normal` đi kèm quãng đường ngắn hơn và tần suất `fallback` rất cao: `EXP-20` dùng `fallback` **41,76 ± 11,76%** số bước (từ chối **43,95 ± 12,23%**, [`results/pixels_v1.md`](../results/pixels_v1.md)) và `EXP-22` dùng `fallback` **36,18 ± 12,57%** (từ chối **38,06 ± 13,05%**, [`results/pixels_v2.md`](../results/pixels_v2.md)), cho thấy `SafetyLayer` đã đảm nhận phần lớn việc phanh/điều khiển. Bổ sung tốc độ ego kéo giảm mạnh `fallback` xuống **7,66 ± 4,03%** (`normal`) / **6,27 ± 3,70%** (`dense`) ở `EXP-21` ([`results/pixels_speed_v1.md`](../results/pixels_speed_v1.md)) và **7,26 ± 3,32%** (`normal`) / **4,48 ± 4,25%** (`dense`) ở `EXP-23` ([`results/pixels_speed_v2.md`](../results/pixels_speed_v2.md)), nhưng tỷ lệ va chạm vẫn cao.*

### Điều kiện hóa ngôn ngữ & chẩn đoán cửa sổ phản hồi

- **Trên trạng thái động học (`v1`, Phase 7 & 9):**
  - **Open-loop (oracle-conditioned, 414 cửa sổ thao tác, 3 seed):** ADE đạt **0,5921 ± 0,0115 m** với lệnh đúng so với **1,5791 ± 0,0478 m** với lệnh khác ngẫu nhiên và **1,0721 ± 0,0305 m** với prefix rỗng ([`results/language_v1.md`](../results/language_v1.md), [`EXP-12`](EXPERIMENTS.md)).
  - **Closed-loop (80 episode thao tác, checkpoint seed 0):** Ở cửa sổ phản hồi 2 s, lệnh đúng không tách biệt với lệnh ngẫu nhiên (`12/80` vs `12/80` ở `EXP-13`, [`results/language_v1.md`](../results/language_v1.md)); huấn luyện tới 60 epoch cũng không tạo khác biệt rõ (`18/80` vs `16/80` ở `EXP-18`, [`results/language_v1_e60.md`](../results/language_v1_e60.md)). Khi nới cửa sổ phản hồi lên **4 s** trên cùng checkpoint 30 epoch (`EXP-19`), lệnh đúng tăng lên **33/80** so với **13/80** của lệnh ngẫu nhiên (kiểm định McNemar hai phía: 20 thắng / 0 thua, **`p = 1,9 × 10⁻⁶`**) và **4/80** của prefix rỗng (`p = 3,7 × 10⁻⁹`), chứng minh mô hình thực sự dùng chỉ dẫn nhưng cần hơn 2 s để hoàn tất thao tác ([`results/language_v1_r4.md`](../results/language_v1_r4.md), [`EXP-19`](EXPERIMENTS.md)). Cả `5/5` lệnh thử không hợp lệ đều bị `InstructionValidator` từ chối và chuyển về `KEEP_LANE`.
- **Trên đầu vào ảnh + tốc độ ego (`v2-pixels`, `EXP-24` chạy lại tại commit `6c891f4`, [`results/language_pixels_v2.md`](../results/language_pixels_v2.md)):**
  - **Khắc phục lượt chạy đầu không hợp lệ:** Lượt `EXP-24` đầu tiên không hợp lệ vì các cách diễn đạt giữ lại (*held-out phrasings*) trên tập test bị ánh xạ thành `UNK` (cùng việc thiếu mẫu lệnh rỗng khi huấn luyện, khiến `SafetyLayer` từ chối toàn bộ dự đoán). Vấn đề được xử lý ở PR `#23` (commit `6c891f4`) bằng chuẩn hóa chỉ dẫn về dạng chuẩn (*canonical instruction parsing*) kết hợp `10%` *instruction dropout*.
  - **Open-loop (oracle-conditioned, tập test `v2-pixels`: 20.400 cửa sổ toàn tập / 1.336 cửa sổ thao tác, 3 seed):** ADE toàn tập / thao tác đạt **0,1017 ± 0,0021 m / 0,5896 ± 0,0077 m** với lệnh đúng, **1,1447 ± 0,0250 m / 1,7740 ± 0,0060 m** với lệnh khác ngẫu nhiên và **0,1427 ± 0,0065 m / 1,1408 ± 0,0170 m** với lệnh rỗng ([`results/language_pixels_v2.md`](../results/language_pixels_v2.md)).
  - **Closed-loop (80 episode thao tác, mật độ `normal`, cửa sổ phản hồi 4 s, checkpoint seed 0):** Lệnh đúng đạt **32/80 (`40,00%`)**, cao hơn có ý nghĩa thống kê so với **19/80 (`23,75%`)** của lệnh khác ngẫu nhiên (McNemar chính xác hai phía: 13 thắng / 0 thua, **`p = 0,0002441`**) và **21/80 (`26,25%`)** của lệnh rỗng (11 thắng / 0 thua, **`p = 0,0009766`**); đối chứng `EXP-23` không ngôn ngữ đạt `14/80` (`17,50%`). Tuy nhiên mức tuân thủ tuyệt đối còn khiêm tốn (`SLOW_DOWN` `20/20`, `LANE_LEFT` `12/15`, trong khi `LANE_RIGHT` `0/20` và `SPEED_UP` `0/25`). Cả `5/5` lệnh thử không hợp lệ bị từ chối về `KEEP_LANE` ([`results/language_pixels_v2.md`](../results/language_pixels_v2.md)).
  - **Lưu ý trung thực:** Khả năng tổng quát hóa qua các cách diễn đạt khác nhau ở `EXP-24` do bộ phân tích/chuẩn hóa chỉ dẫn dựa trên luật (*rule-based parser*) đảm nhiệm, không phải mô hình tự hiểu ngôn ngữ mở.

### Kết luận tổng hợp Phase 10 (đầu vào ảnh)

1. **Tốc độ ego là cải thiện lớn nhất:** Bổ sung tốc độ ego hiện tại (`EXP-21`) giảm ADE test `v1-pixels` từ `0,3879 ± 0,0312 m` xuống `0,1710 ± 0,0040 m` (vượt mốc vận tốc không đổi `0,2199 m`) và giảm mạnh tỷ lệ `fallback` ([`results/pixels_v1.md`](../results/pixels_v1.md), [`results/pixels_speed_v1.md`](../results/pixels_speed_v1.md)).
2. **Chỉ tăng dữ liệu giúp ít hơn:** Mở rộng dữ liệu lên `1.000` episode (`EXP-22`) chỉ hạ ADE test `v1-pixels` xuống `0,2888 ± 0,0158 m`, vẫn kém mốc `0,2199 m` và kém xa `EXP-21` ([`results/pixels_v2.md`](../results/pixels_v2.md)).
3. **Ảnh + tốc độ chưa đạt mốc Transformer Phase 4:** Kết hợp tốc độ ego và `v2-pixels` (`EXP-23`) đạt ADE test `v1-pixels` `0,16076 ± 0,00049 m`, vẫn cao hơn mốc `0,1332 ± 0,0121 m` của Causal Transformer trên trạng thái động học ([`results/pixels_speed_v2.md`](../results/pixels_speed_v2.md), [`results/open_loop_v1.md`](../results/open_loop_v1.md)), đồng thời va chạm closed-loop vẫn cao (`41,00 ± 19,08%` ở `normal`, `80,00 ± 18,03%` ở `dense`).
4. **Điều kiện hóa ngôn ngữ trên ảnh có tác dụng nhưng tuân thủ tuyệt đối còn khiêm tốn:** Ở `EXP-24`, chỉ dẫn làm thay đổi hành vi đáng kể trong closed-loop (`32/80` vs `19/80` lệnh ngẫu nhiên, `p = 0,0002441`; vs `21/80` lệnh rỗng, `p = 0,0009766`), song tuân thủ tuyệt đối mới đạt `40,00%` và tổng quát hóa diễn đạt dựa vào bộ phân tích theo luật ([`results/language_pixels_v2.md`](../results/language_pixels_v2.md)).

### Chẩn đoán thao tác yếu và encoder tiền huấn luyện (`EXP-25`–`EXP-28`)

- **`EXP-25` — Tăng trọng số lấy mẫu (âm tính):** Fine-tune tăng trọng số gấp bốn cho `LANE_RIGHT` và `SPEED_UP` không vượt đối chứng cùng ngân sách: cả hai đều đạt `28/60` lượt `LANE_RIGHT` (`5` thắng / `5` thua) và `0/75` lượt `SPEED_UP`, trong khi va chạm tăng `21/300 -> 25/300`. Chẩn đoán dữ liệu chỉ ra khoảng trống tốc độ của `SPEED_UP`: tốc độ khởi đầu cao nhất trong `1.960` cửa sổ train chỉ đạt `22,78 m/s` (`0` cửa sổ `>= 24 m/s`), còn bài đánh giá phát lệnh ở `25 m/s` ([`docs/maneuver-ablation.md`](maneuver-ablation.md)).
- **`EXP-26` + lặp lại đăng ký trước — Bổ sung dữ liệu khoảng trống tốc độ (âm tính khi lặp lại):** Thêm `303` cửa sổ `SPEED_UP` neo ở `24–26 m/s` đưa `SPEED_UP` từ `0/75` lên `17/75` trên seed `0–2`, nhưng toàn bộ mức tăng nằm ở riêng **seed 2** (`0/25`, `0/25`, `17/25`; va chạm toàn bộ `23/300 -> 25/300`). Phép thử lặp lại đăng ký trước trên 3 seed mới `3–5` (tiêu chí `>= 2/3` seed) cho kết quả âm tính **0/3 seed**: cả hai nhánh cùng đạt `0/75` `SPEED_UP` (`0/25` mỗi seed, McNemar `p = 1`, va chạm `SPEED_UP` cùng `6/75`, va chạm toàn bộ `28/300 -> 25/300`), cho thấy thêm dữ liệu khoảng trống tốc độ chưa khắc phục ổn định `SPEED_UP` ([`docs/speedup-data.md`](speedup-data.md), [`results/speedup_data_replication_seeds_3_5.csv`](../results/speedup_data_replication_seeds_3_5.csv)).
- **`EXP-27` — Tăng tầm nhìn trước Pure Pursuit (đánh đổi):** Chọn `lookahead_gain_s = 0,9 s` trên tập riêng `200000–200099` (`91/108` vs `37/108` đổi làn) nâng hoàn tất đổi làn trên tập xác nhận `100000–100099` từ **`39/105` lên `90/105`** (`LANE_LEFT` `12/45 -> 43/45`, `LANE_RIGHT` `27/60 -> 47/60`; `56` thắng / `5` thua, McNemar cộng gộp `p = 5,645556938604912 × 10⁻¹²`). Tuy nhiên đây là **sự đánh đổi**: tỷ lệ `fallback` của `SafetyLayer` trên nhóm đổi làn tăng từ `46,39%` (`1.145/2.468`) lên `66,43%` (`1.575/2.371`; `LANE_LEFT` `37,99% -> 71,90%`), quãng đường TB đổi làn giảm (`128,997 -> 122,305 m`), va chạm tăng trên `2/3` seed (seed 0: `8 -> 9`, seed 1: `7 -> 9`, seed 2: `8 -> 6`; tổng `23/300 -> 24/300`; các lớp không đổi làn `10/195 -> 12/195`) và seed 2 `LANE_RIGHT` giảm `18/20 -> 13/20` ([`docs/lane-lookahead.md`](lane-lookahead.md)).
- **`EXP-28` — Encoder SigLIP cố định cho văn bản và ảnh (bị nhiễu / âm tính):** Nhánh văn bản **T** dùng chỉ dẫn nguyên văn (tắt bộ chuẩn hóa theo luật) **đạt tiêu chí đăng ký trước về mặt kỹ thuật, nhưng bị nhiễu nặng bởi phanh dự phòng `SafetyLayer`**: hoàn tất **`27/80`** thao tác so với **`20/80`** lệnh ngẫu nhiên (McNemar `p = 0,015625`, `7/0`) và **`7/80`** lệnh rỗng (`p = 1,9073486328125 × 10⁻⁶`, `20/0`). Do ADE open-loop tăng ~3× trên câu giữ lại (`0,09977 -> 0,30459 m`; `KEEP_LANE` `0,06582 -> 0,27043 m`), `SafetyLayer` fallback tới `2.040/2.400` (`85,00%`, so với `559/2.394` ở `EXP-24`), gồm `100%` trên `KEEP_LANE` (`500/500`) và `SPEED_UP` (`611/611`) cùng `344/500` trên `SLOW_DOWN`; phanh `-2 m/s²` tự thỏa mãn `SLOW_DOWN` và chiếm `13/20` cặp thắng trước lệnh rỗng (khi lệnh rỗng chỉ fallback `480/2.386`). Tín hiệu tổng quát hóa sạch chỉ còn ở `LANE_LEFT` (`7/15` vs `0/15` trước lệnh ngẫu nhiên) và vẫn dưới mốc `32/80` của `EXP-24`; nhánh ảnh **V** không đạt ngưỡng ADE (`0,18393 ± 0,02191 m` vs `0,141606 m` của `EXP-23`) nên bỏ qua closed-loop và `V+T` ([`docs/pretrained-encoders.md`](pretrained-encoders.md), [`results/pretrained_text_v1.csv`](../results/pretrained_text_v1.csv), [`results/pretrained_vision_v1.csv`](../results/pretrained_vision_v1.csv)).

**Bài học rút ra:** Phép thử lặp lại đăng ký trước (*preregistered replication*) đã ngăn một kết luận dương tính giả ở `EXP-26`, khi tín hiệu `17/75` đến từ duy nhất một seed biến mất hoàn toàn (`0/3`) trên seed mới. Đồng thời, `EXP-27` cho thấy nút thắt đổi làn nằm chủ yếu ở **tương tác giữa bộ điều khiển và phần đầu quỹ đạo** (tầm nhìn trước Pure Pursuit ngắn chưa bám phần lệch ngang xuất hiện muộn trong các waypoint đầu)—nhưng chỉnh bộ điều khiển cũng kéo theo đánh đổi về phanh `fallback` với `SafetyLayer`, đòi hỏi đánh giá toàn diện thay vì chỉ nhìn tỷ lệ hoàn tất.

### Độ trễ suy luận CPU gói phát hành `v1.0`

Đo trên Windows 11, Intel Core i5-11400H, PyTorch `2.10.0+cpu`, batch 1, 1 luồng, gồm toàn bộ đường suy luận đến action (`--return-command`: tiền xử lý + mô hình + `SafetyLayer` + controller), rất xa dưới ngân sách `200 ms` của chu kỳ 5 Hz ([`results/latency_v1.md`](../results/latency_v1.md), [`EXP-14/17`](EXPERIMENTS.md)):

- **Transformer BC (`fp32`, seed 0):** Forward p50/p95 = **0,460 / 0,745 ms**; `predict` p50/p95 = **1,162 / 1,982 ms**.
- **Transformer ngôn ngữ (`fp32`, seed 0, prefix rỗng):** Forward p50/p95 = **0,571 / 0,948 ms**; `predict` p50/p95 = **1,237 / 2,062 ms**.
- Thử nghiệm lượng tử hóa động `qint8` trên CPU 1 luồng làm tăng cả p95 lẫn ADE test (Transformer từ `0,145830 m` lên `0,233916 m`), nên bản phát hành giữ `fp32` 1 luồng ([`results/latency_v1.md`](../results/latency_v1.md)).

---

## 4. Thực hành kỹ thuật & độ tin cậy

- **Chống rò rỉ dữ liệu bằng mã và kiểm thử:** Chia tập nghiêm ngặt theo episode (kiểm tra trùng ID và alias/hard-link tệp), kiểm thử *poison test* đảm bảo khung `> t` không lọt vào đầu vào kinematics/pixels/ego speed, khớp thống kê chuẩn hóa duy nhất trên `train`, và cấm chồng lấn seed thu thập với dải đánh giá `>= 100000`.
- **Tái lập & truy xuất nguồn gốc (*provenance*):** Cố định seed cho NumPy/PyTorch/DataLoader; mỗi checkpoint và gói phát hành lưu đầy đủ cấu hình YAML đã phân giải, `git commit` + trạng thái `dirty`, thống kê `train` và mã SHA-256 của `split.json` cùng từng tệp gói. Cơ chế đối chiếu SHA-256 đã thực tế phát hiện và chặn một lượt đánh giá trỏ nhầm checkpoint chạy thử ở [`EXP-19`](EXPERIMENTS.md).
- **Kỷ luật thực nghiệm:** Toàn bộ các thí nghiệm (`EXP-01`–`EXP-28`)—bao gồm các kết quả âm tính, chưa đạt mục tiêu hoặc mang tính đánh đổi (`EXP-09`, `EXP-13`, `EXP-18`, `EXP-20`, `EXP-22`, `EXP-23`, `EXP-25`, phép thử lặp lại `EXP-26`, `EXP-27` và nhánh ảnh `EXP-28`) cùng các lượt chạy lỗi/không hợp lệ (lượt closed-loop đầu của `EXP-22` bị Colab thu hồi runtime và lượt đầu không hợp lệ của `EXP-24`)—đều được ghi rõ giả thuyết, lệnh chạy và bài học trong [`docs/EXPERIMENTS.md`](EXPERIMENTS.md).
- **CI hai nền tảng & chạy thực nghiệm trên Colab:** Workflow [`.github/workflows/ci.yml`](../.github/workflows/ci.yml) chạy `ruff check`, `ruff format --check` và bộ kiểm thử `pytest -q` (27 module kiểm thử) trên cả `ubuntu-latest` và `windows-latest` bằng `uv`. Các thí nghiệm tốn CPU ở Phase 9–10 (`EXP-18`–`EXP-24`) chạy trên Google Colab CPU High-RAM (`SDL_VIDEODRIVER=offscreen`) và được kiểm chứng chéo độ ổn định (mốc đối chứng Transformer Phase 4 đạt cùng `21/100` trên cả máy cục bộ lẫn Colab).

---

## 5. Giới hạn hiện tại & hướng phát triển

1. **Môi trường mô phỏng đơn giản:** Đường thẳng 4 làn trên `highway-env`, không có cảm biến thực, nhiễu đo, người đi bộ hay động lực học lốp phức tạp; không thể ngoại suy trực tiếp ra xe thật.
2. **Chuyên gia dựa trên luật & mất cân bằng lớp:** Dữ liệu từ `IDM/MOBIL` chứ không phải tài xế thật; `KEEP_LANE` chiếm > 92% tập dữ liệu khiến các thao tác hiếm như sang phải (`3/20`) và tăng tốc (`2/25`) còn yếu ngay cả ở cửa sổ 4 s ([`results/language_v1_r4.md`](../results/language_v1_r4.md)).
3. **Chưa phải VLA hoàn chỉnh:** Các chính sách đạt kết quả tốt nhất hiện vẫn dùng trạng thái động học có cấu trúc của bộ mô phỏng. Ở Phase 10, kết hợp ảnh xám, tốc độ ego và 1.000 episode (`EXP-23`, ADE test `v1-pixels` `0,16076 ± 0,00049 m`, [`results/pixels_speed_v2.md`](../results/pixels_speed_v2.md)) vẫn chưa bắt kịp Causal Transformer Phase 4 (`0,1332 ± 0,0121 m`, [`results/open_loop_v1.md`](../results/open_loop_v1.md)) và còn tỷ lệ va chạm cao trong closed-loop. Với điều kiện hóa ngôn ngữ trên ảnh (`EXP-24`, [`results/language_pixels_v2.md`](../results/language_pixels_v2.md)), tuân thủ thao tác tuyệt đối còn khiêm tốn (`32/80`, `40,00%`) và khả năng hiểu biến thể diễn đạt phụ thuộc bộ chuẩn hóa theo luật.
4. **Giới hạn của DAgger và SafetyLayer:** Ba vòng DAgger làm tăng va chạm ở mật độ `dense` (`68,33% -> 78,67%`), còn `SafetyLayer` hiện chỉ kiểm tra tính khả thi động học của waypoint (chưa kiểm tra vùng chiếm chỗ hay thời gian đến va chạm *TTC*), dẫn tới hai cực đoan: hoặc vẫn chấp nhận quỹ đạo tông đuôi, hoặc phanh dừng liên tục giữa đường ([`results/gifs/README.md`](../results/gifs/README.md)).
5. **Hướng phát triển tiếp theo:** Thử nghiệm encoder tiền huấn luyện (**SigLIP**) đã hoàn tất ở `EXP-28` với kết quả bị nhiễu hoặc âm tính (nhánh văn bản đạt ngưỡng về mặt kỹ thuật nhưng bị nhiễu nặng bởi phanh dự phòng `SafetyLayer`, nhánh ảnh không đạt ngưỡng ADE). Các hướng còn lại gồm triển khai **DAgger trên đầu vào ảnh**, cải thiện khả năng gắn kết chỉ dẫn ngôn ngữ mở (*text grounding*) và mở rộng kiểm tra an toàn theo vùng chiếm chỗ / *TTC*.
