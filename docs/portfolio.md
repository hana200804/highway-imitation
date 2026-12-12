# Tóm tắt Portfolio — `highway-imitation`

**Chính sách lái cao tốc học bắt chước có điều kiện ngôn ngữ: từ Behavior Cloning đến DAgger, đầu vào ảnh và encoder tiền huấn luyện**

> **Phạm vi trung thực:** Đây là **chính sách lái xe có điều kiện theo ngôn ngữ** trên bộ mô phỏng `highway-env` với chuyên gia quy tắc (`IDM/MOBIL`) — **không phải** hệ VLA đầy đủ có cảm biến camera/LiDAR thực tế. Dự án nhấn mạnh quy trình kỹ thuật ML tái lập được, đánh giá *closed-loop*, báo cáo trung thực mọi kết quả âm tính/bị nhiễu/đánh đổi (`EXP-01`–`EXP-28`) và đóng gói suy luận độ trễ thấp trên CPU.

## 1. Bài toán, kiến trúc và tiến trình triển khai

Trên đường cao tốc mô phỏng 4 làn có 50 xe nền (`highway-v0`, vật lý 15 Hz, ra quyết định 5 Hz, `dt = 0,2 s`), chính sách nhận lịch sử quan sát (và chỉ dẫn tiếng Anh tùy chọn) để dự đoán quỹ đạo 2,0 s tương lai trong vòng lặp kín:

```text
Lịch sử K=5 khung (0,8 s) [+ Chỉ dẫn tiếng Anh qua InstructionValidator]
  → Ego frame neo tại t + chuẩn hóa train-only (hoặc 5 ảnh xám 160×64 ở Phase 10)
  → Chính sách (MLP / Causal Transformer / Pixel CNN / SigLIP) → N=10 waypoint (2,0 s)
  → SafetyLayer (tuổi quan sát, hữu hạn, đi lùi, tốc độ, gia tốc, nhảy ngang)
      ├── Chấp nhận → Pure Pursuit + PID → ContinuousAction (gia tốc, góc lái)
      └── Từ chối   → Phanh dự phòng an toàn (-2 m/s², góc lái 0)
```

- **Nền tảng & Behavior Cloning (Phase 1–5):** Đóng gói Python 3.12 + PyTorch CPU bằng `uv`, thu thập nguyên tử `v1` (`264` episode 30 s, `39.600` khung, 0 va chạm, tách cứng seed đánh giá `>= 100000`), chia tập `70/15/15` theo episode (`185/40/39` tập; `25.160/5.440/5.304` cửa sổ), huấn luyện 3 seed `MLP` (`20.756` tham số) vs `Causal Transformer` (`72.340` tham số) và đánh giá closed-loop 100 seed (`100000–100099`) ở hai mật độ `normal` (`1,0`) và `dense` (`1,5`).
- **DAgger, ngôn ngữ & đóng gói CPU `v1.0` (Phase 6–8):** 3 vòng DAgger (`beta = 0,5 → 0,25 → 0,125`, thêm `72` episode / `5.172` cửa sổ train), gán nhãn 5 lớp chỉ dẫn (`KEEP_LANE` chiếm `93,17%` train), `WordTokenizer` (31 token), `InstructionValidator`, xuất gói `Predictor` CPU kèm `manifest.json` SHA-256, benchmark độ trễ batch 1 và 4 GIF phân tích lỗi.
- **Chẩn đoán, đầu vào ảnh và mở rộng (Phase 9–16, `EXP-18`–`EXP-28`):** Kiểm chứng cửa sổ phản hồi 4 s, thử nghiệm `PixelHistoryEncoder` CNN (`160×64`) trên `v1-pixels` và `v2-pixels` (`1.000` episode bảo toàn split `v1`) kèm tốc độ ego và chỉ dẫn chuẩn hóa, điều tra thao tác yếu (`EXP-25`, `EXP-26` + lặp lại đăng ký trước), đánh đổi tầm nhìn trước Pure Pursuit (`EXP-27`) và encoder SigLIP cố định (`EXP-28`).

## 2. Kết quả thực nghiệm chính

Số liệu trích trực tiếp từ lần chạy thật (trung bình ± độ lệch chuẩn mẫu qua 3 seed `0, 1, 2` và 100 seed ghép cặp `100000–100099`, trừ khi ghi rõ).

### Open-loop (`test v1`, 5.304 cửa sổ) và Closed-loop (`normal` / `dense`)

| Chính sách | ADE / FDE test `v1` (m) | `normal`: Va chạm (%) / Quãng đường (m) | `dense`: Va chạm (%) / Quãng đường (m) | Nguồn |
|---|---:|---:|---:|---|
| Expert IDM/MOBIL (1 lượt) | — | 0,00 / 657,75 | 0,00 / 591,96 | [`closed_loop_v1.md`](../results/closed_loop_v1.md) |
| Vận tốc không đổi | 0,2199 / 0,4967 | — | — | [`open_loop_v1.md`](../results/open_loop_v1.md) |
| MLP 1 khung (BC) | 0,1739 ± 0,0020 / 0,3525 ± 0,0067 | 45,33 ± 23,03 / 493,22 ± 14,82 | 56,67 ± 1,53 / 211,80 ± 9,54 | [`open_loop_v1.md`](../results/open_loop_v1.md) · [`EXP-04/06/07`](EXPERIMENTS.md#exp-04--mlp-dự-đoán-điểm-đường-đi-từ-khung-hiện-tại) |
| Transformer 5 khung (BC) | **0,1332 ± 0,0121 / 0,2801 ± 0,0281** | 32,33 ± 27,65 / 521,89 ± 63,04 | 68,33 ± 19,50 / 315,86 ± 80,81 | [`open_loop_v1.md`](../results/open_loop_v1.md) · [`EXP-05/06/07`](EXPERIMENTS.md#exp-05--transformer-nhân-quả-với-lịch-sử-5-khung) |
| Transformer + DAgger vòng 3 | — | 28,33 ± 20,50 / 542,22 ± 55,51 | 78,67 ± 21,22 / 287,52 ± 85,84 | [`dagger_v1.md`](../results/dagger_v1.md) · [`EXP-09`](EXPERIMENTS.md#exp-09--ba-vòng-dagger-và-so-sánh-ghép-cặp-với-behavior-cloning) |
| Pixel CNN chỉ ảnh, `v1` (`EXP-20`) | 0,3879 ± 0,0312 / 0,7335 ± 0,0648 | 22,33 ± 4,73\* / 411,67 ± 52,70 | 67,67 ± 11,15 / 246,39 ± 13,07 | [`pixels_v1.md`](../results/pixels_v1.md) |
| Pixel CNN + tốc độ ego, `v1` (`EXP-21`) | 0,1710 ± 0,0040 / 0,3690 ± 0,0075 | 35,33 ± 18,15 / 472,09 ± 9,36 | 77,00 ± 12,17 / 272,59 ± 24,47 | [`pixels_speed_v1.md`](../results/pixels_speed_v1.md) |
| Pixel CNN chỉ ảnh, `v2` (`EXP-22`) | 0,2888 ± 0,0158 / 0,5592 ± 0,0316 | 19,67 ± 4,16\* / 433,46 ± 46,44 | 60,67 ± 8,39 / 285,71 ± 16,51 | [`pixels_v2.md`](../results/pixels_v2.md) |
| Pixel CNN + tốc độ ego, `v2` (`EXP-23`) | 0,16076 ± 0,00049 / 0,35095 ± 0,00367 | 41,00 ± 19,08 / 425,41 ± 111,00 | 80,00 ± 18,03 / 227,78 ± 37,01 | [`pixels_speed_v2.md`](../results/pixels_speed_v2.md) |

*\*Tỷ lệ va chạm thấp hơn ở `EXP-20` và `EXP-22` đi kèm quãng đường ngắn và `SafetyLayer` fallback rất cao (`41,76 ± 11,76%` và `36,18 ± 12,57%` tại `normal`). Tốc độ ego kéo fallback xuống `7,66 ± 4,03%` (`EXP-21`) và `7,26 ± 3,32%` (`EXP-23`) đồng thời vượt mốc `0,2199 m`, nhưng trên test `v1` vẫn kém Transformer (`0,1332 m`; trên test `v2` `20.400` cửa sổ, `EXP-23` đạt `0,14161 ± 0,00099 / 0,30795 ± 0,00466 m`) và va chạm closed-loop vẫn cao.*

### Điều kiện hóa ngôn ngữ (`EXP-12/13/18/19` & `EXP-24`)

- **Trạng thái động học (`v1`):** Open-loop (*oracle-conditioned*, 414 cửa sổ thao tác, 3 seed; lệnh đúng dùng nhãn **oracle** suy từ hành vi tương lai của chuyên gia nên là cận trên) đạt ADE `0,5921 ± 0,0115 m` với lệnh đúng vs `1,5791 ± 0,0478 m` lệnh ngẫu nhiên và `1,0721 ± 0,0305 m` prefix rỗng ([`language_v1.md`](../results/language_v1.md)). Trong closed-loop (dùng yêu cầu từ benchmark phát ở trạng thái hiện tại, seed 0, 80 thao tác), cửa sổ 2 s không phân tách được (`12/80` vs `12/80`, [`EXP-13`](EXPERIMENTS.md#exp-13--ablation-closed-loop-theo-lệnh-từ-trạng-thái-hiện-tại)) và tăng lên 60 epoch không giúp (`18/80` vs `16/80`, [`EXP-18`](EXPERIMENTS.md#exp-18--huấn-luyện-mô-hình-ngôn-ngữ-tối-đa-60-epoch-trên-colab)). Nới cửa sổ lên **4 s** trên cùng checkpoint (`EXP-19`) đạt **`33/80`** vs `13/80` lệnh ngẫu nhiên (McNemar `p = 1,9 × 10⁻⁶`) và `4/80` prefix rỗng (`p = 3,7 × 10⁻⁹`), song `LANE_RIGHT` (`3/20`) và `SPEED_UP` (`2/25`) vẫn yếu ([`language_v1_r4.md`](../results/language_v1_r4.md)).
- **Đầu vào ảnh + tốc độ (`v2-pixels`, `EXP-24` tại `6c891f4`):** Sau khi sửa lượt đầu không hợp lệ bằng chuẩn hóa chỉ dẫn theo luật (`word-canonical-v1`) + `10%` instruction dropout, open-loop thao tác (*oracle-conditioned*, `1.336` cửa sổ; lệnh đúng dùng nhãn **oracle** suy từ hành vi tương lai của chuyên gia nên là cận trên) đạt `0,5896 ± 0,0077 m` (đúng) vs `1,7740 ± 0,0060 m` (ngẫu nhiên) và `1,1408 ± 0,0170 m` (rỗng). Closed-loop 4 s (yêu cầu benchmark phát ở trạng thái hiện tại, seed 0) đạt **`32/80` (`40,00%`)** vs `19/80` (`23,75%`, `p = 0,0002441`), `21/80` (`26,25%`, `p = 0,0009766`) và `14/80` (`EXP-23`). Tuy nhiên `LANE_RIGHT` đạt `0/20`, `SPEED_UP` `0/25`, và khả năng hiểu biến thể diễn đạt đến từ **bộ phân tích dựa trên luật**, không phải mạng tự hiểu ngôn ngữ mở ([`language_pixels_v2.md`](../results/language_pixels_v2.md)).

### Kết quả âm tính, đánh đổi và bị nhiễu (`EXP-25`–`EXP-28`)

- **`EXP-25` — Tăng trọng số lấy mẫu 4× (âm tính):** Không vượt đối chứng cùng ngân sách (`LANE_RIGHT` cùng `28/60`, `5` thắng / `5` thua; `SPEED_UP` `0/75`; va chạm `21/300 → 25/300`). Chẩn đoán phát hiện khoảng trống tốc độ: toàn bộ `1.960` cửa sổ train `SPEED_UP` có tốc độ đầu `≤ 22,78 m/s` (`0` cửa sổ `≥ 24 m/s`), trong khi đánh giá phát lệnh ở `25 m/s` ([`maneuver-ablation.md`](maneuver-ablation.md)).
- **`EXP-26` + lặp lại đăng ký trước — Bổ sung dữ liệu tăng tốc (âm tính khi lặp lại):** Thêm `303` cửa sổ `SPEED_UP` ở `24–26 m/s` nâng lên `17/75` vs `0/75` trên seed `0–2`, nhưng toàn bộ đến từ riêng seed 2 (`0/25`, `0/25`, `17/25`; va chạm `23/300 → 25/300`). Phép thử lặp lại đăng ký trước trên seed mới `3–5` (ngưỡng `≥ 2/3` seed) thất bại **`0/3` seed** (cả hai arm `0/75`, `p = 1`, va chạm `SPEED_UP` cùng `6/75`, toàn bộ `28/300 → 25/300`), ngăn một kết luận dương tính giả ([`speedup-data.md`](speedup-data.md), [`speedup_data_replication_seeds_3_5.csv`](../results/speedup_data_replication_seeds_3_5.csv)).
- **`EXP-27` — Tăng tầm nhìn trước Pure Pursuit (đánh đổi):** `lookahead_gain_s = 0,9 s` (chọn trên `200000–200099`: `91/108` vs `37/108`) nâng hoàn tất đổi làn trên `100000–100099` từ **`39/105` lên `90/105`** (`LANE_LEFT` `12/45 → 43/45`, `LANE_RIGHT` `27/60 → 47/60`, McNemar `p = 5,645556938604912 × 10⁻¹²`). Đánh đổi rõ rệt: fallback nhóm đổi làn tăng `46,39%` (`1.145/2.468`) → `66,43%` (`1.575/2.371`), quãng đường TB giảm (`128,997 → 122,305 m`), va chạm tăng trên `2/3` seed (seed 0: `8 → 9`, seed 1: `7 → 9`, seed 2: `8 → 6`; tổng `23/300 → 24/300`; nhóm không đổi làn `10/195 → 12/195`) và seed 2 `LANE_RIGHT` giảm `18/20 → 13/20` ([`lane-lookahead.md`](lane-lookahead.md)).
- **`EXP-28` — Encoder SigLIP cố định (bị nhiễu / âm tính):** Nhánh văn bản **T** dùng câu nguyên văn **đạt ngưỡng đăng ký trước về mặt kỹ thuật nhưng bị nhiễu nặng bởi phanh dự phòng `SafetyLayer`**: hoàn tất **`27/80`** vs **`20/80`** ngẫu nhiên (`p = 0,015625`, `7/0`) và **`7/80`** rỗng (`p = 1,9073486328125 × 10⁻⁶`, `20/0`). Do ADE open-loop tăng ~3× trên câu giữ lại (`0,09977 → 0,30459 m`; `KEEP_LANE` `0,06582 → 0,27043 m`), `SafetyLayer` fallback tới `2.040/2.400` (`85,00%`, so với `559/2.394` ở `EXP-24`; `100%` trên `KEEP_LANE` `500/500` và `SPEED_UP` `611/611`, `344/500` trên `SLOW_DOWN`); phanh `-2 m/s²` tự thỏa mãn `SLOW_DOWN` và chiếm `13/20` cặp thắng trước lệnh rỗng (lệnh rỗng chỉ fallback `480/2.386`). Tín hiệu tổng quát hóa sạch chỉ còn ở `LANE_LEFT` (`7/15` vs `0/15`), tổng vẫn dưới `32/80` của `EXP-24`; nhánh ảnh **V** không đạt ngưỡng ADE (`0,18393 ± 0,02191 m` vs `0,141606 m` của `EXP-23`) nên bỏ qua closed-loop và `V+T` ([`pretrained-encoders.md`](pretrained-encoders.md)).

### Độ trễ suy luận CPU gói `v1.0`

Đo trên Windows 11, Intel Core i5-11400H, PyTorch `2.10.0+cpu`, batch 1, 1 luồng (`--return-command`), rất xa dưới ngân sách `200 ms` của 5 Hz ([`latency_v1.md`](../results/latency_v1.md#đo-lại-hai-gói-phát-hành-v10)):
- **Transformer BC (`fp32`, seed 0):** Forward p50/p95 `0,460 / 0,745 ms`; `predict` p50/p95 **`1,162 / 1,982 ms`**.
- **Transformer ngôn ngữ (`fp32`, seed 0, prefix rỗng):** Forward `0,571 / 0,948 ms`; `predict` **`1,237 / 2,062 ms`**.
- Lượng tử hóa động `qint8` trên 1 luồng tăng cả p95 lẫn ADE test (Transformer `0,145830 → 0,233916 m`), nên bản `v1.0` giữ `fp32`.

## 3. Thực hành kỹ thuật & độ tin cậy

- **Chống rò rỉ được kiểm thử tự động:** Chia tập theo episode, *poison test* chặn khung `> t` ở cả kinematics/pixels/ego speed, chuẩn hóa `train-only` (`std_floor = 0,01`), tách cứng dải seed đánh giá `>= 100000`.
- **Truy xuất nguồn gốc (*provenance*) & SHA-256:** Mọi checkpoint và gói phát hành lưu YAML đã phân giải, `git commit` + `dirty`, thống kê train và SHA-256 của `split.json` cùng từng hiện vật. Kiểm tra SHA-256 đã thực tế chặn một lượt đánh giá trỏ nhầm checkpoint chạy thử ở [`EXP-19`](EXPERIMENTS.md#exp-19--cửa-sổ-phản-hồi-4-s-trong-closed-loop).
- **Kỷ luật thực nghiệm:** Toàn bộ `EXP-01`–`EXP-28`—gồm cả kết quả âm tính, lượt bị Colab thu hồi runtime (`EXP-22`), lượt đầu không hợp lệ (`EXP-24`) và phép thử lặp lại đăng ký trước (`EXP-26`)—đều lưu đầy đủ trong [`docs/EXPERIMENTS.md`](EXPERIMENTS.md).
- **CI hai hệ điều hành:** [`.github/workflows/ci.yml`](../.github/workflows/ci.yml) chạy `ruff check`, `ruff format --check` và `pytest -q` trên cả `ubuntu-latest` và `windows-latest` bằng `uv`; mốc đối chứng Phase 4 khớp `21/100` giữa máy cục bộ và Colab CPU.

## 4. Giới hạn hiện tại & hướng phát triển

1. **Môi trường mô phỏng đơn giản:** Đường cao tốc thẳng 4 làn trên `highway-env` với chuyên gia `IDM/MOBIL`, chưa có cảm biến thực hay động lực học xe thật.
2. **Mất cân bằng dữ liệu & khoảng cách tới VLA:** `KEEP_LANE` chiếm > 92%, `SPEED_UP` có khoảng trống tốc độ, nhánh ảnh + tốc độ `v2` (`0,16076 m`) chưa bắt kịp Transformer kinematics (`0,1332 m`) và hiểu biến thể ngôn ngữ vẫn phụ thuộc luật (`EXP-24`) hoặc bị dịch phân phối (`EXP-28`).
3. **DAgger và `SafetyLayer`:** DAgger làm tăng va chạm ở `dense` (`68,33% → 78,67%`); `SafetyLayer` chỉ kiểm tra tính khả thi động học, chưa có vùng chiếm chỗ hay *TTC* (vừa có thể cho qua va chạm tông đuôi vừa có thể phanh dừng giữa đường).
4. **Hướng tiếp theo:** Mở rộng `SafetyLayer` theo vùng chiếm chỗ / *TTC*, phân tích replay tương tác giữa Pure Pursuit và `SafetyLayer`, triển khai DAgger trên đầu vào ảnh và cải thiện gắn kết ngôn ngữ tự nhiên (*text grounding*) không phụ thuộc luật cứng.
