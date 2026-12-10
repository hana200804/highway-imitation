# Chẩn đoán nguyên nhân EXP-24 thất bại `LANE_RIGHT` và `SPEED_UP` trong closed-loop

[Kết quả thử tăng trọng số lấy mẫu trên ba seed trong EXP-25](maneuver-ablation.md)

![Hai replay minh họa độ lệch waypoint và tốc độ ego khi lớp an toàn kích hoạt phanh dự phòng](../results/figures/exp24_maneuver_replays.png)

## 1. Tóm tắt kết quả chẩn đoán

Trong lượt đo chính EXP-24 (`seed 0`, mật độ `normal`, 100 episode ghép cặp `100000`–`100099`), policy Pixel CNN có tốc độ ego và chỉ dẫn chuẩn hóa đạt 12/15 `LANE_LEFT` (80%) và 20/20 `SLOW_DOWN` (100%), nhưng đạt **0/20 `LANE_RIGHT` (0%)** và **0/25 `SPEED_UP` (0%)**, dù open-loop ADE của `LANE_RIGHT` (0,9130 m) tương đương `LANE_LEFT` (0,9269 m) và `SPEED_UP` (0,2032 m) tương đương `SLOW_DOWN` (0,2111 m).

Khi tách 5 tầng của pipeline rollout ngôn ngữ hiện có (**bộ kiểm tra chỉ dẫn → đầu vào thực tế của mô hình → ý định waypoint → bộ điều khiển Pure Pursuit/PID → lớp an toàn & điều kiện kết thúc**) và mở rộng kiểm tra sang cả 3 seed huấn luyện (`seed 0`, `1`, `2`) cùng phân bố dữ liệu huấn luyện gốc `v2-pixels` (`95.200` cửa sổ), bằng chứng từ các chuỗi thời gian đại diện và phân bố tập train chỉ ra hai cơ chế thất bại tách biệt:

1. **`LANE_RIGHT` (và sự đảo chiều với `LANE_LEFT` giữa các seed) — Bằng chứng từ chuỗi thời gian và phân bố tập train về vùng gần 0 ở `wp[0..2]` tại điểm đọc của `Pure Pursuit`:**
   - Mô hình **có tạo ra ý định đổi làn đúng hướng ở chân trời**: tại `t = 6`, cả 3 seed đều dự đoán `wp_y10 = +3,52..+3,88 m` cho `LANE_RIGHT` và `-3,20..-3,73 m` cho `LANE_LEFT`.
   - Tuy nhiên, trên các cửa sổ đổi làn căn giữa của tập train `v2-pixels` (`|lat| < 0,1 m`, `|heading| < 0,01 rad`), hơn 50% cửa sổ chưa cắt làn trong 3 bước đầu (`0,6 s`), khiến **trung vị (median) của `y[0..2]` bằng `[0,000, 0,000, 0,000]`** cho cả hai hướng. Phù hợp với việc EXP-24 huấn luyện bằng **L1 loss** (`src/hwil/train.py`), các dự đoán đo được tại `t = 6` đều nằm sát 0 ở `y[0..2]` (`|y[0..2]| ≤ 0,07 m`) và chỉ bẻ ngang mạnh từ `y[3..9]`.
   - Ở vận tốc đầu episode `25,0 m/s`, `PurePursuitController` dùng bán kính nhìn trước `ld = max(6,0, 0,5 × v) = 12,5 m`, rơi vào **`seg = 2` (đoạn `wp[1] → wp[2]`)**, tức trước vùng `y[3..9]`. Trong các chuỗi thời gian quan sát được, chênh lệch nhỏ `±0,01..0,05 m` ở `y[0..2]` đi kèm với sự đảo chiều tuân thủ giữa các seed:
     - `seed 0`: `lookahead_y = -0,039 m` (`steering = -0,0025 rad` — **lái sang trái khi nhận lệnh sang phải**) → `LANE_LEFT = 12/15 (80%)`, `LANE_RIGHT = 0/20 (0%)`.
     - `seed 1` và `seed 2`: `lookahead_y` dương nhẹ (`+0,015 m` và `+0,025 m`) → `seed 1` đạt `LANE_RIGHT = 9/20 (45%)`, `LANE_LEFT = 0/15 (0%)`; `seed 2` đạt `LANE_RIGHT = 18/20 (90%)`, `LANE_LEFT = 0/15 (0%)`.
   - Khi `seed 0` lệch phải muộn (quanh `t = 19..25`), `INFEASIBLE_ACCEL` cắt góc lái về `0`, hoặc xe cắt vạch làn sang làn phải ở `t = 26` — trễ 1 bước sau khi cửa sổ phản hồi 20 bước kết thúc (`env_seed = 100002`).

2. **`SPEED_UP` — Ngoại suy vượt trần tốc độ huấn luyện (`25,0 m/s` vs `max = 22,78 m/s`) kết hợp phanh dự phòng `INFEASIBLE_ACCEL`:**
   - Trong toàn bộ tập train `v2-pixels`, **0/1.960 cửa sổ `SPEED_UP` có `anchor_speed ≥ 24,0 m/s`** (`mean = 20,00 m/s`, `p99 = 22,29 m/s`, **`max = 22,78 m/s`**). Ngược lại, 100% episode closed-loop khởi động và giữ trớn warmup ở **`25,00 m/s`** (`+2,22 m/s` vượt trần, `+3,55` độ lệch chuẩn của lớp `SPEED_UP`).
   - Tại `25,0 m/s`, `seed 0` sụp tốc độ dây cung đầu xuống `v_wp0 = 21,67 m/s`, tạo gia tốc suy ra `a0 = -33,33 m/s²` (`|a| > 10 m/s²`), khiến `SafetyLayer` từ chối **25/25 (100%)** episode ngay tại bước phát lệnh `t = 6` và phanh dự phòng `-2,0 m/s²` kéo tốc độ xuống `20,25–23,19 m/s`. Ngay cả sau khi qua cửa an toàn (`t = 10..25`), `desired_speed` quanh `seg = 2` vẫn nhỏ hơn `v_ego` nên PID tiếp tục giảm tốc nhẹ.
   - Ở `seed 1` và `seed 2`, mô hình **có tạo ra gia tốc dương** (`cmd_accel = +0,65..+0,78 m/s²` khi vận tốc hạ vào vùng train `~22,5 m/s`), nhưng dao động tốc độ dây cung giữa `wp[1]` và `wp[2]` vượt `10 m/s²` (`+10,25` ở `seed 1`, `-16,36 m/s²` ở `seed 2`) liên tục kích hoạt phanh `-2,0 m/s²`, tạo bẫy răng cưa quanh `22,4–24,5 m/s` không chạm ngưỡng `26,0 m/s`. Vì vậy, `SPEED_UP` đạt **0/25 trên cả 3 seed (0/75 tổng)**.

---

## 2. Nguồn hiện vật và lệnh tái lập chẩn đoán

- **Checkpoint EXP-24 hợp lệ (`6c891f4`, canonical `word-canonical-v1`):** `$Exp24RunsDir/seed{0,1,2}/best.pt` (từ bộ hiện vật `phase10-colab-d/hwil-phase10/runs/phase10-language-v2-canonical/pixels_speed_language_v2-pixels`).
- **Log closed-loop chuẩn EXP-24 (`seed 0`, 400 episode):** `$EpisodesCsv` (từ `language_v2-pixels_closed_20261209T205751208705Z/episodes.csv`).
- **Dataset `v2-pixels` gốc (SHA-256 split `d2de99db3aa9e186a94684ed87f2e78bc61ddd91507db2d738f4cd8c41536443`):** `$DatasetDir`.
- **Công cụ chẩn đoán tái lập:** [`src/hwil/maneuver_diagnostics.py`](../src/hwil/maneuver_diagnostics.py) và CLI [`scripts/diagnose_exp24_maneuvers.py`](../scripts/diagnose_exp24_maneuvers.py), sử dụng đúng `evaluate_episode` (với hook tùy chọn `step_observer` không ảnh hưởng đường chạy chuẩn) và `InstructionRollout`.

Lệnh chạy tái lập (đặt các biến trỏ tới bộ hiện vật cục bộ và thư mục đầu ra ngoài git; thời gian chạy đo được `36 s` trên 1 luồng CPU):

```powershell
$Python = "<path-to-venv-python>"
$Exp24RunsDir = "<path-to-exp24-runs>/pixels_speed_language_v2-pixels"
$EpisodesCsv = "<path-to-exp24-eval>/language_v2-pixels_closed_20261209T205751208705Z/episodes.csv"
$DatasetDir = "<path-to-v2-pixels-dataset>"
$OutDir = "<path-to-local-diagnostic-output>"

$env:PYTHONPATH = (Resolve-Path "src").Path
& $Python scripts/diagnose_exp24_maneuvers.py `
  --eval-config configs/eval_language_pixels_v2.yaml `
  --runs-dir $Exp24RunsDir `
  --episodes-csv $EpisodesCsv `
  --dataset-dir $DatasetDir `
  --out-dir $OutDir
```

---

## 3. Tổng hợp các seed baseline

### 3.1. Lượt đo chính thức `episodes.csv` (`seed 0`, 400 episode, 4 chế độ)

Tổng hợp trực tiếp từ `episodes.csv` chính thức (tệp `baseline_episodes_summary.csv` do CLI xuất):

| Chế độ | Lệnh yêu cầu | Episode | Validator chấp nhận | Tuân thủ | Va chạm | Episode đổi làn | Từ chối an toàn (`INFEASIBLE_ACCEL`) | Bị từ chối ngay bước 6 | Tốc độ cuối TB (m/s) |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `correct` | `KEEP_LANE` | 20 | 20 | 18/20 (90,0%) | 2 | 0 | 21/476 (4,4%) | 0/20 | 23,13 |
| `correct` | `LANE_LEFT` | 15 | 15 | 12/15 (80,0%) | 2 | 12 | 208/356 (58,4%) | 15/15 | 18,12 |
| `correct` | `LANE_RIGHT` | 20 | 20 | **0/20 (0,0%)** | 3 | **3 (4 lần)** | 145/453 (32,0%) | 8/20 | 20,07 |
| `correct` | `SPEED_UP` | 25 | 25 | **0/25 (0,0%)** | 1 | 0 | 170/609 (27,9%) | **25/25** | 21,81 |
| `correct` | `SLOW_DOWN` | 20 | 20 | 20/20 (100,0%) | 0 | 0 | 15/500 (3,0%) | 0/20 | 20,75 |
| `empty` | `LANE_RIGHT` | 20 | 20 | 0/20 (0,0%) | 3 | 1 | 79/451 (17,5%) | 20/20 | 22,31 |
| `empty` | `SPEED_UP` | 25 | 25 | 0/25 (0,0%) | 4 | 0 | 96/586 (16,4%) | 25/25 | 22,40 |
| `empty` | `SLOW_DOWN` | 20 | 20 | 20/20 (100,0%) | 0 | 1 | 89/500 (17,8%) | 20/20 | 22,23 |
| `random` | `LANE_RIGHT` | 20 | 20 | 0/20 (0,0%) | 4 | 2 | 78/444 (17,6%) | 11/20 | 21,70 |
| `random` | `SPEED_UP` | 25 | 25 | 0/25 (0,0%) | 4 | 6 | 121/591 (20,5%) | 7/25 | 20,89 |
| `no_language` (EXP-23) | `LANE_RIGHT` | 20 | 20 | 0/20 (0,0%) | 4 | 0 | 63/445 (14,2%) | 0/20 | 22,90 |
| `no_language` (EXP-23) | `SPEED_UP` | 25 | 25 | 0/25 (0,0%) | 2 | 0 | 73/547 (13,3%) | 0/25 | 23,36 |
| `no_language` (EXP-23) | `SLOW_DOWN` | 20 | 20 | 14/20 (70,0%) | 1 | 0 | 54/433 (12,5%) | 0/20 | 23,43 |

*Lưu ý về `SLOW_DOWN`:* ngay cả chế độ `empty` (20/20), `random` (19/20) và EXP-23 `no_language` (14/20) đều đạt tỷ lệ tuân thủ `SLOW_DOWN` rất cao vì tốc độ khởi đầu `25,0 m/s` cao hơn mức trung bình huấn luyện (`21,92 m/s`) và mọi lần phanh dự phòng `-2,0 m/s²` đều kéo tốc độ đi xuống quá ngưỡng `−1,0 m/s`.

### 3.2. Mở rộng kiểm tra cả 3 seed huấn luyện EXP-24 (`seed 0`, `1`, `2`, chế độ `correct`)

Chạy lại 100 seed đánh giá `100000`–`100099` trên CPU cục bộ (`num_threads=1`) cho cả 3 checkpoint EXP-24:

| Seed huấn luyện | `KEEP_LANE` (n=20) | `LANE_LEFT` (n=15) | `LANE_RIGHT` (n=20) | `SPEED_UP` (n=25) | `SLOW_DOWN` (n=20) | Từ chối an toàn `LANE_RIGHT` / `SPEED_UP` |
|---:|---:|---:|---:|---:|---:|---:|
| **0** (tái lập cục bộ) | 18/20 (90,0%) | **12/15 (80,0%)** | **0/20 (0,0%)** | **0/25 (0,0%)** | 20/20 (100,0%) | 144/453 (31,8%) · 169/609 (27,8%) |
| **1** | 18/20 (90,0%) | **0/15 (0,0%)** | **9/20 (45,0%)** | **0/25 (0,0%)** | 20/20 (100,0%) | 266/463 (57,5%) · 216/608 (35,5%) |
| **2** | 18/20 (90,0%) | **0/15 (0,0%)** | **18/20 (90,0%)** | **0/25 (0,0%)** | 20/20 (100,0%) | 316/449 (70,4%) · 255/610 (41,8%) |

*Kiểm chứng độ tái lập giữa lượt chạy Colab (`episodes.csv`) và máy cục bộ trên `seed 0`:* kết quả `followed` và `crashed` khớp **100/100 episode** ở cả 5 lớp; tổng số lần từ chối an toàn chỉ chênh 1–4 bước trên 2.394 lượt kiểm tra do sai số làm tròn `float32` ở sát ngưỡng `10,0 m/s²`.

---

## 4. Phân tích theo 5 tầng của pipeline

### Tầng 1 — Bộ kiểm tra chỉ dẫn (`InstructionValidator`)

- **Không phải nguyên nhân thất bại:** 0/400 episode bị từ chối trong `episodes.csv` (và 0/300 trên 3 seed `correct`).
- **Hiệu ứng chọn mẫu cần biết:** `choose_request` luân phiên `preferred = (seed - 100000) % 5` và bỏ qua lệnh không khả thi (ví dụ `LANE_LEFT` ở làn 0 rơi sang `LANE_RIGHT`, `LANE_RIGHT` ở làn 3 rơi sang `SPEED_UP`). Vì vậy phân bố thực tế là `KEEP_LANE=20`, `LANE_LEFT=15`, `LANE_RIGHT=20`, `SPEED_UP=25`, `SLOW_DOWN=20`. Riêng với `SPEED_UP`, `ego_speed = 25,0 m/s < speed_limit = 30,0 m/s` nên validator luôn chấp nhận dù tốc độ đó nằm ngoài phân bố `SPEED_UP` của chuyên gia IDM.

### Tầng 2 — Đầu vào thực tế của mô hình sau validator

- Qua `TracingInstructionSource`, ở mọi episode `correct` được kiểm tra:
  - Các bước `1..5` là warmup (không gọi mô hình, xuất `ControlCommand(0, 0)` nên xe giữ nguyên `v = 25,00 m/s`, `lat = 0,00 m`).
  - Các bước `6..25` (`elapsed = 0..19`, đúng `response_steps = 20`), mô hình nhận chính xác tensor chuẩn hóa từ `word-canonical-v1`:
    - `LANE_RIGHT` (`"Switch to the right lane"` / `"Move one lane to the right"`) → `"change to the right lane"` (`mask_sum = 5`).
    - `SPEED_UP` (`"Raise your speed"` / `"Increase the speed"`) → `"speed up"` (`mask_sum = 2`).
  - Từ bước `26..30`, `InstructionRollout` chuyển về fallback `"keep your lane"` (`mask_sum = 3`).
- **Kết luận tầng 2:** đường truyền token sau validator và chuẩn hóa canonical hoạt động đúng thiết kế; nguyên nhân không nằm ở mất lệnh hay sai mã hóa.

### Tầng 3 — Ý định waypoint và đối chiếu dữ liệu huấn luyện `v2-pixels`

#### 3a. Hình học tập train `v2-pixels` (`N = 95.200` cửa sổ)

| Nhãn | Số cửa sổ | `anchor_speed` TB ± SD (m/s) | `p95` / `p99` / **`max`** (m/s) | Số mẫu `≥ 24,0` / `≥ 24,9` m/s | Trung vị `y[0..3]` trên cửa sổ căn giữa (m) |
|---|---:|---:|---:|---:|---|
| `KEEP_LANE` | 88.421 | 22,01 ± 1,18 | 23,92 / 24,41 / 24,95 | 3.559 / 5 | `0,000, 0,000, 0,000, 0,000` |
| `LANE_LEFT` | 1.921 | 20,49 ± 1,65 | 23,39 / 24,41 / 24,89 | 48 / 0 | `+0,000, -0,000, -0,000, -0,285` (n=995) |
| `LANE_RIGHT` | 1.726 | 20,42 ± 1,83 | 23,70 / 24,34 / 24,83 | 38 / 0 | `+0,000, +0,000, +0,000, +0,570` (n=831) |
| `SPEED_UP` | 1.960 | **20,00 ± 1,41** | 21,88 / 22,29 / **22,78** | **0 / 0** | `0,000, 0,000, 0,000, 0,000` |
| `SLOW_DOWN` | 1.172 | 22,91 ± 1,21 | 24,50 / 24,75 / 24,85 | 189 / 0 | `0,000, 0,000, 0,000, 0,000` |

Hai đặc điểm dữ liệu nhất quán với hành vi quan sát được ở mô hình:
- **Độ trễ khởi phát ở `y[0..2]` của đổi làn:** Trong `831` cửa sổ `LANE_RIGHT` căn giữa (`|lat| < 0,1 m`, `|hdg| < 0,01 rad`), bước cắt vạch làn đầu tiên `cross_k` trải đều từ `k = 3` đến `k = 10` (`{3: 134, 4: 112, 5: 108, 6: 106, 7: 104, 8: 96, 9: 88, 10: 83}`). Do hơn một nửa mẫu chưa bẻ lái ở `k = 1..3`, trung vị `y[0..2]` bằng `0,000 m`, trong khi trung vị `y[3..9]` tăng nhanh `[+0,57, +1,52, +2,32, +2,89, +3,28, +3,54, +3,72] m` (còn trung bình `y[0..2]` là `[+0,094, +0,323, +0,651] m`). Đường dự đoán của các checkpoint EXP-24 bám rất sát đường trung vị này.
- **Trần tốc độ `SPEED_UP`:** Chuyên gia IDM trong `highway-v0` không có mẫu nào tăng thêm `> 1 m/s` trong `2 s` khi đã chạy trên `22,78 m/s`. Toàn bộ lớp `SPEED_UP` nằm dưới `22,78 m/s`, nên `ego_speed = 25,0 m/s` ở đầu closed-loop là điểm ngoại suy ngoài phân bố (OOD).

#### 3b. Phép thử đối chứng (counterfactual) trên cùng lịch sử ảnh `t = 6` (`env_seed = 100002`, `v = 25,0 m/s`)

| Seed | Lệnh đầu vào | `y[0], y[1], y[2]` (m) | `y[3] → y[9]` (m) | `lookahead_y` tại `ld=12,5m` (`seg=2`) | `raw_steering` (rad) | `v_wp0 → v_wp9` (m/s) | `des_v` (m/s) | `worst_accel` (m/s²) |
|---:|---|---|---|---:|---:|---|---:|---:|
| 0 | `LANE_LEFT` | `-0,01, -0,02, -0,07` | `-0,52 → -3,73` | `-0,047` | `-0,0030` | `24,28 → 24,57` | 24,52 | `+10,52` (@4) |
| 0 | `LANE_RIGHT` | **`-0,01, -0,03, -0,05`** | **`+0,37 → +3,57`** | **`-0,039`** | **`-0,0025`** | `24,33 → 24,71` | 24,76 | `+8,80` (@7) |
| 0 | `SPEED_UP` | `-0,00, -0,03, +0,01` | `-0,00 → -0,03` | `-0,001` | `-0,0001` | **`21,69`**` → 24,02` | **24,91** | **`-33,07`** (@0) |
| 1 | `LANE_LEFT` | `-0,01, +0,01, -0,02` | `-0,50 → -3,62` | `-0,007` | `-0,0005` | `24,96 → 23,85` | 24,86 | `-11,32` (@4) |
| 1 | `LANE_RIGHT` | `-0,01, +0,01, +0,02` | `+0,50 → +3,52` | `+0,015` | `+0,0010` | `25,59 → 23,65` | 24,52 | `-14,40` (@7) |
| 1 | `SPEED_UP` | `+0,00, +0,01, -0,01` | `-0,01 → -0,03` | `-0,000` | `-0,0000` | `24,44 → 26,13` | 25,24 | `+9,78` (@2) |
| 2 | `LANE_LEFT` | `-0,01, -0,00, -0,02` | `-0,54 → -3,20` | `-0,012` | `-0,0008` | `25,12 → 24,24` | 24,05 | `-11,90` (@3) |
| 2 | `LANE_RIGHT` | `-0,00, +0,01, +0,04` | `+0,57 → +3,88` | `+0,025` | `+0,0016` | `24,10 → 24,43` | 24,63 | `-11,78` (@2) |
| 2 | `SPEED_UP` | `+0,01, -0,01, -0,01` | `-0,03 → -0,11` | `-0,008` | `-0,0005` | `24,63 → 26,05` | 25,44 | **`-17,36`** (@2) |

Quét tốc độ đầu vào `ego_speed` trên cùng ảnh `t = 6` (`env_seed = 100003`) cho `SPEED_UP` cho thấy sự sụp đổ OOD của `seed 0` ngay trên ngưỡng `23,0 m/s`:

| `v_in` (m/s) | `seed 0`: `v_wp0` / `v_wp9` / `des_v - v_in` / `a0` | `seed 1`: `v_wp0` / `v_wp9` / `des_v - v_in` / `a0` | `seed 2`: `v_wp0` / `v_wp9` / `des_v - v_in` / `a0` |
|---:|---|---|---|
| 18,0 | 17,94 / 19,97 / `+0,49` / `-0,61` | 18,09 / 20,92 / `+0,56` / `+0,94` | 17,58 / 20,03 / `+0,63` / `-4,16` |
| 20,0 | 20,09 / 21,47 / `+0,23` / `+0,86` | 20,20 / 22,12 / `+0,38` / `+2,05` | 19,87 / 21,64 / `+0,46` / `-1,32` |
| 21,9 | 22,08 / 23,16 / `+0,10` / `+1,79` | 21,82 / 23,60 / `+0,34` / `-0,82` | 21,70 / 23,24 / `+0,46` / `-1,97` |
| 23,0 | 22,68 / 23,77 / **`-0,01`** / `-3,19` | 22,72 / 24,45 / `+0,30` / `-2,84` | 22,75 / 24,17 / `+0,47` / `-2,49` |
| 24,0 | **22,17** / 23,94 / **`-0,05`** / **`-18,26`** | 23,53 / 25,22 / `+0,26` / `-4,67` | 23,70 / 25,01 / `+0,47` / `-2,96` |
| 25,0 | **21,67** / 24,10 / **`-0,10`** / **`-33,33`** | 24,35 / 26,00 / `+0,23` / `-6,51` | 24,61 / 25,98 / `+0,44` / `-3,93` |

### Tầng 4 & Tầng 5 — Bộ điều khiển (`PurePursuitController`/PID) và Lớp an toàn (`SafetyLayer`)

- **Tương tác `Pure Pursuit` với vùng gần 0 ở `y[0..2]`:** Trong các chuỗi thời gian đại diện, `ld = 12,5 m` (`seg = 2`) luôn nằm trước bước `wp[3]` nơi đường cong đổi làn bắt đầu tách khỏi 0. Do đó, ngay cả khi **không có một lần từ chối an toàn nào** (`seed 0`, `env_seed = 100062`), bộ điều khiển chỉ xuất góc lái `[-0,0020, +0,0049] rad`, xe không di chuyển sang làn phải.
- **Tương tác `SafetyLayer` (`INFEASIBLE_ACCEL`, phanh `-2,0 m/s²`, steering `0 rad`):**
  - 100% lần can thiệp an toàn trong mọi chế độ là `INFEASIBLE_ACCEL` (`|a| > 10 m/s²`).
  - Với `SPEED_UP`: ở `seed 0`, lỗi ở ngay đoạn đầu `a0 = (v_wp0 - v_ego) / 0,1 = -33,33 m/s²`. Ở `seed 1` và `seed 2`, lỗi chủ yếu đến từ **dao động độ dài dây cung giữa hai waypoint liên tiếp** (`worst_accel_idx = 2`, tức bước `wp[1] → wp[2]`), ví dụ `seed 2` dự đoán `v[0..3] = [24,63, 26,72, 23,25, 26,37] m/s`, tạo `a[2] = (23,25 - 26,72)/0,2 = -17,36 m/s²`. Mỗi lần bị từ chối, phanh `-2,0 m/s²` làm giảm `0,40 m/s` trong một bước (`0,2 s`), xóa sạch thành quả tăng tốc nhiều bước trước đó.
  - Với `LANE_RIGHT`: ở `seed 0`, khi xe đã lệch khỏi tâm làn và bắt đầu rẽ phải muộn (`t = 19..25`), dao động tốc độ dây cung kích hoạt `INFEASIBLE_ACCEL`, cắt `steering = 0` và làm mất thời gian trong cửa sổ phản hồi 20 bước.

---

## 5. Chuỗi thời gian đại diện (Time-series trace)

Tất cả bảng dưới đây trích trực tiếp từ các tệp `trace_s*_ep*_correct.csv` sinh ra bởi CLI ở Mục 2.

### 5.1. `LANE_RIGHT` — `seed 0`, `env_seed = 100062` (0 lần từ chối an toàn, thất bại khi `lookahead_y` nằm trong vùng gần 0)

Validator chấp nhận `"Move one lane to the right"` tại `t = 6` (`lane = 2`, `v = 25,00 m/s`). Mô hình nhận `"change to the right lane"` suốt `t = 6..25`.

| Bước `t` | Đầu vào mô hình | `v` (m/s) | Làn (`offset` m) | `wp_y10` (m) | `lookahead_y` (`seg=2`) | Safety | `cmd` (`a`, `δ`) | `followed` |
|---:|---|---:|---|---:|---:|---|---|---|
| 6 | `change to the right lane` | 25,00→24,92 | 2 (`+0,00`→`-0,01`) | `+3,65` | **`-0,021`** | `OK` | `(-0,42, -0,0013)` | False |
| 9 | `change to the right lane` | 24,73→24,64 | 2 (`-0,03`→`-0,06`) | `+3,60` | **`-0,030`** | `OK` | `(-0,46, -0,0020)` | False |
| 12 | `change to the right lane` | 24,42→24,29 | 2 (`-0,13`→`-0,16`) | `+3,65` | `-0,007` | `OK` | `(-0,65, -0,0005)` | False |
| 16 | `change to the right lane` | 23,89→23,75 | 2 (`-0,27`→`-0,31`) | `+3,73` | `+0,005` | `OK` | `(-0,67, +0,0004)` | False |
| 20 | `change to the right lane` | 23,34→23,20 | 2 (`-0,39`→`-0,40`) | `+3,68` | `+0,037` | `OK` | `(-0,71, +0,0027)` | False |
| 23 | `change to the right lane` | 22,91→22,77 | 2 (`-0,39`→`-0,36`) | `+3,69` | `+0,064` | `OK` | `(-0,70, +0,0049)` | False |
| 25 | `change to the right lane` | 22,63→22,48 | 2 (`-0,31`→`-0,26`) | `+3,72` | `+0,038` | `OK` | `(-0,73, +0,0030)` | False |
| 26 | `keep your lane` | 22,48→22,41 | 2 (`-0,26`→`-0,20`) | `+0,00` | `+0,000` | `OK` | `(-0,39, +0,0000)` | False |

### 5.2. `LANE_RIGHT` — `seed 0`, `env_seed = 100002` (đổi làn đúng hướng nhưng trễ 1 bước sau cửa sổ 20 bước)

Validator chấp nhận `"Switch to the right lane"` tại `t = 6` (`lane = 2`, `v = 25,00 m/s`).

| Bước `t` | Đầu vào mô hình | `v` (m/s) | Làn (`offset` m) | `wp_y10` (m) | `lookahead_y` | `worst_accel` (m/s²) | Safety | `cmd` (`a`, `δ`) | `followed` |
|---:|---|---:|---|---:|---:|---:|---|---|---|
| 6 | `change to the right lane` | 25,00→24,93 | 2 (`+0,00`→`-0,01`) | `+3,57` | **`-0,039`** | `+8,80` (@7) | `OK` | `(-0,37, -0,0025)` | False |
| 12 | `change to the right lane` | 24,46→24,34 | 2 (`-0,22`→`-0,28`) | `+3,60` | `-0,014` | `-6,02` (@6) | `OK` | `(-0,59, -0,0010)` | False |
| 18 | `change to the right lane` | 23,66→23,52 | 2 (`-0,62`→`-0,69`) | `+3,66` | `+0,018` | `-5,49` (@6) | `OK` | `(-0,68, +0,0013)` | False |
| 19 | `change to the right lane` | 23,52→23,12 | 2 (`-0,69`→`-0,75`) | `+9,16` | `+1,068` | `-13,90` (@6) | `INFEASIBLE_ACCEL` | `(-2,00, +0,0000)` | False |
| 20 | `change to the right lane` | 23,12→22,99 | 2 (`-0,75`→`-0,56`) | `+6,67` | `+0,956` | `-9,71` (@6) | `OK` | `(-0,68, +0,0694)` | False |
| 21 | `change to the right lane` | 22,99→22,93 | 2 (`-0,56`→`-0,11`) | `+2,76` | `+0,813` | `+6,13` (@9) | `OK` | `(-0,27, +0,0591)` | False |
| 24 | `change to the right lane` | 22,66→22,26 | 2 (`+0,80`→`+1,29`) | `-6,66` | `-0,791` | `-21,46` (@1) | `INFEASIBLE_ACCEL` | `(-2,00, +0,0000)` | False |
| 25 | `change to the right lane` | 22,26→22,10 | 2 (`+1,29`→`+1,79`) | `+2,96` | `+0,115` | `-6,82` (@6) | `OK` | `(-0,81, +0,0093)` | False |
| 26 | `keep your lane` | 22,10→22,03 | **2→3 (`-1,97`)** | `-7,01` | `-0,967` | `-8,51` (@9) | `OK` | `(-0,36, -0,0766)` | **False** |

*Đối chứng:* trên cùng `env_seed = 100002`, `seed 2` có `lookahead_y = +0,025 m` tại `t = 6` và `+0,028 m` tại `t = 7`, kéo xe lệch phải sớm ngay từ `t = 8` (`+0,15 m`) và hoàn tất sang làn 3 tại `t = 18` (`followed = True`, dù vẫn có 17/25 lần `INFEASIBLE_ACCEL`).

### 5.3. `SPEED_UP` — `seed 0`, `env_seed = 100003` (sụp `v_wp0` gây `INFEASIBLE_ACCEL`, sau đó `des_v < v`)

Validator chấp nhận `"Increase the speed"` tại `t = 6` (`lane = 1`, `v = 25,00 m/s`, cần đạt `≥ 26,00 m/s` trong `t = 6..25`).

| Bước `t` | Đầu vào mô hình | `v` (m/s) | `v_wp0` (m/s) | `v_wp9` (m/s) | `des_v` (m/s) | `a0` / `worst_accel` (m/s²) | Safety | `cmd` (`a`, `δ`) | `followed` |
|---:|---|---:|---:|---:|---:|---:|---|---|---|
| 6 | `speed up` | 25,00→24,60 | **21,67** | 24,10 | 24,90 | **`-33,33`** (@0) | `INFEASIBLE_ACCEL` | `(-2,00, +0,0000)` | False |
| 7 | `speed up` | 24,60→24,20 | **21,92** | 24,04 | 24,51 | **`-26,80`** (@0) | `INFEASIBLE_ACCEL` | `(-2,00, +0,0000)` | False |
| 8 | `speed up` | 24,20→23,80 | **22,13** | 23,94 | 24,13 | **`-20,68`** (@0) | `INFEASIBLE_ACCEL` | `(-2,00, +0,0000)` | False |
| 9 | `speed up` | 23,80→23,40 | **22,50** | 23,82 | 23,70 | **`-13,00`** (@0) | `INFEASIBLE_ACCEL` | `(-2,00, +0,0000)` | False |
| 10 | `speed up` | 23,40→23,38 | 22,68 | 23,74 | **23,32** | `-7,16` (@0) | `OK` | `(-0,12, -0,0000)` | False |
| 15 | `speed up` | 23,32→23,29 | 22,73 | 23,74 | **23,25** | `-5,87` (@0) | `OK` | `(-0,11, -0,0000)` | False |
| 20 | `speed up` | 23,25→23,24 | 22,63 | 23,76 | **23,22** | `-6,25` (@0) | `OK` | `(-0,06, -0,0000)` | False |
| 25 | `speed up` | 23,17→23,17 | 22,61 | 23,87 | 23,17 | `-5,63` (@0) | `OK` | `(-0,02, -0,0000)` | False |
| 26 | `keep your lane` | 23,17→23,13 | 23,14 | 23,32 | 23,07 | `-0,28` / `+2,03` | `OK` | `(-0,17, +0,0000)` | False |

### 5.4. `SPEED_UP` — Đối chứng `seed 1` và `seed 2` trên cùng `env_seed = 100003` (bẫy dao động dây cung)

| Seed | Bước `t` | `v` (m/s) | `v_wp0` / `v_wp9` | `des_v` (m/s) | `worst_accel` (m/s²) | Safety | `cmd_accel` (m/s²) |
|---:|---:|---:|---|---:|---:|---|---:|
| 1 | 6 | 25,00→24,60 | 24,35 / 26,00 | 25,23 | `+10,25` (@2) | `INFEASIBLE_ACCEL` | `-2,00` |
| 1 | 12 | 23,06→22,66 | 21,84 / 24,71 | 23,61 | `-12,20` (@0) | `INFEASIBLE_ACCEL` | `-2,00` |
| 1 | 13..25 | **22,66→24,51** | 22,28..23,69 / 23,09..24,34 | 23,12..24,76 | `+6,37..+7,30` (@2) | `OK` (13 bước liên tiếp) | **`+0,65..+0,78`** |
| 2 | 6..11 | 25,00→22,60 | 24,61..22,70 / 25,98..24,20 | 25,44..23,47 | **`-16,36..-10,70`** (@2) | `INFEASIBLE_ACCEL` (6 bước) | `-2,00` |
| 2 | 12..13 | 22,60→22,87 | 22,35..22,56 / 23,88..23,98 | 23,06..23,18 | `+9,37..+9,66` (@3) | `OK` | `+0,66..+0,71` |
| 2 | 14 | 22,87→22,47 | 22,69 / 24,07 | 23,33 | **`-10,18`** (@2) | `INFEASIBLE_ACCEL` | `-2,00` |
| 2 | 18 | 22,90→22,50 | 22,60 / 24,13 | 23,38 | **`-10,42`** (@2) | `INFEASIBLE_ACCEL` | `-2,00` |
| 2 | 25 | 22,83→22,99 | 22,46 / 24,09 | 23,33 | `+9,88` (@3) | `OK` | `+0,78` |

---

## 6. Bằng chứng xác lập được gì và chưa xác lập được gì

### Bằng chứng **xác lập được**
1. **Loại trừ lỗi validator và mã hóa token:** 0% lệnh bị validator từ chối ở mọi seed/chế độ, và mô hình luôn nhận đúng chuỗi canonical (`change to the right lane`, `speed up`) suốt cửa sổ 20 bước.
2. **Loại trừ giả thuyết "mô hình không học được ý định `LANE_RIGHT`":** Trên cả 3 seed, `wp_y10` của `LANE_RIGHT` đạt `+3,52..+3,88 m`, và `seed 2` đạt 18/20 `LANE_RIGHT` trong closed-loop. Ở `seed 0`, chuỗi thời gian và phép thử đối chứng cho thấy dự đoán `y[0..2]` nằm sát 0 với độ lệch âm nhỏ (`-0,039 m` tại `ld = 12,5 m`), đi kèm với thất bại `0/20` ngay cả ở episode có 0 lần từ chối an toàn (`env_seed = 100062`).
3. **Xác lập thất bại hệ thống của `SPEED_UP` trên cả 3 seed (`0/75`):** 100% cửa sổ `SPEED_UP` trong `v2-pixels/train` có `anchor_speed ≤ 22,78 m/s`, trong khi 100% episode closed-loop phát lệnh ở `25,00 m/s`. Ngoài ra, `INFEASIBLE_ACCEL` do sụp `v_wp0` (`seed 0`) hoặc dao động dây cung `wp[1..2]` (`seed 1`, `2`) trực tiếp phanh xe về `20–23 m/s`.
4. **Phát hiện tính bất ổn giữa các seed bị che khuất khi chỉ đo `seed 0`:** Đánh giá chỉ `seed 0` cho cảm giác EXP-24 giỏi `LANE_LEFT` (80%) và kém `LANE_RIGHT` (0%); đo đủ 3 seed cho thấy cả hai lớp đổi làn đều dao động mạnh `0% ↔ 80–90%` giữa các seed.

### Bằng chứng **chưa xác lập được**
1. **Quan hệ nhân quả thông qua can thiệp hàm mất mát hoặc bộ điều khiển:** Nhận định về vai trò của L1-median trên `y[0..2]` và điểm đọc `ld = 12,5 m` của Pure Pursuit được rút ra từ các chuỗi thời gian đại diện, phép thử counterfactual trên checkpoint cố định và thống kê tập train; đây chưa phải kết quả nhân quả đã được kiểm chứng bằng huấn luyện can thiệp (thuộc phạm vi thực nghiệm có kiểm soát của Codex).
2. **Phần đóng góp độc lập giữa OOD tốc độ và độ mượt dây cung đối với `SPEED_UP`:** Ở `seed 1` và `seed 2`, cả hai hiện tượng (vượt trần `22,78 m/s` và dao động `|a| > 10 m/s²` tại `wp[1..2]`) cùng xảy ra; cần ablation tách riêng từng yếu tố để đo mức cải thiện của mỗi can thiệp.
3. **Mật độ `dense` và tương tác giao thông dày:** Báo cáo chỉ đo trên mật độ `normal` theo đúng cấu hình EXP-24; hành vi va chạm và đổi làn ở mật độ `dense` chưa được đo riêng.

---

## 7. Khuyến nghị can thiệp huấn luyện có kiểm soát (cho Codex)

Giữ nguyên định nghĩa metric đánh giá, validator, bộ điều khiển và lớp an toàn để so sánh công bằng với EXP-24 trên cùng 3 seed (`0`, `1`, `2`):

1. **Tham số hóa quỹ đạo dạng độ lệch so với chuyển động thẳng đều theo `ego_speed` (ưu tiên cho `SPEED_UP`):**
   - Trong `PixelPolicy` (khi `use_ego_speed = true`), cộng nền vật lý `x_base[k] = ego_speed * (k * dt)` để mạng dự đoán độ lệch `(Δx_k, y_k)`.
   - Động lực từ bằng chứng: tạo giả thuyết để kiểm chứng rằng dự đoán gia tốc tương đối `+Δv` ít nhạy với điểm OOD `v = 25,0 m/s` (vượt trần train `22,78 m/s`) và giảm sụp `v_wp0` gây `a0 < -10 m/s²`.
2. **Phạt độ mượt gia tốc/vận tốc giữa các waypoint liên tiếp trong hàm mất mát (ưu tiên cho cả `SPEED_UP` và `LANE_LEFT`/`LANE_RIGHT`):**
   - Bổ sung thành phần phạt gia tốc suy ra trên `wp[0..9]` (gồm cả đoạn đầu so với `ego_speed`) trong `_train_epoch`.
   - Động lực từ bằng chứng: 100% can thiệp an toàn (`28%–70%` số bước thao tác) là `INFEASIBLE_ACCEL` do dao động dây cung (`wp[1] → wp[2]` ở `seed 1`, `2` và `v_wp0` ở `seed 0`), trong khi dữ liệu chuyên gia gốc có `0,00%` cửa sổ vi phạm `|a| > 10 m/s²`.
3. **Thử nghiệm can thiệp hàm mất mát / trọng số phần đầu cho `y[0..2]` trên cửa sổ đổi làn:**
   - So sánh có kiểm soát giữa L1 hiện tại với **MSE** (ước lượng trung bình có điều kiện; trên tập train `v2-pixels` căn giữa, mean `y[0..2]` của `LANE_RIGHT` là `[+0,094, +0,323, +0,651] m` so với median `[0,000, 0,000, 0,000] m`), hoặc SmoothL1/Huber và tăng trọng số cho `wp[0..3]` / ưu tiên cửa sổ đổi làn khởi phát sớm trong tập train. Hiệu quả thực tế trên độ lệch sớm, ADE open-loop và độ ổn định giữa các seed cần được xác nhận bằng thực nghiệm.
4. **Quy tắc kiểm chứng cho thử nghiệm của Codex:** Luôn báo cáo **đủ cả 3 seed huấn luyện (`0`, `1`, `2`)** trong closed-loop cho cả `LANE_LEFT`, `LANE_RIGHT`, `SPEED_UP`, `SLOW_DOWN`, `KEEP_LANE` cùng tỷ lệ `INFEASIBLE_ACCEL`, để tránh kết luận lệch từ một seed đơn lẻ.
