# EXP-26 — Bổ sung dữ liệu tăng tốc gần 25 m/s

## Mục tiêu

Trong EXP-25, cả ba checkpoint đều đạt 0/25 lượt `SPEED_UP` và tốc độ neo
cao nhất của 1.960 cửa sổ train cùng lớp là 22,78 m/s. Bài đánh giá phát lệnh
ở 25 m/s. EXP-26 kiểm tra liệu bổ sung cửa sổ chuyên gia ở dải tốc độ này
có giúp policy hoàn tất nhiều lượt tăng tốc hơn trong closed-loop.
[Chẩn đoán EXP-24](exp24-maneuver-diagnostics.md) ·
[Kết quả EXP-25](maneuver-ablation.md)

## Thiết kế

### Lượt đầu (seed 0–2)

Dùng `highway-env` 1.12.2 và Gymnasium 1.4.0 trên Colab CPU High-RAM.
800 seed thu thập mới nằm trong khoảng `3000–3799`. Mỗi episode dài tối đa
6 giây, chạy ở mật độ thường. Ego bắt đầu từ tốc độ rút đều trong 24–25 m/s
theo seed, với tốc độ đích IDM 30 m/s. Giữ luật điều khiển IDM/MOBIL và
bỏ episode va chạm, ra khỏi đường hoặc quá ngắn theo quy trình thu thập gốc.
Giữ episode có ít nhất một cửa sổ neo ở 24–26 m/s mà bộ gắn nhãn hiện có
xếp vào `SPEED_UP`. Điều này yêu cầu tốc độ tăng hơn 1 m/s trong hai giây
tương lai và không đổi làn trong cùng cửa sổ.

Tách dữ liệu mới thành `v2-pixels-speedup`, chia 70/15/15 theo episode.
Arm A (`original`) dùng toàn bộ tập train gốc. Arm B (`with_gap`) dùng cùng
tập đó và các cửa sổ đủ điều kiện trong tập train bổ sung. Dùng thống kê
chuẩn hóa, tokenizer và cách diễn đạt train của EXP-24 ở cả hai arm. Xác suất
lấy mẫu từng lớp giữ theo EXP-24 ở cả hai arm. Trong mỗi lớp, các cửa sổ có
cùng trọng số. Hai arm khởi tạo từ cùng checkpoint EXP-24 cho từng seed
0, 1 và 2, rồi cập nhật 128 bước bằng AdamW với tốc độ học `0,0001`
(2 epoch, 4.096 lần lấy mẫu mỗi epoch, batch 64). Chấm checkpoint cuối
của mỗi lượt fine-tune.

Mỗi checkpoint chạy đúng lệnh trên 100 kịch bản mật độ thường `100000–100099`.
Bộ kiểm tra chỉ dẫn, SafetyLayer và cửa sổ phản hồi 4 giây theo EXP-24.
Ghép cặp theo seed huấn luyện và seed môi trường. Tiêu chí định trước là
B hoàn tất nhiều lượt `SPEED_UP` hơn A và kiểm định McNemar chính xác hai
phía cho p < 0,05 trên các cặp tăng tốc cộng gộp. Báo va chạm riêng.

### Đăng ký trước phép thử lặp lại (seed 3–5)

Dùng ba seed huấn luyện mới **3, 4 và 5**. Với mỗi seed, huấn luyện checkpoint
khởi tạo theo config EXP-24 trên tập gốc và checkpoint tham chiếu theo config
EXP-23. Hai arm khởi tạo từ cùng checkpoint EXP-24 của seed đó. Giữ nguyên hai
split, tokenizer, thống kê chuẩn hóa, xác suất lấy mẫu từng lớp, ngân sách 128
bước cập nhật và toàn bộ cấu hình closed-loop của EXP-26. Đánh giá đúng lệnh
trên cùng 100 kịch bản `100000–100099`, ghép cặp trong từng seed huấn luyện.

**Tiêu chí thành công** là B hoàn tất nhiều lượt `SPEED_UP` hơn A ở ít nhất
**2 trong 3 seed mới**. Báo số lệnh chấp nhận, số hoàn tất và số va chạm của
từng arm theo seed, cho cả nhóm `SPEED_UP` và toàn bộ kịch bản.

## Kết quả

### Lượt đầu trên seed 0–2

Với `SPEED_UP`, arm B hoàn tất lần lượt **0/25, 0/25 và 17/25** ở seed 0, 1
và 2. Arm A hoàn tất 0/25 ở từng seed. Va chạm trong nhóm tăng tốc là 7/75
ở cả hai arm.

Giữ 116/800 episode. 684 episode không có cửa sổ tăng tốc thỏa dải tốc độ.
Train, val và test lần lượt có 81, 18 và 17 episode, với 303, 56 và 54 cửa
sổ đạt điều kiện. Tốc độ neo train nằm trong khoảng 24,00749–25,94695 m/s
và mức tăng sau hai giây nằm trong khoảng 1,00023–2,01788 m/s. Xác suất
lấy trúng một cửa sổ bổ sung trong arm B là 1,28517% cho mỗi lần rút.
[CSV phạm vi tốc độ theo tập](../results/speedup_data_coverage_v1.csv)

| Lệnh | A hoàn tất | B hoàn tất | A va chạm | B va chạm | A quãng đường TB (m) | B quãng đường TB (m) | A fallback | B fallback |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `KEEP_LANE` | 54/60 | 54/60 | 6 | 6 | 139,293 | 139,258 | 280/1.430 | 202/1.426 |
| `LANE_LEFT` | 5/45 | 5/45 | 1 | 1 | 139,519 | 138,790 | 259/1.113 | 237/1.115 |
| `LANE_RIGHT` | 11/60 | 30/60 | 9 | 11 | 128,119 | 124,911 | 551/1.365 | 586/1.329 |
| `SPEED_UP` | 0/75 | 17/75 | 7 | 7 | 140,668 | 141,074 | 503/1.816 | 528/1.808 |
| `SLOW_DOWN` | 60/60 | 60/60 | 0 | 0 | 138,859 | 138,922 | 183/1.500 | 182/1.500 |
| **Tổng** | **130/300** | **166/300** | **23** | **25** | **137,349** | **136,705** | **1.776/7.224** | **1.735/7.178** |

Fallback tính theo số bước fallback trên số lần kiểm tra waypoint. Các giá trị
quãng đường trong bảng cắt đến ba chữ số thập phân.
[CSV theo seed, lớp và phương án](../results/speedup_data_v1.csv)

McNemar chính xác chỉ dùng các cặp có kết quả khác nhau giữa hai arm.
Toàn bộ 50 cặp `SPEED_UP` từ seed 0 và 1 đều là (0, 0), nên phép thử cộng
gộp dùng đúng 17 cặp chỉ B hoàn tất và 0 cặp chỉ A hoàn tất của seed 2.
Vì vậy p cộng gộp (1,53 × 10⁻⁵) bằng p của riêng seed 2. Kết quả thể hiện
chênh lệch trong một trên ba seed huấn luyện.
[Kết quả trên ba seed mới](#kết-quả-phép-thử-lặp-lại)

`LANE_RIGHT` tăng từ 11/60 lên 30/60 dù tập bổ sung chỉ có cửa sổ `SPEED_UP`.
Fallback trong nhóm `SPEED_UP` tăng từ 503/1.816 lên 528/1.808 lượt kiểm tra
waypoint. Va chạm toàn bộ tăng từ 23/300 lên 25/300, với hai ca tăng thêm
ở nhóm sang phải. Những thay đổi này gợi ý kết quả nhạy với quỹ đạo huấn luyện.

### Kết quả phép thử lặp lại

**Tiêu chí đăng ký trước yêu cầu B vượt A ở ít nhất 2/3 seed mới.
Kết quả là 0/3.** Cả hai arm đều hoàn tất 0/75 lượt `SPEED_UP`, với
0 cặp bất đồng và McNemar hai phía p = 1. Mỗi arm có 6/75 va chạm
trong nhóm tăng tốc. Trên toàn bộ kịch bản, va chạm giảm từ 28/300
ở A xuống 25/300 ở B, còn số lượt hoàn tất giữ ở 149/300.

| Seed | Nhóm | A chấp nhận | A hoàn tất | A va chạm | B chấp nhận | B hoàn tất | B va chạm |
|---:|---|---:|---:|---:|---:|---:|---:|
| 3 | `SPEED_UP` | 25 | 0 | 2 | 25 | 0 | 3 |
| 3 | Toàn bộ | 100 | 49 | 11 | 100 | 59 | 10 |
| 4 | `SPEED_UP` | 25 | 0 | 1 | 25 | 0 | 1 |
| 4 | Toàn bộ | 100 | 40 | 7 | 100 | 42 | 7 |
| 5 | `SPEED_UP` | 25 | 0 | 3 | 25 | 0 | 2 |
| 5 | Toàn bộ | 100 | 60 | 10 | 100 | 48 | 8 |

| Nhóm gộp ba seed | Hoàn tất A → B | Va chạm A → B | Quãng đường TB (m) A → B | Bước fallback / lượt kiểm tra A → B |
|---|---:|---:|---:|---:|
| `KEEP_LANE` | 54/60 → 54/60 | 6 → 6 | 141,37 → 139,87 | 93/1.426 → 127/1.421 |
| `LANE_LEFT` | 12/45 → 9/45 | 5 → 4 | 133,93 → 135,46 | 508/1.087 → 558/1.102 |
| `LANE_RIGHT` | 23/60 → 26/60 | 11 → 9 | 125,08 → 125,52 | 663/1.355 → 720/1.372 |
| `SPEED_UP` | 0/75 → 0/75 | 6 → 6 | 138,77 → 138,55 | 770/1.812 → 764/1.818 |
| `SLOW_DOWN` | 60/60 → 60/60 | 0 → 0 | 137,28 → 138,51 | 441/1.500 → 303/1.500 |
| Toàn bộ | 149/300 → 149/300 | 28 → 25 | 135,53 → 135,74 | 2.475/7.180 → 2.472/7.213 |

[CSV ghép cặp theo seed và lớp (lặp lại seed 3–5)](../results/speedup_data_replication_seeds_3_5.csv)

## Kết luận

Mức tăng 17/25 ở seed 2 của lượt đầu chỉ xuất hiện ở một trong sáu seed
đã đo theo thiết kế này (0/25 ở các seed 0, 1, 3, 4 và 5). Phép thử lặp lại
đăng ký trước cho kết quả âm tính **0/3 seed** (so với ngưỡng 2/3), cho thấy
bổ sung các cửa sổ `SPEED_UP` gần 25 m/s chưa tạo ra mức tăng hoàn tất có thể
lặp lại qua seed.

## Tái lập

### Thời gian và hiện vật

**Lượt đầu (seed 0–2):**
Thu thập, chia tập và gắn nhãn mất 536 s (riêng thu thập 530,099168617 s).
Fine-tune hai arm mất 31 s cho từng seed 0, 1 và 2, chạy ba seed song song.
Closed-loop mất 493 s theo đồng hồ từ lượt đầu đến lượt cuối.

| Arm | Seed 0 (s) | Seed 1 (s) | Seed 2 (s) |
|---|---:|---:|---:|
| A | 240 | 238 | 242 |
| B | 242 | 241 | 251 |

Từ lúc bắt đầu thu thập đến lúc xuất bảng mất 1.066 s. Commit thu thập
là `82ba416`, commit fine-tune và đánh giá là `e023d94`. SHA-256 split
bổ sung là `38be048ae7078dd9ebf1c66af6cbb491451aed24f85802824aa7bea2f3a3921f`.
SHA-256 split gốc là
`d2de99db3aa9e186a94684ed87f2e78bc61ddd91507db2d738f4cd8c41536443`.

Gói `MyDrive/hwil-phase13-exp26/exp26-colab.tgz` gồm log, config
và CSV từng episode. SHA-256 đối chiếu sau khi tải về là
`1259a633968ed7deef35492bebd153ab649f008642334883d00eadb3a2286b38`.
Dataset bổ sung và checkpoint được lưu cùng thư mục Drive.

SHA-256 của sáu checkpoint `final.pt` lấy từ config của từng lượt đánh giá.

| Seed | A (`original`) | B (`with_gap`) |
|---:|---|---|
| 0 | `a082b201224bf0155b80524354b64e8c1b413e1603cf2bbbeec385e276c872ed` | `1695679f18e1ac52f8816556b77c356b973f195c008d51799c0cd253184a3229` |
| 1 | `51e478be3e3b6ab35ad04514bc9d7aa56ed91576f30f9e79828f7a2360faf1b8` | `ad1082e2d8fa6b5522bc2017744c02c2c9c4cc4078ff30cbf5ae92392600f5d2` |
| 2 | `6d3ba181434d22b75500b8e3749bc0abc980525e9ac8e445a0eab0b77b21db81` | `156262a59cc7d3239c4be0735da4ff44d7c54c62e470c37845210def41b54a75` |

**Phép thử lặp lại (seed 3–5):**
Colab CPU High-RAM chạy tại `60f71b5`. Từ bắt đầu khôi phục dữ liệu
đến khi tạo báo cáo mất 8.027 s. Ba seed chạy song song, nên không cộng
thời gian theo hàng để tính tổng thời gian thực.

| Seed | Train EXP-23 (s) | Train EXP-24 (s) | Fine-tune A và B (s) | Closed-loop A (s) | Closed-loop B (s) |
|---:|---:|---:|---:|---:|---:|
| 3 | 3.033 | 4.399 | 24 | 266 | 266 |
| 4 | 3.626 | 2.471 | 26 | 299 | 269 |
| 5 | 2.713 | 2.944 | 30 | 374 | 295 |

Drive lưu hiện vật tại `MyDrive/hwil-phase13-exp26/replication-seeds-3-5/`.
SHA-256 của `exp26-replication-colab.tgz` là
`cfe6c020e8739f7c3e288309496a8090b6c7bb30942c555eb908751dc59131ad`.
CSV tính lại từ 600 episode khớp từng byte với bản Colab.

### Lệnh tái lập lượt đầu trên Colab

Khôi phục `datasets/v2-pixels` và thư mục checkpoint của EXP-23/24 từ Drive.
Đặt `HWIL_DATA_ROOT` bên ngoài checkout đã cài môi trường theo
[hướng dẫn Colab Phase 10](colab-phase10.md). Các lệnh dưới đây chạy trong
checkout dùng để đo kết quả.

```bash
export SDL_VIDEODRIVER=offscreen MPLBACKEND=Agg
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
r="$HWIL_DATA_ROOT/exp26"
runs="$HWIL_DATA_ROOT/runs"
dataset="$HWIL_DATA_ROOT/datasets/v2-pixels"
py=.venv/bin/python
"$py" scripts/prepare_speedup_data.py --output "$r/prepare"
for seed in 0 1 2; do
    initial="$runs/phase10-language-v2-canonical/pixels_speed_language_v2-pixels/seed$seed/best.pt"
    reference="$runs/phase10-speed-v2/pixels_speed/seed$seed/best.pt"
    training="$r/training/seed$seed"
    "$py" scripts/finetune_speedup_data.py --initial-checkpoint "$initial" --output "$training"
    for arm in original with_gap; do
        "$py" scripts/eval_maneuver_ablation.py --dataset "$dataset" \
            --checkpoint "$training/$arm/final.pt" --no-language-checkpoint "$reference" \
            --seed "$seed" --output "$r/eval/$arm/seed$seed"
    done
done
"$py" scripts/report_paired_maneuvers.py --eval-dir "$r/eval" --output "$r/summary.csv" \
    --control original --candidate with_gap
```

### Lệnh tái lập phép thử lặp lại trên Colab (seed 3–5)

Chạy trong một ô `%%bash` trên Colab CPU High-RAM sau khi gắn Drive và cài
`.venv` trong checkout có bản sửa evaluator. Các lệnh khôi phục hai bộ dữ liệu
đã lưu, kiểm tra SHA-256 của split và ghi vào thư mục riêng cho lượt lặp lại.
[Hướng dẫn cài môi trường Colab](colab-phase10.md)

```bash
set -euo pipefail
cd /content/highway-imitation
export HWIL_DATA_ROOT=/content/hwil-phase13 SDL_VIDEODRIVER=offscreen MPLBACKEND=Agg
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
py=.venv/bin/python
phase10=/content/drive/MyDrive/hwil-phase10-backup/hwil-phase10
exp26=/content/drive/MyDrive/hwil-phase13-exp26
dataset="$HWIL_DATA_ROOT/datasets/v2-pixels"
supplement="$HWIL_DATA_ROOT/datasets/v2-pixels-speedup"
r="$HWIL_DATA_ROOT/exp26-replication-seeds-3-5"
mkdir -p "$dataset" "$supplement" "$r/logs"
rsync -rt --omit-dir-times "$phase10/datasets/v2-pixels/" "$dataset/"
rsync -rt --omit-dir-times "$exp26/datasets/v2-pixels-speedup/" "$supplement/"
printf '%s  %s\n' \
    d2de99db3aa9e186a94684ed87f2e78bc61ddd91507db2d738f4cd8c41536443 "$dataset/splits/split.json" \
    38be048ae7078dd9ebf1c66af6cbb491451aed24f85802824aa7bea2f3a3921f "$supplement/splits/split.json" \
    | sha256sum --check -

run_seed() (
    seed=$1
    "$py" scripts/train.py --config configs/model_pixels_speed_v2.yaml \
        --seed "$seed" --runs-dir "$r/exp23"
    "$py" scripts/train.py --config configs/model_pixels_speed_language.yaml \
        --seed "$seed" --runs-dir "$r/exp24"
    initial="$r/exp24/pixels_speed_language_v2-pixels/seed$seed/best.pt"
    reference="$r/exp23/pixels_speed/seed$seed/best.pt"
    training="$r/training/seed$seed"
    "$py" scripts/finetune_speedup_data.py --initial-checkpoint "$initial" --output "$training"
    for arm in original with_gap; do
        "$py" scripts/eval_maneuver_ablation.py --dataset "$dataset" \
            --checkpoint "$training/$arm/final.pt" --no-language-checkpoint "$reference" \
            --seed "$seed" --output "$r/eval/$arm/seed$seed"
    done
)
pids=()
for seed in 3 4 5; do
    run_seed "$seed" > "$r/logs/seed$seed.log" 2>&1 &
    pids+=("$!")
done
status=0
for pid in "${pids[@]}"; do
    wait "$pid" || status=1
done
((status == 0))
"$py" scripts/report_paired_maneuvers.py --eval-dir "$r/eval" --output "$r/summary.csv" \
    --control original --candidate with_gap --seed-start 100000 --episodes 100 --training-seeds 3 4 5
rsync -rt --omit-dir-times "$r/" "$exp26/replication-seeds-3-5/"
```
