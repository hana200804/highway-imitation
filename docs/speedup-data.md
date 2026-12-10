# EXP-26 — Bổ sung dữ liệu tăng tốc gần 25 m/s

Trong EXP-25, cả ba checkpoint đều đạt 0/25 lượt `SPEED_UP` và tốc độ neo
cao nhất của 1.960 cửa sổ train cùng lớp là 22,78 m/s. Bài đánh giá phát lệnh
ở 25 m/s. EXP-26 kiểm tra liệu bổ sung cửa sổ chuyên gia ở dải tốc độ này
có giúp policy hoàn tất nhiều lượt tăng tốc hơn trong closed-loop.
[Chẩn đoán EXP-24](exp24-maneuver-diagnostics.md) ·
[Kết quả EXP-25](maneuver-ablation.md)

## Phương pháp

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

## Dữ liệu và kết quả

Giữ 116/800 episode. 684 episode không có cửa sổ tăng tốc thỏa dải tốc độ.
Train, val và test lần lượt có 81, 18 và 17 episode, với 303, 56 và 54 cửa
sổ đạt điều kiện. Tốc độ neo train nằm trong khoảng 24,00749–25,94694 m/s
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

B đạt tiêu chí cộng gộp `SPEED_UP` với 17 cặp chỉ B hoàn tất, 0 cặp chỉ A
hoàn tất và p = 0,0000152587890625. Seed 0 và 1 cùng đạt 0/25 ở cả hai arm.
Seed 2 tăng từ 0/25 lên 17/25. Va chạm trong nhóm tăng tốc cùng là 7/75.
Va chạm toàn bộ tăng từ 23/300 lên 25/300, tập trung ở nhóm sang phải.
Kết quả cho thấy bổ sung mẫu gần tốc độ đánh giá có thể cải thiện tăng tốc
trong thiết kế này, với hiệu ứng quan sát được ở một trong ba seed.
Các seed huấn luyện dùng lại cùng tập môi trường, nên phép thử cộng gộp
có thể đánh giá thấp bất định do các kịch bản lặp lại.

## Thời gian và hiện vật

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

## Tái lập trên Colab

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
