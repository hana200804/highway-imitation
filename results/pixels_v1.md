# EXP-20 — Đánh giá Pixel CNN trên v1-pixels

Pixel CNN chỉ dùng ảnh cho ADE kiểm thử **0,3879 ± 0,0312 m**, cao hơn mốc vận tốc không đổi **0,2199 m** và Transformer Phase 4 **0,1332 ± 0,0121 m**. Closed-loop ở `normal` có tỷ lệ va chạm thấp hơn Transformer, đi kèm quãng đường ngắn hơn và fallback ở **41,76 ± 11,76%** số bước. Lớp an toàn đã đảm nhận phần đáng kể việc điều khiển xe. EXP-20 là kết quả âm tính đối với chính sách chỉ dùng ảnh.

## Open-loop

Trung bình ± độ lệch chuẩn mẫu qua seed 0, 1 và 2 đối với các mô hình học. Mốc vận tốc không đổi chạy một lần ở Phase 4. Hai bộ dữ liệu dùng cùng danh sách episode theo `split.json` (SHA-256 `ef438cd2e03cd157efe21f889eeed883890c2aa49bf20dd309eab17609d9b6d3`). Train/val/test có lần lượt 185/40/39 episode và 25.160/5.440/5.304 cửa sổ. [Bảng open-loop Phase 4](open_loop_v1.md)

| Mô hình | ADE xác thực (m) | FDE xác thực (m) | ADE kiểm thử (m) | FDE kiểm thử (m) |
| --- | ---: | ---: | ---: | ---: |
| Vận tốc không đổi | 0,2058 | 0,4603 | 0,2199 | 0,4967 |
| MLP Phase 4 | 0,1538 ± 0,0018 | 0,2987 ± 0,0039 | 0,1739 ± 0,0020 | 0,3525 ± 0,0067 |
| Transformer Phase 4 | 0,1225 ± 0,0098 | 0,2512 ± 0,0242 | 0,1332 ± 0,0121 | 0,2801 ± 0,0281 |
| Pixel CNN | 0,3300 ± 0,0130 | 0,6243 ± 0,0248 | 0,3879 ± 0,0312 | 0,7335 ± 0,0648 |

| Seed Pixel CNN | ADE kiểm thử (m) | FDE kiểm thử (m) | Epoch tốt nhất |
| ---: | ---: | ---: | ---: |
| 0 | 0,3659 | 0,6864 | 47 |
| 1 | 0,4235 | 0,8075 | 26 |
| 2 | 0,3741 | 0,7067 | 42 |

## Closed-loop

Mỗi chính sách và seed huấn luyện dùng 100 seed môi trường (`100000`–`100099`) ở từng mật độ. Các mô hình học lấy trung bình theo episode trước, rồi mới tính trung bình ± độ lệch chuẩn mẫu qua ba seed huấn luyện. Expert IDM/MOBIL có một lượt ở mỗi mật độ và cho cùng số liệu ở độ chính xác hiển thị trong hai báo cáo. Môi trường `normal` và `dense` đều có 50 xe nền, mật độ lần lượt là 1,0 và 1,5. [Bảng và định nghĩa chỉ số Phase 4](closed_loop_v1.md)

| Mật độ | Chính sách | Va chạm (%) | Quãng đường (m) | Vận tốc (m/s) | Độ lớn jerk (m/s³) | Ngoài đường (%) | Fallback (%) | Từ chối (%) |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| normal | Expert | 0,00 | 657,75 | 21,91 | 0,20 | 0,00 | 0,00 | 0,00 |
| normal | MLP Phase 4 | 45,33 ± 23,03 | 493,22 ± 14,82 | 22,36 ± 1,40 | 1,76 ± 0,83 | 0,03 ± 0,05 | 11,89 ± 2,25 | 12,76 ± 2,38 |
| normal | Transformer Phase 4 | 32,33 ± 27,65 | 521,89 ± 63,04 | 22,64 ± 1,42 | 0,83 ± 0,41 | 0,10 ± 0,15 | 0,10 ± 0,06 | 0,10 ± 0,06 |
| normal | Pixel CNN | 22,33 ± 4,73 | 411,67 ± 52,70 | 17,37 ± 1,98 | 1,76 ± 0,18 | 0,02 ± 0,02 | 41,76 ± 11,76 | 43,95 ± 12,23 |
| dense | Expert | 0,00 | 591,96 | 19,71 | 0,22 | 0,00 | 0,00 | 0,00 |
| dense | MLP Phase 4 | 56,67 ± 1,53 | 211,80 ± 9,54 | 17,73 ± 0,66 | 4,05 ± 0,05 | 0,00 ± 0,00 | 45,04 ± 5,86 | 49,66 ± 6,63 |
| dense | Transformer Phase 4 | 68,33 ± 19,50 | 315,86 ± 80,81 | 22,57 ± 1,29 | 2,02 ± 0,23 | 0,01 ± 0,01 | 2,55 ± 1,49 | 2,71 ± 1,65 |
| dense | Pixel CNN | 67,67 ± 11,15 | 246,39 ± 13,07 | 20,36 ± 1,65 | 3,62 ± 0,32 | 0,03 ± 0,03 | 27,88 ± 11,06 | 33,65 ± 12,22 |

Fallback tính trên số bước đã chạy trong từng episode. Tỷ lệ từ chối tính trên số dự đoán được đưa vào lớp an toàn. Ở `dense`, tỷ lệ va chạm của hai mô hình gần nhau, trong khi Pixel CNN đi được ít hơn và dùng fallback thường xuyên hơn Transformer. [Bảng CSV](pixels_v1.csv)

![Va chạm và quãng đường theo chính sách và mật độ](figures/pixels_v1.png)

## Nguồn số liệu và thời gian chạy

EXP-20 chạy trên Colab CPU High-RAM (Linux, 8 vCPU, `SDL_VIDEODRIVER=offscreen`) tại commit `54c55ee90a6016076a1fd1bbfe49aef88f3b73a5`. `p10logs/p10.log` ghi kiểm tra ảnh 10 s, thu thập 620 s (`du -sh` báo `12M`), tạo split 3 s, huấn luyện ba seed song song 1080 s, open-loop 18 s và toàn bộ bước closed-loop 1374 s. Harness closed-loop đo **1371,18 s** cho **800 episode** với **6 tiến trình**. Thời gian theo từng seed và ADE/FDE lấy từ `runs/pixels/seed{0,1,2}/final_metrics.json` và `open_loop.json`. Chỉ số closed-loop lấy từ `eval/phase10-summary/closed_loop_v1-pixels.csv`.

Lệnh dưới đây giữ thứ tự và cấu hình trong `p10logs/p10.sh`. Kiểm tra ảnh dùng một episode trong bộ nhớ ở seed bắt đầu của `configs/data_pixels_v1.yaml`. Môi trường Python được chuẩn bị theo [hướng dẫn Colab Phase 10](../docs/colab-phase10.md).

```bash
set -euo pipefail
cd /content/highway-imitation
export SDL_VIDEODRIVER=offscreen HWIL_DATA_ROOT=/content/hwil-phase10 MPLBACKEND=Agg
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
mkdir -p "$HWIL_DATA_ROOT" /content/p10logs
L=/content/p10logs

.venv/bin/python - <<'PY'
import numpy as np, pygame
from hwil.data import collect_episode, load_data_config
config = load_data_config("configs/data_pixels_v1.yaml")
ep = collect_episode(config, seed=config["data"]["seed_start"])
f = ep.arrays["pixels"]
assert pygame.display.get_driver() == "offscreen"
assert f.dtype == np.uint8 and np.ptp(f, axis=(1, 2)).all() and np.any(f[1:] != f[:-1])
print("SANITY OK", f.shape, f.min(), f.max())
PY

.venv/bin/python scripts/collect_expert.py --config configs/data_pixels_v1.yaml > "$L/collect.log" 2>&1
.venv/bin/python scripts/build_splits.py --config configs/dataset_pixels_v1.yaml > "$L/splits.log" 2>&1
sha256sum "$HWIL_DATA_ROOT/datasets/v1-pixels/splits/split.json"
for s in 0 1 2; do
  .venv/bin/python scripts/train.py --config configs/model_pixels.yaml --seed "$s" > "$L/train$s.log" 2>&1 &
done
wait
for s in 0 1 2; do
  .venv/bin/python scripts/eval_open_loop.py --checkpoint "$HWIL_DATA_ROOT/runs/pixels/seed$s/best.pt" \
    > "$HWIL_DATA_ROOT/runs/pixels/seed$s/open_loop.json" 2> "$L/open$s.log"
done
.venv/bin/python scripts/eval_closed_loop.py --config configs/eval_closed_loop_pixels.yaml \
  --results-dir "$HWIL_DATA_ROOT/eval/phase10-summary" > "$L/closed.log" 2>&1
```

SHA-256 của checkpoint lấy từ `eval/closed_loop_v1-pixels_20261209T082404964058Z/config.yaml`.

| Checkpoint dưới `$HWIL_DATA_ROOT` | SHA-256 |
| --- | --- |
| `runs/pixels/seed0/best.pt` | `9196f719be238edf81b871cd705519c897ec893fcdb633cbf756134da9150a6a` |
| `runs/pixels/seed1/best.pt` | `096f307aa5224ea51004ce69c55de147ed068778f4055e913e50e5ad1d80f8b3` |
| `runs/pixels/seed2/best.pt` | `b3cb67c1c4ae6bbfe5d2f3b85a26b61f63ab607611c476980ca02b62d15a66af` |
