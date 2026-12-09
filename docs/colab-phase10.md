# Phase 10 trên Colab CPU

Chạy khối lệnh sau từ thư mục gốc của checkout chứa mã Phase 10 trên Colab Linux (CPU).
Trong notebook, đặt `%%bash` ở đầu ô để các lệnh dùng chung biến môi trường. Dữ liệu và
kết quả được ghi vào `/content/hwil-phase10` trong phiên Colab hiện tại.

## Cài đặt, kiểm tra ảnh và thu thập

```bash
set -euo pipefail
python -m pip install 'uv==0.13.7'
uv venv --python 3.12
uv pip install --python .venv/bin/python -r requirements.txt -e .
export SDL_VIDEODRIVER=offscreen
export HWIL_DATA_ROOT=/content/hwil-phase10
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
mkdir -p "$HWIL_DATA_ROOT"

.venv/bin/python - <<'PY'
import numpy as np
import pygame

from hwil.data import collect_episode, load_data_config

config = load_data_config("configs/data_pixels_v1.yaml")
episode = collect_episode(config, seed=config["data"]["seed_start"])
frames = episode.arrays["pixels"]
observation = config["env"]["config"]["observation"]
assert pygame.display.get_driver() == "offscreen"
assert frames.dtype == np.uint8
assert frames.shape == (len(episode.arrays["t"]), *observation["observation_shape"])
assert np.ptp(frames, axis=(1, 2)).all(), "Có khung hình chỉ chứa một giá trị"
assert np.any(frames[1:] != frames[:-1]), "Khung hình không đổi qua các bước"
print(pygame.display.get_driver(), frames.shape, frames.dtype, frames.min(), frames.max())
PY

.venv/bin/python scripts/collect_expert.py --config configs/data_pixels_v1.yaml
.venv/bin/python scripts/build_splits.py --config configs/dataset_pixels_v1.yaml

.venv/bin/python - <<'PY'
import hashlib
import os
from pathlib import Path

path = Path(os.environ["HWIL_DATA_ROOT"]) / "datasets/v1-pixels/splits/split.json"
lf = path.read_bytes().replace(b"\r\n", b"\n")
phase4_hash = "ef438cd2e03cd157efe21f889eeed883890c2aa49bf20dd309eab17609d9b6d3"
assert phase4_hash in {
    hashlib.sha256(lf).hexdigest(),
    hashlib.sha256(lf.replace(b"\n", b"\r\n")).hexdigest(),
}, "Danh sách hoặc thứ tự episode khác split Phase 4"
print(path, hashlib.sha256(lf).hexdigest())
PY
```

Lần kiểm tra đầu chạy một episode IDM/MOBIL trong bộ nhớ với seed 0. Lần thu thập chính
dùng seed 0–263 và 4 tiến trình, kế thừa thời lượng 30 giây và tần số policy 5 Hz từ v1.
Collector và harness closed-loop dừng ngay nếu ảnh mới nhất trống hoặc chỉ có một mức xám.
Split theo episode dùng tỷ lệ 70/15/15, seed 42 và dự kiến có 185/40/39 episode nếu giữ đủ
264 episode như v1. Kiểm tra SHA-256 chấp nhận cả LF và CRLF để đối chiếu thứ tự episode với
Phase 4. Thống kê chuẩn hóa được khớp trên train và tiếp tục dùng các trường kinematics cùng
waypoint. CNN chia pixel cho 255 khi chạy. [Thống kê v1](../results/data_v1_stats.md) ·
[Split Phase 4](../results/open_loop_v1.md)

## Huấn luyện và đánh giá

Chạy tiếp trong cùng thư mục. Ô lệnh này khai báo lại các biến cho một tiến trình Bash mới.

```bash
set -euo pipefail
export SDL_VIDEODRIVER=offscreen
export HWIL_DATA_ROOT=/content/hwil-phase10
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1

for seed in 0 1 2; do
  .venv/bin/python scripts/train.py --config configs/model_pixels.yaml --seed "$seed"
done

for seed in 0 1 2; do
  run="$HWIL_DATA_ROOT/runs/pixels/seed${seed}"
  .venv/bin/python scripts/eval_open_loop.py --checkpoint "$run/best.pt" \
    | tee "$run/open_loop.json"
done

.venv/bin/python scripts/eval_closed_loop.py --config configs/eval_closed_loop_pixels.yaml \
  --results-dir "$HWIL_DATA_ROOT/eval/phase10-summary"
```

So sánh ADE/FDE trên val/test bằng trung bình và độ lệch chuẩn mẫu của ba seed. Closed-loop
dùng expert IDM/MOBIL và ba checkpoint pixel, cùng 100 seed môi trường `100000`–`100099` ở
mỗi mật độ `normal`/`dense` như Phase 4. Policy pixel bắt đầu dự đoán ở quyết định thứ sáu
vì năm ảnh đầu được lấy sau năm bước mô phỏng, khớp cách collection ghi các khung. Mốc
Transformer Phase 4 dùng bốn bước khởi động vì lịch sử kinematics online tính cả trạng thái
`reset`. Đối chiếu ADE/FDE, va chạm, quãng đường, tốc độ, jerk, ngoài đường, fallback và tỷ lệ
từ chối với bảng đã lưu. [Open-loop Phase 4](../results/open_loop_v1.md) ·
[Closed-loop Phase 4](../results/closed_loop_v1.md)

## Tệp kết quả và dung lượng

| Đường dẫn dưới `$HWIL_DATA_ROOT` | Nội dung |
| --- | --- |
| `datasets/v1-pixels/` | Các episode NPZ và `metadata.json` |
| `datasets/v1-pixels/splits/` | `split.json` và `normalizer.json` |
| `runs/pixels/seed{0,1,2}/` | `best.pt`, `config.yaml`, `metrics.csv`, `final_metrics.json`, `open_loop.json` |
| `eval/closed_loop_v1-pixels_<UTC>/` | `config.yaml`, `episodes.csv`, `wall_clock_seconds.txt` |
| `eval/phase10-summary/` | `closed_loop_v1-pixels_expert-pixels.csv`, báo cáo Markdown và biểu đồ PNG trong `figures/` |

Với 39.600 khung `uint8` kích thước 160×64, riêng phần pixel chiếm khoảng 387 MiB trước khi nén.
Ước lượng bảo thủ cho dữ liệu trên đĩa là khoảng 400 MiB, tính cả các mảng kinematics nếu NPZ
nén được rất ít. Dự trù 1 GiB cho dữ liệu và kết quả Phase 10, rồi đo dung lượng thực tế bằng
`du -sh "$HWIL_DATA_ROOT/datasets/v1-pixels"` ngay sau thu thập.
Các probe Windows và WSL2 cung cấp ước lượng thông lượng. Lần chạy EXP-20 trên Colab ghi
nhận 620 s và dung lượng `12M` từ `du -sh`. [Probe pixel](pixel-observation.md) ·
[Báo cáo EXP-20](../results/pixels_v1.md)

## EXP-21 — Thêm tốc độ hiện tại của ego

Chạy từ thư mục gốc của checkout có `configs/model_pixels_speed.yaml` trên Colab CPU. Tái
sử dụng thư mục `datasets/v1-pixels/` đầy đủ từ EXP-20, gồm các episode NPZ, `split.json` và
`normalizer.json`. Mô hình lấy một giá trị tốc độ tại khung cuối của cửa sổ ảnh, chuẩn hóa
bằng trung bình và độ lệch chuẩn tính trên các khung neo của tập train, rồi ghép vào embedding
CNN trước đầu dự đoán waypoint. Checkpoint lưu thống kê tốc độ cùng trọng số để open-loop và
closed-loop dùng cùng phép chuẩn hóa. [Báo cáo EXP-20](../results/pixels_v1.md)

```bash
set -euo pipefail
export HWIL_DATA_ROOT=/content/hwil-phase10 SDL_VIDEODRIVER=offscreen MPLBACKEND=Agg
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1

training_pids=()
for seed in 0 1 2; do
  .venv/bin/python scripts/train.py --config configs/model_pixels_speed.yaml --seed "$seed" &
  training_pids+=("$!")
done
training_status=0
for pid in "${training_pids[@]}"; do
  wait "$pid" || training_status=1
done
test "$training_status" -eq 0

for seed in 0 1 2; do
  run="$HWIL_DATA_ROOT/runs/pixels_speed/seed${seed}"
  .venv/bin/python scripts/eval_open_loop.py --checkpoint "$run/best.pt" \
    | tee "$run/open_loop.json"
done

.venv/bin/python scripts/eval_closed_loop.py --config configs/eval_closed_loop_pixels_speed.yaml \
  --results-dir "$HWIL_DATA_ROOT/eval/phase10-speed-summary"
```

Tiêu chí thành công là ADE test trung bình qua ba seed nhỏ hơn **0,2199 m**, mốc vận tốc
không đổi trên cùng split. Closed-loop dùng cùng mật độ và seed môi trường với EXP-20.
Đối chiếu va chạm cùng quãng đường, fallback và tỷ lệ từ chối. [Mốc Phase 4](../results/open_loop_v1.md)

## EXP-22 — Tăng số episode huấn luyện

Chạy khối này sau EXP-21 trong cùng phiên Colab CPU High-RAM 8 vCPU, với cùng checkout,
`.venv` và dữ liệu EXP-20. Collector thử 1.000 seed từ 0 đến 999 với 4 tiến trình.
Các seed 0–263 của `v1-pixels` nằm trong dải này, còn closed-loop dùng 100000–100099.
Khi chia tập, giữ nguyên phân nhóm train/val/test của các episode v1 rồi dùng seed 42 để
điền episode mới vào hạn ngạch 70/15/15, dự kiến 700/150/150 nếu giữ đủ 1.000 episode.
Cấu hình huấn luyện giữ kiến trúc, đầu vào chỉ ảnh và siêu tham số của EXP-20.

```bash
set -euo pipefail
export HWIL_DATA_ROOT=/content/hwil-phase10 SDL_VIDEODRIVER=offscreen MPLBACKEND=Agg
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1

.venv/bin/python scripts/collect_expert.py --config configs/data_pixels_v2.yaml
.venv/bin/python scripts/build_splits.py --config configs/dataset_pixels_v2.yaml

runs="$HWIL_DATA_ROOT/runs/phase10-v2"
training_pids=()
for seed in 0 1 2; do
  .venv/bin/python scripts/train.py --config configs/model_pixels_v2.yaml --seed "$seed" \
    --runs-dir "$runs" &
  training_pids+=("$!")
done
training_status=0
for pid in "${training_pids[@]}"; do
  wait "$pid" || training_status=1
done
test "$training_status" -eq 0

for seed in 0 1 2; do
  run="$runs/pixels/seed${seed}"
  .venv/bin/python scripts/eval_open_loop.py --checkpoint "$run/best.pt" \
    | tee "$run/open_loop.json"
  .venv/bin/python scripts/eval_open_loop.py --checkpoint "$run/best.pt" \
    --test-data-version v1-pixels | tee "$run/open_loop_v1_test.json"
done

.venv/bin/python scripts/eval_closed_loop.py --config configs/eval_closed_loop_pixels_v2.yaml \
  --results-dir "$HWIL_DATA_ROOT/eval/phase10-v2-summary"
```

So sánh trực tiếp EXP-20/21/22 bằng ADE/FDE trên 39 episode test v1. Lệnh
`--test-data-version v1-pixels` đọc NPZ gốc của v1, dùng thống kê chuẩn hóa trong checkpoint v2
và xác nhận từng ID thuộc tập test của checkpoint. Báo riêng kết quả test v2 vì tập đó có thêm
episode. Closed-loop tiếp tục dùng cùng mật độ và seed môi trường với EXP-20.

Ước tính cho EXP-22 là khoảng 39 phút thu thập và 68 phút huấn luyện ba seed song song nếu
thời gian mỗi episode hoặc mỗi epoch tăng tuyến tính với tập dữ liệu và số epoch tương đương.
Các mốc đo từ EXP-20 là 620 s cho 264 episode với 4 tiến trình và 1080 s cho ba seed song song.
Closed-loop có cùng 800 episode với 6 tiến trình, ngân sách khoảng 23 phút theo mốc 1371,18 s.
Tổng dự trù khoảng 2 giờ 10 phút, cộng chia tập và open-loop. Thời gian thực tế phụ thuộc số
episode được giữ, epoch dừng sớm và độ dài rollout. Chạy xong từng bước trước khi bắt đầu
bước tiếp theo để ba lượt train, mỗi lượt hai luồng, dùng riêng phần CPU của pha huấn luyện.
[Số đo EXP-20](../results/pixels_v1.md)

## Khôi phục dữ liệu và lưu tiến độ trên Drive

Gắn Drive bằng `drive.mount('/content/drive')` từ một ô Python. Trên phiên Colab CPU mới,
cài `.venv` theo ba lệnh đầu của phần cài đặt ở trên. Từ thư mục checkout, chạy khối sau
trong một ô `%%bash` để tạo các hàm dùng chung và khôi phục bản sao. Cần có cả hai bộ NPZ,
split và thống kê chuẩn hóa của `v1-pixels` và `v2-pixels` trong bản sao Drive.

```bash
set -euo pipefail
cat > /content/hwil-phase10-env.sh <<'BASH'
export HWIL_DATA_ROOT=/content/hwil-phase10 SDL_VIDEODRIVER=offscreen MPLBACKEND=Agg
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
backup=/content/drive/MyDrive/hwil-phase10-backup/hwil-phase10
test -d "$backup/datasets/v2-pixels"
mkdir -p "$HWIL_DATA_ROOT"

sync_to_drive() {
  flock /content/hwil-phase10-rsync.lock rsync -rt --omit-dir-times \
    --exclude='*.tmp' --exclude='tmp*/' "$HWIL_DATA_ROOT/" "$backup/"
}

start_drive_sync() {
  (while sleep 300; do sync_to_drive || echo 'Drive sync will retry' >&2; done) &
  drive_sync_pid=$!
  trap 'status=$?; kill "$drive_sync_pid" 2>/dev/null || true; wait "$drive_sync_pid" 2>/dev/null || true; sync_to_drive || exit 1; exit "$status"' EXIT
}

train_three_seeds() {
  local config=$1 runs=$2 name=$3 seed run pid status=0
  local -a pids=()
  for seed in 0 1 2; do
    run="$runs/$name/seed${seed}"
    if [[ -s "$run/final_metrics.json" && -s "$run/best.pt" ]]; then
      continue
    fi
    if [[ -d "$run" ]]; then
      mkdir -p "$HWIL_DATA_ROOT/interrupted"
      mv "$run" "$(mktemp -d "$HWIL_DATA_ROOT/interrupted/${name}-seed${seed}.XXXXXX")/"
    fi
    .venv/bin/python scripts/train.py --config "$config" --seed "$seed" --runs-dir "$runs" &
    pids+=("$!")
  done
  for pid in "${pids[@]}"; do
    wait "$pid" || status=1
  done
  return "$status"
}
BASH
source /content/hwil-phase10-env.sh
rsync -rt --omit-dir-times "$backup/" "$HWIL_DATA_ROOT/"
for version in v1-pixels v2-pixels; do
  test -s "$HWIL_DATA_ROOT/datasets/$version/metadata.json"
  test -s "$HWIL_DATA_ROOT/datasets/$version/splits/split.json"
  test -s "$HWIL_DATA_ROOT/datasets/$version/splits/normalizer.json"
done
```

Giữ ô chạy thí nghiệm hoạt động. Trong khi ô chạy, bản sao đồng bộ mỗi 5 phút và thêm một
lần khi ô kết thúc. Nếu Colab thu hồi runtime, chạy lại phần khôi phục. Hàm train bỏ qua seed
đã có cả `best.pt` và `final_metrics.json`, lưu thư mục seed dở dang rồi huấn luyện lại seed
đó từ đầu. Open-loop và closed-loop có thể chạy lại từ checkpoint đã khôi phục.

## EXP-23 — Kết hợp tốc độ ego và dữ liệu v2

Chạy trong một ô `%%bash` từ cùng checkout. EXP-23 dùng cùng đầu vào và siêu tham số với
EXP-21, trên split `v2-pixels` từ EXP-22. Dùng checkpoint v2 chấm cả test v2 và 39 episode
test `v1-pixels`. Đạt tiêu chí nếu ADE test v1 trung bình qua ba seed nhỏ hơn **0,1332 m**
của Transformer Phase 4. [Mốc Phase 4](../results/open_loop_v1.md)

```bash
set -euo pipefail
source /content/hwil-phase10-env.sh
start_drive_sync
runs="$HWIL_DATA_ROOT/runs/phase10-speed-v2"
time train_three_seeds configs/model_pixels_speed_v2.yaml "$runs" pixels_speed

for seed in 0 1 2; do
  run="$runs/pixels_speed/seed${seed}"
  .venv/bin/python scripts/eval_open_loop.py --checkpoint "$run/best.pt" \
    | tee "$run/open_loop.json.tmp"
  mv "$run/open_loop.json.tmp" "$run/open_loop.json"
  .venv/bin/python scripts/eval_open_loop.py --checkpoint "$run/best.pt" \
    --test-data-version v1-pixels | tee "$run/open_loop_v1_test.json.tmp"
  mv "$run/open_loop_v1_test.json.tmp" "$run/open_loop_v1_test.json"
done

.venv/bin/python scripts/eval_closed_loop.py --config configs/eval_closed_loop_pixels_speed_v2.yaml \
  --results-dir "$HWIL_DATA_ROOT/eval/phase10-speed-v2-summary"
```

Dự trù khoảng 2 giờ trên Colab CPU High-RAM 8 vCPU, gồm 90–100 phút train ba seed song song,
2–4 phút open-loop và 22–28 phút closed-loop. Mốc tham chiếu là 5.566 s huấn luyện EXP-22
cùng tập v2 và 1.309 s closed-loop EXP-21 cùng kiến trúc. Thời gian train thay đổi theo epoch
dừng sớm. Các lệnh trên dùng bản sao dữ liệu đã có.

## EXP-24 — Điều kiện hóa policy ảnh bằng chỉ dẫn

Chạy sau EXP-23 để có checkpoint đối chứng cùng seed và cùng split. `v2-pixels` giữ phân
nhóm của các episode chung với v1 và thêm episode mới. Script Phase 7 tạo lại nhãn từ làn
và tốc độ đã có trong NPZ, bỏ qua mảng ảnh. Nhãn khớp theo ID episode và mốc `t` của từng
cửa sổ. Cách diễn đạt test được giữ riêng, tokenizer chỉ học từ nhóm train. Từ tương lai của
quỹ đạo chuyên gia chỉ dùng để suy ra nhãn oracle cho huấn luyện và open-loop. Khi chạy
closed-loop, chỉ dẫn được phát ở bước suy luận đầu tiên. [Nhãn và tokenizer Phase 7](language.md)

Policy dùng năm ảnh tới thời điểm hiện tại, tốc độ ego tại ảnh cuối và các token chỉ dẫn.
Embedding từ được lấy trung bình trên token hợp lệ rồi kết hợp với embedding ảnh
và tốc độ qua một lớp tuyến tính và ReLU. Giữ cách lấy mẫu lớp của Phase 7 với số mũ `0,5`.
Kết quả open-loop báo ADE/FDE theo lớp cho cả bốn chế độ. Lệnh đúng dùng nhãn oracle nên
phép so sánh này đo mức phụ thuộc vào chỉ dẫn. Closed-loop dùng checkpoint seed 0 và 100
seed môi trường ở mật độ `normal`, cùng cửa sổ phản hồi 4 s và ngưỡng 1 m/s như EXP-19.
Lệnh đến từ bước 6 sau năm ảnh hậu bước, đủ thời gian trước giới hạn episode 6 s. Báo tỷ lệ
tuân thủ và va chạm, số lệnh bị từ chối và McNemar chính xác hai phía trên cặp thao tác hợp
lệ, so lệnh đúng với lệnh ngẫu nhiên và lệnh rỗng. [Kết quả EXP-19](../results/language_v1_r4.md)

```bash
set -euo pipefail
source /content/hwil-phase10-env.sh
start_drive_sync
runs="$HWIL_DATA_ROOT/runs/phase10-language-v2"
summary="$HWIL_DATA_ROOT/eval/phase10-language-v2-summary"
mkdir -p "$summary"
for seed in 0 1 2; do
  test -s "$HWIL_DATA_ROOT/runs/phase10-speed-v2/pixels_speed/seed${seed}/best.pt"
done

.venv/bin/python scripts/label_instructions.py --config configs/language_pixels_v2.yaml \
  --report-path "$summary/language_v2-pixels_labels.md" | tee "$summary/label_metrics.json"
time train_three_seeds configs/model_pixels_speed_language.yaml "$runs" pixels_speed_language_v2-pixels

for section in open closed; do
  log="$summary/${section}.log"
  .venv/bin/python scripts/eval_language.py --config configs/eval_language_pixels_v2.yaml \
    --runs-dir "$runs" --section "$section" | tee "$log"
done
.venv/bin/python scripts/report_language.py --open-run "$(head -n 1 "$summary/open.log")" \
  --closed-run "$(head -n 1 "$summary/closed.log")" --results-dir "$summary"
```

Dự trù 1–3 phút để gắn nhãn, 90–110 phút để train ba seed song song, 4–8 phút open-loop
và 15–25 phút closed-loop trên Colab CPU High-RAM 8 vCPU, tổng khoảng 2–2,5 giờ sau EXP-23.
Thời gian closed-loop phụ thuộc thời lượng rollout và chi phí render ảnh. Cách tính cặp theo
seed cần đủ cả bốn chế độ, vì vậy nếu runtime bị thu hồi trong lúc đánh giá thì chạy lại
phần open hoặc closed còn thiếu trước khi tạo báo cáo.
