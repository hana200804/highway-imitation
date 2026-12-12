# Language-Conditioned Imitation Learning for Highway Driving: from Behavior Cloning to DAgger

[![CI](https://github.com/hana200804/highway-imitation/actions/workflows/ci.yml/badge.svg)](https://github.com/hana200804/highway-imitation/actions/workflows/ci.yml)
[![Mở trong Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/hana200804/highway-imitation/blob/v1.0/notebooks/demo_colab.ipynb)

Dự án xây dựng chính sách lái cao tốc **có điều kiện theo ngôn ngữ** trên `highway-env` (`K = 5` khung lịch sử → `N = 10` waypoint trong hệ tọa độ xe chủ → `SafetyLayer` → bộ điều khiển Pure Pursuit/PID), đi từ dữ liệu chuyên gia quy tắc IDM/MOBIL đến Behavior Cloning, DAgger, Transformer có prefix ngôn ngữ, gói suy luận CPU và các thử nghiệm mở rộng với ảnh xám (`160×64`) cùng encoder SigLIP cố định (`EXP-01`–`EXP-28`). Mọi kết quả—bao gồm cả các giả thuyết bị bác bỏ, kết quả đánh đổi và nhiễu thực nghiệm—được ghi chép trung thực trong [nhật ký thí nghiệm](docs/EXPERIMENTS.md) và tóm tắt hai trang tại [docs/portfolio.md](docs/portfolio.md); đây là chính sách dựa trên môi trường mô phỏng, **không phải** hệ VLA đầy đủ có cảm biến camera/LiDAR thực tế. Xem [sơ đồ luồng xử lý](docs/figures/pipeline.png) · [hướng dẫn Colab](notebooks/README.md) · [demo Phase 10](docs/demo-phase10.md).

## Luồng xử lý

```mermaid
flowchart LR
    Obs["5 khung trạng thái"] --> Norm["Hệ tọa độ xe chủ và chuẩn hóa"]
    Text["Chỉ dẫn và trạng thái làn"] --> Check["Kiểm tra chỉ dẫn và tách từ"]
    Norm --> Model["MLP hoặc Transformer"]
    Check -->|"Token cho mô hình ngôn ngữ"| Model
    Model --> WP["10 waypoint trong hệ tọa độ xe chủ"]
    WP --> Safe["SafetyLayer"]
    Safe -->|"Chấp nhận"| Control["Pure pursuit và PID"]
    Safe -->|"Từ chối"| Brake["Phanh dự phòng"]
    Check -->|"Từ chối"| Brake
    Control --> Env["Gia tốc và góc lái trong HighwayEnv"]
    Brake --> Env
    Env --> Obs
```

![Sơ đồ luồng xử lý từ dữ liệu chuyên gia đến suy luận và điều khiển trong mô phỏng](docs/figures/pipeline.png)

*Toàn bộ luồng dữ liệu, huấn luyện, điều khiển, đánh giá và phát hành.* [Tệp nguồn Excalidraw](docs/figures/pipeline.excalidraw)

## Bắt đầu nhanh

Yêu cầu Python 3.12 và `uv`. `pyproject.toml` định tuyến riêng PyTorch sang wheel CPU; mọi dữ liệu và checkpoint nằm ngoài Git dưới `$HWIL_DATA_ROOT` (mặc định `./data`). Chỉ hỗ trợ và kiểm thử trên **Linux, Windows và Google Colab** (không hỗ trợ macOS vì `torch==2.10.0+cpu` không tồn tại trên chỉ mục wheel CPU cho macOS).

```bash
# Linux
uv venv --python 3.12
uv pip install --python .venv/bin/python -r requirements.txt -e ".[dev]"
.venv/bin/ruff check . && .venv/bin/python -m pytest -q
```

```powershell
# Windows (PowerShell)
uv venv --python 3.12
uv pip install --python .venv\Scripts\python.exe -r requirements.txt -e ".[dev]"
.\.venv\Scripts\ruff.exe check .
.\.venv\Scripts\python.exe -m pytest -q
```

Muốn chạy thử ngay không cần cài cục bộ: mở [demo gói phát hành v1.0 trên Colab](notebooks/demo_colab.ipynb) ([hướng dẫn](notebooks/README.md)) hoặc [demo Phase 10 EXP-24](notebooks/demo_phase10_colab.ipynb) ([hướng dẫn](docs/demo-phase10.md)).

## Kết quả chính

Mọi số liệu bên dưới trích trực tiếp từ lần chạy thật (trung bình ± độ lệch chuẩn mẫu qua 3 seed huấn luyện `0–2` và 100 seed môi trường ghép cặp `100000–100099`, trừ khi ghi rõ).

### Bảng tổng hợp các mốc chính

| Hạng mục / Chính sách | Chỉ số chính | Ghi chú & nguồn |
|---|---|---|
| Open-loop — Vận tốc không đổi | ADE `0,2199 m` · FDE `0,4967 m` | Tập test `v1` ([open_loop_v1.md](results/open_loop_v1.md)) |
| Open-loop — MLP một khung (BC) | ADE `0,1739 ± 0,0020 m` · FDE `0,3525 ± 0,0067 m` | Tập test `v1` ([open_loop_v1.md](results/open_loop_v1.md)) |
| Open-loop — Transformer năm khung (BC) | ADE `0,1332 ± 0,0121 m` · FDE `0,2801 ± 0,0281 m` | Tập test `v1` ([open_loop_v1.md](results/open_loop_v1.md)) |
| Closed-loop — Transformer BC (`normal` / `dense`) | Va chạm `32,33 ± 27,65%` / `68,33 ± 19,50%` | Quãng đường `521,89 ± 63,04 m` / `315,86 ± 80,81 m` ([closed_loop_v1.md](results/closed_loop_v1.md)) |
| Closed-loop — DAgger vòng 3 (`normal` / `dense`) | Va chạm `28,33 ± 20,50%` / `78,67 ± 21,22%` | Quãng đường `542,22 ± 55,51 m` / `287,52 ± 85,84 m`; tăng va chạm ở `dense` ([dagger_v1.md](results/dagger_v1.md), [EXP-09](docs/EXPERIMENTS.md#exp-09--ba-vòng-dagger-và-so-sánh-ghép-cặp-với-behavior-cloning)) |
| Ngôn ngữ kinematics — Open-loop *oracle-conditioned* (414 cửa sổ thao tác) | ADE `0,5921 ± 0,0115 m` (đúng) vs `1,5791 ± 0,0478 m` (ngẫu nhiên) | Lệnh đúng suy từ hành vi tương lai của chuyên gia (nhãn **oracle**, là cận trên); prefix rỗng `1,0721 ± 0,0305 m`, Phase 4 `1,0650 ± 0,0490 m` ([language_v1.md](results/language_v1.md)) |
| Ngôn ngữ kinematics — Closed-loop (seed 0, 80 thao tác, lệnh phát từ benchmark) | 2 s: `12/80` vs `12/80` · 4 s: `33/80` vs `13/80` (`p = 1,9 × 10⁻⁶`) | Yêu cầu benchmark phát ở trạng thái hiện tại; 2 s: đúng `32,00%` (va chạm `9,00%`), ngẫu nhiên `31,00%` (`12,00%`), rỗng `24,00%` (`4/80`, `9,00%`), Phase 4 `21,00%` (`1/80`, `11,00%`) ([language_v1.md](results/language_v1.md), [language_v1_r4.md](results/language_v1_r4.md)) |
| Pixel CNN Phase 10 (`EXP-20`–`EXP-24`) | ADE test `v1`: `0,3879 m` → `0,16076 m` · Closed-loop: `32/80` vs `19/80` (ngẫu nhiên) & `21/80` (rỗng) | Vẫn cao hơn mốc Transformer `0,1332 m`; `EXP-24` dùng bộ phân tích lệnh theo luật ([EXP-23](results/pixels_speed_v2.md), [EXP-24](results/language_pixels_v2.md)) |
| Độ trễ CPU `v1.0` fp32 seed 0 (batch 1, 1 luồng, `--return-command`) | BC: forward `0,460 / 0,745 ms`, `predict` `1,162 / 1,982 ms` · Ngôn ngữ (rỗng): forward `0,571 / 0,948 ms`, `predict` `1,237 / 2,062 ms` | Tuổi quan sát p50/p95 `0,000 / 0,000 ms` trên Windows ([latency_v1.md](results/latency_v1.md#đo-lại-hai-gói-phát-hành-v10)) |

### Những điều rút ra (bao gồm kết quả âm tính và bị nhiễu)

- **Cửa sổ phản hồi 2 s và độ ổn định khung đánh giá (`EXP-13`, `EXP-18`, `EXP-19`):** Ở cửa sổ 2 s, closed-loop không phân biệt được lệnh đúng và lệnh ngẫu nhiên (`12/80` vs `12/80`, [EXP-13](docs/EXPERIMENTS.md#exp-13--ablation-closed-loop-theo-lệnh-từ-trạng-thái-hiện-tại)), và huấn luyện tới 60 epoch cũng không tạo khác biệt rõ (`18/80` vs `16/80`, [EXP-18](docs/EXPERIMENTS.md#exp-18--huấn-luyện-mô-hình-ngôn-ngữ-tối-đa-60-epoch-trên-colab)). Nới cửa sổ lên 4 s trên cùng checkpoint nâng kết quả lên `33/80` so với `13/80` (McNemar `p = 1,9 × 10⁻⁶`, [EXP-19](docs/EXPERIMENTS.md#exp-19--cửa-sổ-phản-hồi-4-s-trong-closed-loop)), dù sang phải và tăng tốc vẫn yếu. Mốc đối chứng Transformer Phase 4 giữ cùng mức `21/100` trên cả máy cục bộ lẫn Google Colab ([language_v1.md](results/language_v1.md), [language_v1_e60.md](results/language_v1_e60.md)).
- **Thao tác hiếm & khoảng trống tốc độ (`EXP-25`, âm tính):** Tăng trọng số lấy mẫu gấp bốn khi fine-tune không vượt đối chứng cùng ngân sách: giữ nguyên `28/60` lượt `LANE_RIGHT` (`5` thắng / `5` thua, va chạm toàn bộ `25/300` vs `21/300`) và `0/75` lượt `SPEED_UP`. Chẩn đoán dữ liệu phát hiện khoảng trống tốc độ: toàn bộ `1.960` cửa sổ train `SPEED_UP` có tốc độ khởi đầu tối đa `22,78 m/s` (`0` cửa sổ `≥ 24 m/s`), trong khi đánh giá phát lệnh ở `25 m/s` ([docs/maneuver-ablation.md](docs/maneuver-ablation.md)).
- **Bổ sung dữ liệu tăng tốc & phép thử lặp lại đăng ký trước (`EXP-26`, âm tính khi lặp lại):** Thêm `303` cửa sổ `SPEED_UP` ở `24–26 m/s` nâng hoàn tất lên `17/75` so với `0/75` ở lượt đầu, nhưng toàn bộ `17` lượt đến từ riêng seed 2 (`0/25`, `0/25`, `17/25`). Phép thử lặp lại đăng ký trước trên ba seed mới `3–5` cho kết quả âm tính **`0/3` seed** (cả hai nhánh đạt `0/75`, McNemar `p = 1`; va chạm `SPEED_UP` cùng `6/75`, toàn bộ `28/300 → 25/300`), cho thấy bổ sung dữ liệu khoảng trống tốc độ chưa khắc phục ổn định `SPEED_UP` ([docs/speedup-data.md](docs/speedup-data.md), [speedup_data_replication_seeds_3_5.csv](results/speedup_data_replication_seeds_3_5.csv)).
- **Tầm nhìn trước Pure Pursuit (`EXP-27`, đánh đổi rõ rệt):** Hệ số `lookahead_gain_s = 0,9 s` (chọn trên tập riêng `200000–200099`) nâng hoàn tất đổi làn trên tập xác nhận `100000–100099` từ **`39/105` lên `90/105`** (`LANE_LEFT` `12/45 → 43/45`, `LANE_RIGHT` `27/60 → 47/60`, McNemar cộng gộp `p = 5,645556938604912 × 10⁻¹²`). Tuy nhiên đây là sự đánh đổi: tỷ lệ fallback trên nhóm đổi làn tăng từ `46,39%` (`1.145/2.468`) lên `66,43%` (`1.575/2.371`), va chạm toàn bộ tăng ở `2/3` seed (seed 0: `8 → 9`, seed 1: `7 → 9`, seed 2: `8 → 6`; tổng `23/300 → 24/300`) và `LANE_RIGHT` ở seed 2 giảm từ `18/20` xuống `13/20` ([docs/lane-lookahead.md](docs/lane-lookahead.md)).
- **Encoder SigLIP cố định (`EXP-28`, bị nhiễu / âm tính):** Nhánh văn bản **T** dùng chỉ dẫn nguyên văn (tắt bộ chuẩn hóa theo luật) **đạt tiêu chí đăng ký trước về mặt kỹ thuật, nhưng bị nhiễu nặng bởi phanh dự phòng `SafetyLayer`**: hoàn tất **`27/80`** thao tác so với **`20/80`** lệnh ngẫu nhiên (McNemar `p = 0,015625`) và **`7/80`** lệnh rỗng (`p = 1,9073486328125 × 10⁻⁶`). Ở lệnh đúng, `SafetyLayer` fallback **`2.040/2.400` (`85,00%`)** (so với `559/2.394` ở `EXP-24`; `100%` trên `KEEP_LANE` `500/500` và `SPEED_UP` `611/611`, `344/500` trên `SLOW_DOWN`) vì ADE open-loop tăng ~3× trên câu giữ lại (`0,09977 → 0,30459 m`); phanh `-2 m/s²` tự thỏa mãn `SLOW_DOWN` và chiếm `13/20` cặp thắng trước lệnh rỗng (khi lệnh rỗng chỉ fallback `480/2.386`). Bằng chứng tổng quát hóa sạch chỉ thu hẹp ở `LANE_LEFT` `7/15` vs `0/15` trước lệnh ngẫu nhiên, và tổng hoàn tất vẫn dưới `32/80` của `EXP-24`; nhánh ảnh **V** không đạt ngưỡng ADE (`0,18393 ± 0,02191 m` vs `0,141606 m` của `EXP-23`) nên bỏ qua closed-loop và `V+T` ([docs/pretrained-encoders.md](docs/pretrained-encoders.md), [pretrained_text_v1.csv](results/pretrained_text_v1.csv), [pretrained_vision_v1.csv](results/pretrained_vision_v1.csv)).

### Phát lại các tình huống lỗi (GIF)

| Mật độ và seed môi trường | Chính sách | Tình huống |
|---|---|---|
| Normal `100000` | Transformer seed 1 | Tông đuôi ở bước `15`. [GIF](results/gifs/normal_100000_transformer_seed1.gif) |
| Normal `100005` | Transformer seed 0 | Trôi khỏi tâm làn và va chạm ở bước `131`. [GIF](results/gifs/normal_100005_transformer_seed0.gif) |
| Dense `100001` | MLP seed 1 | Dừng sau nhiều lần dùng phanh dự phòng. [GIF](results/gifs/dense_100001_mlp_seed1.gif) |
| Normal `100000` | Expert IDM/MOBIL | Chạy đủ `150` bước, không va chạm. [GIF](results/gifs/normal_100000_expert.gif) |

Mỗi GIF vẽ song song waypoint mô hình và waypoint Expert từ cùng trạng thái đầu bước (ví dụ: `python scripts/render_episode.py --policy transformer --train-seed 1 --env-seed 100000 --density normal --start-step 1 --end-step 15 --out results/gifs/normal_100000_transformer_seed1.gif`). [Phân tích và lệnh tạo lại bốn GIF](results/gifs/README.md)

## Hợp đồng vào/ra

| Thành phần | Định dạng |
|---|---|
| Lịch sử | `5` khung liên tiếp cách nhau `0,2 s`. Mỗi khung có `t`, `ego (6,)`, `neighbors (8, 5)` và `neighbor_mask (8,)` trong hệ tọa độ đường mô phỏng. |
| Chỉ dẫn | Mô hình ngôn ngữ nhận `instruction` tiếng Anh cùng `ego_lane_index` và `scene`. Bộ xác thực kiểm tra từ vựng, làn khả dụng, khoảng trống và tốc độ trước suy luận. |
| Waypoint | `float32 (10, 2)` tính bằng mét, cách nhau `0,2 s`, neo ở khung mới nhất (`+x` hướng về trước, `+y` hướng sang phải). |
| Quyết định và action | `accepted`, `reason`, tuổi quan sát và độ trễ. Đầu ra bị từ chối có waypoint bằng `None` và lệnh dự phòng. Dùng `return_command=True` để lấy gia tốc, góc lái và action chuẩn hóa. |

`now` và `t` dùng cùng miền thời gian. Gói phát hành lưu kèm cấu hình, thống kê train, SHA-256 từng thành phần (và tokenizer cho gói ngôn ngữ). [Hợp đồng đầy đủ](docs/io-contract.md) · [Cách tạo gói](release/README.md)

## Cấu trúc repo

| Thư mục / Tệp | Nội dung |
|---|---|
| `src/hwil/` | Dữ liệu, mô hình (`MLP`, `Causal Transformer`, `Pixel CNN`, `SigLIP`), DAgger, ngôn ngữ, `SafetyLayer`, controller và `Predictor` |
| `scripts/`, `configs/` | CLI pipeline và cấu hình YAML kế thừa (không hardcode siêu tham số) |
| `tests/` | Kiểm thử split, chống rò rỉ, waypoint, chỉ dẫn ngôn ngữ, điều khiển, gói phát hành và notebook |
| `results/` | Bảng CSV/Markdown, biểu đồ PNG và 4 GIF phát lại |
| `release/`, `notebooks/` | Hướng dẫn gói CPU `v1.0` và notebook Colab |
| `docs/` | [Hợp đồng](docs/io-contract.md), [tóm tắt portfolio](docs/portfolio.md), [nhật ký EXP-01–28](docs/EXPERIMENTS.md), [ghi chú theo giai đoạn](docs/learning/README.md) và [pitch phỏng vấn](docs/learning/INTERVIEW.md) |

## Tái lập trên Linux và Windows

Chạy từ thư mục gốc với Python 3.12, `uv` và `$HWIL_DATA_ROOT`. Dùng thư mục dữ liệu mới để thu thập và huấn luyện lại từ đầu, hoặc dùng dữ liệu và checkpoint có sẵn để chạy thẳng các lệnh đánh giá.

### Linux

```bash
uv venv --python 3.12
uv pip install --python .venv/bin/python -r requirements.txt -e ".[dev]"
export HWIL_DATA_ROOT="$PWD/data"
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
py=.venv/bin/python
"$py" scripts/collect_expert.py --config configs/data_v1.yaml
"$py" scripts/build_splits.py --config configs/dataset_v1.yaml
for cfg in mlp transformer; do
  for seed in 0 1 2; do
    "$py" scripts/train.py --config "configs/model_${cfg}.yaml" --seed "$seed"
  done
done
"$py" scripts/aggregate_open_loop.py --dataset-config configs/dataset_v1.yaml
"$py" scripts/eval_closed_loop.py --config configs/eval_closed_loop.yaml
# Cập nhật dagger.baseline_episodes trong configs/dagger.yaml theo CSV vừa in trước khi chạy DAgger.
"$py" scripts/run_dagger.py --config configs/dagger.yaml
"$py" scripts/label_instructions.py --config configs/language.yaml
languageRuns="$HWIL_DATA_ROOT/runs/phase7b-windows-compact"
for seed in 0 1 2; do
  "$py" scripts/train.py --config configs/model_transformer_language.yaml --seed "$seed" --runs-dir "$languageRuns"
done
"$py" scripts/eval_language.py --config configs/eval_language.yaml --runs-dir "$languageRuns" --section open
"$py" scripts/eval_language.py --config configs/eval_language.yaml --runs-dir "$languageRuns" --section closed
.venv/bin/ruff check .
.venv/bin/ruff format --check .
"$py" -m pytest -q
```

### Windows (PowerShell)

```powershell
uv venv --python 3.12
uv pip install --python .venv\Scripts\python.exe -r requirements.txt -e ".[dev]"
$env:HWIL_DATA_ROOT = Join-Path $PWD 'data'
$env:OMP_NUM_THREADS = $env:OPENBLAS_NUM_THREADS = $env:MKL_NUM_THREADS = '1'
$py = '.\.venv\Scripts\python.exe'
& $py scripts/collect_expert.py --config configs/data_v1.yaml
& $py scripts/build_splits.py --config configs/dataset_v1.yaml
foreach ($cfg in 'mlp', 'transformer') {
    foreach ($seed in 0..2) {
        & $py scripts/train.py --config "configs/model_$cfg.yaml" --seed $seed
    }
}
& $py scripts/aggregate_open_loop.py --dataset-config configs/dataset_v1.yaml
& $py scripts/eval_closed_loop.py --config configs/eval_closed_loop.yaml
# Cập nhật dagger.baseline_episodes trong configs/dagger.yaml theo CSV vừa in trước khi chạy DAgger.
& $py scripts/run_dagger.py --config configs/dagger.yaml
& $py scripts/label_instructions.py --config configs/language.yaml
$languageRuns = Join-Path $env:HWIL_DATA_ROOT 'runs/phase7b-windows-compact'
foreach ($seed in 0..2) {
    & $py scripts/train.py --config configs/model_transformer_language.yaml --seed $seed --runs-dir $languageRuns
}
& $py scripts/eval_language.py --config configs/eval_language.yaml --runs-dir $languageRuns --section open
& $py scripts/eval_language.py --config configs/eval_language.yaml --runs-dir $languageRuns --section closed
.\.venv\Scripts\ruff.exe check .
.\.venv\Scripts\ruff.exe format --check .
& $py -m pytest -q
```

Lệnh tổng hợp từng bảng:
- **Open-loop:** `python scripts/aggregate_open_loop.py --dataset-config configs/dataset_v1.yaml`
- **Ablation ngôn ngữ:** gán `openRun` và `closedRun` bằng hai đường dẫn vừa in ra rồi chạy `python scripts/report_language.py --open-run "$openRun" --closed-run "$closedRun"` ([chi tiết Phase 7B](docs/language.md#huấn-luyện-và-đánh-giá-phase-7b))
- **Đo độ trễ gói `v1.0`:** `python scripts/bench_latency.py --release "$out/transformer-fp32" --release "$out/transformer-language-fp32" --threads 1 --warmup 100 --calls 1000 --return-command --out "$out/latency_final.md"` ([lệnh xuất gói và đo độ trễ](release/README.md))
- **Các thí nghiệm Phase 10–16 (`EXP-20`–`EXP-28`):** xem lệnh tái lập Colab trong [colab-phase10.md](docs/colab-phase10.md), [maneuver-ablation.md](docs/maneuver-ablation.md), [speedup-data.md](docs/speedup-data.md), [lane-lookahead.md](docs/lane-lookahead.md) và [pretrained-encoders.md](docs/pretrained-encoders.md).

## Giới hạn và hướng tiếp

- **Khoảng cách open-loop vs closed-loop:** Sai số open-loop thấp giúp chọn checkpoint nhưng không dự báo được hành vi vòng lặp kín, nơi chính sách tự tạo ra lịch sử cho các bước tiếp theo.
- **DAgger ở mật độ cao (`EXP-09`):** Ba vòng DAgger giảm va chạm ở mật độ thường nhưng tăng va chạm ở mật độ cao so với BC. Cần phân tích sâu theo seed, đa dạng hóa dữ liệu `dense` và mở rộng DAgger sang nhánh đầu vào ảnh.
- **Thao tác hiếm và hiểu ngôn ngữ mở (`EXP-19`, `EXP-24`–`EXP-28`):** Ngay cả khi nới cửa sổ lên 4 s, sang phải và tăng tốc vẫn yếu; tăng trọng số lấy mẫu (`EXP-25`) và bổ sung dữ liệu khoảng trống tốc độ (`EXP-26`, lặp lại `0/3` seed) chưa khắc phục ổn định `SPEED_UP`. Khả năng hiểu biến thể diễn đạt ở `EXP-24` dựa trên bộ phân tích theo luật, còn nhánh văn bản SigLIP cố định (`EXP-28`) bị dịch phân phối trên câu giữ lại và nhiễu nặng bởi phanh dự phòng `SafetyLayer`. Cần bài đánh giá đa checkpoint với câu lệnh tự nhiên và cơ chế gắn kết ngôn ngữ bền vững hơn.
- **Tương tác bộ điều khiển và `SafetyLayer` (`EXP-16`, `EXP-27`):** `SafetyLayer` hiện chỉ kiểm tra tuổi quan sát và tính khả thi động học (chưa xét vùng chiếm chỗ hay thời gian đến va chạm *TTC*), dẫn tới hai cực đoan: chấp nhận quỹ đạo tông đuôi hoặc phanh dừng giữa hành trình. Tăng tầm nhìn trước Pure Pursuit (`EXP-27`) cải thiện đổi làn nhưng đi kèm tăng mạnh fallback và tăng va chạm ở `2/3` seed. Kiểm tra vùng chiếm chỗ, *TTC* và phục hồi sau khi dừng là các bước tiếp theo.
- **Phạm vi mô phỏng:** Kết quả đo trên đường cao tốc thẳng 4 làn của `highway-env` với chuyên gia IDM/MOBIL và tải CPU cụ thể; chưa có cảm biến camera/LiDAR thực tế hay động lực học xe thật. [Nhật ký thí nghiệm EXP-01–28](docs/EXPERIMENTS.md)
