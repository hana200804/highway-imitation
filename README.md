# Language-Conditioned Imitation Learning for Highway Driving: from Behavior Cloning to DAgger

[![CI](https://github.com/hana200804/highway-imitation/actions/workflows/ci.yml/badge.svg)](https://github.com/hana200804/highway-imitation/actions/workflows/ci.yml)
[![Mở trong Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/hana200804/highway-imitation/blob/v1.0/notebooks/demo_colab.ipynb)

Dự án xây dựng chính sách lái xe **có điều kiện theo ngôn ngữ** trên `highway-env`. Từ lịch sử động học có cấu trúc của xe chủ và xe lân cận, mô hình dự đoán waypoint để bộ điều khiển lái trong mô phỏng. Quy trình đi từ dữ liệu chuyên gia IDM/MOBIL đến Behavior Cloning, DAgger, Transformer có prefix ngôn ngữ và gói suy luận CPU. Hệ thống dùng trạng thái số của bộ mô phỏng. Một hệ VLA đầy đủ còn cần đầu vào thị giác, chẳng hạn ảnh camera. [Hướng dẫn Colab](notebooks/README.md)

## Kết quả chính và điều rút ra

- **Pixel CNN (Phase 10).** Thêm tốc độ ego và huấn luyện trên v2 đưa ADE test v1 từ 0,3879 m xuống 0,16076 m, còn trên mốc Transformer 0,1332 m. Với bộ phân tích lệnh dựa trên luật, checkpoint EXP-24 hoàn tất 32/80 thao tác khi nhận lệnh đúng, so với 19/80 khi nhận lệnh ngẫu nhiên và 21/80 khi nhận lệnh rỗng. [EXP-23](results/pixels_speed_v2.md) · [EXP-24](results/language_pixels_v2.md)
- **Thao tác hiếm & khoảng trống tốc độ (EXP-25).** Tăng trọng số lấy mẫu gấp bốn khi fine-tune cho kết quả âm tính: giữ nguyên 28/60 lượt `LANE_RIGHT` (5 thắng / 5 thua so với đối chứng cùng ngân sách, va chạm 25/300 vs 21/300) và 0/75 lượt `SPEED_UP`. Chẩn đoán dữ liệu phát hiện khoảng trống tốc độ: toàn bộ 1.960 cửa sổ train `SPEED_UP` có tốc độ khởi đầu tối đa 22,78 m/s (0 cửa sổ ≥ 24 m/s), trong khi đánh giá phát lệnh ở 25 m/s ([docs/maneuver-ablation.md](docs/maneuver-ablation.md)).
- **Bổ sung dữ liệu tăng tốc & lặp lại đăng ký trước (EXP-26).** Thêm 303 cửa sổ `SPEED_UP` ở 24–26 m/s nâng hoàn tất lên 17/75 so với 0/75 ở lượt đầu, nhưng toàn bộ 17 lượt đến từ riêng seed 2 (`0/25`, `0/25`, `17/25`). Phép thử lặp lại đăng ký trước trên ba seed mới 3–5 cho kết quả âm tính **0/3 seed** (cả hai nhánh đạt `0/75`, McNemar p = 1; va chạm `SPEED_UP` cùng 6/75, toàn bộ 28/300 → 25/300), cho thấy bổ sung dữ liệu ở khoảng trống tốc độ chưa khắc phục ổn định `SPEED_UP` ([docs/speedup-data.md](docs/speedup-data.md), [results/speedup_data_replication_seeds_3_5.csv](results/speedup_data_replication_seeds_3_5.csv)).
- **Tầm nhìn trước Pure Pursuit (EXP-27).** Hệ số `lookahead_gain_s = 0,9 s` (chọn trên tập riêng `200000–200099`) nâng hoàn tất đổi làn trên tập xác nhận `100000–100099` từ **39/105 lên 90/105** (`LANE_LEFT` 12/45 → 43/45, `LANE_RIGHT` 27/60 → 47/60, McNemar cộng gộp p = 5,645556938604912 × 10⁻¹²). Đây là sự đánh đổi rõ rệt: tỷ lệ fallback trên nhóm đổi làn tăng từ 46,39% (1.145/2.468) lên 66,43% (1.575/2.371), va chạm toàn bộ tăng ở 2/3 seed (seed 0: 8 → 9, seed 1: 7 → 9, seed 2: 8 → 6; tổng 23/300 → 24/300) và `LANE_RIGHT` ở seed 2 giảm từ 18/20 xuống 13/20 ([docs/lane-lookahead.md](docs/lane-lookahead.md)).
- **Encoder SigLIP cố định (EXP-28).** Nhánh văn bản T dùng chỉ dẫn nguyên văn (tắt bộ chuẩn hóa theo luật) **đạt tiêu chí đăng ký trước về mặt kỹ thuật, nhưng bị nhiễu nặng bởi phanh dự phòng `SafetyLayer`**: hoàn tất **27/80** thao tác so với **20/80** lệnh ngẫu nhiên (McNemar p = 0,015625) và **7/80** lệnh rỗng (p = 1,9073486328125 × 10⁻⁶). Ở lệnh đúng, `SafetyLayer` fallback **2.040/2.400 (85,00%)** (so với 559/2.394 ở EXP-24; 100% trên `KEEP_LANE` 500/500 và `SPEED_UP` 611/611, 344/500 trên `SLOW_DOWN`) vì ADE open-loop tăng ~3× trên câu giữ lại (0,09977 → 0,30459 m); phanh `-2 m/s²` tự thỏa mãn `SLOW_DOWN` và chiếm 13/20 cặp thắng trước lệnh rỗng (khi lệnh rỗng chỉ fallback 480/2.386). Bằng chứng tổng quát hóa sạch chỉ thu hẹp ở `LANE_LEFT` 7/15 vs 0/15 trước lệnh ngẫu nhiên, và tổng hoàn tất vẫn dưới 32/80 của EXP-24; nhánh ảnh V không đạt ngưỡng ADE (0,18393 ± 0,02191 m vs 0,141606 m của EXP-23) nên bỏ qua closed-loop và V+T ([docs/pretrained-encoders.md](docs/pretrained-encoders.md), [results/pretrained_text_v1.csv](results/pretrained_text_v1.csv), [results/pretrained_vision_v1.csv](results/pretrained_vision_v1.csv)).
- **Điều kiện hóa ngôn ngữ:** ADE open-loop trên nhóm thao tác đạt 0,5921 ± 0,0115 m với lệnh đúng so với 1,5791 ± 0,0478 m với lệnh ngẫu nhiên ([language_v1.md](results/language_v1.md)). Với cửa sổ phản hồi 2 s, closed-loop không phân biệt được hai chế độ (12/80 và 12/80, [EXP-13](docs/EXPERIMENTS.md)), và huấn luyện tới 60 epoch cũng không giúp (18/80 và 16/80, [EXP-18](docs/EXPERIMENTS.md)). Nới cửa sổ lên 4 s với cùng checkpoint cho 33/80 so với 13/80, McNemar p = 1,9 × 10⁻⁶ ([language_v1_r4.md](results/language_v1_r4.md), [EXP-19](docs/EXPERIMENTS.md)). Phần lớn khoảng cách đến từ cửa sổ đánh giá quá ngắn, dù sang phải và tăng tốc vẫn yếu.
- **DAgger (ba vòng):** Tỷ lệ va chạm giảm ở mật độ thường từ 32,33 ± 27,65% xuống 28,33 ± 20,50%, nhưng tăng ở mật độ cao từ 68,33 ± 19,50% lên 78,67 ± 21,22% so với Behavior Cloning ([dagger_v1.md](results/dagger_v1.md), [EXP-09](docs/EXPERIMENTS.md)).
- **Khung đánh giá tái lập được:** Mốc đối chứng Transformer Phase 4 đạt cùng mức tuân thủ closed-loop 21/100 trên cả máy cục bộ lẫn Google Colab ([language_v1.md](results/language_v1.md), [language_v1_e60.md](results/language_v1_e60.md)).

Dự án báo cáo trung thực cả các kết quả âm tính trong [nhật ký thí nghiệm](docs/EXPERIMENTS.md), và đây là một chính sách có điều kiện theo ngôn ngữ dựa trên trạng thái mô phỏng, không phải hệ VLA đầy đủ.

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

*Luồng dữ liệu, huấn luyện, điều khiển, đánh giá và phát hành của dự án.* [Tệp nguồn Excalidraw](docs/figures/pipeline.excalidraw)

## Hợp đồng vào/ra

| Thành phần | Định dạng |
|---|---|
| Lịch sử | 5 khung liên tiếp cách nhau 0,2 s. Mỗi khung có `t`, `ego (6,)`, `neighbors (8, 5)` và `neighbor_mask (8,)`. Tọa độ đầu vào ở hệ đường mô phỏng. |
| Chỉ dẫn | Mô hình ngôn ngữ nhận `instruction` tiếng Anh cùng `ego_lane_index` và `scene`. Bộ xác thực kiểm tra từ vựng, làn khả dụng, khoảng trống và tốc độ trước suy luận. |
| Waypoint | `float32 (10, 2)` tính bằng mét, cách nhau 0,2 s và neo ở khung mới nhất. Trục `+x` hướng về trước và `+y` hướng sang phải. |
| Quyết định và action | `accepted`, `reason`, tuổi quan sát và độ trễ. Đầu ra bị từ chối có waypoint bằng `None` và lệnh dự phòng. Dùng `return_command=True` để lấy gia tốc, góc lái và action chuẩn hóa. |

`now` và `t` dùng cùng miền thời gian. Gói phát hành mang theo cấu hình, thống kê train và SHA-256 từng thành phần. Gói Phase 7 còn mang theo tokenizer. [Hợp đồng đầy đủ](docs/io-contract.md) · [Cách tạo gói](release/README.md)

## Kết quả

### Open-loop

ADE là khoảng cách trung bình giữa các waypoint. FDE là khoảng cách ở waypoint cuối. Các hàng mô hình ghi trung bình ± độ lệch chuẩn mẫu qua ba seed trên tập test v1.

| Chính sách | ADE (m) | FDE (m) |
|---|---:|---:|
| Vận tốc không đổi | 0,2199 | 0,4967 |
| MLP một khung | 0,1739 ± 0,0020 | 0,3525 ± 0,0067 |
| Transformer năm khung | 0,1332 ± 0,0121 | 0,2801 ± 0,0281 |

Lệnh tổng hợp là `python scripts/aggregate_open_loop.py --dataset-config configs/dataset_v1.yaml`. [Bảng open-loop](results/open_loop_v1.md)

### Closed-loop ở hai mật độ

BC và DAgger vòng 3 dùng Transformer và ba seed huấn luyện, với 100 seed môi trường ghép cặp ở mỗi mật độ. Tỷ lệ va chạm giảm ở mật độ thường và tăng ở mật độ cao sau vòng cuối.

| Mật độ | Chính sách | Va chạm (%) | Quãng đường (m) |
|---|---|---:|---:|
| Normal | BC | 32,33 ± 27,65 | 521,89 ± 63,04 |
| Normal | DAgger vòng 3 | 28,33 ± 20,50 | 542,22 ± 55,51 |
| Dense | BC | 68,33 ± 19,50 | 315,86 ± 80,81 |
| Dense | DAgger vòng 3 | 78,67 ± 21,22 | 287,52 ± 85,84 |

Chạy `python scripts/eval_closed_loop.py --config configs/eval_closed_loop.yaml` để tạo mốc BC. Trỏ `dagger.baseline_episodes` trong `configs/dagger.yaml` vào CSV vừa tạo bằng đường dẫn tương đối với `HWIL_DATA_ROOT`. Chạy `python scripts/run_dagger.py --config configs/dagger.yaml` với thư mục dữ liệu có split v1 và checkpoint BC. [BC closed-loop](results/closed_loop_v1.md) · [Các vòng DAgger](results/dagger_v1.md)

### Ablation ngôn ngữ

ADE dưới đây tính trên 414 cửa sổ thao tác, trung bình qua ba seed. Lệnh đúng ở open-loop được suy từ tương lai của chuyên gia nên phép đo có điều kiện oracle. Closed-loop phát lệnh từ trạng thái hiện tại, dùng checkpoint seed 0 và 100 episode ở mật độ v1 cho mỗi chế độ.

| Chế độ | ADE thao tác (m) | Tuân thủ toàn bộ (%) | Tuân thủ nhóm thao tác | Va chạm (%) |
|---|---:|---:|---:|---:|
| Lệnh đúng | 0,5921 ± 0,0115 | 32,00 | 12/80 | 9,00 |
| Lệnh khác ngẫu nhiên | 1,5791 ± 0,0478 | 31,00 | 12/80 | 12,00 |
| Prefix rỗng | 1,0721 ± 0,0305 | 24,00 | 4/80 | 9,00 |
| Transformer Phase 4 | 1,0650 ± 0,0490 | 21,00 | 1/80 | 11,00 |

Chạy `python scripts/eval_language.py --config configs/eval_language.yaml --runs-dir "$languageRuns" --section open` và cùng lệnh với `--section closed`. Dùng hai đường dẫn được in ra cho `python scripts/report_language.py --open-run "$openRun" --closed-run "$closedRun"`. [Số đo theo lớp và mã từ chối](results/language_v1.md) · [Cách tạo nhãn và huấn luyện](docs/language.md#huấn-luyện-và-đánh-giá-phase-7b)

### Phát lại các tình huống lỗi

| Mật độ và seed môi trường | Chính sách | Tình huống |
|---|---|---|
| Normal `100000` | Transformer seed 1 | Tông đuôi ở bước 15. [GIF](results/gifs/normal_100000_transformer_seed1.gif) |
| Normal `100005` | Transformer seed 0 | Trôi khỏi tâm làn và va chạm ở bước 131. [GIF](results/gifs/normal_100005_transformer_seed0.gif) |
| Dense `100001` | MLP seed 1 | Dừng sau nhiều lần dùng phanh dự phòng. [GIF](results/gifs/dense_100001_mlp_seed1.gif) |
| Normal `100000` | Expert IDM/MOBIL | Chạy đủ 150 bước, không va chạm. [GIF](results/gifs/normal_100000_expert.gif) |

Mỗi GIF vẽ waypoint mô hình và waypoint của Expert trên cùng trạng thái đầu bước. Ví dụ `python scripts/render_episode.py --policy transformer --train-seed 1 --env-seed 100000 --density normal --start-step 1 --end-step 15 --out results/gifs/normal_100000_transformer_seed1.gif`. [Bốn GIF, phân tích và lệnh tạo lại từng đoạn](results/gifs/README.md)

### Độ trễ gói phát hành

Lượt cuối đo trên Windows với batch 1, một luồng và `--return-command`. Gói ngôn ngữ chạy với prefix rỗng.

| Gói fp32 seed 0 | Forward p50 / p95 (ms) | predict p50 / p95 (ms) | Tuổi quan sát p50 / p95 (ms) |
|---|---:|---:|---:|
| Transformer BC | 0,460 / 0,745 | 1,162 / 1,982 | 0,000 / 0,000 |
| Transformer ngôn ngữ | 0,571 / 0,948 | 1,237 / 2,062 | 0,000 / 0,000 |

Với `out` là thư mục chứa hai gói, chạy `python scripts/bench_latency.py --release "$out/transformer-fp32" --release "$out/transformer-language-fp32" --threads 1 --warmup 100 --calls 1000 --return-command --out "$out/latency_final.md"`. [Số đo, tải máy và CSV](results/latency_v1.md#đo-lại-hai-gói-phát-hành-v10)

## Giới hạn và hướng tiếp

- Sai số open-loop thấp giúp chọn checkpoint. Closed-loop cần phép đo riêng vì chính sách tự tạo ra lịch sử cho các bước tiếp theo.
- DAgger trên thiết lập này chưa cải thiện mật độ cao. Cần phân tích theo seed, đa dạng hóa dữ liệu dense và đánh giá lại các tình huống gần va chạm.
- Open-loop có điều kiện oracle cho thấy mô hình dùng lệnh, còn ablation closed-loop cho thấy mức tuân thủ thao tác của lệnh đúng và ngẫu nhiên đều là 12/80. Cần thêm dữ liệu thao tác hiếm, nhiều checkpoint và đánh giá trên lệnh do người dùng cung cấp.
- SafetyLayer kiểm tra tuổi quan sát và tính khả thi động học. Phanh dự phòng có thể làm xe dừng giữa hành trình. Kiểm tra vùng chiếm chỗ, thời gian đến va chạm và phục hồi sau khi dừng là các bước tiếp theo.
- Thời gian đo trên CPU phản ánh cấu hình chạy, cửa sổ phát lại và tải máy đã ghi. Các kết quả từ đường cao tốc mô phỏng cần đánh giá bổ sung trước khi dùng cho xe thật. [Nhật ký thí nghiệm](docs/EXPERIMENTS.md)

## Tái lập trên Linux và Windows

Chạy từ thư mục gốc với Python 3.12, `uv` và checkpoint trong `HWIL_DATA_ROOT`. Cấu hình `pyproject.toml` chọn wheel PyTorch CPU. Dùng thư mục dữ liệu mới để thu và huấn luyện lại từ đầu. Có thể dùng dữ liệu và checkpoint có sẵn để chạy thẳng các lệnh đánh giá.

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
# Cập nhật dagger.baseline_episodes theo CSV vừa in trước khi chạy DAgger.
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
# Cập nhật dagger.baseline_episodes theo CSV vừa in trước khi chạy DAgger.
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

Gán `openRun` và `closedRun` bằng đường dẫn hai lượt ablation trước khi gọi `report_language.py`. Các lệnh GIF và đo độ trễ dùng cùng trình thông dịch theo hệ điều hành. [Lệnh tạo gói và đo độ trễ](release/README.md)

## Cấu trúc repo

| Thư mục | Nội dung |
|---|---|
| `src/hwil/` | Dữ liệu, mô hình, DAgger, ngôn ngữ, SafetyLayer, controller và Predictor |
| `scripts/`, `configs/` | Lệnh pipeline và cấu hình YAML |
| `tests/` | Kiểm thử split, waypoint, lệnh ngôn ngữ, điều khiển, gói phát hành và notebook |
| `results/` | Bảng, biểu đồ và các GIF nhỏ |
| `release/`, `notebooks/` | Hướng dẫn gói CPU và notebook Colab |
| `docs/` | Hợp đồng, nhật ký và ghi chú học tập |

## Lộ trình

| Giai đoạn | Đầu ra | Trạng thái |
|---|---|:---:|
| 1 | Cấu hình, seed, Python/CPU và CI | ✅ |
| 2 | Dữ liệu chuyên gia IDM/MOBIL v1 | ✅ |
| 3 | Cửa sổ, hệ tọa độ ego và split chống rò rỉ | ✅ |
| 4 | MLP và Transformer Behavior Cloning | ✅ |
| 5 | Controller, SafetyLayer và đánh giá closed-loop | ✅ |
| 6 | DAgger qua ba vòng và so sánh ghép cặp | ✅ |
| 7 | Tokenizer, validator và ablation ngôn ngữ | ✅ |
| 8 | Predictor, gói CPU, GIF, độ trễ và Colab | ✅ |

[Ghi chú theo giai đoạn](docs/learning/README.md) · [Pitch và câu hỏi phỏng vấn](docs/learning/INTERVIEW.md)
