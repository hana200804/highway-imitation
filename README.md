# Language-Conditioned Imitation Learning for Highway Driving: from Behavior Cloning to DAgger

![CI](https://github.com/hana200804/highway-imitation/actions/workflows/ci.yml/badge.svg)

Dự án xây dựng chính sách lái xe tự hành có điều kiện ngôn ngữ (*language-conditioned driving policy*) trên môi trường mô phỏng `highway-env`, đi trọn vẹn quy trình kỹ thuật từ thu thập dữ liệu chuyên gia, huấn luyện **Behavior Cloning** (`MLP` một khung hình so với `Causal Transformer` đa khung hình), tích hợp bộ điều khiển và tầng an toàn trong vòng lặp đóng (*closed-loop*), khắc phục lệch phân phối bằng **DAgger**, đến điều khiển theo câu lệnh ngôn ngữ và đóng gói suy luận trên CPU. Toàn bộ dự án ưu tiên tính tái lập nghiêm ngặt, kiểm thử chống rò rỉ dữ liệu (*data leakage*) và báo cáo trung thực số liệu thực nghiệm thực tế.

## Bài toán

Tại mỗi bước thời gian trên đường cao tốc nhiều làn, chính sách nhận vào lịch sử $K = 5$ khung hình quá khứ (trạng thái xe chủ thể và các phương tiện lân cận) cùng một câu lệnh điều khiển ngôn ngữ tùy chọn (như giữ làn, chuyển làn trái/phải, tăng tốc hoặc giảm tốc), sau đó dự đoán quỹ đạo gồm $N = 10$ `waypoint` tương lai trong hệ quy chiếu gắn với xe chủ thể (`ego frame`).

Quỹ đạo `waypoint` đầu ra không truyền thẳng xuống môi trường mà đi qua **tầng an toàn** (*safety layer*) để kiểm tra tính hợp lệ vật lý, loại bỏ giá trị `NaN` hoặc quan sát quá cũ (*stale observation*) và kích hoạt phanh nhẹ dự phòng (*fallback*) khi cần, trước khi bộ điều khiển `pure-pursuit` / `PID` chuyển đổi thành lệnh cơ cấu chấp hành `(acceleration, steering)`. Hệ thống được đánh giá ở cả hai chế độ:

- **Open-loop:** sai số khoảng cách trung bình `ADE` (*Average Displacement Error*) và sai số điểm cuối `FDE` (*Final Displacement Error*) trên tập kiểm tra độc lập theo từng `episode`.
- **Closed-loop:** tỷ lệ va chạm, quãng đường di chuyển, vận tốc trung bình, độ giật (`jerk`), tỷ lệ lệch làn, số lần kích hoạt `fallback`, tỷ lệ tuân thủ lệnh ngôn ngữ và độ trễ suy luận (`p50`/`p95`, `observation age`), bao gồm cả kịch bản lệch phân phối (*distribution shift*) với mật độ giao thông cao hơn lúc huấn luyện.

## Phạm vi trung thực

Dự án được thiết kế như một bài thực hành kỹ thuật chuẩn mực cho vị trí **Machine Learning Engineer – E2E Driving & VLA**, đồng thời nêu rõ ranh giới thực tế của hệ thống:

- **Là chính sách điều kiện hóa ngôn ngữ (*language-conditioned policy*), KHÔNG phải mô hình VLA hoàn chỉnh:** hệ thống không xử lý ảnh camera hay đám mây điểm LiDAR thực tế (*no real vision*), mà sử dụng quan sát trạng thái động học có cấu trúc từ bộ mô phỏng.
- **Môi trường mô phỏng 2D:** toàn bộ quá trình thu thập dữ liệu và đánh giá diễn ra trên `highway-env` (`gymnasium`), không huấn luyện trên dữ liệu xe thật ngoài đời thực.
- **Chuyên gia quy tắc (`IDM`/`MOBIL`):** dữ liệu mẫu được sinh từ bộ điều khiển quy tắc tích hợp sẵn của `highway-env` (Intelligent Driver Model & MOBIL), không phải dữ liệu lái của con người.
- **Ngôn ngữ có cấu trúc:** câu lệnh thuộc 5 nhóm hành vi lái cơ bản kèm các câu diễn đạt tiếng Anh đa dạng, được mã hóa bằng bộ tách từ mức từ (*word-level tokenizer*) kết hợp kiểm tra từ chối lệnh không hợp lệ, không sử dụng LLM sinh tự do.
- **Tối ưu cho CPU cục bộ:** toàn bộ quy trình huấn luyện, kiểm thử và đo độ trễ được thiết kế để chạy gọn, tái lập hoàn toàn trên CPU mà không phụ thuộc cụm GPU lớn.

## Kiến trúc hệ thống

```mermaid
flowchart LR
    Obs["Quan sát K=5 frames"] --> TokNorm["Tokenizer / Normalizer"]
    Instr["Lệnh ngôn ngữ (tùy chọn)"] --> TokNorm
    TokNorm --> Policy["Causal Transformer"]
    Policy --> Waypoints["N=10 Waypoints (ego frame)"]
    Waypoints --> Safety["Safety Layer"]
    Safety --> Controller["Pure-Pursuit / PID Controller"]
    Controller --> Action["Điều khiển (accel, steering)"]
    Action --> Env["Môi trường highway-env"]
    Env -.-> Obs
```

## Lộ trình 8 giai đoạn

| Giai đoạn | Nhánh dự kiến | Nội dung chính | Trạng thái |
|---|---|---|---|
| 1. Thiết lập nền tảng | `feat/01-setup` | Tổ chức package `src/hwil/`, khóa phiên bản thư viện (`uv`, CPU PyTorch), hệ thống YAML config, tiện ích seed, CI (`ruff` + `pytest`), khảo sát API thực tế của `highway-env`/`gymnasium` và tài liệu tiếng Việt | 🟢 hoàn thành |
| 2. Dữ liệu chuyên gia | `feat/02-data` | Thu thập quỹ đạo chuyên gia `IDM`/`MOBIL`, lưu theo từng `episode` kèm `seed` và cấu hình môi trường; đóng gói dataset `v1` kèm thống kê, loại bỏ và ghi nhận lý do các `episode` chuyên gia gặp va chạm | 🟢 hoàn thành |
| 3. Dataset & Biến đổi tọa độ | `feat/03-dataset` | Cửa sổ mẫu $K=5$ quá khứ $\rightarrow N=10$ tương lai, biến đổi `ego frame` có kiểm thử khứ hồi (*round-trip*), chia `train/val/test` 70/15/15 theo `episode` chống rò rỉ dữ liệu, chuẩn hóa chỉ khớp trên tập `train` | 🟢 hoàn thành |
| 4. Mô hình Open-loop | `feat/04-models` | Đối sánh baseline `MLP` (1 frame) và `Causal Transformer` ($K=5$ frames) với hàm mất mát L1; đo `ADE`/`FDE`, dừng sớm, lưu checkpoint kèm config + thống kê chuẩn hóa + phiên bản dữ liệu trên 3 `seed` (`mean ± std`) | 🟢 hoàn thành |
| 5. Điều khiển & Closed-loop | `feat/05-closed-loop` | Bộ điều khiển `pure-pursuit`/`PID`, tầng an toàn từ chối đầu ra `NaN`/phi vật lý/trễ kèm phanh nhẹ `fallback`; đánh giá `Expert` vs `MLP` vs `Transformer` trên 100 `seed` độc lập ở mật độ thường và mật độ cao | 🟢 hoàn thành |
| 6. Học tương tác DAgger | `feat/06-dagger` | Ba vòng `DAgger` với hệ số $\beta$ giảm dần, quản lý phiên bản `v1-dagger1` đến `v1-dagger3`, so sánh closed-loop theo từng vòng với `Behavior Cloning` ở hai mật độ | 🟢 hoàn thành |
| 7. Điều kiện hóa ngôn ngữ | `feat/07-language` | Tự động gán nhãn 5 lệnh (`KEEP_LANE`, `LANE_LEFT`, `LANE_RIGHT`, `SPEED_UP`, `SLOW_DOWN`) với các cách diễn đạt tiếng Anh; `tokenizer` mức từ đưa vào `Transformer`; từ chối lệnh bất khả thi/OOV và khảo sát cắt bỏ (*ablation*) | ⬜ |
| 8. Đóng gói & Phát hành | `feat/08-release` | Phân tích tình huống thất bại (GIF), đo độ trễ CPU (batch 1, `p50`/`p95`, `observation age`), lượng tử hóa động tùy chọn, giao diện `predict()` độc lập trong `release/`, notebook demo Colab và tổng kết dự án | ⬜ |

## Cấu trúc repo

```text
highway-imitation/
├── src/hwil/           # Mã nguồn chính của package
│   ├── seeding.py      # Cố định seed cho Python / NumPy / PyTorch
│   ├── config.py       # Đọc, kiểm tra và lưu cấu hình YAML + git commit hash
│   ├── data.py         # Thu thập dữ liệu chuyên gia IDM/MOBIL và quản lý phiên bản dataset
│   ├── dataset.py      # PyTorch Dataset, chia tập theo episode và chuẩn hóa không rò rỉ
│   ├── transforms.py   # Biến đổi tọa độ world <-> ego frame
│   ├── models.py       # Kiến trúc MLP baseline và Causal Transformer
│   ├── train.py        # Vòng lặp huấn luyện, đánh giá open-loop (ADE/FDE), lưu checkpoint
│   ├── controller.py   # Bộ điều khiển bám quỹ đạo pure-pursuit / PID
│   ├── safety.py       # Kiểm tra tính hợp lệ đầu ra, giới hạn vật lý và cơ chế fallback
│   ├── eval.py         # Đánh giá closed-loop ở mật độ chuẩn và mật độ cao
│   ├── dagger.py       # Thu thập tương tác và huấn luyện lặp DAgger
│   ├── language.py     # Sinh câu lệnh, word-level tokenizer và bộ lọc từ chối lệnh sai
│   └── export.py       # Xuất mô hình, lượng tử hóa CPU và hàm suy luận độc lập predict()
├── scripts/            # Các điểm vào dòng lệnh (CLI) cho thu thập dữ liệu, huấn luyện và đánh giá
├── configs/            # Cấu hình YAML cho từng thí nghiệm (mọi siêu tham số đều nằm tại đây)
├── tests/              # Kiểm thử tự động pytest (biến đổi tọa độ, chống leakage, safety, API...)
├── notebooks/          # Notebook minh họa mỏng gọi lại module trong src/hwil/ (demo Colab ở Phase 8)
├── results/            # Bảng số liệu tổng hợp và biểu đồ kích thước nhỏ được theo dõi trong git
└── docs/               # Nhật ký thí nghiệm (EXPERIMENTS.md), ghi chú API và tài liệu học theo từng phase
```

> **Lưu trữ dữ liệu và checkpoint:** Các tập dữ liệu thô, dữ liệu đã xử lý và trọng số mô hình có dung lượng lớn nằm **ngoài git** tại thư mục do biến môi trường `$HWIL_DATA_ROOT` chỉ định (mặc định là `./data` nếu chưa thiết lập).

## Tái lập kết quả

Mọi thí nghiệm trong dự án tuân thủ quy tắc tái lập: dùng `Python 3.12` quản lý qua `uv` (với bản dựng `PyTorch` dành cho CPU), cố định toàn bộ `seed`, đặt mọi siêu tham số trong tệp cấu hình `configs/*.yaml` và lưu kèm bản sao cấu hình cùng mã băm `git commit` vào mỗi lần chạy.

```bash
# Thiết lập môi trường phát triển cục bộ (CPU, phiên bản đã khoá trong requirements.txt)
uv venv --python 3.12
uv pip install -r requirements.txt -e ".[dev]"
export HWIL_DATA_ROOT=$PWD/data   # nơi lưu dữ liệu/checkpoint, nằm ngoài git

# In phiên bản thư viện và API thực tế của highway-env (kết quả: docs/api-notes.md)
.venv/bin/python scripts/inspect_env.py

# Chạy kiểm tra chất lượng mã nguồn và bộ kiểm thử
ruff check .
ruff format --check .
pytest -q
```

*Ghi chú:* Lệnh dòng lệnh (CLI) chính xác để tái tạo từng tập dữ liệu, mô hình và bảng kết quả sẽ được bổ sung tuần tự theo từng giai đoạn ngay khi module tương ứng hoàn thành.

Tạo lại bảng, CSV và biểu đồ closed-loop sau khi có split v1 và các checkpoint Phase 4 trong `$HWIL_DATA_ROOT`.

```sh
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 .venv/bin/python scripts/eval_closed_loop.py --config configs/eval_closed_loop.yaml
```

CSV từng episode và cấu hình hiệu lực được lưu trong `$HWIL_DATA_ROOT/eval/`. [Bảng closed-loop v1](results/closed_loop_v1.md)

Tạo lại báo cáo DAgger từ một thư mục dữ liệu có tập `v1`, ba checkpoint Transformer BC và CSV từng episode của Phase 5. Nếu tự chạy lại Phase 5, cập nhật `dagger.baseline_episodes` trong cấu hình thành đường dẫn CSV tương đối so với `HWIL_DATA_ROOT`. Đặt `HWIL_DAGGER_RESULTS` là thư mục xuất báo cáo.

```sh
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 .venv/bin/python scripts/run_dagger.py --config configs/dagger.yaml --results-dir "$HWIL_DAGGER_RESULTS"
```

Trên PowerShell với các biến môi trường tương ứng, chạy lệnh sau.

```powershell
$env:OPENBLAS_NUM_THREADS = '1'
$env:OMP_NUM_THREADS = '1'
.venv/Scripts/python.exe scripts/run_dagger.py --config configs/dagger.yaml --results-dir "$env:HWIL_DAGGER_RESULTS"
```

Ba vòng ghi `v1-dagger1` đến `v1-dagger3` dưới `$HWIL_DATA_ROOT/datasets/` và checkpoint dưới `$HWIL_DATA_ROOT/runs/dagger_v1/`. [Bảng, biểu đồ và seed va chạm DAgger](results/dagger_v1.md)

## Kết quả

[GIF phát lại ba tình huống thất bại và một lượt Expert](results/gifs/README.md)

Ở vòng DAgger cuối, tỷ lệ va chạm qua ba seed huấn luyện giảm từ 32,33 ± 27,65% xuống 28,33 ± 20,50% ở mật độ thường. Ở mật độ cao, tỷ lệ tăng từ 68,33 ± 19,50% lên 78,67 ± 21,22%. [EXP-09 và cấu hình tái lập](docs/EXPERIMENTS.md#exp-09--ba-vòng-dagger-và-so-sánh-ghép-cặp-với-behavior-cloning)

Các giai đoạn tiếp theo sẽ đo tỷ lệ tuân thủ lệnh ngôn ngữ và độ trễ suy luận CPU (`p50`/`p95`). Các bảng của Behavior Cloning ghi sai số waypoint, tỷ lệ va chạm, quãng đường, tốc độ, `jerk`, lệch làn và `fallback`. [Bảng open-loop v1](results/open_loop_v1.md) · [Bảng closed-loop v1](results/closed_loop_v1.md)

Tạo lại bảng phân bố nhãn chỉ dẫn v1 bằng `.venv/bin/python scripts/label_instructions.py --config configs/language.yaml` sau khi đặt `HWIL_DATA_ROOT`. [Bảng phân bố nhãn](results/language_v1_labels.md)

Phase 7B đo ADE/FDE theo lớp, mức tuân thủ và tỷ lệ va chạm trong ablation ghép cặp trên v1. [Bảng và biểu đồ](results/language_v1.md) · [Lệnh tái lập](docs/language.md#huấn-luyện-và-đánh-giá-phase-7b)

Dự án **không điền sẵn số liệu ước lượng hay số giả định**. Nhật ký chi tiết của toàn bộ các lần thử nghiệm — bao gồm cả những thí nghiệm thất bại hoặc không cải thiện kết quả — được lưu tại [`docs/EXPERIMENTS.md`](docs/EXPERIMENTS.md).

Bộ đo độ trễ CPU chạy qua `.venv/bin/python scripts/bench_latency.py` với các đường dẫn `--release` đến gói cần đo. [Hướng dẫn tạo gói và chạy phép đo v1](release/README.md)
