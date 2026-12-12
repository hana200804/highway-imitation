# Chạy thử mô hình dùng ảnh ở giai đoạn 10 trên Google Colab (EXP-24)

Notebook [`notebooks/demo_phase10_colab.ipynb`](../notebooks/demo_phase10_colab.ipynb) nạp tệp trọng số **EXP-24** trên CPU. Pixel CNN nhận 5 khung ảnh xám `160×64`, tốc độ xe và chỉ dẫn chuẩn hóa. Notebook chạy cùng kịch bản (`SCENARIO_SEED`) hai lần với lệnh đúng (`mode="correct"`) và lệnh rỗng (`mode="empty"`). Bản chạy thử v1.0 dùng dữ liệu chuyển động nằm ở [`notebooks/demo_colab.ipynb`](../notebooks/demo_colab.ipynb).

> **Phạm vi đánh giá.** Bản chạy thử chỉ minh họa cách xe tự lái trong một tình huống. Toàn bộ số liệu đánh giá chính thức (dự đoán trên dữ liệu ghi sẵn qua ba lần huấn luyện và đánh giá vòng kín trên 400 lượt mô phỏng kèm kiểm định McNemar) nằm tại [`results/language_pixels_v2.md`](../results/language_pixels_v2.md). Khả năng xử lý các cách diễn đạt tiếng Anh khác nhau đến từ **bộ phân tích dựa trên luật** (`word-canonical-v1`), không phải tổng quát hóa ngôn ngữ tự do của mạng nơ-ron.

## Chuẩn bị trước khi chạy

Chọn môi trường chạy **CPU** trong Colab và dùng tệp trọng số EXP-24 từ nguồn tin cậy. Chọn một trong ba cách sau.

1. **Tệp phát hành.** Nếu dự án cung cấp tệp trọng số, điền URL HTTPS trực tiếp vào `RELEASE_URL` hoặc đặt `HWIL_PHASE10_RELEASE_URL`. Notebook kiểm tra SHA-256 trước khi nạp và kiểm tra lại tệp lưu đệm ở mỗi lượt chạy. Mã SHA-256 đã ghim cho seed 0 là `b70db50e623297b45e72360906625cbdba1facc97e4214ecfd5309f759b928f5`. Chỉ ghi đè `RELEASE_SHA256` (`HWIL_PHASE10_RELEASE_SHA256`) bằng mã băm do dự án cung cấp qua nguồn tin cậy. URL mặc định để trống vì tệp trọng số của demo mới được chuẩn bị cục bộ.
2. **Tệp đã có.** Tải tệp lên môi trường chạy Colab rồi đặt `LOCAL_CHECKPOINT` (`HWIL_PHASE10_LOCAL_CHECKPOINT`) thành đường dẫn tuyệt đối, ví dụ `/content/best.pt`.
3. **Bản sao Drive.** Để trống `RELEASE_URL` và `LOCAL_CHECKPOINT`. Notebook dùng bản sao Google Drive theo đường dẫn mặc định dưới đây. Điều chỉnh `DRIVE_BACKUP_ROOT` và `CHECKPOINT_REL_PATH` nếu bố trí thư mục khác.

   ```text
   /content/drive/MyDrive/hwil-phase10-backup/hwil-phase10/runs/phase10-language-v2-canonical/pixels_speed_language_v2-pixels/seed0/best.pt
   ```

Tệp trọng số chứa thống kê chuẩn hóa, bộ tách từ và cấu hình `InstructionValidator`. Bản chạy thử chỉ cần tệp này và mã nguồn.

## Cách chạy trên Google Colab

Mở [`notebooks/demo_phase10_colab.ipynb`](../notebooks/demo_phase10_colab.ipynb) trên Colab CPU và chạy tuần tự 4 ô mã từ trên xuống:

1. **Ô 1 — Cấu hình (`config`):**
   - Kiểm tra `REPO_REF` (mặc định `"main"`, có thể ghi đè qua biến môi trường `HWIL_DEMO_REF` bằng tên nhánh, tag hoặc commit SHA).
   - Chọn nguồn tệp trọng số như trên. Khi tải bản phát hành, chọn phiên bản mã nguồn có `scripts/phase10_release.py`. Với nguồn Drive, có thể chỉ định `seed1/best.pt` hoặc `seed2/best.pt` để xem khác biệt giữa các seed huấn luyện.
   - Chọn `SCENARIO_SEED` (mặc định `100001`, thuộc dải đánh giá `100000–100099`, ưu tiên `LANE_LEFT`). Có thể đặt `INSTRUCTION_OVERRIDE` (mặc định `None` để giữ đúng quy tắc chọn câu lệnh khả thi từ tập giữ lại của benchmark; mọi giá trị khác `None`, kể cả chuỗi rỗng `""`, đều được truyền vào `--instruction`).
2. **Ô 2 — Chuẩn bị nguồn tệp trọng số (`mount-drive`).** Chỉ gắn Drive trong Colab khi chọn nguồn Drive. Nếu đặt `LOCAL_CHECKPOINT`, ô này xác nhận đường dẫn tuyệt đối trỏ tới tệp hiện có.
3. **Ô 3 — Đồng bộ `REPO_REF` và cài môi trường (`setup`):**
   - Clone repo (nếu chưa có), luôn chạy `git fetch --tags --prune origin` trước khi `git checkout --detach` theo `REPO_REF` để các lần chạy lại luôn nhận ref mới, và in commit hash đã phân giải.
   - Cài `uv==0.13.7`, tạo/tái sử dụng môi trường Python 3.12 (`uv venv --allow-existing --python 3.12`) và cài `-r requirements.txt -e .` theo đúng quy trình trong [`docs/colab-phase10.md`](colab-phase10.md).
   - Đặt `MPLBACKEND=Agg` và 1 luồng CPU (`OMP_NUM_THREADS=1`, `OPENBLAS_NUM_THREADS=1`, `MKL_NUM_THREADS=1`). Riêng `SDL_VIDEODRIVER=offscreen` **chỉ đặt trên Linux** (bao gồm Colab); trên Windows phải để trống `SDL_VIDEODRIVER` và `OFFSCREEN_RENDERING` theo [`docs/pixel-observation.md`](pixel-observation.md), sau đó xác nhận driver SDL không phải `dummy` (và đúng là `offscreen` trên Linux) cùng PyTorch bản CPU.
4. **Ô 4 — Chạy đối chiếu và hiển thị đầu ra (`run-demo`):**
   - Nếu đã đặt `RELEASE_URL`, tải tệp trọng số bằng `scripts/phase10_release.py` và xác minh mã băm trước khi chạy mô phỏng. Khi xảy ra lỗi, sửa cấu hình hoặc chọn nguồn khác và chạy lại từ ô 2. Chương trình mô phỏng nhận đường dẫn tệp đã chuẩn bị.
   - Gọi `notebooks/demo_phase10.py`, tái sử dụng trực tiếp `hwil.maneuver_diagnostics.trace_language_episode`, `hwil.replay_plot.SceneRecorder`, `hwil.replay_plot.render_snapshot_rgb` và `hwil.replay_plot.save_gif` để chạy cùng `SCENARIO_SEED` ở hai chế độ `correct` và `empty`.
   - Hiển thị inline ảnh động phát lại và biểu đồ chẩn đoán song song, cùng tổng thời gian chạy.

### Chuẩn bị tệp trọng số phát hành cục bộ

Đặt `HWIL_DATA_ROOT` trỏ đến kho dữ liệu dự án có thư mục `phase10-colab-d`. Chọn thư mục đầu ra mới với thư mục cha đã tồn tại bên ngoài Git, sau đó chạy trong môi trường Python của dự án.

```sh
python scripts/phase10_release.py stage --out /path/to/local-stage/exp24-seed0
```

Chương trình sao chép nguyên vẹn `best.pt` từ lần huấn luyện dùng lệnh chuẩn hóa, đối chiếu SHA-256 đã ghim và kiểm tra nạp mô hình trên CPU. Thư mục đầu ra chứa `exp24-seed0-best.pt` và `provenance.json` ghi đường dẫn nguồn, nhật ký chạy, giá trị khởi tạo ngẫu nhiên 0, vòng huấn luyện 35, phiên bản mã nguồn và mã SHA-256 của tệp trọng số cùng bản chia dữ liệu.

### Dựng video cho hồ sơ Phenikaa-X

Video dài 81 giây với phụ đề tiếng Anh. Hai đoạn mô phỏng cho thấy lượt đổi làn trái ở kịch bản `100001` và lượt tăng tốc thất bại ở kịch bản `100003`. Bảng so sánh lấy số liệu từ [`results/language_pixels_v2.csv`](../results/language_pixels_v2.csv) và phần giới hạn dùng [báo cáo chẩn đoán EXP-24](exp24-maneuver-diagnostics.md).

Ví dụ trên Windows PowerShell với FFmpeg và FFprobe trong `PATH`. Đặt `$DemoDir` thành thư mục đầu ra cục bộ và `$Checkpoint` thành đường dẫn tới tệp trọng số đã chuẩn bị ở trên. Lệnh dựng tạo cả MP4 có phụ đề gắn sẵn và tệp SRT. Chương trình lồng tiếng dùng giọng tiếng Anh Microsoft Zira có sẵn trên máy Windows.

```powershell
Remove-Item Env:SDL_VIDEODRIVER, Env:OFFSCREEN_RENDERING -ErrorAction SilentlyContinue
$env:MPLBACKEND = "Agg"
$Visuals = Join-Path $DemoDir "phenikaa-x-visuals.mp4"
python -m notebooks.render_phenikaa_demo --checkpoint $Checkpoint --out $Visuals
.\notebooks\narrate_phenikaa_demo.ps1 -Video $Visuals -Out (Join-Path $DemoDir "phenikaa-x-portfolio-EXP24.mp4")
```

### Chạy lại cục bộ (tùy chọn)

Nếu đã có mã nguồn và tệp `best.pt` trên máy (đã cài `.venv`), có thể chạy trực tiếp chương trình bằng Python trong `.venv`. Theo [`docs/pixel-observation.md`](pixel-observation.md), **chỉ đặt `SDL_VIDEODRIVER=offscreen` trên Linux không có màn hình**; trên Windows để trống biến này (vì bản SDL trên Windows trả lỗi `offscreen not available`):

**Trên Linux / WSL2 headless:**

```bash
SDL_VIDEODRIVER=offscreen MPLBACKEND=Agg \
  .venv/bin/python notebooks/demo_phase10.py \
  --checkpoint /path/to/best.pt \
  --seed 100001 \
  --out-dir /tmp/hwil-phase10-demo
```

**Trên Windows PowerShell (không đặt `SDL_VIDEODRIVER`):**

```powershell
$env:MPLBACKEND = "Agg"
Remove-Item Env:SDL_VIDEODRIVER, Env:OFFSCREEN_RENDERING -ErrorAction SilentlyContinue
.venv\Scripts\python.exe notebooks/demo_phase10.py `
  --checkpoint C:\path\to\best.pt `
  --seed 100001 `
  --out-dir C:\tmp\hwil-phase10-demo
```

## Kết quả hiển thị

Mọi đầu ra đều đặt **lệnh đúng** (cột trái) cạnh **lệnh rỗng** (cột phải) trên cùng tình huống mô phỏng:

| Đầu ra | Tệp / Vị trí | Nội dung |
|---|---|---|
| Thông tin mã nguồn, tệp trọng số và bộ phân tích lệnh | Đầu ra văn bản ô 4 | Mã phiên bản thực tế (`repo_commit`, `dirty`), đường dẫn & dung lượng tệp `best.pt`, SHA-256, `training_seed`, `best_epoch`, phiên bản bộ tách từ (`word-canonical-v1`), ví dụ chuẩn hóa các cách diễn đạt theo quy tắc và từ chối câu ngoài từ vựng (`"Teleport now"` → `OUT_OF_VOCAB`). |
| GIF phát lại song song | `side_by_side_replay.gif` | Góc nhìn từ trên xuống đồng bộ ở 5 Hz vẽ qua `hwil.replay_plot.render_snapshot_rgb`: làn đường `L0–L3`, xe lân cận (tô đỏ theo trạng thái va chạm sau bước), xe chủ (kèm khung nét đứt tại vị trí va chạm nếu crash), waypoint dự đoán chiếu ra hệ tọa độ đường, nhãn `SafetyLayer` và kết quả cuối. |
| Biểu đồ chẩn đoán song song | `side_by_side_diagnostics.png` | 3 hàng × 2 cột: (1) các điểm dự đoán trong hệ tọa độ xe (`+x` tiến, `+y` sang phải) tại bước phát lệnh và một bước giữa cửa sổ phản hồi; (2) lý do kích hoạt phanh dự phòng của `SafetyLayer` ở từng bước `1..30`; (3) quỹ đạo tọa độ ngang/làn và tốc độ xe kèm kết quả cuối. |
| Bảng kết quả cuối và bảng từng bước | Đầu ra văn bản ô 4 | Bảng tổng hợp song song (`followed`, `crashed`, số bước sống sót, số lần đổi làn, bước ngoài đường, quãng đường, tốc độ cuối, làn cuối, tổng số fallback/kiểm tra và số lần fallback theo từng mã lý do) cùng bảng từng bước `1..30` (mã `SafetyLayer`, tốc độ, làn và `wp_y10`). |
| Tóm tắt máy đọc được | `summary.json` | `repo_commit`, `repo_dirty`, `checkpoint`, `checkpoint_metadata`, `env_seed`, `instruction_override`, `gif_frames` và hai khối `correct` / `empty` (mỗi khối gồm `requested_text`, `requested_instruction`, `canonical_decoded`, `followed`, `crashed`, `fallback_count`, `safety_checks`, `fallback_reasons`). |

## Giới hạn cần nắm rõ

1. **Một kịch bản đơn lẻ không thay thế số liệu benchmark:** Một seed chạy đẹp (hoặc chạy lỗi) không đại diện cho hiệu năng toàn cục. Số liệu chuẩn trên 100 kịch bản ghép cặp mật độ `normal` với `seed 0` được ghi đầy đủ trong [`results/language_pixels_v2.md`](../results/language_pixels_v2.md): lệnh đúng hoàn tất **32/80 thao tác (40,00%)**, so với **21/80 (26,25%)** với lệnh rỗng (`p = 0,0009765625`, McNemar hai phía) và **19/80 (23,75%)** với lệnh ngẫu nhiên (`p = 0,000244140625`).
2. **Sự chênh lệch giữa các lớp thao tác và giữa các seed huấn luyện:**
   - Với `seed 0`, `LANE_LEFT` đạt 12/15 (80%) so với 1/15 (6,67%) của lệnh rỗng — đây là lý do seed mặc định `100001` minh họa sự khác biệt rõ nhất.
   - `SLOW_DOWN` đạt 20/20 ở cả lệnh đúng lẫn lệnh rỗng vì tốc độ khởi đầu 25 m/s cao hơn tốc độ trung bình tập train và các bước phanh dự phòng `-2 m/s²` đều kéo tốc độ giảm quá ngưỡng `1 m/s`.
   - `LANE_RIGHT` đạt **0/20** trên `seed 0` (nhưng đạt 9/20 trên `seed 1` và 18/20 trên `seed 2`), còn `SPEED_UP` đạt **0/25** trên cả ba seed (`0/75`). Xem phân tích từng bước tại [`docs/exp24-maneuver-diagnostics.md`](exp24-maneuver-diagnostics.md) và thử nghiệm tăng trọng số lấy mẫu tại [`docs/maneuver-ablation.md`](maneuver-ablation.md).
3. **Tổng quát hóa cách diễn đạt nằm ở bộ phân tích dựa trên luật:** `WordTokenizer` (`word-canonical-v1`) dùng tập luật regex cố định trong `src/hwil/language.py` để quy các câu lệnh hợp lệ về một câu đại diện duy nhất lấy từ tập train trước khi mã hóa thành token ID. Mạng CNN chỉ học điều khiển theo 5 lớp lệnh chuẩn hóa (cộng trạng thái rỗng từ `instruction_dropout = 0,1`), không xử lý câu lệnh tự do ngoài luật.
4. **Can thiệp thường xuyên của `SafetyLayer`:** Trong lượt đo chính thức EXP-24, `SafetyLayer` từ chối 559/2.394 dự đoán của lệnh đúng và 452/2.398 dự đoán của lệnh rỗng (toàn bộ là `INFEASIBLE_ACCEL`). Demo hiển thị trực tiếp các bước fallback này thay vì ẩn đi.
5. **Phạm vi mô phỏng:** Hệ thống vận hành trên ảnh xám tổng hợp `160×64` của `highway-env` và dữ liệu chuyên gia IDM/MOBIL, không phải hệ VLA dùng camera hay cảm biến xe thật.
