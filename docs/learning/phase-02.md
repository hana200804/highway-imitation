# Phase 2 — Thu thập dữ liệu chuyên gia IDM/MOBIL, định dạng NPZ và quản lý phiên bản `v1`

Tài liệu này giúp bạn nắm vững toàn bộ những gì đã xây dựng ở **Phase 2** trên nhánh `feat/02-data` — từ quy trình thu thập quỹ đạo chuyên gia quy tắc `IDM`/`MOBIL`, thiết kế lược đồ mảng nhị phân `.npz` kèm `metadata.json`, cách chống rò rỉ dữ liệu ngay ở tầng `seed` môi trường, lý do đánh đổi của từng lựa chọn kỹ thuật, các sự cố thực tế đã phát hiện và khắc phục (bản thử nghiệm 8 giây, lỗi đồng hồ dấu phẩy động ở mốc 30 giây, giới hạn 0 va chạm), cho tới 5 câu hỏi phỏng vấn thực chiến dùng số liệu thật của tập dữ liệu `v1`.

---

## 1. Đã xây dựng gì ở Phase 2?

Ở giai đoạn thứ hai, dự án xây dựng đường ống thu thập, kiểm định chất lượng và đóng gói tập dữ liệu chuyên gia có gắn phiên bản (**versioned expert dataset pipeline**):

- **Module thu thập dữ liệu chuyên gia và đóng gói phiên bản:**
  - [`src/hwil/data.py`](../../src/hwil/data.py): cài đặt trọn vẹn quy trình thu thập mức bước chính sách (`policy_frequency = 5 Hz`, `dt = 0,2 s`), bao gồm:
    - Hằng số `EVAL_SEED_START = 100_000` và hàm `collection_seeds(start, count)` khoá cứng ranh giới không gian `seed` giữa dữ liệu thu thập và tập đánh giá closed-loop.
    - Hàm `load_data_config(path)` nạp cấu hình thu thập kế thừa từ cấu hình gốc qua khoá `extends`.
    - Hàm `install_idm_ego(env)` (chuyển từ script khảo sát Phase 1 vào thư viện cốt lõi để dùng chung) thay xe `ego` bằng `IDMVehicle` ngay sau `reset(seed=...)`.
    - Hàm `collect_episode(config, seed)` chạy một tập mô phỏng tất định với bộ giới hạn bước nguyên `gym.wrappers.TimeLimit`, ghi nhận 11 mảng trạng thái/hành động/cờ ở hệ toạ độ thế giới (*world frame*).
    - Các hàm kiểm tra loại bỏ tập lỗi (`_drop_reason`), chạy song song đa tiến trình (`_collect_rollouts` qua `ProcessPoolExecutor`), tổng hợp thống kê (`_summarize`) và xuất bản nguyên tử tập dữ liệu qua thư mục tạm (`collect_dataset`).
  - [`src/hwil/config.py`](../../src/hwil/config.py): tách hàm dùng chung `git_provenance(repo_dir)` để cả bước lưu cấu hình huấn luyện (`save_run_config`) lẫn bước đóng gói `metadata.json` của dataset đều ghi nhận chính xác mã `commit` và cờ `dirty`.
- **Điểm vào dòng lệnh (CLI) và cấu hình thu thập `v1`:**
  - [`scripts/collect_expert.py`](../../scripts/collect_expert.py): CLI nhận `--config`, nạp cấu hình, gọi `collect_dataset()` ghi vào `$HWIL_DATA_ROOT/datasets/<version>/` và in tóm tắt JSON (số tập, thống kê động học, thời gian thực thi).
  - [`scripts/inspect_env.py`](../../scripts/inspect_env.py): cập nhật để tái sử dụng `install_idm_ego` trực tiếp từ `hwil.data`, tránh trùng lặp logic gắn chuyên gia.
  - [`configs/data_v1.yaml`](../../configs/data_v1.yaml): cấu hình chính thức của phiên bản `v1` kế thừa `base.yaml` (`duration: 30`, `offroad_terminal: true`, `seed_start: 0`, `episodes: 264`, `neighbors: 8`, `min_frames: 15`, `workers: 4`).
- **Kiểm thử tự động (`pytest`):**
  - [`tests/test_data.py`](../../tests/test_data.py): bổ sung **5 bài kiểm thử mới** (nâng tổng số kiểm thử toàn repo lên **12 bài**), kiểm chứng lược đồ kiểu dữ liệu/kích thước/sắp xếp khoảng cách/mặt nạ đệm (`test_episode_schema`), tính tất định tuyệt đối theo `seed` (`test_episode_is_deterministic`), kết thúc đúng bước `150` ở `t = 30,0 s` (`test_episode_ends_at_exact_policy_horizon`), chặn tràn `seed` sang vùng đánh giá (`test_collection_seeds_reject_eval_overlap`) và luồng loại bỏ + ghi log tập gặp tai nạn (`test_dataset_keeps_valid_episode_and_logs_crash`).
- **Đặc tả định dạng, bảng thống kê thực nghiệm và nhật ký thí nghiệm:**
  - [`docs/data-format.md`](../data-format.md): tài liệu quy ước chi tiết 11 mảng trong mỗi tệp `.npz`, đơn vị vật lý, quy tắc đệm và thứ tự lý do loại bỏ.
  - [`results/data_v1_stats.md`](../../results/data_v1_stats.md): bảng thống kê đo thực tế trên **264 episode** (`39.600` khung hình) của tập `v1`.
  - [`docs/EXPERIMENTS.md`](../EXPERIMENTS.md): ghi nhận trung thực cả bản chạy thử 8 giây đã bị thay thế (`EXP-01`) lẫn lần thu thập bản chính thức 30 giây (`EXP-02`).

---

## 2. Các khái niệm cốt lõi (giải thích cho người mới)

### 2.1. Dữ liệu chuyên gia (*Expert Demonstrations*) trong Imitation Learning

Khác với Học tăng cường (*Reinforcement Learning* — tự thử sai hàng triệu bước dựa trên hàm điểm thưởng `reward`), **Imitation Learning (Học bắt chước)** biến bài toán điều khiển liên tục thành bài toán học có giám sát từ các quỹ đạo mẫu (**demonstrations**) của một chuyên gia:

$$\mathcal{D} = \left\{ \tau^{(i)} \right\}_{i=1}^{E}, \quad \tau^{(i)} = \left( s_1^{(i)}, a_1^{(i)}, s_2^{(i)}, a_2^{(i)}, \dots, s_T^{(i)}, a_T^{(i)} \right)$$

Trong dự án này, chuyên gia là xe `IDMVehicle` (kết hợp điều khiển dọc **IDM** và quyết định đổi làn **MOBIL**). Trần hiệu năng của mô hình học bắt chước phụ thuộc trực tiếp vào độ sạch và độ phủ của $\mathcal{D}$:
- Nếu giữ lại một tập mà chính chuyên gia bị kẹt và đâm xe, mạng nơ-ron sẽ học luôn hành vi lao vào vật cản! Vì vậy hàm `_drop_reason()` ([`src/hwil/data.py`](../../src/hwil/data.py#L129-L140)) kiểm tra tuần tự 4 điều kiện loại bỏ trước khi lưu:
  1. `crashed`: có bất kỳ khung nào xe `ego` va chạm (`arrays["crashed"].any()`).
  2. `off_road`: có bất kỳ khung nào xe rời khỏi mặt đường hợp lệ (`arrays["off_road"].any()`, đồng bộ với `offroad_terminal: true`).
  3. `too_short`: tổng số khung nhỏ hơn `min_frames = 15` (không đủ ghép một cửa sổ gồm $K=5$ khung lịch sử + $N=10$ bước tương lai).
  4. `nonfinite`: xuất hiện `NaN` hoặc `±Inf` trong thời gian, trạng thái `ego`, lệnh điều khiển hoặc các xe lân cận.

### 2.2. Đồng bộ thời gian: `t`, `step`, `dt = 0,2 s` và số cửa sổ trượt

Trong mỗi tệp `.npz`, trục thời gian được ghi bởi hai mảng song song có độ dài $T = 150$ (với thời lượng `duration = 30` giây):

```mermaid
flowchart LR
    R["reset(seed)\nt = 0,0 s (chưa ghi hàng)"] -->|"3 bước vật lý (15 Hz)"| F1["step = 1\nt = 0,2 s (hàng 0)"]
    F1 -->|"3 bước vật lý (15 Hz)"| F2["step = 2\nt = 0,4 s (hàng 1)"]
    F2 -.->|"dt = 0,2 s"| F150["step = 150\nt = 30,0 s (hàng 149)"]
```

- **`step` (`int32`, giá trị `1..150`):** chỉ số bước ra quyết định của chính sách (*policy step*), đánh số từ `1` ngay sau lần gọi `rollout.step(idle)` đầu tiên.
- **`t` (`float64`, đơn vị giây):** thời gian vật lý thực sự trôi qua kể từ lúc `reset`, tính trực tiếp bằng phép chia số nguyên bước vật lý `env.steps / sim_hz` ([`src/hwil/data.py`](../../src/hwil/data.py#L91)). Do mỗi bước chính sách ở `5 Hz` chạy ngầm `15 / 5 = 3` bước vật lý ở `15 Hz`, `env.steps` tăng lần lượt `3, 6, 9, ..., 450`, tạo ra dãy `t = [0.2, 0.4, 0.6, ..., 30.0]` cách đều nhau đúng **`dt = 0,2 s`**.
- **Từ số khung sang số mẫu huấn luyện (cửa sổ trượt):** Ở Phase 3, mỗi mẫu học cần $K = 5$ khung quá khứ/hiện tại (chỉ số $i - 4 \dots i$) để dự đoán $N = 10$ vị trí tương lai (chỉ số $i + 1 \dots i + 10$). Tổng bề rộng một cửa sổ là $K + N = 15$ khung liên tiếp (`min_frames: 15`). Trên một episode dài $T = 150$ khung, số cửa sổ hợp lệ là:
  $$W = T - (K + N) + 1 = 150 - 15 + 1 = 136\text{ cửa sổ/episode}$$
  Nhân với `264` episode giữ lại, toàn tập `v1` cung cấp đúng **$264 \times 136 = 35.904$ cửa sổ** trước khi chia tập `train/val/test`.

### 2.3. Trạng thái `ego` vs lệnh cơ cấu chấp hành `expert_action` — vì sao lưu cả hai?

Tại cuối mỗi nhịp `0,2 s`, `collect_episode` lưu tách biệt cả trạng thái động học lẫn lệnh điều khiển cấp thấp của chuyên gia:

1. **`ego` (`float32`, shape `(T, 6)`):** gồm `[x, y, heading, speed, vx, vy]`:
   - `x, y` (m): tọa độ tâm xe trên mặt đường.
   - `heading` (rad): góc hướng mũi xe $\psi$.
   - `speed` (m/s): tốc độ vô hướng dọc theo thân xe.
   - `vx, vy` (m/s): vận tốc chiếu lên hai trục thế giới (`Vehicle.velocity`).
   - Ngoài ra còn có `ego_lane_index` (`int32`, shape `(T,)`): chỉ số làn gần nhất (`0, 1, 2, 3` trên cao tốc 4 làn).
2. **`expert_action` (`float32`, shape `(T, 2)`):** gồm `[acceleration, steering]` tính bằng $\text{m/s}^2$ và $\text{rad}$, đọc từ `expert.action` ([`src/hwil/data.py`](../../src/hwil/data.py#L95)). Trong `Vehicle.step()` của `highway-env`, trước khi tích phân mô hình xe đạp (*kinematic bicycle model*), xe gọi `self.clip_actions()` để kẹp lệnh vào giới hạn vật lý, nên giá trị lưu lại chính là **lệnh cơ cấu chấp hành thực tế đã tác động ở bước vật lý thứ 3** của nhịp đó.

**Câu hỏi cốt lõi: Ở Phase 4 mô hình dự đoán `waypoint` (lấy nhãn từ vị trí `x, y` tương lai của `ego`), tại sao vẫn tốn công lưu `expert_action`?**
- **Hiệu chỉnh bộ điều khiển & tầng an toàn (Phase 5):** Biết miền giá trị thực tế của chuyên gia trên `v1` — gia tốc trong đoạn **`[-6,000, 2,486] m/s²`** (phanh khẩn cấp tối đa `-6 m/s²`, tăng tốc êm `~2,49 m/s²`) và góc lái trong đoạn **`[-0,586, 0,762] rad`** — giúp ta đặt ngưỡng kẹp (*clipping limits*) và điều kiện kiểm tra khả thi vật lý cho `pure-pursuit`/`PID` cùng `safety layer` dựa trên số đo thật thay vì đoán mò.
- **Gán nhãn hành vi ngôn ngữ & chẩn đoán lỗi (Phase 7 & 8):** Mảng `acceleration` kết hợp `ego_lane_index` giúp phân biệt rõ khi nào chuyên gia chủ động phanh/tăng tốc (`SLOW_DOWN` / `SPEED_UP`) so với trôi đều (`KEEP_LANE`), cũng như đối chiếu trực tiếp đầu ra của bộ điều khiển với lệnh gốc của `IDM`/`MOBIL`.
- **Không phải thu thập lại khi thử nghiệm mở rộng:** Nếu muốn so sánh mô hình dự đoán `waypoint` với một baseline dự đoán trực tiếp `(accel, steering)` (*direct action cloning*), dữ liệu đã có sẵn 100%.

### 2.4. Hệ toạ độ thế giới (*World Frame*)

Mọi đại lượng hình học trong tệp `.npz` (`ego` và `neighbors`) đều được ghi trong **hệ toạ độ thế giới cố định với mặt đường**:
- Trục $X$ hướng dọc theo chiều lưu thông của đường cao tốc `highway-v0` ($x$ tăng dần hàng trăm mét theo thời gian: trong 30 giây ở vận tốc trung bình `21,961 m/s`, xe đi được khoảng `659 m`).
- Trục $Y$ hướng ngang vuông góc qua 4 làn xe (tâm các làn `0, 1, 2, 3` lần lượt nằm quanh $y = 0, 4, 8, 12\text{ m}$).
- Góc `heading` = `0 rad` khi mũi xe song song hoàn toàn với trục $X$.

Lưu ý: mạng nơ-ron sẽ **không** học trực tiếp trên tọa độ thế giới thô này (vì $x = 100\text{ m}$ hay $x = 600\text{ m}$ đều có tình huống lái như nhau), mà Phase 3 sẽ biến đổi từng cửa sổ về **hệ quy chiếu gắn với xe chủ thể (`ego frame`)** tại thời điểm hiện tại.

### 2.5. Đệm (*Padding*) và mặt nạ (`neighbor_mask`) cho số lượng xe thay đổi

Trên đường mô phỏng, số lượng xe xung quanh có thể thay đổi tuỳ cấu hình hoặc kịch bản (ví dụ bài kiểm thử dùng 2 xe, hoặc kịch bản đường vắng chỉ có 3 xe quanh `ego`), nhưng tensor đưa vào `DataLoader` và mạng nơ-ron bắt buộc phải có kích thước cố định.

Dự án giải quyết bằng cặp mảng đi đôi ([`src/hwil/data.py`](../../src/hwil/data.py#L97-L105)):
- **`neighbors` (`float32`, shape `(T, M, 5)` với `M = 8`):** chứa tối đa `8` xe khác gần tâm `ego` nhất theo khoảng cách Euclid, mỗi xe gồm 5 đặc trưng `[x, y, heading, vx, vy]`. Nếu tại khung $t$ chỉ có $k < M$ xe trên đường, các hàng từ $k$ đến $M - 1$ được điền toàn số **`0.0`**.
- **`neighbor_mask` (`bool`, shape `(T, M)`):** mang giá trị `True` tại các hàng `[0 .. k-1]` có xe thật và `False` tại các hàng `[k .. M-1]` là ô đệm.

**Vì sao không chỉ điền `0.0` mà phải có `neighbor_mask` riêng?**
Nếu không có mặt nạ boolean, một hàng toàn số `0.0` sẽ bị hiểu nhầm là *"có một chiếc xe đang đứng yên tại gốc tọa độ $(0, 0)$"*! Khi chuyển sang `ego frame` ở Phase 3, tọa độ $(0, 0)$ của ô đệm lại biến thành vị trí lệch $(-x_{\text{ego}}, -y_{\text{ego}})$ giả tạo, làm sai lệch trung bình/độ lệch chuẩn lúc chuẩn hóa và làm nhiễu cơ chế *attention* của Transformer. Có `neighbor_mask`, bước chuẩn hóa chỉ tính trên các hàng `True` và mạng Transformer sẽ che (*mask out*) hoàn toàn các hàng `False`.

### 2.6. Định dạng `.npz` + `metadata.json` và quản lý phiên bản dữ liệu (*Versioning*)

Tập dữ liệu `v1` nằm tại `$HWIL_DATA_ROOT/datasets/v1/` gồm hai thành phần bổ trợ nhau:

1. **Các tệp mảng nhị phân nén `episode_<seed 6 chữ số>.npz`** (ví dụ `episode_000000.npz` đến `episode_000263.npz`):
   - Tạo bằng `np.savez_compressed`, giúp toàn bộ **264 tệp** (tổng cộng `39.600` khung × 11 mảng) chỉ chiếm **`4,80 MiB`** trên đĩa (~`19,1 KiB`/episode).
   - Khi đọc luôn bật **`allow_pickle=False`** để đảm bảo tệp chỉ chứa mảng số nguyên thủy thuần túy của NumPy, loại bỏ rủi ro thực thi mã bất kỳ của định dạng `pickle` và đảm bảo tương thích lâu dài giữa các phiên bản Python.
2. **Tệp danh mục trung tâm `metadata.json`** (~`462,9 KiB`):
   - Ghi nhận siêu dữ liệu cấp tập dữ liệu: `version` (`"v1"`), thời điểm tạo UTC, `git` (`commit` + `dirty`), bản chụp `config` đầy đủ sau khi gộp `base.yaml`, `seed_range` (`0..264`), `eval_seed_start` (`100000`), `counts` (`collected`, `kept`, `dropped`, `dropped_by_reason`), `stats` tổng hợp, `wall_clock_seconds`, và danh sách chi tiết từng `episode` (nếu một tập bị loại, bản ghi vẫn xuất hiện trong `episodes` với `drop_reason` cụ thể và `file: null` để kiểm toán minh bạch).
   - Ghi với `allow_nan=False` ([`src/hwil/data.py`](../../src/hwil/data.py#L242)) để đảm bảo JSON chuẩn tuyệt đối, không lọt giá trị `NaN`/`Infinity` phi chuẩn.

**Ba nguyên tắc quản lý phiên bản (*Dataset Versioning*) trong `collect_dataset`:**
- **Bất biến (*Immutability*):** Nếu `$HWIL_DATA_ROOT/datasets/v1` đã tồn tại, hàm lập tức ném `FileExistsError` thay vì âm thầm ghi đè hay trộn lẫn tệp cũ với tệp mới.
- **Xuất bản nguyên tử (*Atomic publish*):** Quá trình chạy mất gần 10 phút; mọi tệp `.npz` và `metadata.json` được ghi vào một thư mục tạm ẩn cùng cấp `.v1-<ngẫu_nhiên>/` (`TemporaryDirectory`), chỉ khi **tất cả** 264 tập hoàn tất mới thực hiện một lệnh đổi tên thư mục duy nhất `staging_dir.rename(dataset_dir)` ([`src/hwil/data.py`](../../src/hwil/data.py#L196-L244)). Nếu mất điện hay nhấn `Ctrl+C` ở phút thứ 5, thư mục tạm tự dọn sạch, không bao giờ để lại một dataset `v1` hỏng một nửa.
- **Chuẩn bị cho vòng lặp DAgger:** Ở Phase 6, mỗi vòng thu thập tương tác sẽ xuất ra phiên bản độc lập (`v1-dagger1`, `v1-dagger2`...) kèm khóa `data_version` lưu thẳng vào checkpoint mô hình để truy vết chính xác mô hình nào học từ tập dữ liệu nào.

### 2.7. Tách `seed` dữ liệu (`< 100.000`) và `seed` đánh giá (`>= 100.000`): Chống rò rỉ ở mức môi trường

Trong Học máy truyền thống, mọi người quen với chống rò rỉ (*data leakage*) bằng cách tách tệp ảnh/văn bản thành `train/val/test`. Nhưng trong mô phỏng lái tự hành có thêm một tầng rò rỉ tinh vi hơn: **rò rỉ kịch bản môi trường (*environment-level seed leakage*)**.

Trong `highway-v0`, con số `seed` truyền vào `reset(seed=...)` quyết định hoàn toàn:
- Làn xuất phát và vận tốc đầu của xe `ego`.
- Vị trí ban đầu, làn đường và các tham số hành vi của toàn bộ 49 phương tiện xung quanh.

Nếu bạn thu thập dữ liệu chuyên gia (ở Phase 2 hoặc thu thập bổ sung DAgger ở Phase 6) trên `seed = 0..500`, rồi ở Phase 5 lại đem mô hình đi chấm điểm closed-loop trên `seed = 0..99`, mô hình đang chạy lại trên **đúng những bố cục xe cộ mà nó đã nhìn thấy quỹ đạo lời giải trong tập huấn luyện**!

Để chặn triệt để lỗi này ngay từ gốc thay vì dựa vào trí nhớ của lập trình viên, [`src/hwil/data.py`](../../src/hwil/data.py#L22-L45) đặt hằng số `EVAL_SEED_START = 100_000` và kiểm tra bắt buộc trong `collection_seeds()`:
- **Không gian thu thập dữ liệu (`[0, 100.000)`):** dành cho `v1` (`0..263`) và mọi tập mở rộng/DAgger về sau.
- **Không gian đánh giá closed-loop (`[100.000, ∞)`):** dành riêng cho các bài thi độc lập ở Phase 5, 6, 7. Bất kỳ lệnh thu thập dữ liệu nào chạm tới mốc `100.000` đều bị chặn ngay lập tức bằng `ValueError`.

---

## 3. Lựa chọn thiết kế và so sánh với các phương án thay thế

### 3.1. Tệp `.npz` nén theo từng `episode` vs Một tệp lớn / `Parquet` / `HDF5`

| Phương án | Ưu điểm | Nhược điểm trong bối cảnh dự án | Quyết định |
|---|---|---|---|
| **Một tệp `.npz` / `.npy` khổng lồ duy nhất** | Chỉ mở 1 file khi nạp toàn bộ tập | Phải gom toàn bộ 264 tập vào RAM hoặc nối mảng lớn có độ dài $T$ khác nhau (cần mảng chỉ số offset); muốn kiểm tra lẻ 1 episode hay chia tập theo `episode` kém trực quan. | Loại — kém linh hoạt khi độ dài $T$ biến thiên ở DAgger (khi có tập dừng sớm). |
| **`Parquet` (`pyarrow` / `polars`)** | Chuẩn công nghiệp cho dữ liệu dạng bảng phẳng, nén cột tốt | Dữ liệu của ta chứa tensor 3 chiều `neighbors (T, 8, 5)`; ép sang bảng phẳng phải tách thành 40 cột `neighbor_0_x...` hoặc lưu cột mảng lồng nhau rất cồng kềnh, thêm phụ thuộc nặng (`pyarrow` hàng chục MB). | Loại — không tự nhiên cho tensor nhiều chiều kích thước nhỏ-vừa. |
| **`HDF5` (`h5py`)** | Hỗ trợ đọc lát cắt (*slicing*) trên tập hàng chục GB không vừa RAM | Thêm phụ thuộc C nhị phân (`libhdf5`); dễ gặp lỗi khoá tệp (*file locking*) hoặc hỏng tệp khi nhiều tiến trình `ProcessPoolExecutor` cùng truy cập; dư thừa khi cả tập `v1` chỉ nặng `4,80 MiB`. | Loại — *over-engineering* cho quy mô CPU cục bộ. |
| **Một tệp `.npz` nén mỗi `episode` + `metadata.json`** | Có sẵn trong `numpy`, không thêm thư viện ngoài; mỗi episode độc lập 1-1 với 1 tệp (`~19,1 KiB`), cực dễ chia `train/val/test` theo danh sách tệp ở Phase 3 mà không thể lẫn khung hình; an toàn với `allow_pickle=False`. | Mở 264 tệp nhỏ lúc khởi tạo Dataset (trên SSD Linux chỉ mất vài chục mili-giây). | **Chọn** — đơn giản, minh bạch, cô lập ranh giới `episode` ngay trên hệ thống tệp. |

### 3.2. Sắp xếp xe lân cận theo khoảng cách Euclid tăng dần vs Theo ô làn cố định

Khi chọn các xe xung quanh đưa vào `neighbors`, có hai cách biểu diễn phổ biến trong tự hành:

1. **Theo ô làn cố định (*Lane-slot representation* — ví dụ 8 ô cố định: xe ngay trước và ngay sau trên từng làn trong 4 làn):**
   - *Nhược điểm:* Nếu trên cùng một làn có **2 xe đi sát nhau** ngay phía trước `ego` (tình huống dồn toa phanh gấp quan trọng nhất!), ô "xe trước cùng làn" chỉ giữ được 1 xe và làm **mất hoàn toàn xe thứ hai**, trong khi làn xa bên kia không có xe nào lại để trống lãng phí. Ngoài ra lúc một xe đang chuyển làn nằm đè vạch giữa hai làn, việc gán cứng vào một ô làn gây nhảy bậc gián đoạn (*discontinuity*).
2. **Sắp xếp theo khoảng cách Euclid tăng dần (`dist(expert.position, vehicle.position)`)** ([`src/hwil/data.py`](../../src/hwil/data.py#L97-L100)):
   - *Ưu điểm:* Luôn giữ trọn $M$ phương tiện có nguy cơ tương tác vật lý gần `ego` nhất bất kể chúng phân bố dồn cục ở làn nào hay đang lửng lơ đổi làn. Khi hai xe cách đều nhau, Python `sorted()` là thuật toán sắp xếp ổn định (*Timsort*) nên bảo toàn thứ tự tất định trong `env.road.vehicles`.
   - *Đánh đổi cần biết:* Thứ tự chỉ số hàng của một chiếc xe cụ thể có thể đổi chỗ giữa khung $t$ và $t+1$ khi xe này vượt qua xe kia (*slot permutation*). Kiến trúc `Causal Transformer` hoặc lớp gộp đặc trưng ở các phase sau xử lý tốt tập vector có kèm tọa độ `(x, y, vx, vy)` liên tục này.

### 3.3. Vì sao chọn `M = 8` xe lân cận?

- Trong [`configs/base.yaml`](../../configs/base.yaml) ở Phase 1, cấu hình quan sát mặc định của `highway-env` chỉ đặt `vehicles_count: 5` (tức `ego` + **4** xe lân cận). Trên đường cao tốc **4 làn**, 4 xe lân cận là quá chật: chỉ cần mỗi làn có 1 xe ngang hông hoặc phía trước là hết sạch chỗ, làm mù hoàn toàn xe đang lao nhanh từ phía sau ở làn kế bên (yếu tố sống còn để học quy tắc an toàn MOBIL khi chuyển làn!).
- Ngược lại, nếu lưu toàn bộ `49` xe còn lại (`vehicles_count: 50` trên đường), phần lớn các xe ở cách xa `200–400 m` không hề ảnh hưởng tới quỹ đạo `2,0 s` tới của `ego`, chỉ làm phình kích thước đầu vào gấp 6 lần và gây nhiễu cho mô hình nhỏ chạy trên CPU.
- Chọn **`M = 8`** đủ bao phủ trọn vẹn vòng vây 2 chiều quanh `ego` trên cả 4 làn (trước + sau ở làn hiện tại và các làn kề), giữ dung lượng gọn nhẹ. Kiểm tra thực tế trên toàn bộ `39.600` khung của `v1`, cả 8 ô đều có xe thật (`neighbor_mask` đạt `8/8` ở mọi khung do đường có 50 xe), trong khi cơ chế đệm + mặt nạ vẫn sẵn sàng cho các kịch bản thưa xe.

### 3.4. Lưu toạ độ `world frame` trên đĩa thay vì biến đổi sẵn sang `ego frame`

Tại sao không chuyển hết sang hệ quy chiếu gắn với xe `ego` ngay trong `collect_episode` trước khi lưu `.npz`?

Bởi vì mỗi mẫu huấn luyện dùng **cửa sổ trượt $K = 5$ quá khứ và $N = 10$ tương lai quy chiếu về gốc tọa độ của `ego` tại thời điểm neo hiện tại $t_0$**!
- Cùng một trạng thái vật lý tại $t = 2,0\text{ s}$:
  - Khi làm điểm hiện tại của cửa sổ neo ở $t_0 = 2,0\text{ s}$, gốc tọa độ là vị trí/góc hướng của `ego` lúc $2,0\text{ s}$.
  - Khi làm khung lịch sử thứ 3 của cửa sổ neo ở $t_0 = 2,4\text{ s}$, nó phải được xoay và tịnh tiến theo vị trí/góc hướng của `ego` lúc **$2,4\text{ s}$**!
  - Khi làm `waypoint` nhãn tương lai của cửa sổ neo ở $t_0 = 1,0\text{ s}$, nó lại phải chiếu vào hệ trục của `ego` lúc **$1,0\text{ s}$**!
- Nếu biến đổi cứng từng khung theo chính `ego` của khung đó ngay lúc thu thập, bạn sẽ làm mất quỹ đạo chuyển động tương đối giữa các bước thời gian. Lưu **`world frame` một lần duy nhất** trên đĩa là biểu diễn gốc không mất thông tin (*lossless canonical representation*): từ đó Phase 3 có thể chiếu bất kỳ cửa sổ $(K, N)$ nào về đúng khung neo $t_0$, dễ dàng đổi $K$ hoặc $N$ trong cấu hình mà không bao giờ phải chạy lại mô phỏng 10 phút.

### 3.5. Đa tiến trình `ProcessPoolExecutor` (`workers = 4`) và tính tất định theo `seed`

Mô phỏng vật lý `highway-env` chạy thuần Python/NumPy trên từng bước nhỏ nên bị giới hạn bởi khóa thông dịch toàn cục (**GIL**) nếu dùng đa luồng (`threading`). Thay vào đó, [`src/hwil/data.py`](../../src/hwil/data.py#L143-L150) dùng `ProcessPoolExecutor(max_workers=workers)` với `workers = 4`:

- **Tại sao chạy song song 4 tiến trình mà kết quả vẫn tất định 100% như chạy 1 tiến trình?**
  1. **Trạng thái ngẫu nhiên cô lập theo tập:** Mỗi lệnh gọi `collect_episode(config, seed)` khởi tạo một môi trường `gym.make(...)` riêng biệt và gọi `rollout.reset(seed=seed)`. Kết quả của `seed = 17` chỉ phụ thuộc duy nhất vào con số `17` và `config`, hoàn toàn không phụ thuộc worker đó trước đó đã chạy `seed` nào hay tiến trình nào chạy xong trước.
  2. **Thứ tự đầu ra cố định:** Hàm `pool.map(collect, seeds)` trả về các `Episode` theo **đúng thứ tự tăng dần của `seeds` (`0, 1, ..., 263`)**, nên thứ tự cộng dồn mảng thống kê (`speeds`, `actions`, `lane_changes`) và danh sách `episodes` trong `metadata.json` bất biến tuyệt đối với số lượng `workers`.

---

## 4. Điều gì đã sai và được sửa? (Sự thật từ lịch sử Git và thực nghiệm)

Khi đi phỏng vấn, trình bày rõ ba vấn đề thực tế dưới đây cho thấy bạn thực sự kiểm tra dữ liệu và đọc kỹ hành vi hệ thống thay vì chỉ chạy script lấy lệ:

### 4.1. Thay thế bản chạy thử (pilot) `8 s` (`EXP-01`) bằng bản `30 s` (`EXP-02`)

- **Dấu vết lịch sử:** `EXP-01` trong [`docs/EXPERIMENTS.md`](../EXPERIMENTS.md#exp-01--thử-nghiệm-thu-thập-8-giây-đã-thay-thế), commit thu thập đầu `574e9ea` / `7324ffd`, sau đó nâng cấp ở `4e9298a` và cập nhật thống kê ở `2550510`.
- **Chuyện gì đã xảy ra?**
  Ở lần thu thập đầu tiên (`EXP-01`), `configs/data_v1.yaml` đặt `duration: 8` giây và `episodes: 240`. Quá trình thu chạy rất nhanh (`169,0 s` trên 4 workers, giữ `240/240` tập, `9.600` khung, `189` lần đổi làn), nhưng khi phân tích kỹ để chuẩn bị cho Phase 3–5 thì lộ ra **hai nhược điểm nghiêm trọng**:
  1. **Hao hụt biên cửa sổ quá lớn, tổng mẫu ít:** Với `duration = 8 s` (`40` khung/episode) và cửa sổ $K + N = 15$ khung, mỗi tập mất trắng `14` khung biên (chiếm **35%** độ dài tập!), chỉ còn tạo được $40 - 15 + 1 = 26$ cửa sổ $\rightarrow$ toàn bộ 240 tập chỉ được **`6.240` mẫu** (trước cả khi trích 30% cho `val` và `test`), khá mỏng để huấn luyện Transformer đa khung hình.
  2. **Lệch phân phối thời gian (*temporal distribution mismatch*) với closed-loop:** Ngay sau `reset()`, các xe trên đường được sinh cách đều nhau theo `ego_spacing: 2.0`. Trong `8 s` đầu tiên, dòng xe mới đang bắt đầu tăng/giảm tốc để tìm trạng thái cân bằng, chưa kịp hình thành các đám đông dồn ứ đặc trưng ở giây thứ `15–30` của một bài đánh giá closed-loop dài hạn.
- **Cách sửa dựa trên đo đạc (benchmark):**
  Đo thử 16 tập dài `30 s` trên 4 workers mất `50,1 s`. Từ tốc độ thực tế đó, dự án chọn **`duration: 30` giây** và **`episodes: 264`** (`EXP-02`): mất **`594,3 s`** (~9,9 phút, nằm gọn dưới ngưỡng ngân sách 15 phút trên CPU), thu được `150` khung/tập $\rightarrow$ `136` cửa sổ/tập (hao hụt biên giảm xuống dưới **9,4%**) và nâng tổng số cửa sổ lên **`35.904` mẫu** (tăng gấp **5,75 lần** so với bản 8 giây!).

### 4.2. Lỗi đồng hồ dấu phẩy động của `HighwayEnv` làm thừa 1 bước ở mốc `30 s` (commit `4e5354c`)

- **Commit sửa lỗi:** `4e5354c` — `fix: end collection at the configured policy step`
- **Nguyên nhân gốc rễ cực kỳ thú vị (vì sao `8 s` không lỗi mà `30 s` lại lỗi?):**
  Bên trong `AbstractEnv.step()` của `highway-env==1.12.2`, bộ mô phỏng cập nhật đồng hồ bằng phép cộng dồn số thực dấu phẩy động `float64`:
  ```python
  self.time += 1 / self.config["policy_frequency"]  # cộng thêm 1/5 = 0.2 mỗi bước
  ```
  rồi kiểm tra kết thúc tập tại `HighwayEnv._is_truncated()` bằng biểu thức `self.time >= self.config["duration"]`.
  Trong chuẩn nhị phân IEEE 754, số `0.2` không biểu diễn hữu hạn được mà xấp xỉ `0.2000000000000000111...`:
  - Khi cộng dồn **40 lần** (ở bản pilot `duration = 8`), sai số làm tròn dương khiến `self.time` bằng `8.000000000000004 >= 8` (`True`) $\rightarrow$ tập kết thúc đúng ở bước `40`, **che giấu hoàn toàn lỗi này**!
  - Nhưng khi nâng lên `duration = 30` (cộng dồn **150 lần**), sai số làm tròn đổi chiều khiến `self.time` chỉ đạt **`29.999999999999925`**, nhỏ hơn `30` một lượng $7,5 \times 10^{-14}$! Do đó ở bước `150`, `_is_truncated()` trả về `False`, làm vòng lặp thu thập chạy lố thêm **bước thứ 151** (`t = 30,2 s`).
- **Cách sửa triệt để ở hai chỗ:**
  1. Bọc môi trường bằng bộ đếm bước nguyên chuẩn của Gymnasium:
     ```python
     rollout = gym.wrappers.TimeLimit(
         wrapped, max_episode_steps=ceil(env.config["duration"] * policy_hz)
     )
     ```
     Với `duration = 30` và `policy_hz = 5`, `TimeLimit` đếm bằng số nguyên `int` nên luôn bật `truncated = True` chính xác tuyệt đối tại bước `150`.
  2. Tính `timestamps` từ bộ đếm bước vật lý nguyên `env.steps / sim_hz` (`450 / 15 = 30.0`), tuyệt đối không dùng biến cộng dồn `env.time`, kèm bài kiểm thử hồi quy `test_episode_ends_at_exact_policy_horizon` ([`tests/test_data.py`](../../tests/test_data.py#L68-L74)).

### 4.3. Giới hạn thực tế cần nói thẳng: `0` va chạm của chuyên gia trong `v1`

Nhìn vào [`results/data_v1_stats.md`](../../results/data_v1_stats.md), trên cả `264` tập (`seed` `0..263`) ở mật độ chuẩn `vehicles_density: 1.0`, chuyên gia `IDM`/`MOBIL` đạt **0 va chạm** (`kept = 264`, `dropped = 0`, `dropped_by_reason = {}`). Khi phỏng vấn, bạn cần chủ động nêu rõ đây là **một giới hạn kỹ thuật hai mặt** chứ không phải chỉ khoe "dữ liệu sạch 100%":

1. **Giới hạn về độ phủ kiểm chứng của bộ lọc trên dữ liệu thật:** Toàn bộ nhánh xử lý loại bỏ tập lỗi (`_drop_reason` cho `crashed`, `off_road`, `too_short`, `nonfinite` và việc ghi `file: null` vào `metadata.json`) **chưa từng bị kích hoạt bởi một ca va chạm tự nhiên nào trong quá trình thu `v1`**, mà hiện chỉ được đảm bảo tính đúng đắn nhờ **unit test giả lập va chạm bằng `monkeypatch`** (`test_dataset_keeps_valid_episode_and_logs_crash` trong [`tests/test_data.py`](../../tests/test_data.py#L83-L116)). Khi tăng mật độ giao thông hoặc chạy tương tác sau này, cơ chế này mới thực sự gặp các ca lỗi thật.
2. **Giới hạn về phân phối trạng thái cho Behavior Cloning:** Vì chuyên gia điều khiển quá chuẩn, toàn bộ `39.600` khung hình của `v1` chỉ nằm quanh quỹ đạo an toàn ở giữa các làn, hoàn toàn **vắng bóng các trạng thái "chớm sai lầm"** (ví dụ xe trôi sát mép làn hoặc áp quá gần đuôi xe trước) kèm hành động đánh lái/phanh cứu nguy. Đây chính là nguyên nhân thực nghiệm dẫn tới hiện tượng sai số tích lũy (*covariate shift*) khi chạy closed-loop ở Phase 5 và tạo động lực trực tiếp để áp dụng **DAgger** ở Phase 6.

---

## 5. 5 câu hỏi phỏng vấn thực chiến (kèm câu trả lời mẫu dùng số liệu thật)

> **Lưu ý:** Tất cả các con số dưới đây được trích trực tiếp từ tập dữ liệu thật `$HWIL_DATA_ROOT/datasets/v1/metadata.json`, [`results/data_v1_stats.md`](../../results/data_v1_stats.md) và [`docs/EXPERIMENTS.md`](../EXPERIMENTS.md).

### Câu 1: Hãy tóm tắt quy mô, đặc trưng thống kê và chi phí thu thập thực tế của tập dữ liệu `v1`. Làm sao bạn tính ra số mẫu huấn luyện từ số khung hình?

**Câu trả lời mẫu:**
> "Tập dữ liệu chuyên gia `v1` được thu từ `264` tập mô phỏng tất định (`seed` từ `0` đến `263`) trên môi trường `highway-v0` 4 làn, 50 phương tiện (`vehicles_density = 1,0`), thời lượng `30 s` mỗi tập ở tần số chính sách `5 Hz` (`dt = 0,2 s`, vật lý chạy ngầm ở `15 Hz`). Toàn bộ **264/264 episode** đều vượt qua bộ lọc an toàn (không có va chạm hay trượt khỏi đường), mỗi tập dài đúng **`150` khung**, tổng cộng **`39.600` khung hình**.
>
> Trên CPU Intel Core i5-11400H dùng `ProcessPoolExecutor` với **4 tiến trình**, toàn bộ quá trình mô phỏng và nén 264 tệp `.npz` mất **`594,3 s`** (~9,9 phút) và chỉ tốn **`4,80 MiB`** dung lượng đĩa (~`19,1 KiB`/tập). Về hành vi lái, chuyên gia `IDM`/`MOBIL` duy trì tốc độ trung bình **`21,96 m/s`** (chính xác `21,961 ± 1,280 m/s`), thực hiện **`261` lần đổi làn** phân bố trên `149/264` episode, với dải gia tốc thực tế từ **`-6,000` đến `2,486 m/s²`** và góc lái từ **`-0,586` đến `0,762 rad`**.
>
> Khi trượt cửa sổ gồm $K = 5$ khung lịch sử và $N = 10$ bước dự đoán (tổng bề rộng `15` khung liên tiếp), mỗi episode `150` khung sinh ra $150 - 15 + 1 = 136$ cửa sổ hợp lệ. Nhân trên `264` tập độc lập, toàn bộ `v1` tạo được chính xác **$264 \times 136 = 35.904$ cửa sổ mẫu** trước khi chia tập `train/val/test` theo từng episode."

### Câu 2: Tại sao ban đầu bạn không dùng luôn tập chạy thử `8 s` (`EXP-01`) mà phải thu lại bản `30 s` (`EXP-02`)? Việc kéo dài thời lượng đã làm lộ ra lỗi kỹ thuật nào trong bộ mô phỏng?

**Câu trả lời mẫu:**
> "Ở `EXP-01`, em chạy thử `240` episode dài `8 s` (`40` khung/tập) trong `169,0 s`. Dù rất nhanh, bản `8 s` có hai vấn đề lớn: thứ nhất, mỗi tập phải bỏ `14` khung biên cho cửa sổ $K=5, N=10$ (lãng phí tới `35%` dữ liệu), nên cả `9.600` khung chỉ ghép được `240 × 26 = 6.240` cửa sổ — quá ít để huấn luyện Transformer; thứ hai, `8 s` đầu sau khi `reset()` các xe mới rời vị trí khởi tạo giãn cách đều (`ego_spacing = 2.0`), chưa phản ánh mật độ dồn ứ ở trạng thái ổn định khi đánh giá closed-loop dài `30 s`. Chuyển sang `264` tập `30 s` (`EXP-02`), tỷ lệ hao hụt biên giảm xuống dưới `10%` và số cửa sổ tăng gấp **5,75 lần** lên `35.904` mẫu trong `594,3 s`.
>
> Đáng chú ý là ngay khi đổi từ `8 s` lên `30 s`, em phát hiện một lỗi dấu phẩy động nằm sẵn trong `HighwayEnv`: hàm `AbstractEnv.step()` cộng dồn `self.time += 1 / 5` bằng `float64` rồi so sánh `self.time >= duration`. Ở `40` bước (`8 s`), tổng cộng dồn là `8.000000000000004 >= 8` nên dừng đúng bước 40. Nhưng ở `150` bước (`30 s`), tổng cộng dồn lại thành `29.999999999999925 < 30`, khiến simulator không cắt tập ở bước `150` mà chạy thừa sang bước `151` (`30,2 s`). Ở commit `4e5354c`, em khắc phục triệt để bằng cách bọc `gym.wrappers.TimeLimit` giới hạn đúng `ceil(duration * policy_hz) = 150` bước nguyên, tính mốc thời gian `t` từ số bước vật lý nguyên `env.steps / sim_hz`, và khóa lại bằng test hồi quy `test_episode_ends_at_exact_policy_horizon`."

### Câu 3: Mô hình của bạn dự đoán quỹ đạo `waypoint` trong `ego frame`, vậy tại sao ở Phase 2 bạn lại lưu tọa độ ở `world frame` và lưu thêm cả `expert_action (acceleration, steering)`?

**Câu trả lời mẫu:**
> "Quyết định lưu `world frame` trên đĩa xuất phát từ bản chất của cửa sổ trượt thời gian: một khung hình tại thời điểm $t$ sẽ đóng vai trò khác nhau trong `15` cửa sổ liên tiếp — lúc là khung hiện tại, lúc là khung quá khứ cách `0,8 s`, lúc lại là `waypoint` tương lai cách `2,0 s` của một cửa sổ neo ở thời điểm trước đó. Mỗi cửa sổ phải được xoay và tịnh tiến về hệ trục của `ego` tại **đúng thời điểm neo của cửa sổ đó**. Nếu biến đổi cứng từng khung theo `ego` của riêng nó ngay lúc thu thập, ta sẽ làm mất quan hệ chuyển dịch giữa các bước. Lưu `world frame` một lần giữ nguyên thông tin gốc không suy hao, cho phép Phase 3 biến đổi sang `ego frame` cho mọi cấu hình $(K, N)$ mà không cần chạy lại simulator.
>
> Còn việc lưu kèm `expert_action` — gia tốc và góc lái đã qua `clip_actions()` ở bước vật lý cuối mỗi nhịp `0,2 s` — phục vụ trực tiếp cho thiết kế hệ thống phía sau: từ số đo thật trên `v1` (`acceleration` trong `[-6,000, 2,486] m/s²`, `steering` trong `[-0,586, 0,762] rad`), ở Phase 5 em có căn cứ vật lý chính xác để đặt giới hạn bão hòa cho bộ điều khiển `pure-pursuit`/`PID` và ngưỡng từ chối của `safety layer`, đồng thời dùng gia tốc chuyên gia để đối chiếu hành vi tăng/giảm tốc ở Phase 7 mà không tốn thêm chi phí mô phỏng."

### Câu 4: Bạn xử lý sự thay đổi số lượng phương tiện xung quanh và bài toán chống rò rỉ dữ liệu (*data leakage*) ở tầng thu thập dữ liệu như thế nào?

**Câu trả lời mẫu:**
> "Đối với các phương tiện xung quanh, tại mỗi bước `0,2 s` em lọc toàn bộ xe khác `ego`, sắp xếp theo khoảng cách Euclid tăng dần tới tâm `ego` và lấy tối đa `M = 8` xe gần nhất đưa vào mảng `neighbors` kích thước cố định `(T, 8, 5)`. Chọn `8` xe thay vì mặc định `4` xe giúp bao quát đủ cả phía trước lẫn phía sau trên đường cao tốc 4 làn, và sắp xếp theo khoảng cách tránh được điểm mù của cách chia cứng theo ô làn khi có 2 xe bám sát nhau trên cùng một làn. Nếu trên đường có ít hơn `8` xe lân cận, các hàng cuối được đệm `0.0` đi kèm mặt nạ boolean `neighbor_mask` shape `(T, 8)` để bước chuẩn hóa và cơ chế *attention* của Transformer bỏ qua hoàn toàn các ô đệm, không nhầm hàng toàn số `0` thành một chiếc xe đứng yên tại gốc tọa độ.
>
> Về chống rò rỉ dữ liệu, bên cạnh việc lưu tách rời từng tệp `episode_<seed>.npz` để Phase 3 chia `train/val/test` 70/15/15 theo đơn vị `episode` (tuyệt đối không chia ngẫu nhiên theo frame vì 2 frame cách nhau `0,2 s` gần như giống hệt nhau), em còn chặn **rò rỉ ở mức môi trường** bằng hằng số `EVAL_SEED_START = 100_000`. Hàm `collection_seeds()` cưỡng chế mọi tập thu thập dữ liệu và DAgger chỉ được nằm trong nửa dưới `[0, 100000)` (`v1` dùng `0..263`), dành riêng toàn bộ dải `seed >= 100000` cho đánh giá closed-loop, đảm bảo mô hình không bao giờ được chấm điểm trên kịch bản bố trí giao thông mà nó từng thấy lúc học."

### Câu 5: Trong tập dữ liệu `v1`, chuyên gia đạt `0` va chạm trên cả `264` episode. Đó có phải là kết quả hoàn hảo không, hay tiềm ẩn rủi ro gì cho mô hình Behavior Cloning?

**Câu trả lời mẫu:**
> "Về mặt vệ sinh dữ liệu thì `0` va chạm là tin tốt vì ta không bị lọt nhãn điều khiển lỗi vào `39.600` khung hình, nhưng dưới góc nhìn kỹ thuật ML và kiểm thử phần mềm, em coi đây là **hai giới hạn cần nhìn nhận thẳng thắn**:
> 1. **Về kiểm thử đường ống dữ liệu:** Vì chuyên gia `IDM`/`MOBIL` ở mật độ chuẩn `vehicles_density = 1,0` không hề gặp tai nạn hay lao ra khỏi đường trên các `seed 0..263`, nhánh code loại bỏ tập lỗi (`_drop_reason` cho `crashed`, `off_road`, `too_short`, `nonfinite`) và cơ chế ghi vết `file: null` vào `metadata.json` chưa được kích hoạt bởi một ca va chạm tự nhiên nào trên dữ liệu thật mà mới chỉ được kiểm chứng thông qua unit test tiêm lỗi giả lập bằng `monkeypatch` (`test_dataset_keeps_valid_episode_and_logs_crash`).
> 2. **Về học máy (Covariate Shift trong Behavior Cloning):** Việc chuyên gia lái quá an toàn đồng nghĩa toàn bộ `35.904` cửa sổ huấn luyện chỉ phân bố hẹp quanh tâm làn và khoảng cách bám đuôi chuẩn. Mạng nơ-ron hoàn toàn không được thấy dữ liệu mẫu trả lời câu hỏi: *'Nếu xe lỡ trôi lệch sát vạch làn hoặc bị xe khác ép sát ở mật độ giao thông cao thì phải đánh lái/phanh khôi phục ra sao?'*. Khi đưa vào vòng lặp đóng (*closed-loop*) ở Phase 5, sai số dự đoán nhỏ tích lũy qua từng bước `0,2 s` sẽ đẩy xe ra ngoài phân phối trạng thái của `v1`, và đó chính là lý do dự án cần tầng `safety fallback` ở Phase 5 cùng vòng lặp thu thập tương tác **DAgger** ở Phase 6."
