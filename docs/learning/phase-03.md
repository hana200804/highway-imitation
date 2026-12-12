# Phase 3 — Biến đổi hệ quy chiếu Ego, cửa sổ chuỗi thời gian và chuẩn hóa chống rò rỉ dữ liệu

Tài liệu này giúp bạn nắm chắc toàn bộ những gì đã xây dựng ở **Phase 3** trên nhánh `feat/03-dataset` — bước chuyển hóa **39.600 khung hình thô ở hệ tọa độ mặt đất (`world frame`)** của Phase 2 thành **35.904 mẫu cửa sổ trượt chuẩn hóa trong hệ quy chiếu gắn với xe chủ thể (`ego frame`)**, sẵn sàng nạp vào `MLP` và `Causal Transformer` ở Phase 4 mà không để lọt bất kỳ dạng rò rỉ dữ liệu (*data leakage*) nào.

---

## 1. Đã xây dựng gì ở Phase 3?

Phase 3 được tách thành các mô-đun độc lập, có kiểm thử khứ hồi (*round-trip*) và kiểm thử tiêm dữ liệu bẩn (*poison test*) riêng cho từng tầng:

- **Phép biến đổi hình học 2D thuần NumPy (`float64`):**
  - [`src/hwil/transforms.py`](../../src/hwil/transforms.py): cài đặt vector hóa các hàm chuyển đổi hai chiều giữa `world frame` và `ego frame` gồm vị trí (`world_to_ego`, `ego_to_world`), góc hướng (`wrap_angle`, `heading_world_to_ego`, `heading_ego_to_world`) và vận tốc (`vectors_world_to_ego`, `vectors_ego_to_world`), hoàn toàn không phụ thuộc `torch`.
  - [`tests/test_transforms.py`](../../tests/test_transforms.py): **10 bài kiểm thử** kiểm tra khứ hồi ngẫu nhiên 2.000 tư thế (kể cả vùng sát biên $\pm\pi$), điểm phía trước $(+d, 0)$, điểm bên mạn phải $(0, +d)$, bảo toàn chuẩn vận tốc, broadcasting mảng `(T, M, 2)` và xác nhận không nạp `torch` lúc chạy.
- **Chia tập ở mức `episode` và kiểm tra rò rỉ chéo:**
  - [`src/hwil/split.py`](../../src/hwil/split.py): lớp `EpisodeSplit`, hàm chia tất định `split_episodes` theo quy tắc làm tròn phần dư lớn nhất (*Hamilton's method*), hàm gác cổng `assert_no_leakage` và lưu/đọc JSON kèm `seed` + `fractions` (`save_split`, `load_split`).
  - [`tests/test_split.py`](../../tests/test_split.py): **12 bài kiểm thử** xác minh tính rời nhau (*disjoint*), phủ kín (*exhaustive*), tất định theo `seed`, quy tắc làm tròn ở các cỡ mẫu dễ lỗi dấu phẩy động (`300`, `180`, `10`, `7`) và phát hiện tệp JSON bị sửa bẩn.
- **Xây dựng cửa sổ mẫu, bộ chuẩn hóa `train-only` và PyTorch `DataLoader`:**
  - [`src/hwil/dataset.py`](../../src/hwil/dataset.py): hàm kiểm tra rò rỉ thời gian (`assert_no_temporal_leakage`, `verified_window_indices`), hàm cắt cửa sổ `K=5` lịch sử / `N=10` đích (`build_episode_windows`, `build_window`), bộ chuẩn hóa z-score chỉ khớp trên tập `train` (`Normalizer` kèm `std_floor` và mã băm `split_file_sha256`), lớp `WindowDataset` tiền tính toán trong RAM và hàm tạo bộ nạp tất định `make_dataloaders`.
  - [`tests/test_dataset.py`](../../tests/test_dataset.py): **6 bài kiểm thử** (nâng tổng số kiểm thử toàn repo lên **40 bài**) kiểm tra đúng hợp đồng tensor, quỹ đạo thẳng đều `(v*dt*i, 0)`, bất biến quay + tịnh tiến, tiêm `NaN`/`1e30` vào tương lai (*poison test*), tính bất biến của `Normalizer` khi đổi dữ liệu `val/test`, tính rời nhau ở mức cửa sổ và bài *smoke test* trên dữ liệu `v1` thật (tự động `skip` trên CI không có dữ liệu ngoài Git).
- **Cấu hình, CLI sinh dữ liệu chia tập, hình minh họa và tài liệu tiếng Việt:**
  - [`configs/dataset_v1.yaml`](../../configs/dataset_v1.yaml) và [`scripts/build_splits.py`](../../scripts/build_splits.py): cấu hình và CLI chạy thực tế trên `datasets/v1` trong **0,60 giây**, xuất `split.json` và `normalizer.json` vào `$HWIL_DATA_ROOT/datasets/v1/splits/`.
  - [`scripts/plot_sample.py`](../../scripts/plot_sample.py) và [`results/figures/sample_window.png`](../../results/figures/sample_window.png): vẽ trực quan một mẫu chuyển làn thực tế trong `ego frame`.
  - [`docs/coordinate-frames.md`](../coordinate-frames.md), mục **Mẫu huấn luyện** trong [`docs/data-format.md`](../data-format.md#mẫu-huấn-luyện) và mục **EXP-03** trong [`docs/EXPERIMENTS.md`](../EXPERIMENTS.md#exp-03--chia-tập-theo-episode-và-chuẩn-hóa-trên-tập-huấn-luyện).

---

## 2. Các khái niệm cốt lõi (giải thích từ gốc để tự tin trả lời phỏng vấn)

### 2.1. Cửa sổ trượt $K = 5$, $N = 10$ với $\Delta t = 0,2\text{ s}$: nhìn lại $0,8\text{ s}$, dự đoán $2,0\text{ s}$

Mỗi tập chạy (`episode`) trong `v1` là một cuốn băng dài $T = 150$ khung hình liên tiếp cách nhau $\Delta t = 0,2\text{ s}$ (tổng thời lượng $30,0\text{ s}$). Mô hình học bắt chước không nhìn toàn bộ 30 giây cùng lúc, mà tại mỗi bước thời gian hiện tại $t$ nó cắt ra một **cửa sổ trượt (*sliding window*)** gồm hai nửa tách biệt:

```mermaid
flowchart LR
    H0["t - 4 (-0,8 s)"] --> H1["t - 3 (-0,6 s)"]
    H1 --> H2["t - 2 (-0,4 s)"]
    H2 --> H3["t - 1 (-0,2 s)"]
    H3 --> H4["t (0,0 s - Hiện tại)"]
    H4 ==> W1["t + 1 (+0,2 s)"]
    W1 --> W2["..."]
    W2 --> W10["t + 10 (+2,0 s)"]
```

- **Đầu vào lịch sử ($K = 5$ khung, chỉ số $t - 4, t - 3, t - 2, t - 1, t$):** bao gồm 4 khung quá khứ và 1 khung hiện tại. Vì có **4 khoảng thời gian** giữa 5 mốc nên độ dài lịch sử nhìn lại là $(5 - 1) \times 0,2 = \mathbf{0,8\text{ s}}$. Khoảng $0,8\text{ s}$ đủ để mô hình đa khung hình nhận ra vận tốc ngang khi xe đang chuyển làn hoặc xu hướng phanh của xe phía trước.
- **Đầu ra mục tiêu ($N = 10$ bước, chỉ số $t + 1, \dots, t + 10$):** gồm 10 vị trí tương lai của tâm xe `ego`, trải dài từ $+0,2\text{ s}$ đến $10 \times 0,2 = \mathbf{2,0\text{ s}}$ phía trước. Ở vận tốc ~`22 m/s`, `2,0 s` tương ứng quãng đường ~`44 m` — đủ xa để hoạch định trọn vẹn một nhịp chuyển làn mượt, nhưng không quá xa đến mức tương lai trở nên bất định hoàn toàn do xe khác đổi ý.
- **Công thức đếm số cửa sổ mỗi tập chạy:** Để có đủ 4 khung trước $t$ và 10 khung sau $t$, chỉ số $t$ (đánh số từ `0` đến `T - 1`) phải thỏa mãn:
  $$K - 1 \le t \le T - 1 - N \quad \Longleftrightarrow \quad 4 \le t \le 139$$
  Số cửa sổ hợp lệ trên mỗi tập `150` khung là $139 - 4 + 1 = T - K - N + 1 = 150 - 5 - 10 + 1 = \mathbf{136\text{ cửa sổ}}$.

### 2.2. Hệ `World Frame` vs `Ego Frame`: phép tịnh tiến + phép quay và tính thuận/nghịch

Khi xác minh trực tiếp mã nguồn `highway-env==1.12.2` (`RoadNetwork.straight_road_network`, `StraightLane`, `RoadObject` — chi tiết tại [`docs/coordinate-frames.md`](../coordinate-frames.md)), hệ tọa độ mặt đất (`world frame`) của bộ mô phỏng có quy ước màn hình Pygame:

- $+x_w$: dọc theo đường cao tốc theo chiều xe chạy ($0 \rightarrow 10.000\text{ m}$).
- $+y_w$: hướng sang **các làn bên phải** (đi từ trên xuống dưới trên màn hình; tâm 4 làn nằm ở $y_w = 0, 4, 8, 12\text{ m}$).
- `heading` ($\psi$): đo từ trục $+x_w$ quay về phía $+y_w$ (chiều kim đồng hồ trên màn hình), nên véc-tơ đơn vị hướng đầu xe là $(\cos\psi, \sin\psi)$.

Nếu đưa thẳng tọa độ `world frame` vào mạng nơ-ron, mô hình sẽ học vẹt vị trí tuyệt đối (ví dụ thấy $x_w = 200\text{ m}$ khác hẳn $x_w = 850\text{ m}$ dù tình huống giao thông y hệt nhau!). Do đó ta chuyển sang **`ego frame` neo tại khung hiện tại $t$** với tư thế $(x_t, y_t, \psi_t)$:

1. **Vị trí (tịnh tiến + quay — [`world_to_ego`](../../src/hwil/transforms.py#L88-L102)):**
   Trước hết trừ gốc $\Delta x = x_w - x_t, \Delta y = y_w - y_t$, sau đó chiếu lên hai trục cơ sở của xe: trục dọc $+x_e = (\cos\psi_t, \sin\psi_t)$ hướng theo mũi xe và trục ngang $+y_e = (-\sin\psi_t, \cos\psi_t)$ hướng sang **mạn phải** của xe:
   $$x_e = \Delta x \cos\psi_t + \Delta y \sin\psi_t, \qquad y_e = -\Delta x \sin\psi_t + \Delta y \cos\psi_t$$
   Về tính thuận/nghịch (*handedness*): ma trận quay 2D có $\det R(\psi_t) = +1$ ($\mathrm{SO}(2)$); trong không gian 3D, bộ ba $(+x \text{ tiến}, +y \text{ phải}, +z \text{ hướng xuống mặt đường})$ tạo thành hệ **thuận tay phải FRD** (*Forward–Right–Down*, ngược dấu trục ngang với chuẩn ISO 8855 FLU vốn chọn $+y$ sang trái và $+z$ hướng lên).
2. **Vận tốc (chỉ quay, không tịnh tiến — [`vectors_world_to_ego`](../../src/hwil/transforms.py#L52-L69)):**
   Vận tốc là véc-tơ tự do (đạo hàm vị trí theo thời gian), nên chỉ quay góc $-\psi_t$ mà **không trừ vị trí** (và trong hợp đồng dự án này cũng giữ vận tốc đối đất đã quay sang hệ trục `ego`, bảo toàn chuẩn tốc độ $\|v_e\| = \|v_w\|$).
3. **Tại sao phải tính trung gian bằng `float64` trước khi ép về `float32`?**
   Trên cao tốc dài hàng nghìn mét, `float32` chỉ có ~7 chữ số thập phân có nghĩa (ở $x_w \approx 2.000\text{ m}$, bước lượng tử ULP đã cỡ $1,2 \times 10^{-4}\text{ m}$). Ép sang `float64` ngay đầu [`transforms.py`](../../src/hwil/transforms.py#L37-L41) giúp phép trừ $x_w - x_t$ và lượng giác đạt sai số khứ hồi $< 10^{-11}\text{ m}$ ngay cả khi $x_w$ tới $10.000\text{ m}$.

### 2.3. Vì sao biểu diễn góc bằng $(\cos\Delta\psi, \sin\Delta\psi)$ thay vì góc radian thô?

Mọi góc hướng sau khi đưa về `ego frame` ($\Delta\psi = \mathrm{wrap}(\psi - \psi_t) \in [-\pi, \pi)$) đều được tách thành cặp $(\cos\Delta\psi, \sin\Delta\psi)$ trong [`build_episode_windows`](../../src/hwil/dataset.py#L209-L216). Lý do là **sự gián đoạn bước nhảy tại biên $\pm\pi$**:

- Trên đường tròn vật lý, góc $+\pi - 0,01 \approx +3,1316\text{ rad}$ và góc $-\pi + 0,01 \approx -3,1316\text{ rad}$ gần như trùng khít nhau (chỉ lệch $0,02\text{ rad} \approx 1,1^\circ$).
- Nhưng nếu đưa con số thô vào mạng tuyến tính hoặc tính `mean`/`std`, khoảng cách số học giữa chúng nhảy vọt lên $6,263\text{ rad}$! Trung bình cộng của hai góc đó lại ra $0,0\text{ rad}$ (quay ngược $180^\circ$ về phía trước — sai hoàn toàn!).
- Ngược lại, ánh xạ $\Delta\psi \mapsto (\cos\Delta\psi, \sin\Delta\psi)$ nhúng vòng tròn $S^1$ một cách **liên tục, trơn và đơn ánh** vào $\mathbb{R}^2$: tại hai góc trên, cả hai đều cho xấp xỉ $(-0,99995, \pm 0,01)$, rất gần nhau theo khoảng cách Euclid và có đạo hàm mượt ở mọi hướng.

### 2.4. Vì sao toàn bộ $K$ khung lịch sử và $N$ `waypoint` phải quy về CÙNG tư thế hiện tại $t$?

Một lỗi tư duy rất phổ biến của người mới là: *"Ở khung lịch sử $t-3$, sao không lấy tâm xe ở $t-3$ làm gốc, còn ở khung $t-2$ lấy tâm xe ở $t-2$ làm gốc?"*. Làm vậy sẽ **xóa sạch chuyển động của chính xe `ego`** (mọi khung lịch sử vị trí `ego` đều biến thành $(0, 0)$!).

Trong [`build_episode_windows`](../../src/hwil/dataset.py#L196-L246), chỉ có **duy nhất một mỏ neo `(anchor_xy, anchor_heading)` lấy tại khung hiện tại $t$**:
1. **Không rò rỉ tương lai (*No future leakage*):** Khi xe chạy thật trong vòng lặp đóng (*closed-loop*), tại thời điểm $t$ ta biết chính xác $(x_t, y_t, \psi_t)$ nhưng hoàn toàn chưa biết $(x_{t+1}, \dots, x_{t+N})$. Mỏ neo chỉ dùng thông tin hợp lệ tại $t$.
2. **Bảo toàn hình học chuyển động trong 1 hệ quán tính cục bộ:** Khi cả 5 khung $t-4 \dots t$ cùng chiếu lên hệ trục đứng yên gắn tại vị trí xe ở thời điểm $t$, chuỗi vị trí `ego` đi từ khoảng $(-35\text{ m}, 0) \rightarrow \dots \rightarrow (0, 0)$ phản ánh trực tiếp quãng đường, độ cong quỹ đạo và gia tốc vừa diễn ra. Tương tự, vị trí của xe lân cận ở các bước quá khứ cũng nằm chung một thước đo không gian với khung hiện tại.
3. **Đầu ra khớp trực tiếp bộ điều khiển:** $N = 10$ `waypoint` mục tiêu chính là tọa độ tương lai nhìn từ mũi xe hiện tại — thứ mà bộ điều khiển `pure-pursuit` ở Phase 5 cần ngay lập tức để tính góc đánh lái mà không cần bản đồ toàn cục.

### 2.5. Hai dạng rò rỉ dữ liệu (*Data Leakage*) và cơ chế phòng thủ nhiều lớp trong repo

Rò rỉ dữ liệu là lỗi chí mạng khiến điểm `ADE`/`FDE` lúc test giả tạo cực đẹp nhưng khi đưa vào lái closed-loop thì đâm xe ngay. Dự án chặn cứng cả hai dạng:

| Dạng rò rỉ | Bản chất lỗi nếu làm sai | Cơ chế chặn trong mã nguồn & kiểm thử |
|---|---|---|
| **1. Rò rỉ thời gian (*Temporal leakage*)** | Khi tạo đặc trưng đầu vào tại bước $t$, code vô tình đọc nhầm sang khung $t+1$ (lệch chỉ số mảng `off-by-one`), hoặc tính thống kê cửa sổ có dính khung tương lai. | - Hàm [`assert_no_temporal_leakage`](../../src/hwil/dataset.py#L84-L110) kiểm tra tường minh `hist_indices <= t`, `hist_indices[:, -1] == t` và `t + 1 <= target_indices <= t + N` (`max(hist) < min(target)`).<br>- [`build_window`](../../src/hwil/dataset.py#L261-L323) và [`build_episode_windows`](../../src/hwil/dataset.py#L176-L258) chỉ cắt lát `ego[hist_indices]` / `neighbors[hist_indices]` cho đầu vào.<br>- **Poison test** ([`test_temporal_leakage_guard_and_future_poison_isolation`](../../tests/test_dataset.py#L172-L219)): gán `NaN` và `1e30` vào toàn bộ khung $> t$, chứng minh `ego_hist` và `nbr_hist` vẫn hữu hạn và trùng khít từng bit với bản sạch. |
| **2. Rò rỉ giữa các tập (*Split & Normalizer leakage*)** | Chia ngẫu nhiên 35.904 cửa sổ sang `train/val/test`, hoặc tính `mean`/`std` chuẩn hóa trên toàn bộ `v1` trước khi chia tập. Vì cửa sổ $t$ (thuộc `train`) và $t+1$ (rơi vào `test`) cách nhau đúng `0,2 s`, chúng trùng tới **4/5 khung lịch sử** và **9/10 waypoint** — mô hình chỉ cần nhớ bài là đạt sai số gần `0`! | - Chia `70/15/15` ở mức **`episode`** bằng [`split_episodes`](../../src/hwil/split.py#L119-L162) + [`assert_no_leakage`](../../src/hwil/split.py#L91-L116).<br>- Kiểm tra lại ở mức cửa sổ bằng [`assert_window_splits_disjoint`](../../src/hwil/dataset.py#L656-L667) (không một cửa sổ nào của `val`/`test` mang `episode_id` trùng với `train`).<br>- [`Normalizer.fit`](../../src/hwil/dataset.py#L349-L407) chỉ nhận `datasets["train"]`, lưu kèm mã băm SHA-256 của `split.json` (`split_file_sha256`), được kiểm chứng bởi test ghi đè dữ liệu cực đoan lên mọi tệp `val/test` trên đĩa mà thống kê `normalizer.json` không đổi một bit ([`test_normalizer_fits_train_only...`](../../tests/test_dataset.py#L222-L290)). |

### 2.6. Chuẩn hóa Z-score, ngưỡng dưới `std_floor` và mặt nạ `nbr_mask`

Các đặc trưng đầu vào có thang đo chênh nhau hàng nghìn lần: vị trí dọc `nbr_x` có độ lệch chuẩn ~`54,75 m`, tốc độ dọc `ego_vx` ~`21,94 m/s`, trong khi `cos(heading)` luôn xấp xỉ `0,9997` với độ lệch chuẩn thực tế trên `v1` chỉ khoảng **`0,0027`**!

- **Chuẩn hóa Z-score kèm `std_floor = 0,01`:**
  Với mỗi đặc trưng $j$, [`Normalizer.fit`](../../src/hwil/dataset.py#L376-L395) tính trung bình $\mu_j$ và độ lệch chuẩn $\sigma_j$ ở `float64` trên tập `train`, sau đó kẹp mẫu số:
  $$\tilde{\sigma}_j = \max(\sigma_j, \text{std\_floor}), \qquad x_{\text{norm}, j} = \frac{x_j - \mu_j}{\tilde{\sigma}_j}$$
  Nếu không có `std_floor = 0,01`:
  1. Ở các bài test quỹ đạo thẳng đều ($y \equiv 0, \cos\Delta\psi \equiv 1$), $\sigma = 0$ sẽ gây phép chia cho `0` tạo ra `NaN`/`Inf`.
  2. Trên dữ liệu thật `v1`, $\sigma_{\cos} \approx 0,0027$ quá nhỏ sẽ phóng đại mọi dao động góc lái nhỏ lên gần **370 lần**; khi sang Phase 5 đánh giá ở mật độ giao thông cao cần đánh lái gắt hơn ($\cos(0,35) \approx 0,94$), giá trị chuẩn hóa sẽ vọt lên âm hàng chục đơn vị làm mất ổn định mạng. Với `std_floor = 0,01`, cả `ego` và `nbr` đều kẹp gọn mẫu số của `cos(heading)` ở `0,01`, trong khi các đặc trưng còn lại ($\sigma \ge 0,024$) giữ nguyên độ lệch chuẩn thực nghiệm.
- **Mặt nạ xe lân cận `nbr_mask` ở 3 thời điểm:**
  Mảng xe lân cận luôn có kích thước cố định `M = 8` ô mỗi khung, kèm `nbr_mask` kiểu `bool` (`True` = xe thật, `False` = ô đệm trống):
  1. *Trước và sau khi biến đổi sang `ego frame`* ([`dataset.py`](../../src/hwil/dataset.py#L220-L239)): ô đệm chứa `(0, 0)` ở `world frame`; nếu không xóa về `0.0` theo `nbr_mask`, phép `world_to_ego((0, 0), ego_xy, ...)` sẽ biến ô trống thành một "xe ma" nằm tại tọa độ $(-x_t, -y_t)$ cách hàng trăm mét phía sau!
  2. *Khi khớp thống kê `Normalizer.fit`* ([`dataset.py`](../../src/hwil/dataset.py#L381-L389)): chỉ lấy `real_nbr = nbr_hist[nbr_mask]` để các số `0` của ô đệm không kéo tụt trung bình vận tốc `20,37 m/s` của xe thật về `0`.
  3. *Sau khi chuẩn hóa `normalize_batch`* ([`dataset.py`](../../src/hwil/dataset.py#L422-L433)): phép $(0 - \mu)/\sigma$ sẽ biến ô đệm thành $-\mu/\sigma \neq 0$, nên hàm dùng `torch.where(mask, nbr_norm, 0.0)` đặt lại đúng `0.0` cho mọi ô đệm — đảm bảo đúng cam kết *"zeros where padded"* trong hợp đồng tensor (và bằng đúng giá trị kỳ vọng trung bình `0.0` sau chuẩn hóa nếu `MLP` nối phẳng).

### 2.7. `WindowDataset`, `DataLoader` và trộn mẫu tất định (*Seeded Shuffling*)

Trong PyTorch, quy trình cấp dữ liệu tách làm hai lớp rõ ràng tại [`src/hwil/dataset.py`](../../src/hwil/dataset.py#L522-L799):

- **`WindowDataset(torch.utils.data.Dataset)`:** giữ các tensor đã căn chỉnh sẵn trên CPU và định nghĩa hai phương thức cốt lõi: `__len__()` trả về tổng số cửa sổ trong tập (`25.160` cho `train`) và `__getitem__(index)` trả về từ điển một mẫu gồm `ego_hist` `(5, 6)`, `nbr_hist` `(5, 8, 6)`, `nbr_mask` `(5, 8)`, `target` `(10, 2)` và `meta`. Lưu ý trong `meta`, mã tập chạy `episode_id` được chuyển từ chuỗi `"episode_000126"` thành số nguyên `126` kiểu `int64` ([`parse_episode_int_id`](../../src/hwil/dataset.py#L46-L58)) để hàm gộp lô mặc định (`default_collate`) của PyTorch đóng gói gọn thành tensor `(B,)` thay vì danh sách chuỗi Python.
- **`DataLoader` và `torch.Generator`:** trong [`make_dataloaders`](../../src/hwil/dataset.py#L734-L799):
  - Tập **`train`** bật `shuffle=True` với `batch_size = 64` để phá vỡ tương quan chuỗi giữa các cửa sổ liên tiếp cùng một tập chạy trong mỗi bước cập nhật gradient SGD/Adam. Đặc biệt, thay vì phụ thuộc trạng thái ngẫu nhiên toàn cục dễ bị thay đổi bởi nơi khác, hàm truyền riêng một bộ sinh `train_generator = torch.Generator(); train_generator.manual_seed(loader_seed)` (`loader_seed = 42`), đảm bảo hai lần gọi `make_dataloaders` luôn cho ra **thứ tự lô giống hệt nhau 100%**.
  - Tập **`val`** và **`test`** đặt `shuffle=False` vì lúc đánh giá không cập nhật trọng số; giữ thứ tự cố định giúp việc gỡ lỗi theo từng mẫu và tái lập bảng điểm nhanh, minh bạch.

---

## 3. Lựa chọn thiết kế và so sánh với các phương án thay thế

### 3.1. Chia `70/15/15` theo `episode` vs chia theo `frame` vs chia theo thời gian trong cùng `episode`

| Phương án chia tập | Phân tích ưu / nhược điểm | Quyết định |
|---|---|---|
| **Chia ngẫu nhiên theo `frame` / cửa sổ** | Dễ code nhất (`random_split` của PyTorch), nhưng gây **rò rỉ dữ liệu nghiêm trọng**: hai cửa sổ kế tiếp cách nhau `0,2 s` gần như trùng khít, làm sai số `val`/`test` thấp giả tạo và mất khả năng phát hiện *overfitting*. | **Loại tuyệt đối.** |
| **Chia cắt khúc thời gian trong cùng `episode`** *(ví dụ `0..21 s` cho `train`, `21..25,5 s` cho `val`, `25,5..30 s` cho `test`)* | Tránh trùng cửa sổ trực tiếp nếu bỏ đệm biên $K+N$, nhưng có hai nhược điểm lớn: (1) mỗi đoạn bị cắt cụt mất thêm biên cửa sổ, và tệ hơn là (2) **lệch phân phối theo thời gian** — tập `train` toàn giai đoạn đầu mới khởi hành, còn `test` toàn giai đoạn cuối đường đông, đồng thời cùng một bố cục đám xe (`seed`) vẫn xuất hiện ở cả 3 tập. | **Loại.** |
| **Chia `70/15/15` theo `episode`** ([`split.py`](../../src/hwil/split.py#L119-L162)) | Mỗi `episode` là một lần chạy mô phỏng độc lập với `seed` riêng; cả `train`, `val`, `test` đều bao phủ trọn vẹn hành trình `0..30 s` (mỗi tập chạy đóng góp trọn `136` cửa sổ) và không có bất kỳ phương tiện hay tình huống giao thông chung nào giữa các tập. | **Chọn** (`185 / 40 / 39` episode trên `v1`). |

### 3.2. Làm tròn kích thước tập bằng quy tắc Hamilton (`Decimal`) vs `int(N * f)` vs dồn phần dư cho tập cuối

Khi nhân tổng số tập $N$ với tỷ lệ `(0.7, 0.15, 0.15)`, tích số thường không nguyên (ví dụ với `v1`, $264 \times 0.7 = 184.8$ và $264 \times 0.15 = 39.6$) — thậm chí ngay cả khi tích toán học là số nguyên, số thực nhị phân IEEE-754 vẫn có bẫy ngầm!

- **Bẫy thực tế của `int(N * f)`:** Trong Python chuẩn IEEE-754, biểu thức `180 * 0.7` không ra `126.0` mà ra **`125.99999999999999`**! Nếu dùng `int(180 * 0.7)`, tập `train` bị tụt xuống `125` thay vì `126` (đã khóa bằng test hồi quy tại [`tests/test_split.py`](../../tests/test_split.py#L25-L41)).
- **Nhược điểm của cách `round` hai tập đầu rồi lấy `N - n_train - n_val`:** Tập cuối (`test`) phải gánh toàn bộ sai số làm tròn cộng dồn của các tập trước, có thể lệch quá 1 đơn vị so với hạn ngạch thực $N \cdot f_{\text{test}}$.
- **Quy tắc phần dư lớn nhất Hamilton với `decimal.Decimal` ([`_compute_split_sizes`](../../src/hwil/split.py#L70-L88)):** Tính hạn ngạch chính xác $q_i = N \cdot w_i / \sum w$ bằng số thập phân `Decimal`, chia phần nguyên $\lfloor q_i \rfloor$ trước, rồi phát từng đơn vị còn thiếu cho các tập có phần lẻ $q_i - \lfloor q_i \rfloor$ lớn nhất (nếu bằng nhau thì ưu tiên theo thứ tự `train -> val -> test`). Cách này đảm bảo tổng luôn bằng đúng $N$ và **mọi tập đều lệch chưa tới 1 episode** so với tỷ lệ lý thuyết ($\lfloor q_i \rfloor \le k_i \le \lceil q_i \rceil$). Với $N = 264$, hạn ngạch là `(184.8, 39.6, 39.6)` $\rightarrow$ phần nguyên `(184, 39, 39)` còn dư `2` tập, chia cho phần lẻ `0.8` (`train`) và tập đầu tiên trong cặp đồng hạng `0.6` (`val`), thu được đúng **`185 / 40 / 39`**.

### 3.3. Chuẩn hóa trong `WindowDataset` + lớp `Normalizer` độc lập vs chuẩn hóa cứng trong `nn.Module`

- Nếu nhúng phép chuẩn hóa dạng lớp học được (`BatchNorm` / `LayerNorm` đầu vào) bên trong `models.py`, thống kê đầu vào sẽ trôi theo từng lô nhỏ, còn nhãn `target` vẫn cần bộ giải chuẩn hóa riêng để tính `ADE`/`FDE` bằng mét và xuất quỹ đạo cho bộ điều khiển Phase 5.
- Tách [`Normalizer`](../../src/hwil/dataset.py#L326-L505) thành đối tượng dữ liệu bất biến (`@dataclass(frozen=True)`) có `normalize_batch`, `denormalize_target` và `to_dict()` / `save()` mang lại ba lợi ích:
  1. Áp dụng sẵn một lần khi khởi tạo `WindowDataset` (không tốn phép chia lặp lại qua hàng chục epoch huấn luyện).
  2. Lưu độc lập thành `normalizer.json` cạnh `split.json` **và** nhúng gọn vào mọi tệp checkpoint của Phase 4 qua `to_dict()`.
  3. Tái sử dụng y nguyên `normalize_batch` và `denormalize_target` trong vòng lặp điều khiển thời gian thực ở Phase 5 và hàm suy luận độc lập `predict()` ở Phase 8 (nơi không hề có `WindowDataset`).

### 3.4. Tiền tính toán toàn bộ trong RAM (*Precompute in Memory*) vs Đọc lười từ đĩa (*Lazy Loading*)

- **Đọc lười (*lazy loading* trong `__getitem__`):** Mỗi lần lấy 1 mẫu lại mở tệp `.npz`, giải nén `zlib` và gọi hàm lượng giác `world_to_ego`. Với `25.160` mẫu `train` chạy `50` epoch (`1,26 triệu` lượt truy cập), CPU sẽ nghẽn cổ chai ở giải nén đĩa thay vì huấn luyện mạng!
- **Tiền tính toán trong RAM ([`WindowDataset`](../../src/hwil/dataset.py#L522-L607)):** Hãy tính dung lượng bộ nhớ thật cho toàn bộ `35.904` cửa sổ của cả 3 tập gộp lại:
  - `ego_hist` `(35904, 5, 6)` `float32` $\approx 4,3\text{ MB}$
  - `nbr_hist` `(35904, 5, 8, 6)` `float32` $\approx 34,5\text{ MB}$
  - `nbr_mask` `(35904, 5, 8)` `bool` $\approx 1,4\text{ MB}$
  - `target` `(35904, 10, 2)` `float32` $\approx 2,9\text{ MB}$
  Tổng cộng chưa tới **45 MB RAM** (kể cả giữ bản thô + bản chuẩn hóa dùng chung bộ đệm NumPy qua `torch.from_numpy` cũng dưới **90 MB**), thời gian dựng toàn bộ 264 tập chỉ mất **`0,60 s`**, sau đó mỗi bước `__getitem__` chỉ là phép cắt chỉ số mảng $O(1)$ gần như tức thì trên CPU.

---

## 4. Điều gì đã sai và được sửa? (Đối chiếu trung thực lịch sử Git của nhánh `feat/03-dataset`)

Kiểm tra trực tiếp `git log origin/main..HEAD` trên nhánh `feat/03-dataset` (`ed7a4f4` $\rightarrow$ `cbf5af3`), **không có lỗi thuật toán nghiêm trọng nào phải vá lại sau khi commit mã nguồn**, bởi hai bẫy dấu phẩy động tinh vi đã được phát hiện và chặn ngay trong lúc viết kiểm thử trước khi commit:

1. **Bẫy tràn biên phải của phép gập góc modulo tại sát $-\pi$ ([`wrap_angle`](../../src/hwil/transforms.py#L44-L49)):**
   Công thức chuẩn `(x + pi) % (2 * pi) - pi` hoạt động đúng với hầu hết các góc, nhưng với giá trị nhỏ hơn $-\pi$ đúng 1 bước biểu diễn nhị phân (`x = np.nextafter(-np.pi, -np.inf)` $\approx -3.1415926535897936$), tổng `x + np.pi` ra một số âm cực nhỏ $\approx -4.44 \times 10^{-16}$, khiến phép `% (2 * np.pi)` trong IEEE-754 làm tròn vọt lên đúng `2 * np.pi`, và sau khi trừ `np.pi` trả về **`+np.pi`** — vi phạm khoảng nửa mở $[-\pi, \pi)$! Hàm `wrap_angle` đã thêm dòng `np.where(wrapped == np.pi, -np.pi, wrapped)` và khóa lại bằng test biên trong [`tests/test_transforms.py`](../../tests/test_transforms.py#L88-L103).
2. **Bẫy làm tròn số thực `180 * 0.7` khi chia tập:** như đã phân tích ở mục 3.2, việc chuyển sang `Decimal` trong Hamilton rounding ngay từ commit `9b62cbd` đã loại bỏ hoàn toàn sai số nhị phân này.

Bên cạnh đó, trong quá trình hoàn thiện nhánh có **hai chỉnh sửa thực tế đáng ghi nhận**:
- **Commit `cbf5af3` (`docs: drop machine-specific path from EXP-03 command`):** Ở commit tài liệu `a4ffb31` ngay trước đó, dòng ghi lệnh chạy của `EXP-03` trong [`docs/EXPERIMENTS.md`](../EXPERIMENTS.md#exp-03--chia-tập-theo-episode-và-chuẩn-hóa-trên-tập-huấn-luyện) đã sơ suất dán nguyên đường dẫn thư mục dữ liệu tuyệt đối trên máy chạy thực nghiệm vào biến `HWIL_DATA_ROOT=...`. Commit `cbf5af3` sửa lại thành `HWIL_DATA_ROOT=$PWD/data .venv/bin/python scripts/build_splits.py --config configs/dataset_v1.yaml` để mọi hướng dẫn tái lập trong repo hoàn toàn độc lập với máy cá nhân.
- **Điều chỉnh vị trí hộp chú giải khi kiểm tra mắt hình [`sample_window.png`](../../results/figures/sample_window.png):** Ở lần xuất ảnh đầu tiên trước commit `b035ced`, đặt `legend` ở góc trên bên trái (`upper left`) vô tình che mờ một xe lân cận ở làn trái phía sau ($x_e \approx -14\text{ m}, y_e = -8\text{ m}$); đổi sang `loc="lower left"` giúp toàn bộ 4 xe lân cận, vệt lịch sử và 10 điểm đích hiển thị rõ ràng không bị chồng lấp.

---

## 5. 5 câu hỏi phỏng vấn thực chiến (kèm đáp án dùng số liệu thật của Phase 3)

### Câu 1: Từ 264 tập chạy của `v1`, bạn chia `train/val/test` và tạo ra bao nhiêu mẫu huấn luyện? Quá trình tiền xử lý tốn bao lâu trên CPU và được kiểm chứng bằng bao nhiêu bài test?

**Câu trả lời mẫu:**
> "Từ **264 episode** sạch của `v1` (mỗi episode dài `150` khung ở `5 Hz`, tổng cộng `39.600` khung), em chia ở mức episode theo tỷ lệ `70% / 15% / 15%` với `split_seed = 42` bằng quy tắc phần dư lớn nhất Hamilton, thu được **185 episode cho `train`, 40 episode cho `val` và 39 episode cho `test`**.
>
> Với cửa sổ lịch sử $K = 5$ khung (`0,8 s`) và dự đoán $N = 10$ bước tương lai (`2,0 s`), mỗi episode `150` khung tạo ra chính xác $150 - 5 - 10 + 1 = 136$ cửa sổ trượt. Nhờ vậy số mẫu thực tế trên ba tập lần lượt là **`25.160` cửa sổ `train`, `5.440` cửa sổ `val` và `5.304` cửa sổ `test`** (tổng cộng **`35.904` cửa sổ**). Nhờ vector hóa toàn bộ phép biến đổi tọa độ bằng NumPy `float64`, lệnh `scripts/build_splits.py --config configs/dataset_v1.yaml` chạy xong toàn bộ kiểm tra chống rò rỉ, dựng cửa sổ và khớp thống kê chuẩn hóa chỉ trong **`0,60 s`** (`0,597 s`) trên CPU. Toàn bộ dự án hiện được bảo vệ bởi **40 bài kiểm thử tự động (`pytest -q`)** chạy xanh trong khoảng `3,5 s`, bao gồm kiểm thử khứ hồi tọa độ, kiểm thử tiêm `NaN` chống rò rỉ thời gian và kiểm thử bất biến thống kê `train-only`."

### Câu 2: Làm thế nào bạn chứng minh chắc chắn với người phỏng vấn rằng đường ống dữ liệu của bạn không bị *data leakage* (cả giữa các tập lẫn từ tương lai về quá khứ)?

**Câu trả lời mẫu:**
> "Em thiết kế cơ chế phòng thủ và bằng chứng kiểm thử riêng cho từng chiều rò rỉ:
> 1. **Chiều giữa các tập (`train` vs `val/test`):** Tuyệt đối không chia ngẫu nhiên trên `35.904` cửa sổ vì hai cửa sổ kế tiếp cách nhau `0,2 s` trùng tới `4/5` khung đầu vào và `9/10` điểm đích. Em chia trên danh sách mã episode kèm `assert_no_leakage` kiểm tra giao của ba tập bằng rỗng, sau đó sau khi dựng `WindowDataset` lại kiểm tra lần hai ở mức cửa sổ bằng `assert_window_splits_disjoint` trên trường `meta['episode_id']`. Bộ `Normalizer` chỉ được gọi `.fit()` trên `25.160` cửa sổ của tập `train` và lưu kèm mã băm `split_file_sha256` của tệp `split.json`; trong `test_dataset.py`, em có bài test ghi đè tốc độ `999 m/s` và tọa độ hàng chục nghìn mét lên toàn bộ các tệp `.npz` của `val` và `test` trên đĩa rồi chạy lại pipeline để chứng minh mọi con số trong `normalizer.json` giữ nguyên từng bit.
> 2. **Chiều thời gian (tương lai rò vào đầu vào tại bước $t$):** Hàm `assert_no_temporal_leakage` cưỡng chế mảng chỉ số lịch sử `hist_indices <= t` và mảng đích `t + 1 <= target_indices <= t + N`. Mạnh hơn nữa, em viết bài *poison test* gán `NaN` và `1e30` vào toàn bộ các khung từ `t + 1` trở đi của một episode rồi dựng mẫu tại `t`: kết quả `ego_hist` và `nbr_hist` vẫn hữu hạn 100% và bằng hệt bản chưa tiêm bẩn, chứng tỏ phần tạo đầu vào không hề chạm tới bất kỳ byte dữ liệu tương lai nào."

### Câu 3: Tại sao bạn mã hóa góc hướng thành `(cos, sin)` và đặt `std_floor = 0.01` trong `Normalizer`? Con số thực tế trên tập `v1` cho thấy điều gì nếu bỏ `std_floor`?

**Câu trả lời mẫu:**
> "Mã hóa góc lệch $\Delta\psi$ thành $(\cos\Delta\psi, \sin\Delta\psi)$ giải quyết điểm gián đoạn biên $\pm\pi$: hai hướng gần như trùng nhau là $+\pi - 0,01$ và $-\pi + 0,01$ có hiệu đại số nhảy vọt gần $2\pi \approx 6,28\text{ rad}$, trong khi giá trị `cos` và `sin` của chúng liên tục và sát nhau trên vòng tròn đơn vị.
>
> Tuy nhiên, khi đưa `cos(heading)` vào chuẩn hóa z-score trên dữ liệu lái cao tốc thật của `v1`, số đo thực tế trên `25.160` cửa sổ `train` cho thấy hầu hết thời gian xe chạy dọc làn với góc lệch nhỏ nên trung bình của `cos(heading)` bằng **`0,9997`**, còn độ lệch chuẩn thô chỉ khoảng **`0,0027`**! Nếu chia thẳng cho `0,0027` mà không có ngưỡng dưới, mọi dao động góc nhỏ bị nhân phóng đại lên ~**370 lần**, và ở bài test quỹ đạo thẳng lý tưởng ($\sigma = 0$) phép chia sẽ sinh `NaN`. Khi đặt `std_floor = 0.01`, cả đặc trưng `cos(heading)` của `ego` và của xe lân cận đều được kẹp mẫu số an toàn ở `0,010`, trong khi các đặc trưng có biến thiên thực sự như `sin(heading)` (`std = 0,024` cho `ego`, `0,038` cho `nbr`) hay `target` (`mean = (24,07; 0,003) m`, `std = (12,65; 0,63) m`) hoàn toàn giữ nguyên thang chuẩn hóa tự nhiên của dữ liệu."

### Câu 4: Tại sao với ô đệm của xe lân cận (`nbr_mask == False`), bạn phải xóa về `0` ở cả bước biến đổi tọa độ lẫn sau bước chuẩn hóa z-score?

**Câu trả lời mẫu:**
> "Vì mỗi khung cố định `M = 8` ô xe lân cận nên khi xung quanh có ít hơn 8 xe, các ô cuối trong tệp `.npz` chứa toàn số `0` ở `world frame` kèm `nbr_mask = False`. Nếu không xử lý mặt nạ ở cả ba chặng thì sẽ phát sinh ba lỗi ngầm khác nhau:
> 1. Ở bước `world_to_ego`, điểm `(0, 0)` của `world frame` nếu đem trừ vị trí xe `ego` (ví dụ đang ở $x_w = 400\text{ m}$) rồi quay sẽ biến thành một chiếc xe giả ở tọa độ $(-400\text{ m}, \dots)$ thay vì ô trống.
> 2. Ở bước `Normalizer.fit`, nếu tính gộp cả các ô `0` vào trung bình và độ lệch chuẩn thì thống kê vận tốc thực của dòng xe (`mean vx = 20,37 m/s` trên `v1`) sẽ bị kéo lệch theo tỷ lệ ô trống.
> 3. Ở bước `normalize_batch`, ngay cả khi ô đệm đã bằng `0.0` trong `ego frame`, phép chuẩn hóa tuyến tính $(0 - \mu) / \sigma$ sẽ biến nó thành $-\mu / \sigma \neq 0$ (ví dụ với `vx` là $-20,37 / 1,30 \approx -15,7$!). Đặt lại `0.0` tại `~nbr_mask` sau khi chuẩn hóa vừa giữ đúng hợp đồng tensor, vừa đảm bảo ô trống mang giá trị trung hòa bằng đúng kỳ vọng trung bình `0.0` của phân phối chuẩn hóa khi mô hình `MLP` nối phẳng vector đặc trưng."

### Câu 5: Hãy giải thích chi tiết từng thành phần trên hình [`results/figures/sample_window.png`](../../results/figures/sample_window.png) — tại sao trục tung lại hướng xuống dưới và bức hình này cho biết xe đang làm gì?

**Câu trả lời mẫu:**
> "Hình `results/figures/sample_window.png` vẽ mẫu số `#5085` của tập `train` (thuộc `episode_000126`, tại chỉ số khung `t = 57`, tương ứng thời điểm `11,6 s` kể từ đầu tập) trong hệ quy chiếu `ego frame` chưa chuẩn hóa (đơn vị mét):
> - **Hệ trục và lý do trục $y_{\text{ego}}$ hướng xuống:** Tâm xe `ego` hiện tại nằm đúng tại gốc `(0, 0)` (chấm tròn đỏ), trục hoành $+x_{\text{ego}}$ hướng thẳng theo mũi xe hiện tại. Trục tung được đảo chiều (`+y` từ `0` đến `+10 m` nằm phía dưới, `-y` từ `0` đến `-10 m` nằm phía trên) để khớp đúng góc nhìn từ trên xuống của `HighwayEnv` — nơi $+y$ tăng về phía **các làn bên phải** của người lái (trên hình là đi xuống làn phải, đi lên là sang làn trái).
> - **Lịch sử `ego` ($K = 5$, đường xanh dương liền nét):** 5 chấm tròn từ khoảng `x = -19 m` tiến đều dọc trục `y ≈ 0` về `(0, 0)`, cho thấy trong `0,8 s` vừa qua xe đang chạy thẳng ổn định ở khoảng `23–24 m/s`.
> - **Các xe lân cận (`nbr_hist`, hình thoi cam kèm mũi tên hướng và vệt chấm mờ):** Có 4 xe thật xung quanh đều nằm ở hai làn bên trái của `ego` (`y ≈ -4 m` và `y ≈ -8 m`, mỗi làn rộng `4 m`). Vệt 4 chấm cam mờ phía sau mỗi hình thoi là vị trí của các xe đó ở `t-4 .. t-1` quy chiếu về gốc hiện tại `t`, và mũi tên cam chỉ hướng $(\cos\Delta\psi, \sin\Delta\psi)$ tại khung `t` song song với trục `+x`.
> - **Quỹ đạo mục tiêu ($N = 10$, đường xanh lá đứt nét):** Từ `(0, 0)`, 5 điểm đầu vẫn tiến dọc làn hiện tại rồi từ điểm thứ 6 đến thứ 10 uốn mượt xuống phía `+y`, kết thúc tại `(47,33 m; +3,18 m)` sau `2,0 s` — thể hiện rõ chuyên gia `IDM`/`MOBIL` bắt đầu thực hiện thao tác **chuyển sang làn bên phải** với không gian phía trước bên phải hoàn toàn thông thoáng."
