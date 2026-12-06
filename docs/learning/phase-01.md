# Phase 1 — Thiết lập nền tảng, khảo sát API thực tế và tính tái lập

Tài liệu này giúp bạn nắm vững toàn bộ những gì đã xây dựng ở **Phase 1** trên nhánh `feat/01-setup` — từ cách bộ mô phỏng `highway-env` vận hành bên dưới, lý do chọn từng thiết kế kỹ thuật, các lỗi thực tế đã phát sinh và được sửa trong lịch sử Git, đến cách trả lời phỏng vấn vị trí **Machine Learning Engineer (E2E Driving / VLA)** bằng số liệu thật của dự án.

---

## 1. Đã xây dựng gì ở Phase 1?

Ở giai đoạn đầu tiên, dự án chưa huấn luyện mạng nơ-ron ngay mà xây dựng **khung kỹ thuật tái lập được (reproducible engineering foundation)** và kiểm chứng trực tiếp bộ mô phỏng đã cài đặt:

- **Đóng gói package và khoá phiên bản CPU:**
  - [`pyproject.toml`](../../pyproject.toml) và [`src/hwil/__init__.py`](../../src/hwil/__init__.py): định nghĩa package `hwil` (`0.1.0`) theo bố cục chuẩn `src/`, yêu cầu Python `>=3.12`, khai báo phụ thuộc chính, cấu hình `ruff`, `pytest` và chỉ mục wheel CPU riêng cho `torch`.
  - [`requirements.txt`](../../requirements.txt): khoá cứng phiên bản của toàn bộ **28 gói** (cả phụ thuộc trực tiếp lẫn phụ thuộc bắc cầu) trên Linux x86-64 với `torch==2.10.0+cpu`.
- **Quản lý cấu hình và truy vết nguồn gốc lần chạy (provenance):**
  - [`configs/base.yaml`](../../configs/base.yaml): cấu hình cơ sở cho môi trường `highway-v0` (quan sát `Kinematics`, tần số `15 Hz` / `5 Hz`, `dt: 0.2` giây, `K=5` khung lịch sử, `N=10` bước dự đoán, `seed: 1`).
  - [`src/hwil/config.py`](../../src/hwil/config.py): đọc YAML (`load_config`) hỗ trợ ghi đè lồng nhau an toàn, phân giải thư mục dữ liệu ngoài Git qua `$HWIL_DATA_ROOT` (`resolve_data_root`) và lưu cấu hình kèm mã `git commit` + cờ `dirty` (`save_run_config`).
- **Cố định tính ngẫu nhiên (seeding):**
  - [`src/hwil/seeding.py`](../../src/hwil/seeding.py): hàm `set_seed(seed)` đồng bộ bộ sinh số ngẫu nhiên của `random`, `numpy`, `torch` và bật chế độ thuật toán tất định (*deterministic algorithms*).
- **Khảo sát API thực tế và chạy thử chuyên gia IDM/MOBIL:**
  - [`scripts/inspect_env.py`](../../scripts/inspect_env.py): in phiên bản thư viện thật, danh sách 32 môi trường đăng ký của `highway-env`, cấu hình mặc định, không gian quan sát/hành động và hàm `install_idm_ego(env)` thay xe `ego` sang chuyên gia `IDMVehicle` để chạy thử 20 bước.
  - [`docs/api-notes.md`](../api-notes.md): ghi chép đầy đủ hành vi API đã kiểm chứng và đầu ra thực tế của script bằng tiếng Việt.
- **Kiểm thử tự động, CI và tài liệu quy chuẩn:**
  - Bộ test [`tests/test_config.py`](../../tests/test_config.py), [`tests/test_seeding.py`](../../tests/test_seeding.py), [`tests/test_env_smoke.py`](../../tests/test_env_smoke.py) (tổng cộng **7 bài kiểm thử**).
  - [`.github/workflows/ci.yml`](../../.github/workflows/ci.yml): pipeline GitHub Actions tự động kiểm tra `ruff check .`, `ruff format --check .` và `pytest -q` trên Python 3.12.
  - [`README.md`](../../README.md), [`docs/EXPERIMENTS.md`](../EXPERIMENTS.md), [`.gitignore`](../../.gitignore): tổng quan kiến trúc 8 giai đoạn, mẫu nhật ký thực nghiệm trung thực và quy tắc loại trừ tệp lớn khỏi Git.

---

## 2. Các khái niệm cốt lõi (giải thích cho người mới)

### 2.1. `gymnasium` và `highway-env`: vòng lặp tương tác `reset` / `step`

Hãy hình dung bộ mô phỏng giống như một trò chơi lái xe điều khiển bằng code Python thông qua giao diện chuẩn của thư viện **`gymnasium`** (`1.4.0`), còn **`highway-env`** (`1.12.2`) cung cấp bối cảnh đường cao tốc `highway-v0`:

1. **Tạo môi trường:** `gym.make("highway-v0", config=...)` khởi tạo mặt đường 4 làn và các xe xung quanh. Lưu ý `gym.make` bọc môi trường gốc trong các lớp kiểm tra (*wrappers* như giới hạn thời gian `TimeLimit`); muốn truy cập trực tiếp thuộc tính nội bộ của `highway-env` (như `env.vehicle` hay `env.road`), ta dùng `env = wrapped.unwrapped`.
2. **Đặt lại đầu ván (`reset`):** `obs, info = wrapped.reset(seed=1)` xếp xe của ta (**ego vehicle**) và các xe khác vào vị trí xuất phát xác định bởi `seed`, trả về khung quan sát đầu tiên `obs`.
3. **Bước tiến thời gian (`step`):** Mỗi lần gọi `obs, reward, terminated, truncated, info = wrapped.step(action)`, môi trường cho các xe di chuyển một nhịp rồi trả về:
   - `obs`: trạng thái mới nhận được.
   - `reward`: điểm thưởng (dùng trong Reinforcement Learning; với Imitation Learning của dự án này, ta quan tâm tới quỹ đạo và an toàn hơn là điểm thưởng).
   - `terminated`: kết thúc sớm do sự kiện vật lý (ví dụ **đâm xe**).
   - `truncated`: hết thời lượng tối đa của một ván (`duration: 40` giây) mà chưa va chạm.

### 2.2. Quan sát `Kinematics` và các kiểu hành động (`Action Types`)

Dự án **không** dùng ảnh camera (pixel), mà dùng quan sát có cấu trúc kiểu **`Kinematics`** (động học). Đây là lý do `README.md` nói rõ hệ thống là *language-conditioned policy*, chưa phải mô hình VLA (*Vision-Language-Action*) có thị giác thật.

Trong [`configs/base.yaml`](../../configs/base.yaml), mỗi quan sát là một bảng số `numpy.ndarray` kiểu `float32` kích thước **`(5, 5)`**:

- **5 hàng** tương ứng với **5 chiếc xe** (`vehicles_count: 5`):
  - **Hàng 0:** chính là xe chủ thể (**ego**), luôn dùng **tọa độ tuyệt đối** trên mặt đường mô phỏng.
  - **Hàng 1 đến 4:** tối đa 4 xe lân cận gần nhất (cả phía trước lẫn phía sau nhờ `see_behind: true`), sắp xếp tăng dần theo khoảng cách (`order: sorted`). Nếu xung quanh có ít hơn 4 xe, các hàng thừa sẽ được đệm số `0`.
- **5 cột** tương ứng với `features: [presence, x, y, vx, vy]`:
  - `presence`: `1.0` nếu hàng đó có xe thật, `0.0` nếu là hàng đệm trống.
  - `x`, `y`: vị trí dọc theo đường cao tốc và vị trí ngang qua các làn (đơn vị **mét** vì `normalize: false`).
  - `vx`, `vy`: vận tốc dọc và ngang (đơn vị **m/s** vì `normalize: false`).
  - Nhờ `absolute: false`, tọa độ và vận tốc của 4 xe lân cận được trừ đi giá trị tương ứng của xe `ego` (theo trục tọa độ thế giới của mô phỏng).

Về phía điều khiển, `highway-env` hỗ trợ 4 kiểu không gian hành động chính (đã kiểm tra bằng `action_factory` trong [`scripts/inspect_env.py`](../../scripts/inspect_env.py#L54-L62)):

| Kiểu hành động | Không gian `gymnasium` | Ý nghĩa thực tế |
|---|---|---|
| `ContinuousAction` | `Box(-1.0, 1.0, (2,), float32)` | Điều khiển liên tục 2 chiều: gia tốc (ga/phanh) và góc đánh lái (*steering*) — sẽ dùng ở Phase 5 khi bộ điều khiển `pure-pursuit`/`PID` lái xe. |
| `DiscreteMetaAction` | `Discrete(5)` | 5 lệnh mức cao: `0: LANE_LEFT`, `1: IDLE`, `2: LANE_RIGHT`, `3: FASTER`, `4: SLOWER` — đang để ở `base.yaml` khi cho chuyên gia chạy cùng lệnh `IDLE`. |
| `DiscreteAction` | `Discrete(9)` | Lưới rời rạc kết hợp 3 mức gia tốc × 3 mức đánh lái. |
| `MultiAgentAction` | `Tuple(Discrete(5))` | Điều khiển nhiều xe `ego` cùng lúc (dự án này chỉ điều khiển 1 xe: `controlled_vehicles: 1`). |

### 2.3. `IDM` và `MOBIL` là gì? Vì sao dùng làm "chuyên gia" (Expert)?

Trong học bắt chước (*Imitation Learning*), mô hình học lái bằng cách quan sát một "người thầy" (**expert**). Ở đây, người thầy là cặp thuật toán quy tắc cổ điển đã tích hợp sẵn trong lớp `IDMVehicle` của `highway-env`:

- **IDM (*Intelligent Driver Model*):** công thức toán học điều khiển **theo phương dọc** (tăng tốc / giữ khoảng cách / phanh). Nếu đường thoáng, xe tăng tốc mượt tới vận tốc mong muốn; nếu tiến sát xe trước hoặc xe trước chạy chậm, IDM tự giảm ga/phanh để giữ khoảng cách an toàn theo thời gian bám đuôi.
- **MOBIL (*Minimizing Overall Braking Induced by Lane Changes*):** bộ quy tắc quyết định **chuyển làn ngang**. Nó đặt 2 câu hỏi trước khi đổi làn:
  1. *Tiêu chí an toàn (Safety):* Nếu mình tạt sang làn bên cạnh, xe đang lao tới từ phía sau ở làn đó có bị ép phanh gấp quá ngưỡng nguy hiểm không?
  2. *Tiêu chí lợi ích (Incentive):* Đổi làn có giúp mình tăng gia tốc đủ nhiều (thoát khỏi xe chậm phía trước) sau khi đã trừ đi phần bất tiện gây ra cho các xe xung quanh không?

**Vì sao chọn IDM/MOBIL làm chuyên gia?**
1. **Miễn phí, sẵn có và tái lập 100%:** có thể sinh hàng nghìn tập dữ liệu sạch trên CPU mà không cần vô-lăng hay người lái thật; đặc biệt ở **Phase 6 (DAgger)**, ta cần hỏi chuyên gia *"tại trạng thái mới này thì nên đi đâu tiếp?"* ngay trong vòng lặp mô phỏng — người thật không thể ngồi gán nhãn tự động từng bước như vậy, còn `IDMVehicle` làm được tức thì.
2. **Đủ hành vi phi tầm thường:** kết hợp giữ tốc độ, phanh tránh va chạm và vượt xe đổi làn (như ở `seed=1`, xe tự chuyển từ làn `1` sang làn `0` ở `t=1.20s` rồi chuyển lại làn `1` ở `t=2.20s`).
3. **Trung thực về giới hạn:** IDM/MOBIL vẫn chỉ là bộ quy tắc xác định và đôi khi vẫn có thể gặp tình huống kẹt/va chạm trong giao thông dày đặc (đó là lý do Phase 2 sẽ phải lọc bỏ các `episode` mà chính chuyên gia gặp tai nạn).

### 2.4. `simulation_frequency` (15 Hz) vs `policy_frequency` (5 Hz) và `dt = 0.2 s`

Người mới rất dễ nhầm hai tần số này trong mô phỏng vật lý:

```mermaid
flowchart LR
    S0["t = 0.00 s (Khung quan sát 0)"] --> P1["Bước vật lý 1 (+1/15 s)"]
    P1 --> P2["Bước vật lý 2 (+1/15 s)"]
    P2 --> S1["t = 0.20 s (Bước vật lý 3 -> Khung quan sát 1)"]
```

- **`simulation_frequency: 15` (Hz):** Tần số tích phân vật lý bên trong bộ mô phỏng. Cứ mỗi $\Delta t_{\text{physics}} = \frac{1}{15} \approx 0.0667$ giây, simulator cập nhật lại vị trí, vận tốc và kiểm tra va chạm của mọi xe. Nếu tần số này quá thấp, xe đi nhanh sẽ "nhảy cóc" xuyên qua nhau mà không phát hiện va chạm.
- **`policy_frequency: 5` (Hz):** Tần số mà mô hình AI nhận quan sát mới và ra quyết định (mỗi lần gọi `env.step()`). Mặc định của `highway-v0` chỉ là `1 Hz` (1 giây mới nhìn đường một lần — quá thưa để lái xe ở tốc độ ~20–25 m/s vì 1 giây xe đã trôi đi gần 25 mét!). Dự án tăng lên **`5 Hz`**, tức:
  $$\text{dt} = \frac{1}{\text{policy\_frequency}} = \frac{1}{5} = 0.2\text{ giây}$$
- Mỗi lần gọi `env.step(...)`, simulator chạy ngầm $\frac{15}{5} = 3$ bước vật lý liên tiếp.
- Với cấu hình chuỗi trong `base.yaml`:
  - **`history_frames: 5` ($K=5$):** gồm 4 khung quá khứ + 1 khung hiện tại, cách đều `0.2 s` $\rightarrow$ nhìn lại **$4 \times 0.2 = 0.8$ giây** lịch sử chuyển động.
  - **`prediction_steps: 10` ($N=10$):** dự đoán 10 `waypoint` kế tiếp cách đều `0.2 s` $\rightarrow$ hoạch định quỹ đạo **$10 \times 0.2 = 2.0$ giây** tương lai.

### 2.5. `seed` và tính tái lập (Reproducibility)

Trong Python và Học máy, có ít nhất **4 nguồn ngẫu nhiên độc lập**: thư viện chuẩn `random`, `numpy.random`, `torch` (khởi tạo trọng số mạng, `DataLoader` shuffle) và bộ sinh ngẫu nhiên riêng bên trong môi trường `gymnasium`.

Nếu không cố định tất cả, hôm nay bạn sửa code thấy mô hình tốt hơn 2%, bạn sẽ không biết là nhờ thuật toán tốt thật hay chỉ do hên xui bốc trúng `seed` dễ! Do đó [`src/hwil/seeding.py`](../../src/hwil/seeding.py) thiết lập đồng thời:
- `random.seed(seed)`, `np.random.seed(seed)`, `torch.manual_seed(seed)` để khoá chuỗi số giả ngẫu nhiên.
- `torch.use_deterministic_algorithms(True)` cùng `cudnn.deterministic = True`, `cudnn.benchmark = False` để bắt buộc PyTorch chọn các phép toán cho kết quả giống hệt nhau qua từng lần chạy (tránh sai lệch dấu phẩy động không tất định).
- Riêng môi trường mô phỏng được truyền tường minh qua `wrapped.reset(seed=...)`.

### 2.6. Khoá phiên bản (Pinning) và CPU Wheel của PyTorch

- **Khoá phiên bản (*Version Pinning*):** Nếu chỉ ghi `gymnasium` hay `highway-env` không kèm số phiên bản, vài tháng sau thư viện ra bản mới đổi công thức tính vận tốc hoặc đổi định dạng `obs`, toàn bộ code cũ sẽ gãy hoặc âm thầm cho kết quả khác. Dự án khoá chặt bằng `==` trong cả [`pyproject.toml`](../../pyproject.toml) (7 gói runtime + 2 gói dev) lẫn [`requirements.txt`](../../requirements.txt) (đầy đủ 28 gói).
- **CPU Wheel của PyTorch (`torch==2.10.0+cpu`):** Một gói `.whl` (*wheel*) là bản biên dịch sẵn của thư viện Python. Mặc định trên PyPI, `pip install torch` trên Linux sẽ tải bản kèm toàn bộ thư viện GPU NVIDIA (`CUDA`, `cuDNN`, `NCCL`...) nặng hàng **gigabyte**, trong khi mô hình của dự án nhỏ gọn, chạy hoàn toàn trên CPU local và trên máy ảo GitHub Actions không có GPU. Bản `+cpu` từ `https://download.pytorch.org/whl/cpu` bỏ toàn bộ phần CUDA (`torch.version.cuda` trả về `None`), nhẹ hơn nhiều lần, cài và cache cực nhanh mà API `torch.nn` / `torch.Tensor` không đổi.

### 2.7. CI, `ruff` và `pytest` là gì?

- **`ruff` (`0.17.6`):** công cụ kiểm tra mã nguồn (*linter*) và định dạng code (*formatter*) viết bằng Rust, chạy trong tích tắc:
  - `ruff check .` bắt lỗi cú pháp, biến thừa chưa dùng, thứ tự `import` lộn xộn (bộ quy tắc `E`, `F`, `I` trong `pyproject.toml`, độ dài dòng tối đa `100`).
  - `ruff format --check .` đảm bảo toàn bộ file Python tuân thủ đúng một chuẩn trình bày thống nhất.
- **`pytest` (`9.2.0`):** framework chạy kiểm thử tự động các hàm trong `tests/`. Cờ `--strict-markers` trong `pyproject.toml` buộc mọi nhãn đánh dấu test (như `@pytest.mark.smoke` cho bài test tích hợp chạy mô phỏng thật) phải được khai báo rõ ràng, tránh gõ nhầm tên marker (`@pytest.mark.smke`) mà không ai phát hiện.
- **CI (*Continuous Integration* — Tích hợp liên tục):** cấu hình tại [`.github/workflows/ci.yml`](../../.github/workflows/ci.yml). Mỗi khi có `push` hoặc mở `pull_request` lên GitHub, một máy ảo Ubuntu sạch (`ubuntu-latest`) tự động cài Python `3.12`, cài `uv 0.13.7`, cài đúng `requirements.txt` rồi chạy `ruff check`, `ruff format --check` và `pytest -q`. Nó loại bỏ triệt để căn bệnh *"chạy được trên máy em nhưng lỗi trên máy người chấm"*.

---

## 3. Vì sao chọn từng thiết kế? (So sánh với các phương án thay thế)

Trong phỏng vấn kỹ thuật, nhà tuyển dụng hiếm khi chỉ hỏi *"bạn dùng thư viện gì"*, mà luôn hỏi *"tại sao chọn cách đó thay vì cách X, Y?"*. Bảng và phân tích dưới đây là câu trả lời trực diện cho từng quyết định ở Phase 1:

### 3.1. Cấu hình bằng YAML thuần + `config.py` vs `argparse` vs `Hydra`

| Phương án | Ưu điểm | Nhược điểm trong bối cảnh dự án | Quyết định |
|---|---|---|---|
| **`argparse` thuần** | Có sẵn trong Python chuẩn | Tham số nằm rải rác ở các file `scripts/*.py`; khó biểu diễn cấu trúc lồng sâu như `env.config.observation`; dễ lệch giá trị mặc định giữa lúc train và lúc eval. | Loại cho phần lưu siêu tham số (chỉ dùng CLI mỏng để trỏ tới file YAML). |
| **`Hydra` / `OmegaConf`** | Ghép nối cấu hình mạnh, hỗ trợ sweep | Quá nặng cho repo nhỏ; tự động đổi thư mục làm việc (`cwd`) dễ gây nhầm đường dẫn; tạo tầng trừu tượng phức tạp khiến người mới khó đọc hiểu luồng dữ liệu. | Loại vì *over-engineering*. |
| **YAML + [`src/hwil/config.py`](../../src/hwil/config.py)** | Chỉ 49 dòng code dễ đọc từ đầu đến cuối; cấu trúc cây khớp 1-1 với dict của `highway-env`; hỗ trợ ghi đè lồng nhau (`_merge_overrides` có `deepcopy` để không làm bẩn dict truyền vào) | Cần tự viết vài chục dòng kiểm tra kiểu và gộp dict | **Chọn** — tối ưu giữa sự minh bạch, gọn nhẹ và dễ lưu kèm checkpoint. |

### 3.2. Lưu `git commit` hash kèm cờ `dirty` trong `save_run_config`

- **Tại sao không chỉ lưu mỗi file `config.yaml`?** Hai lần chạy có thể dùng chung một file `configs/base.yaml`, nhưng code hàm xử lý dữ liệu hoặc kiến trúc mạng trong `src/hwil/` đã thay đổi giữa hai commit. Không có `commit` SHA thì không biết mô hình sinh ra từ phiên bản code nào.
- **Tại sao phải thêm cờ `dirty: true/false`?** Giả sử bạn đang ở commit `abc1234`, bạn sửa thử một dòng công thức trong `src/hwil/`, **chưa `git commit`** mà chạy thử ngay. Khi đó `git rev-parse HEAD` vẫn báo `abc1234`! Nhờ chạy thêm `git status --porcelain --untracked-files=normal` ([`src/hwil/config.py`](../../src/hwil/config.py#L40-L44)), hàm `save_run_config` ghi lại `dirty: true` nếu thư mục làm việc có bất kỳ sửa đổi hay tệp mới chưa được theo dõi nào. Nhìn vào `dirty: false`, ta dám khẳng định 100% kết quả tái tạo lại được từ đúng commit đó.
- **Phương án thay thế:** Dùng nền tảng quản lý thí nghiệm như *Weights & Biases (W&B)* hoặc *MLflow*. Dự án không dùng vì muốn mọi kết quả tự chứa cục bộ (*self-contained*), chạy offline trên CPU mà không bắt người chấm bài phải tạo tài khoản hay dựng server.

### 3.3. Đặt dữ liệu ngoài Git qua `$HWIL_DATA_ROOT` (mặc định `./data`)

- **Vấn đề nếu đưa dữ liệu/checkpoint vào Git:** Các tệp quỹ đạo `.npz` và trọng số mạng `.pt` là tệp nhị phân lớn. Đưa vào Git sẽ làm phình thư mục `.git` vĩnh viễn (kể cả khi xoá ở commit sau, dữ liệu vẫn nằm trong lịch sử) và chạm giới hạn tệp của GitHub.
- **Vì sao dùng biến môi trường `$HWIL_DATA_ROOT` thay vì gán cứng `./data`?**
  - Khi phát triển theo nhiều nhánh / nhiều *git worktree* song song (ví dụ `feat-01-setup`, `feat-02-data`...), đặt `HWIL_DATA_ROOT=/home/hau/orca/workspaces/highway-imitation/hwil-data` giúp mọi nhánh trỏ chung về một kho dữ liệu duy nhất ngoài cây mã nguồn mà không phải copy hàng trăm MB qua lại.
  - Nếu người dùng mới clone repo về máy cá nhân mà chưa đặt biến môi trường, hàm `resolve_data_root()` ([`src/hwil/config.py`](../../src/hwil/config.py#L33-L35)) tự động rơi về `./data` (đã được chặn sẵn bởi `/data/` trong [`.gitignore`](../../.gitignore)), đảm bảo chạy được ngay lập tức (*zero-config fallback*).
- **Phương án thay thế:** *Git LFS* hoặc *DVC* (tốn băng thông/cấu hình remote storage không cần thiết cho bài toán có thể tự sinh lại dữ liệu chuyên gia từ `seed` chỉ trong vài phút trên CPU).

### 3.4. Dùng `IDMVehicle.create_from(original)` để thay xe `ego`

Khi kiểm tra mã nguồn thực tế của `highway-env==1.12.2` (ghi lại tại [`docs/api-notes.md`](../api-notes.md#L32-L43)), ta phát hiện một chi tiết cực kỳ quan trọng mà nếu chỉ đoán mò API sẽ viết sai:

1. Trong `highway-v0`, với `action.type = DiscreteMetaAction`, hàm `reset()` tạo xe `ego` thuộc lớp **`MDPVehicle`**, không phải `IDMVehicle` (`other_vehicles_type` chỉ áp dụng cho các xe xung quanh!). Nếu chỉ truyền lệnh `IDLE` cho `MDPVehicle`, xe `ego` sẽ cứ giữ nguyên tốc độ và làn hiện tại rồi tông thẳng vào đuôi xe chậm phía trước.
2. **Tại sao không khởi tạo mới `IDMVehicle(env.road, ...)`?** Vì `wrapped.reset(seed=...)` vừa tính toán xong vị trí xuất phát, làn xuất phát, vận tốc ban đầu và khoảng cách an toàn `ego_spacing` cho xe `original`. Gọi **`IDMVehicle.create_from(original)`** ([`scripts/inspect_env.py`](../../scripts/inspect_env.py#L18-L25)) sao chép nguyên vẹn toàn bộ trạng thái vật lý ban đầu đó sang đối tượng `IDMVehicle` mới (với `enable_lane_change = True`, tức bật sẵn MOBIL).
3. **Tại sao phải gán ở CẢ HAI NƠI?**
   ```python
   env.road.vehicles[env.road.vehicles.index(original)] = expert
   env.vehicle = expert
   ```
   - `env.road.vehicles` là danh sách mà vòng lặp vật lý `Road.act()` và `Road.step()` duyệt qua để cập nhật gia tốc IDM/MOBIL và di chuyển từng xe. Nếu quên dòng đầu, chiếc `original` cũ vẫn nằm trên đường như một "bóng ma" còn `expert` đứng yên!
   - `env.vehicle = expert` kích hoạt `@vehicle.setter` của `AbstractEnv` để cập nhật `env.controlled_vehicles = [expert]`, nhờ đó hàm trích xuất quan sát `Kinematics` và kiểm tra va chạm đọc đúng từ chiếc `expert` mới.
   - Cuối cùng, ở mỗi bước `wrapped.step(idle)`, ta truyền mã hành động hợp lệ `IDLE` (`1`) để thoả mãn kiểm tra kiểu của `gymnasium`, trong khi bên dưới `IDMVehicle.act()` tự tính gia tốc IDM và quyết định đổi làn MOBIL.

### 3.5. Quản lý môi trường bằng `uv` thay vì `pip`/`venv` hay `conda`

- **So với `pip` + `python -m venv`:** `uv` (`0.13.7`) giải quyết phụ thuộc và giải nén wheel bằng Rust nhanh hơn gấp nhiều lần, tự động tìm/quản lý đúng Python `3.12` (`uv venv --python 3.12`), đồng thời hỗ trợ định tuyến nguồn tải gói theo từng thư viện (`[tool.uv.sources]`) mà `pip` chuẩn không làm được gọn gàng.
- **So với `conda`:** Môi trường `conda` nặng, thời gian khởi tạo trên CI lâu và thường xuyên xảy ra xung đột khi trộn gói từ `conda-forge` với các gói chỉ có bản mới trên PyPI như `highway-env==1.12.2` hay `gymnasium==1.4.0`.

---

## 4. Điều gì đã sai và được sửa? (Từ lịch sử Git thật `main..HEAD`)

Nhà tuyển dụng đánh giá rất cao ứng viên trung thực về những lỗi thực tế đã gặp và cách xử lý có hệ thống. Xem lịch sử thật trên nhánh `feat/01-setup` (`git log --oneline main..HEAD`), có các vấn đề thực tế đã phát sinh và được khắc phục bằng commit riêng thay vì xoá dấu vết:

### 4.1. Lỗi chỉ mục phụ toàn cục che khuất phiên bản NumPy (`a8bb5f3`)

- **Commit sửa lỗi:** `a8bb5f3` — `fix: scope the CPU wheel index to torch`
- **Chuyện gì đã xảy ra?**
  Ở commit khởi tạo package đầu tiên (`39e300d`), tệp `requirements.txt` dùng dòng cấu hình quen thuộc của `pip`:
  ```text
  --extra-index-url https://download.pytorch.org/whl/cpu
  ```
  Kho wheel CPU của PyTorch không chỉ chứa mỗi `torch`, mà còn lưu kèm bản dựng cũ của một vài thư viện phụ trợ như **`numpy`**, nhưng **không có** bản `numpy==2.5.5` mà dự án đã khoá. Theo chiến lược tra cứu chỉ mục mặc định của `uv` khi gặp `--extra-index-url` toàn cục, kho phụ này đã che khuất (*hid*) bản phát hành `numpy==2.5.5` trên PyPI khi chạy cài đặt mới hoàn toàn (*clean uv install*), làm quá trình phân giải gói thất bại.
- **Cách sửa triệt để:**
  Xoá `--extra-index-url` khỏi [`requirements.txt`](../../requirements.txt), chuyển sang khai báo chỉ mục có phạm vi hẹp (*scoped / explicit index*) trong [`pyproject.toml`](../../pyproject.toml#L29-L35):
  ```toml
  [tool.uv.sources]
  torch = { index = "pytorch-cpu" }

  [[tool.uv.index]]
  name = "pytorch-cpu"
  url = "https://download.pytorch.org/whl/cpu"
  explicit = true
  ```
  Cờ `explicit = true` ra lệnh cho `uv`: **chỉ** gói nào được chỉ đích danh trong `[tool.uv.sources]` (ở đây duy nhất là `torch`) mới được tìm trên `pytorch-cpu`; toàn bộ 27 gói còn lại (`numpy==2.5.5`, `gymnasium==1.4.0`...) luôn lấy trực tiếp từ PyPI chuẩn. Đồng thời đây cũng là thực hành bảo mật tốt hơn (tránh rủi ro *dependency confusion* giữa hai kho gói).

### 4.2. Lệch mô tả cấu trúc thư mục và câu lệnh cài đặt khi viết tài liệu song song (`926fe86`)

- **Commit sửa lỗi:** `926fe86` — `docs: align README layout and setup commands with the real package`
- **Chuyện gì đã xảy ra?**
  Trong Phase 1, nhánh viết tài liệu tiếng Việt (`docs/01-vietnamese-docs`, gộp vào `feat/01-setup` ở merge commit `796a069`) được soạn song song với lúc xây dựng package. Do viết trước khi chốt code, `README.md` đã vẽ cây thư mục `src/hwil/` gồm các **thư mục con** (`config/`, `data/`, `models/`...) và ghi lệnh cài đặt là `uv pip install -e ".[dev]"` (bỏ sót `-r requirements.txt` và thiếu bước `ruff format --check .`). Trong khi đó, package thực tế sử dụng thiết kế **module phẳng** (`src/hwil/seeding.py`, `src/hwil/config.py`...) gọn nhẹ hơn nhiều.
- **Cách sửa:**
  Đối chiếu lại trực tiếp với cây thư mục thật và `.github/workflows/ci.yml`: sửa sơ đồ trong [`README.md`](../../README.md#L57-L78) sang đúng danh sách các tệp `.py` (thêm `seeding.py`), cập nhật lệnh cài đặt thành `uv pip install -r requirements.txt -e ".[dev]"` để người đọc cài đúng bộ 28 gói đã ghim, và bổ sung `ruff format --check .` cùng `.venv/bin/python scripts/inspect_env.py`.

### 4.3. Hai điều chỉnh thực tế khác đáng chú ý trong quá trình dựng Phase 1

- **Đổi `seed` cơ sở từ `42` sang `1` để bài smoke test thực sự kiểm chứng được MOBIL (`8122883`):**
  Ở commit `7d7b8f3`, `configs/base.yaml` ban đầu đặt `seed: 42`. Khi viết [`scripts/inspect_env.py`](../../scripts/inspect_env.py) và [`tests/test_env_smoke.py`](../../tests/test_env_smoke.py) ở commit `8122883`, mục tiêu không chỉ là kiểm tra xe chạy thẳng mà phải xác nhận chuyên gia `IDMVehicle` **thực sự đổi làn bằng MOBIL** trong cửa sổ 20 bước ngắn ngủi (4.0 giây). Chuyển sang `seed: 1` tạo ra tình huống giao thông tất định mà xe `ego` đổi làn ngay ở bước 6 (`t = 1.20s`, từ làn `1` sang làn `0`), cho phép đặt khẳng định chặt `assert expert.lane_index != start_lane` trong smoke test.
- **Mở lại `results/` và chặn rác build cục bộ trong `.gitignore` (`95b9bae`):**
  Tệp `.gitignore` cũ có từ mẫu ban đầu đã chặn cả thư mục `results/` (kèm ghi chú cũ về Google Drive), nhưng lại thiếu `*.egg-info/`, `.pytest_cache/` và `.ruff_cache/` sinh ra khi cài editable package (`-e .`) và chạy kiểm thử. Commit `95b9bae` xoá `results/` khỏi danh sách bị chặn (để các phase sau commit được bảng số liệu và biểu đồ nhỏ) và bổ sung đầy đủ các mẫu thư mục đệm cục bộ.

---

## 5. 5 câu hỏi phỏng vấn thực chiến (kèm câu trả lời mẫu dựa trên số liệu thật)

> **Lưu ý khi đi phỏng vấn:** Mọi con số dưới đây đều lấy trực tiếp từ môi trường đã chạy thật của repo (`Python 3.12.15`, `uv 0.13.7`, `pytest 9.2.0`, `ruff 0.17.6`). Bạn có thể tự kiểm tra lại bất kỳ lúc nào bằng `.venv/bin/python scripts/inspect_env.py` và `.venv/bin/pytest -v`.

### Câu 1: Hãy mô tả chính xác đầu vào quan sát và bước thời gian của hệ thống. Tại sao bạn không để cấu hình tần số mặc định của `highway-env`?

**Câu trả lời mẫu:**
> "Trên `highway-env==1.12.2` và `gymnasium==1.4.0` với môi trường `highway-v0`, em dùng quan sát `Kinematics` trả về tensor/mảng `float32` có shape **`(5, 5)`**, tương ứng với 5 xe (hàng đầu là xe `ego` ở tọa độ tuyệt đối, 4 hàng sau là tối đa 4 xe lân cận gần nhất tính cả phía sau nhờ `see_behind: true`, biểu diễn tương đối so với `ego` do `absolute: false`) nhân với 5 đặc trưng `[presence, x, y, vx, vy]` giữ nguyên đơn vị vật lý mét và m/s (`normalize: false`).
>
> Về tần số, mặc định của `highway-v0` chạy vật lý ở `simulation_frequency = 15 Hz` nhưng `policy_frequency` chỉ là **`1 Hz`** — nghĩa là mỗi giây mô hình mới quan sát và điều khiển một lần. Ở vận tốc cao tốc khoảng `20–25 m/s` (ví dụ ở `seed=1`, bước 1 xe chạy `24.492 m/s`), `1 giây` tương đương gần `25 mét` mù thông tin, quá thưa để phản ứng tránh va chạm hay bám quỹ đạo mượt. Vì vậy em giữ tần số vật lý ở **`15 Hz`** ($\Delta t_{\text{physics}} = 1/15 \approx 0.0667\text{ s}$) và nâng `policy_frequency` lên **`5 Hz`**, tức mỗi bước `env.step()` gộp đúng **3 bước vật lý** và cách nhau **`dt = 0.2 s`**. Với cửa sổ lịch sử $K=5$ khung và dự đoán $N=10$ bước, mô hình nhìn lại **`0.8 s`** quá khứ (từ $t - 0.8\text{ s}$ đến $t$) để dự đoán quỹ đạo **`2.0 s`** phía trước."

### Câu 2: Trong `highway-v0`, các xe khác vốn đã chạy theo `IDMVehicle`, vậy tại sao bạn phải viết riêng hàm `install_idm_ego` để thu thập dữ liệu chuyên gia?

**Câu trả lời mẫu:**
> "Khi em đọc trực tiếp mã nguồn đã cài của `highway-env==1.12.2` thay vì đoán qua tài liệu, em thấy khóa `other_vehicles_type` chỉ quyết định lớp của các phương tiện xung quanh, còn xe `ego` được tạo dựa theo `action_type.vehicle_class`. Với `DiscreteMetaAction`, `reset()` sinh ra xe `ego` thuộc lớp **`MDPVehicle`** — lớp này chỉ đổi làn hoặc đổi tốc độ mục tiêu khi có lệnh rời rạc bên ngoài truyền vào, chứ không tự chạy thuật toán IDM/MOBIL.
>
> Để biến `ego` thành chuyên gia thực thụ mà không làm hỏng trạng thái khởi tạo ngẫu nhiên theo `seed`, ngay sau `reset(seed=...)`, hàm `install_idm_ego` gọi `IDMVehicle.create_from(original)` để sao chép nguyên vị trí, vận tốc, góc hướng và làn xuất phát sang một thực thể `IDMVehicle` (có `enable_lane_change=True`). Điểm mấu chốt là phải thay thế đối tượng ở **cả hai nơi**: trong danh sách `env.road.vehicles` (để vòng lặp vật lý `Road.act()` gọi `IDMVehicle.act()` tính gia tốc IDM và đổi làn MOBIL ở từng bước `1/15 s`) và gán vào thuộc tính `env.vehicle` (để setter của `AbstractEnv` cập nhật danh sách xe được điều khiển phục vụ trích xuất quan sát). Ở bài smoke test với `seed=1` khi truyền lệnh `IDLE`, xe xuất phát ở làn `('0', '1', 1)` với tốc độ `24.492 m/s` và tự động thực hiện chuyển sang làn `('0', '1', 0)` ngay tại bước thứ 6 (`t = 1.20 s`)."

### Câu 3: Làm thế nào bạn đảm bảo một kết quả huấn luyện hay đánh giá trong repo có thể tái lập chính xác trên máy khác (và cả trên CI)?

**Câu trả lời mẫu:**
> "Em kiểm soát tính tái lập ở 4 tầng độc lập:
> 1. **Môi trường & gói thư viện:** dùng Python `3.12` (`3.12.15`) quản lý qua `uv` (`0.13.7`), khoá cứng phiên bản của toàn bộ **28 gói** trong `requirements.txt` (như `torch==2.10.0+cpu`, `numpy==2.5.5`, `gymnasium==1.4.0`, `highway-env==1.12.2`). Em cũng từng gặp lỗi thực tế khi `--extra-index-url` của PyTorch CPU làm che khuất `numpy==2.5.5` lúc cài sạch, nên đã cô lập chỉ mục `pytorch-cpu` với `explicit = true` trong `pyproject.toml` chỉ dành riêng cho `torch`.
> 2. **Nguồn ngẫu nhiên:** hàm `set_seed()` cố định đồng thời `random`, `numpy.random`, `torch.manual_seed`, bật `torch.use_deterministic_algorithms(True)` và tắt `cudnn.benchmark`; còn simulator nhận `seed` tường minh qua `env.reset(seed=...)`.
> 3. **Cấu hình & truy vết mã nguồn:** mọi siêu tham số nằm trong file YAML thay vì gán cứng trong code. Khi lưu một lần chạy, `save_run_config()` ghi lại bản chụp cấu hình thực tế kèm mã `git commit` (`HEAD`) **và cả cờ `dirty`** lấy từ `git status --porcelain --untracked-files=normal` để phát hiện ngay nếu kết quả được chạy từ working tree có code chưa commit.
> 4. **Kiểm chứng tự động trên CI:** GitHub Actions dựng lại môi trường từ đầu trên Ubuntu và chạy `ruff check .`, `ruff format --check .` cùng `pytest -q` trên mỗi lần push/PR."

### Câu 4: Bộ kiểm thử ở Phase 1 hiện kiểm tra những gì, mất bao lâu trên CPU, và vì sao bạn tách nhãn `@pytest.mark.smoke`?

**Câu trả lời mẫu:**
> "Hiện tại Phase 1 có **7 bài kiểm thử** chạy xanh hoàn toàn trong khoảng **4.2 đến 7.1 giây** trên CPU tùy tải hệ thống (khi chạy độc lập thường khoảng `4.2–4.9 s`):
> - **5 bài trong `tests/test_config.py`:** kiểm tra đọc `configs/base.yaml` kèm ghi đè lồng nhau mà không làm biến đổi dict đầu vào (`deepcopy`), từ chối file YAML không phải kiểu ánh xạ (`dict`), phân giải `$HWIL_DATA_ROOT` (mặc định rơi về `./data` khi chưa đặt biến môi trường), và kiểm tra `save_run_config` trên một kho Git tạm cho cả 2 trường hợp `dirty=False` và `dirty=True`.
> - **1 bài trong `tests/test_seeding.py`:** xác nhận cùng `seed=42` sinh ra dãy số hệt nhau trên cả `random`, `numpy` và `torch`, đồng thời xác nhận cờ thuật toán tất định đã bật.
> - **1 bài tích hợp `@pytest.mark.smoke` trong `tests/test_env_smoke.py`:** khởi tạo thật `highway-v0`, kiểm tra shape `(5, 5)`, kiểm tra `simulation_frequency` chia hết cho `policy_frequency` (`15 % 5 == 0`) và `dt == 0.2 s`, gắn chuyên gia `IDMVehicle` rồi chạy 20 bước (`60` bước vật lý, tương ứng `4.0 s` mô phỏng), kiểm tra mọi giá trị hữu hạn (`np.isfinite`), không va chạm và xác nhận chuyên gia thực sự di chuyển, thay đổi tốc độ lẫn đổi làn.
>
> Gần như toàn bộ ~4 giây chạy test nằm ở thời gian import thư viện và bước qua simulator trong bài `smoke`, còn 6 unit test thuần logic chỉ mất vài phần trăm giây. Việc gắn `@pytest.mark.smoke` kết hợp `--strict-markers` giúp các phase sau có thể chạy riêng nhóm unit test tức thì (`pytest -m 'not smoke'`) khi đang sửa code nhanh, hoặc chạy riêng kiểm tra tích hợp simulator (`pytest -m smoke`)."

### Câu 5: Dự án tự nhận là "Language-Conditioned Imitation Learning", vậy nó khác gì với một hệ thống End-to-End Driving / VLA ngoài thực tế công nghiệp (như ở VinFast ADAS hay Phenikaa-X)?

**Câu trả lời mẫu:**
> "Em phân biệt rất rõ ranh giới này ngay trong `README.md` để không phóng đại phạm vi dự án:
> 1. **Về đầu vào cảm biến (Perception):** Một mô hình VLA hay E2E Driving thực thụ nhận ảnh đa camera hoặc đám mây điểm LiDAR thô, phải giải bài toán trích xuất đặc trưng thị giác dưới nhiễu ánh sáng, thời tiết và che khuất. Hệ thống của em nhận trực tiếp vector trạng thái động học `Kinematics (5, 5)` sạch từ simulator — tức giả định tầng Perception/Tracking phía trước đã giải xong.
> 2. **Về chuyên gia và môi trường:** Dữ liệu mẫu ở đây đến từ bộ quy tắc `IDM`/`MOBIL` trên đường phẳng 2D của `highway-env`, chưa có động lực học lốp phức tạp, độ trễ cơ cấu chấp hành thực tế hay hành vi bất quy tắc của người tham gia giao thông thật.
> 3. **Điểm tương đồng cốt lõi có giá trị chuyển giao trực tiếp:** Toàn bộ phần khung kiến trúc phía sau mà dự án đi qua — biến đổi hệ quy chiếu về `ego frame`, chống rò rỉ dữ liệu bằng cách chia tập theo `episode`, đối sánh mô hình đơn khung (`MLP`) với chuỗi thời gian nhân quả (`Causal Transformer`), khắc phục sai số tích lũy (*covariate shift*) giữa open-loop và closed-loop bằng **DAgger**, tách rời mạng dự đoán `waypoint` với tầng kiểm tra an toàn (*safety layer* + phanh `fallback`) và bộ điều khiển `pure-pursuit`/`PID`, từ chối câu lệnh ngôn ngữ bất khả thi và đo độ trễ `p50`/`p95` cùng tuổi quan sát (*observation age*) trên CPU — đều chính là các bài toán kỹ thuật xương sống của một pipeline tự hành ngoài đời thực."
