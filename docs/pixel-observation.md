# Quan sát ảnh cho Phase 10

Phase 10 sẽ đo tác động của việc thay đầu vào kinematics bằng ảnh khi giữ cùng expert IDM/MOBIL,
cùng cách chia tập theo episode và cùng quy trình đánh giá closed-loop. Phần chuẩn bị này gồm cấu
hình quan sát, hàm cắt lịch sử theo thời gian và CNN tạo embedding cho waypoint head.

## API đã kiểm tra trên Windows

Probe chạy trên Windows 11 (build 26300), Intel Core i5-11400H, Python `3.12.10`,
`gymnasium==1.4.0`, `highway-env==1.12.2`, `pygame-ce==2.5.8` (SDL `2.32.10`),
`numpy==2.5.5` và `torch==2.10.0+cpu`. Môi trường `highway-v0` giữ `DiscreteMetaAction`
với không gian `Discrete(5)`, mô phỏng 15 Hz và trả quan sát ở 5 Hz. Ba cấu hình đo kết thúc ở
cùng vị trí, vận tốc và làn của ego IDM với seed 1.

`observation_factory` trong `highway_env/envs/common/observation.py` đăng ký một kiểu quan sát từ ảnh
render, `GrayscaleObservation`. `OccupancyGrid` biểu diễn trạng thái lên lưới. Với `Kinematics`,
`reset` và `step` trả mảng `float32` dạng `(5, 5)`. Với `GrayscaleObservation`, chúng trả mảng
`uint8` dạng `(K, W, H)`, có giá trị trong `[0, 255]`. RGB cũng có qua `env.render()` với
`render_mode="rgb_array"`, trả một ảnh `uint8` dạng `(H, W, 3)` (đo được `(150, 600, 3)` với cấu
hình màn hình mặc định). Ảnh RGB này nằm ngoài `observation_space`.

| Khóa trong `env.config.observation` | Giá trị dùng trong Phase 10 |
| --- | --- |
| `type` | `GrayscaleObservation` |
| `observation_shape` | `(160, 64)`, theo thứ tự `(width, height)` |
| `stack_size` | `5`, khớp `sequence.history_frames` |
| `weights` | `[0.2989, 0.5870, 0.1140]` để chuyển RGB sang grayscale |
| `scaling` | `1.5` pixel/m. Khóa tùy chọn, mặc định lấy từ `env.config` |
| `centering_position` | `[0.3, 0.5]`, tỷ lệ vị trí ego theo chiều ngang và dọc. Khóa tùy chọn, mặc định lấy từ `env.config` |

[`pixels.yaml`](../configs/pixels.yaml) kế thừa `base.yaml` và giữ thời lượng 30 giây cùng cờ
`offroad_terminal` của `data_v1.yaml`. `hwil.pixels.load_pixel_config` phân giải kế thừa,
đổi kích thước từ danh sách YAML thành `tuple` như constructor yêu cầu, và dùng đúng các khóa
quan sát ảnh. Stack xếp cũ đến mới. Sau `reset`, bốn kênh đầu là số 0 và kênh cuối chứa ảnh
đầu tiên. Mỗi `step` dịch stack một khung và thêm ảnh mới ở cuối. Việc cắt cửa sổ offline dùng
`build_pixel_history(frames, t=..., history_frames=5)` trên mảng ảnh `(T, W, H)` của từng episode,
chỉ lấy `[t-4, t]` khi đủ năm khung. Với online, cần đủ năm bước ở tần số policy nếu muốn khớp
lịch sử v1, vốn bắt đầu ghi sau bước đầu tiên. Tránh gọi thêm `observation_type.observe()`
giữa các bước vì mỗi lần gọi sẽ dịch stack.

`PixelHistoryEncoder` nhận tensor `(B, 5, 160, 64)` kiểu `uint8`, đổi hai trục ảnh về `(H, W)`
cho `Conv2d` và chia giá trị pixel cho 255. Với `d_model=64`, embedding `(B, 64)` đi vào
`waypoint_head` hiện có và cho đầu ra `(B, 10, 2)`. Việc đưa policy ảnh vào `build_model` thuộc
phần tích hợp Phase 10, vì hàm đó tạo policy hoàn chỉnh và các pipeline hiện nhận batch kinematics.

## Chi phí đo trên Windows

Mỗi lượt dùng `env.config` của `data_v1.yaml`, 50 xe lưu thông, seed 1, `install_idm_ego` và
action `IDLE`. Với ảnh, thay toàn bộ mapping `observation` bằng các khóa trong bảng trên.
Sau ba bước làm nóng, đo 20 lần `env.step()` bằng `perf_counter`. `ms/observe` đo riêng thời
gian trong `observation_type.observe()` của chính 20 bước đó, gồm render, đổi xám và dịch stack
đối với quan sát ảnh. Tổng thời gian probe là 9,676 giây, gồm cả khởi tạo và kiểm tra driver.

| Quan sát | `observation_shape` / `scaling` | Thời gian 20 bước (s) | Bước/s | ms/bước | ms/observe |
| --- | --- | ---: | ---: | ---: | ---: |
| `Kinematics` | — | 2,083490 | 9,60 | 104,174 | 3,408 |
| `GrayscaleObservation` | `(160, 64)` / `1.5` | 1,939119 | 10,31 | 96,956 | 4,494 |
| `GrayscaleObservation` | `(320, 128)` / `3.0` | 1,944612 | 10,28 | 97,231 | 5,517 |

Mẫu ngắn cho thấy thông lượng tổng gần nhau. Chi phí đo riêng của `observe()` tăng 1,086 ms
ở 160×64 so với `Kinematics` và giảm 1,023 ms so với ảnh 320×128. Chọn 160×64 để giảm bốn
lần lượng pixel cần lưu. Hai cấu hình có cùng vùng quan sát khoảng 106,7 × 42,7 m nhờ giữ
tỷ lệ kích thước trên `scaling`. Một làn rộng 4 m tương ứng 6 pixel ở kích thước đã chọn.
Độ phân giải này là điểm khởi đầu cho phép so sánh policy. Chất lượng waypoint ở hai kích
thước còn chờ thí nghiệm Phase 10.

Một lượt kiểm tra Windows khác, đo 24 bước ngay sau `reset` với `install_idm_ego` tương đương
và vùng quan sát 80 × 32 m, cho `Kinematics` 1,602719 s (14,975 bước/s), ảnh 160×64 với
`scaling=2.0` 1,893822 s (12,673 bước/s) và ảnh 240×96 với `scaling=3.0` 1,536351 s
(15,621 bước/s). Thứ tự thông lượng thay đổi giữa các lượt ngắn. Quyết định kích thước dựa
trên chi phí `observe()` đo riêng ở cùng vùng quan sát và lượng pixel cần lưu.

## Backend SDL và chi phí trên Linux headless

Trên Windows, bỏ `SDL_VIDEODRIVER` và `OFFSCREEN_RENDERING`, dùng `gym.make(..., config=...)`
với `render_mode=None`. `GrayscaleObservation` tự tạo viewer với `offscreen_rendering=True`.
Viewer vẫn khởi tạo `pygame.display` và dùng driver `windows`, chạy trên bề mặt bộ nhớ mà
không mở cửa sổ. Trong probe, kênh cuối có giá trị từ 59 đến 254 sau bước đo. Với
`SDL_VIDEODRIVER=dummy`, `EnvViewer` đặt `enabled=False` và trả ảnh toàn số 0. Thử
`SDL_VIDEODRIVER=offscreen` trên chính bản SDL của Windows trả lỗi `offscreen not available`.
`OFFSCREEN_RENDERING` là biến môi trường đã bị `AbstractEnv.configure()` bỏ qua trong phiên
bản này.

Trên WSL2 x86-64 (Linux `6.18.58.1`, glibc `2.43`, Python `3.14.4`), probe dùng cùng phiên bản
Gymnasium, HighwayEnv, NumPy, pygame-ce và SDL như trên Windows. Khi bỏ `DISPLAY`,
`WAYLAND_DISPLAY` và `XDG_RUNTIME_DIR`, `SDL_VIDEODRIVER=offscreen` vẫn tạo được ảnh thật trên
bề mặt bộ nhớ. Kênh cuối có giá trị từ 59 đến 254 và thay đổi sau một bước. `dummy` trả toàn số
0, giống Windows. Đặt driver trước khi khởi tạo SDL. Backend `offscreen` phụ thuộc bản build
SDL. [Tài liệu pygame-ce về backend hiển thị](https://pyga.me/docs/ref/display.html#pygame.display.init)

Probe WSL2 dùng cùng seed, 50 xe, ba bước làm nóng và 20 bước đo cho mỗi cấu hình. Ego IDM kết
thúc ở cùng vị trí, vận tốc và làn. Hai probe `offscreen` và `dummy` lần lượt mất 3,196 và
0,172 giây, gồm khởi tạo.

| Quan sát | Thời gian 20 bước (s) | Bước/s | ms/bước | ms/observe |
| --- | ---: | ---: | ---: | ---: |
| `Kinematics` | 1,220182 | 16,39 | 61,009 | 3,017 |
| `GrayscaleObservation` (160×64) | 1,247246 | 16,04 | 62,362 | 2,635 |

## Ước lượng cho Colab CPU

V1 có 39.600 khung trong 264 episode. Theo thông lượng ảnh đo trên hai hệ thống (10,31–16,04
bước/s), phần mô phỏng và render sẽ mất khoảng 41–64 phút nếu một worker Colab đạt thông lượng
tương đương, hoặc 21–32 phút nếu hai worker chạy song song mà vẫn giữ được thông lượng đó.
Thời gian reset, đọc trạng thái, nén và ghi tệp cần được tính thêm. Lưu mỗi khung `uint8` 160×64
một lần sẽ cần khoảng 387 MiB pixel thô. [Thống kê v1](../results/data_v1_stats.md)

Probe headless đã chạy trên WSL2. Có thể dùng kiểm tra sau trên tiến trình Colab mới để xác nhận
backend của wheel thực tế. Độ chênh giá trị và sự thay đổi giữa hai ảnh giúp phát hiện backend trả
màn đen.

```python
import os

os.environ["SDL_VIDEODRIVER"] = "offscreen"
os.environ.pop("OFFSCREEN_RENDERING", None)

import gymnasium as gym
import highway_env  # Register highway-v0.
import numpy as np
import pygame

from hwil.data import install_idm_ego
from hwil.pixels import load_pixel_config

settings = load_pixel_config("configs/pixels.yaml")["env"]
with gym.make(settings["id"], config=settings["config"]) as env:
    start, _ = env.reset(seed=1)
    install_idm_ego(env.unwrapped)
    idle = env.unwrapped.action_type.actions_indexes["IDLE"]
    next_obs, *_ = env.step(idle)
    print(pygame.display.get_driver(), next_obs.shape, next_obs.dtype)
    assert next_obs.shape == (5, 160, 64) and next_obs.dtype == np.uint8
    assert np.ptp(next_obs[-1]) > 0
    assert not np.array_equal(start[-1], next_obs[-1])
    np.testing.assert_array_equal(next_obs[:-1], start[1:])
```
