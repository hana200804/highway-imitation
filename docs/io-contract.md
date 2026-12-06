# Hợp đồng vào/ra cho suy luận

`Predictor` nạp gói CPU và kiểm tra SHA-256 của các tệp theo manifest, bao gồm `controller.yaml` trong các gói mới. Phiên bản hợp đồng là `hwil-waypoints-v1`. Các gói Phase 4 dùng 5 khung lịch sử, 8 ô xe lân cận mỗi khung và dự đoán 10 điểm cách nhau 0,2 s.

Gói qint8 chỉ nạp được khi backend lượng tử hóa đang hoạt động của PyTorch khớp với `quantized_engine` trong manifest. Các gói Phase 8A xuất trên Linux dùng `x86`, còn bản PyTorch CPU đã kiểm tra trên Windows dùng `onednn`. Với backend khác backend ghi trong manifest, hãy dùng gói fp32 hoặc xuất lại gói qint8 từ checkpoint fp32 gốc trong môi trường đích. [Cách xuất gói](../release/README.md)

## Đầu vào

`predict(history, instruction=None, now=None, *, return_command=False, ego_lane_index=None, scene=None)` nhận các khung liên tiếp theo thứ tự cũ đến mới. Truyền danh sách khung, mảng NumPy gồm các bản ghi khung hoặc từ điển chứa các mảng đã xếp theo thời gian. Tên trường giống dữ liệu thu thập.

| Trường | Một khung | Các trường và đơn vị |
|---|---|---|
| `t` | Số thực | Thời điểm quan sát, tính bằng giây. |
| `ego` | Mảng `(6,)` | `x, y, heading, speed, vx, vy`. Vị trí tính bằng m, hướng bằng rad, tốc độ và vận tốc bằng m/s. |
| `neighbors` | Mảng `(8, 5)` | Mỗi hàng là `x, y, heading, vx, vy`, cùng đơn vị với xe chủ. Chọn xe theo khoảng cách như khi thu thập dữ liệu. |
| `neighbor_mask` | Mảng `bool (8,)` | `True` đánh dấu ô có xe thật. Dùng hàng số 0 cho ô đệm. |

Vị trí, hướng và vận tốc ở hệ tọa độ đường mô phỏng. Trục `+x` theo chiều đường, `+y` hướng về các làn bên phải. `heading` đo từ `+x` về `+y`. Bộ suy luận dùng cùng phép biến đổi và thống kê chuẩn hóa với Dataset khi huấn luyện. Lịch sử được quy chiếu về tâm và hướng của xe chủ ở khung cuối. Hai mô hình Phase 4 bỏ qua tham số `instruction`.

Gói Transformer ngôn ngữ nhận `instruction` tiếng Anh, `ego_lane_index` và `Scene` của khung cuối. `Scene` chứa số làn, giới hạn tốc độ và khoảng cách dọc tương đối của các xe theo từng làn. `Predictor` lấy tốc độ xe chủ từ lịch sử đã kiểm tra. Lệnh hợp lệ được mã hóa bằng tokenizer đóng gói rồi đưa vào mô hình. Lệnh thiếu ngữ cảnh trả `INVALID_SCENE`. Lệnh bị từ chối trả mã từ `InstructionValidator` và lệnh phanh dự phòng, bỏ qua lượt chạy mô hình. Với `instruction=None`, mô hình dùng prefix rỗng. Chuỗi rỗng được kiểm tra như một lệnh và trả `EMPTY` khi có đủ ngữ cảnh. [Các mã từ chối chỉ dẫn](language.md#kiểm-tra-chỉ-dẫn-tại-thời-điểm-chạy)

```python
from hwil.language_eval import instruction_scene

ego, scene = instruction_scene(env.unwrapped)
result = predictor.predict(
    history,
    instruction="Keep your lane",
    now=history["t"][-1],
    ego_lane_index=ego.lane_index,
    scene=scene,
    return_command=True,
)
```

`now` và `t` phải dùng cùng miền thời gian. Mặc định API đọc thời gian hệ thống theo giây Unix. Khi phát lại dữ liệu hoặc chạy bằng đồng hồ mô phỏng, hãy truyền `now` từ đồng hồ đó.

## Đầu ra

| Trường | Ý nghĩa |
|---|---|
| `waypoints` | Mảng `float32 (10, 2)` theo thứ tự từ 0,2 đến 2,0 s sau khung cuối. Tọa độ tính bằng m, gốc tại tâm xe chủ của khung cuối, `+x` theo hướng xe và `+y` sang phải. Một yêu cầu bị từ chối trả `None`. |
| `timestamp` | Dấu thời gian của khung cuối được dùng để suy luận. |
| `observation_age_s` | Hiệu `now - timestamp` đo khi bắt đầu xử lý, tính bằng giây. |
| `latency_ms` | Thời gian xử lý trong API, tính bằng ms theo đồng hồ đơn điệu. Bao gồm SafetyLayer và, khi được yêu cầu, bước tạo lệnh điều khiển và chuẩn hóa action. |
| `accepted`, `reason`, `detail` | Trạng thái chấp nhận, mã lý do và thông tin bổ sung nếu có. |
| `fallback_command` | Lệnh dự phòng `ControlCommand(acceleration, steering)` khi bị từ chối, tính bằng m/s² và rad. Bằng `None` khi được chấp nhận. |
| `command` | Khi đặt `return_command=True`, đây là lệnh actuator do controller giới hạn hoặc lệnh dự phòng khi bị từ chối. Đơn vị là m/s² và rad. Mặc định là `None`. |
| `env_action` | Khi đặt `return_command=True`, đây là mảng `float32` trong `[-1, 1]` theo thứ tự gia tốc, góc lái của `ContinuousAction` mặc định. Mặc định là `None`. |

Khi khung sai cấu trúc, trường thời điểm và tuổi quan sát có thể là `None`. Với khung quá cũ hoặc ở tương lai, API trả hai giá trị này để chẩn đoán. Tuổi quan sát phản ánh thời gian từ lúc ghi nhận khung đến lúc bắt đầu xử lý. Phép đo độ trễ bao quát khoảng thời gian xử lý tiếp theo.

Khi dùng lệnh điều khiển liên tiếp, dùng một `Predictor` cho mỗi luồng quan sát và gọi `reset_controller()` khi bắt đầu episode mới. Controller lưu trạng thái PID và giới hạn độ thay đổi lệnh giữa các lần điều khiển. Mỗi lần từ chối sẽ đặt lại trạng thái đó.

## Kiểm tra và từ chối

| Mã | Điều kiện |
|---|---|
| `WRONG_HISTORY_LENGTH` | Số khung khác K. |
| `BAD_SHAPE` | Thiếu trường hoặc kích thước mảng đầu vào hay đầu ra sai. |
| `BAD_DTYPE` | Trạng thái hoặc thời điểm dùng kiểu khác số thực hoặc số nguyên, hay mặt nạ dùng kiểu khác bool. |
| `NON_FINITE` | NaN hoặc vô cực trong đầu vào hay đặc trưng đã chuẩn hóa, bao gồm kiểm tra dữ liệu thô ở ô đệm. |
| `NON_MONOTONIC_TIMESTAMPS` | Thời điểm các khung không tăng nghiêm ngặt. |
| `BAD_TIMESTEP` | Chênh lệch thời điểm của hai khung liền kề nằm ngoài khoảng 0,2 s ± 0,001 s theo mặc định. |
| `INVALID_CLOCK` | `now` sai kiểu hoặc không hữu hạn. |
| `FUTURE_TIMESTAMP` | Thời điểm khung cuối lớn hơn `now`. |
| `STALE_OBSERVATION` | Tuổi quan sát vượt `max_age_s` tại thời điểm bắt đầu xử lý. |
| `NAN_OR_INF` | Có NaN hoặc vô cực trong quỹ đạo dự đoán. |
| `BACKWARDS` | Độ dịch chuyển dọc của một đoạn thấp hơn ngưỡng cho phép. |
| `INFEASIBLE_LATERAL_JUMP` | Độ dịch chuyển ngang của một đoạn vượt ngưỡng. |
| `INFEASIBLE_SPEED` | Tốc độ suy ra từ chiều dài đoạn vượt ngưỡng. |
| `INFEASIBLE_ACCEL` | Gia tốc suy ra từ tốc độ đo được hoặc từ hai đoạn liên tiếp vượt ngưỡng. |
| `OK` | Đầu vào và quỹ đạo đều qua kiểm tra. |

SafetyLayer dùng tốc độ xe chủ ở khung cuối và các ngưỡng trong `controller.yaml`. Gói mới dùng giới hạn tuổi mặc định 0,3 s. Gói v1 cũ dùng giới hạn tuổi đã lưu, thường là 0,5 s, cùng các ngưỡng quỹ đạo và điều khiển mặc định của Phase 5. Có thể ghi đè dung sai thời gian với `dt_tolerance_s` và giới hạn tuổi với `max_age_s` khi tạo `Predictor`. Phương thức `prepare_batch` phát sinh `PredictionInputError` kèm mã lý do khi tiền xử lý thất bại.

Lệnh dự phòng mặc định phanh ở −2 m/s² và giữ góc lái 0 rad. Khi có tốc độ hợp lệ, mức phanh được giới hạn để xe không lùi trong một bước mô phỏng. SafetyLayer kiểm tra tính khả thi động học của quỹ đạo trong mô phỏng. [Chi tiết Phase 5](controller-safety.md)
