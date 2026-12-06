# Hợp đồng vào/ra cho suy luận

`Predictor` nạp gói CPU và kiểm tra SHA-256 của các tệp theo manifest. Phiên bản hợp đồng là `hwil-waypoints-v1`. Các gói Phase 4 dùng 5 khung lịch sử, 8 ô xe lân cận mỗi khung và dự đoán 10 điểm cách nhau 0,2 s.

## Đầu vào

`predict(history, instruction=None, now=None)` nhận các khung liên tiếp theo thứ tự cũ đến mới. Truyền danh sách khung, mảng NumPy gồm các bản ghi khung hoặc từ điển chứa các mảng đã xếp theo thời gian. Tên trường giống dữ liệu thu thập.

| Trường | Một khung | Các trường và đơn vị |
|---|---|---|
| `t` | Số thực | Thời điểm quan sát, tính bằng giây. |
| `ego` | Mảng `(6,)` | `x, y, heading, speed, vx, vy`. Vị trí tính bằng m, hướng bằng rad, tốc độ và vận tốc bằng m/s. |
| `neighbors` | Mảng `(8, 5)` | Mỗi hàng là `x, y, heading, vx, vy`, cùng đơn vị với xe chủ. Chọn xe theo khoảng cách như khi thu thập dữ liệu. |
| `neighbor_mask` | Mảng `bool (8,)` | `True` đánh dấu ô có xe thật. Dùng hàng số 0 cho ô đệm. |

Vị trí, hướng và vận tốc ở hệ tọa độ đường mô phỏng. Trục `+x` theo chiều đường, `+y` hướng về các làn bên phải. `heading` đo từ `+x` về `+y`. Bộ suy luận dùng cùng phép biến đổi và thống kê chuẩn hóa với Dataset khi huấn luyện. Lịch sử được quy chiếu về tâm và hướng của xe chủ ở khung cuối. Hai mô hình Phase 4 bỏ qua tham số `instruction`.

`now` và `t` phải dùng cùng miền thời gian. Mặc định API đọc thời gian hệ thống theo giây Unix. Khi phát lại dữ liệu hoặc chạy bằng đồng hồ mô phỏng, hãy truyền `now` từ đồng hồ đó.

## Đầu ra

| Trường | Ý nghĩa |
|---|---|
| `waypoints` | Mảng `float32 (10, 2)` theo thứ tự từ 0,2 đến 2,0 s sau khung cuối. Tọa độ tính bằng m, gốc tại tâm xe chủ của khung cuối, `+x` theo hướng xe và `+y` sang phải. Một yêu cầu bị từ chối trả `None`. |
| `timestamp` | Dấu thời gian của khung cuối được dùng để suy luận. |
| `observation_age_s` | Hiệu `now - timestamp` đo khi bắt đầu xử lý, tính bằng giây. |
| `latency_ms` | Thời gian xử lý trong API, tính bằng ms theo đồng hồ đơn điệu. Gồm kiểm tra dữ liệu, tiền xử lý, chạy mô hình và đổi đầu ra về mét. |
| `accepted`, `reason`, `detail` | Trạng thái chấp nhận, mã lý do và thông báo chi tiết khi bị từ chối. |

Khi khung sai cấu trúc, trường thời điểm và tuổi quan sát có thể là `None`. Với khung quá cũ hoặc ở tương lai, API trả hai giá trị này để chẩn đoán. Tuổi quan sát phản ánh thời gian từ lúc ghi nhận khung đến lúc bắt đầu xử lý. Phép đo độ trễ bao quát khoảng thời gian xử lý tiếp theo.

## Kiểm tra và từ chối

| Mã | Điều kiện |
|---|---|
| `WRONG_HISTORY_LENGTH` | Số khung khác K. |
| `BAD_SHAPE` | Thiếu trường hoặc kích thước mảng sai. |
| `BAD_DTYPE` | Trạng thái hoặc thời điểm dùng kiểu khác số thực hoặc số nguyên, hay mặt nạ dùng kiểu khác bool. |
| `NON_FINITE` | NaN hoặc vô cực trong đầu vào hay đặc trưng đã chuẩn hóa, bao gồm kiểm tra dữ liệu thô ở ô đệm. |
| `NON_MONOTONIC_TIMESTAMPS` | Thời điểm các khung không tăng nghiêm ngặt. |
| `BAD_TIMESTEP` | Chênh lệch thời điểm của hai khung liền kề nằm ngoài khoảng 0,2 s ± 0,001 s theo mặc định. |
| `INVALID_CLOCK` | `now` sai kiểu hoặc không hữu hạn. |
| `FUTURE_TIMESTAMP` | Thời điểm khung cuối lớn hơn `now`. |
| `STALE_INPUT` | Tuổi quan sát vượt `max_age_s`, mặc định 0,5 s. |
| `OK` | Đầu vào qua kiểm tra và mô hình trả waypoint. |

Có thể ghi đè dung sai thời gian với `dt_tolerance_s` và giới hạn tuổi với `max_age_s` khi tạo `Predictor`. Nếu cần ngoại lệ tại bước tiền xử lý, `prepare_batch` phát sinh `PredictionInputError` kèm cùng mã lý do. Việc kiểm tra tính khả thi của quỹ đạo và hành vi dự phòng sẽ dùng `SafetyLayer` tại vị trí đã đánh dấu trong `predict` sau khi Phase 5 được tích hợp.
