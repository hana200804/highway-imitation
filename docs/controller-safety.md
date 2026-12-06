# Điều khiển bám quỹ đạo và bộ lọc an toàn

## Hợp đồng đầu ra của policy

Policy dự đoán 10 waypoint có dạng `(10, 2)`, đã đưa về đơn vị mét sau khi hoàn nguyên
chuẩn hóa. Điểm thứ `i` ứng với thời điểm `t + i × 0,2 s`, với `i` từ 1 đến 10.
Mọi điểm đều dùng cùng hệ tọa độ ego ở thời điểm quan sát `t`. Gốc là tâm xe, trục
`+x` hướng về phía trước và trục `+y` hướng sang phải.

Waypoint mô tả vị trí mà xe dự định đi tới. Controller dùng quỹ đạo đó và tốc độ ego
đo được để tính lệnh cơ cấu chấp hành `(gia tốc dọc, góc lái bánh trước)` theo thứ tự,
với đơn vị `m/s²` và `rad`. `to_env_action` đổi lệnh vật lý thành vector `float32`
trong `[-1, 1]` cho `env.step`. Cấu hình nằm trong `configs/controller.yaml` và kế thừa
tần số cùng độ dài chuỗi từ `configs/base.yaml`.

## Pure pursuit và PID

Nối `(0, 0)` với các waypoint để tạo đường gấp khúc. Tại mỗi bước, tính bán kính
nhìn trước `ld = max(6 m, 0,5 s × v_ego)`. Chọn giao điểm đầu tiên giữa đường này và
đường tròn bán kính `ld` quanh ego. Nếu cả quỹ đạo nằm trong đường tròn, chọn waypoint
cuối. Với điểm đích `(x*, y*)`, tính `d = hypot(x*, y*)` và `α = atan2(y*, x*)`, sau
đó tính góc lái `δ = atan(2L × sin(α) / d)` với `L = 5 m`. Khi đích trùng gốc,
góc lái bằng 0.

Tốc độ đích `v_ref` là trung bình tốc độ suy ra từ các đoạn quanh điểm nhìn trước.
Mỗi tốc độ đoạn bằng chiều dài dây cung chia cho `dt = 0,2 s`, giới hạn ở `40 m/s`.
Mặc định lấy đoạn chứa điểm đích và tối đa một đoạn ở mỗi phía. PID tính gia tốc từ
`e = v_ref − v_ego` theo `a = Kp × e + Ki × I − Kd × Δv_ego / dt`. Lấy đạo hàm theo
tốc độ đo để tránh xung gia tốc khi policy đổi tốc độ đích. Tích phân `I` bị chặn
theo cấu hình và chỉ tăng theo hướng còn dư biên gia tốc. Khi lệnh chạm giới hạn
biên độ hoặc giới hạn thay đổi, tích phân vẫn có thể giảm mức bão hòa.

Controller chặn gia tốc trong `[-5, 5] m/s²` và góc lái trong `[-π/4, π/4] rad`.
Mỗi bước chính sách được đổi tối đa `2 m/s²` gia tốc và `0,2 rad` góc lái so với
lệnh trước. Gọi `controller.reset()` ở đầu mỗi tập chạy để xóa tích phân, tốc độ đo
trước đó và đưa lệnh trước về 0.

## Đối chiếu với HighwayEnv 1.12.2

Trong bản cài đặt, `highway_env/envs/common/action.py` định nghĩa `ContinuousAction`
với cả hai kênh bật, theo thứ tự `[acceleration, steering]`. Hai khoảng vật lý mặc
định là `[-5, 5] m/s²` và `[-π/4, π/4] rad`. `get_action` dùng ánh xạ tuyến tính
từ `[-1, 1]` về từng khoảng. Khi `clip: true`, môi trường chặn đầu vào chuẩn hóa
trước khi ánh xạ. `to_env_action` tự chặn giá trị vật lý `q` vào khoảng cấu hình
`[lo, hi]` rồi tính ánh xạ ngược `u = 2 × (q − lo) / (hi − lo) − 1`.

Với `dynamical: false`, `ContinuousAction` dùng `Vehicle` trong
`highway_env/vehicle/kinematics.py`. Mô hình xe đạp đặt `LENGTH = 5 m`,
`MAX_SPEED = 40 m/s` và `MIN_SPEED = −40 m/s`. `clip_actions` điều chỉnh gia tốc
khi tốc độ hiện tại đã vượt các ngưỡng này. Với góc lái `δ`, bước vật lý tính
`β = atan(0,5 × tan(δ))`, cập nhật vị trí theo `v × (cos(ψ + β), sin(ψ + β))` và
cập nhật hướng theo `dψ/dt = v × sin(β) / (L / 2)`. Khi xe chạy tiến, góc lái
dương làm xe đổi hướng về phía `+y`. Mỗi bước chính sách ở 5 Hz chạy ba bước vật lý
ở 15 Hz.

## Kiểm tra quỹ đạo và lệnh dự phòng

Gọi `SafetyLayer.check(waypoints, obs_timestamp, now, ego_speed)` trước controller.
Hai mốc thời gian dùng giây trên cùng một đồng hồ. Với điểm đầu `p₀ = (0, 0)`,
đặt `Δpᵢ = pᵢ − pᵢ₋₁` và `vᵢ = ‖Δpᵢ‖ / dt`. Tốc độ đoạn đầu đại diện cho
tốc độ ở giữa khoảng đầu, nên gia tốc suy ra là `a₁ = 2 × (v₁ − v_ego) / dt`.
Các đoạn sau dùng `aᵢ = (vᵢ − vᵢ₋₁) / dt`.

| Lý do | Điều kiện theo cấu hình mặc định |
| --- | --- |
| `BAD_SHAPE` | Waypoint không có dạng `(10, 2)` hoặc không biểu diễn được tọa độ thực. |
| `NAN_OR_INF` | Tọa độ, thời gian hoặc tốc độ ego không hữu hạn. |
| `STALE_OBSERVATION` | Quan sát hơn `0,3 s` tuổi hoặc đến từ tương lai, với dung sai `1 µs`. |
| `BACKWARDS` | `Δx < −0,05 m` trong một đoạn. |
| `INFEASIBLE_LATERAL_JUMP` | `abs(Δy) > 3 m` trong một đoạn. |
| `INFEASIBLE_SPEED` | `vᵢ > 40 m/s`, với dung sai tương đối `10⁻⁶`. |
| `INFEASIBLE_ACCEL` | `abs(aᵢ) > 10 m/s²`. |
| `OK` | Quỹ đạo qua tất cả các kiểm tra. |

Bộ lọc kiểm tra định dạng, giá trị hữu hạn và tuổi quan sát trước. Sau đó nó duyệt
từng đoạn theo thời gian. Nếu nhiều điều kiện cùng sai trong một đoạn, thứ tự ưu tiên
là lùi, nhảy ngang, tốc độ rồi gia tốc. Mỗi lần gọi tăng bộ đếm cho đúng một lý do.
`counts_by_reason()` trả về cả các lý do có số đếm bằng 0 để bộ đánh giá ghi nhận.

Khi `accepted` bằng `False`, đưa `decision.fallback` qua `to_env_action`. Lệnh dự
phòng mặc định phanh nhẹ ở `−2 m/s²` với góc lái `0 rad`. Khi có tốc độ hữu hạn,
gia tốc phanh được chặn từ dưới bởi `−max(v_ego, 0) / dt` để tránh ra lệnh lùi khi
xe gần dừng. Nếu tốc độ đo không hữu hạn, dùng mức phanh đã cấu hình. Nhánh dự phòng
gửi lệnh trực tiếp, bỏ qua giới hạn đổi lệnh của PID.
Bộ lọc chỉ xét quỹ đạo dự đoán và trạng thái ego. Va chạm và việc xe còn trên đường
được kiểm tra riêng trong vòng lặp mô phỏng.

Chạy kiểm thử tích hợp bằng `pytest -q tests/test_controller_smoke.py -m smoke`.
Kiểm thử chạy `highway-v0` trong 50 bước chính sách với quỹ đạo giữ làn tính từ tâm
làn và tốc độ hiện tại. Xe bắt đầu lệch tâm làn một mét để kiểm tra vòng lặp lái.
