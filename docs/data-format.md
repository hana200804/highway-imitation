# Định dạng tập dữ liệu chuyên gia v1

Tập dữ liệu nằm ở `$HWIL_DATA_ROOT/datasets/v1/`. Mỗi tập chạy được giữ có một tệp nén
`episode_<seed 6 chữ số>.npz`, đọc được bằng `numpy.load(..., allow_pickle=False)`.
Danh sách `episodes` trong `metadata.json` ghi mã tập chạy, seed, cấu hình môi trường thực tế,
số khung, cờ va chạm, lý do loại và tên tệp cho từng lần chạy. Tập chạy bị loại có `file: null`.
Cùng tệp này lưu phiên bản, cấu hình đầy đủ, mã commit, cờ thay đổi chưa commit và thống kê
các tập chạy được giữ. V1 thu thập seed từ 0 đến 263 và dành seed từ 100000 trở lên cho
đánh giá closed-loop.

## Mảng trong mỗi tệp NPZ

`T` là số khung của tập chạy. `M` là số ô xe lân cận mỗi khung, bằng 8 trong cấu hình v1.

| Mảng | Dạng | Kiểu | Nội dung và đơn vị |
|---|---|---|---|
| `t` | `(T,)` | `float64` | Thời gian mô phỏng kể từ lúc reset, tính bằng s. |
| `step` | `(T,)` | `int32` | Chỉ số bước chính sách, bắt đầu từ 1. |
| `ego` | `(T, 6)` | `float32` | Theo thứ tự `x, y, heading, speed, vx, vy` với đơn vị m, m, rad, m/s, m/s, m/s. |
| `ego_lane_index` | `(T,)` | `int32` | Số thứ tự làn gần nhất theo HighwayEnv, bắt đầu từ 0 trên đoạn đường của `highway-v0`. |
| `expert_action` | `(T, 2)` | `float32` | Gia tốc (m/s²) và góc lái (rad), theo thứ tự đó. |
| `neighbors` | `(T, M, 5)` | `float32` | Theo thứ tự `x, y, heading, vx, vy` với đơn vị m, m, rad, m/s, m/s. |
| `neighbor_mask` | `(T, M)` | `bool` | `True` tại ô có xe, `False` tại ô đệm. |
| `crashed` | `(T,)` | `bool` | Ego đã va chạm. |
| `terminated` | `(T,)` | `bool` | Cờ kết thúc của Gymnasium. |
| `truncated` | `(T,)` | `bool` | Cờ cắt ngắn của Gymnasium, ví dụ khi hết thời lượng. |
| `off_road` | `(T,)` | `bool` | Ego ở ngoài đường theo cờ `on_road` của HighwayEnv. |

Mỗi hàng chứa trạng thái sau một bước chính sách. Giữa hai hàng, mô phỏng chạy ba bước vật lý
ở 15 Hz, nên `dt = 0.2 s` và hàng đầu tiên có `t = 0.2 s`. Lệnh trong
`expert_action` là lệnh đã áp dụng ở bước vật lý cuối cùng của khoảng thời gian đó.
Gymnasium giới hạn số bước chính sách, nên tập chạy đủ thời lượng có 150 khung và kết thúc
ở `t = 30.0 s` dù bộ đếm thời gian của HighwayEnv có sai số khi cộng dồn.

Vị trí, hướng và vận tốc dùng hệ tọa độ thế giới của mô phỏng. Thành phần `vx, vy` lấy từ
`Vehicle.velocity`, bằng tốc độ nhân với véc-tơ đơn vị theo hướng xe. Xe lân cận được xếp
theo khoảng cách Euclid tăng dần tính từ tâm ego ở từng khung. Nếu bằng khoảng cách, ưu tiên
thứ tự trong danh sách xe của mô phỏng. Một vị trí trong mảng có thể chứa xe khác ở khung kế
tiếp. Nếu có ít hơn `M` xe, các ô cuối được điền 0 cho cả năm cột và đánh dấu `False` trên
`neighbor_mask`.

Tập chạy có va chạm, có khung ngoài đường, có ít hơn 15 khung hoặc có giá trị không hữu hạn
được ghi lý do loại tương ứng là `crashed`, `off_road`, `too_short` hoặc `nonfinite`.
Mỗi tập chạy bị loại được tính một lần theo lý do đầu tiên phù hợp theo thứ tự trên.
