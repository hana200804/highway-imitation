# Hệ quy chiếu tọa độ: World Frame và Ego Frame

Tài liệu này định nghĩa hai hệ quy chiếu dùng trong `src/hwil/transforms.py`, đối chiếu trực tiếp với mã nguồn thực tế của `highway-env==1.12.2` (`RoadNetwork.straight_road_network`, `StraightLane`, `RoadObject`).

## 1. Hệ quy chiếu thế giới (`World Frame`)

Trong môi trường `highway-v0`, mặt đường phẳng 2D sử dụng hệ tọa độ gắn với màn hình mô phỏng:

- **Trục $+x_w$:** hướng dọc theo chiều đường cao tốc thẳng (`lane 0..3` chạy từ $x = 0$ đến $x = 10\,000\text{ m}$).
- **Trục $+y_w$:** tăng dần về phía **các làn bên phải** theo chiều xe chạy (tương ứng hướng từ trên xuống dưới trên màn hình Pygame). Với 4 làn mặc định rộng $4\text{ m}$, tâm các làn `0, 1, 2, 3` nằm tại $y_w \in \{0, 4, 8, 12\}\text{ m}$; hành động `LANE_RIGHT` làm tăng chỉ số làn ($y_w$ tăng), `LANE_LEFT` làm giảm chỉ số làn ($y_w$ giảm).
- **Góc hướng `heading` ($\psi$):** đo từ trục $+x_w$ quay về phía $+y_w$ (theo chiều kim đồng hồ khi nhìn từ trên xuống). Véc-tơ đơn vị hướng mũi xe là $(\cos\psi, \sin\psi)$: khi xe đánh lái sang phải thì $\psi > 0$, sang trái thì $\psi < 0$.

## 2. Hệ quy chiếu xe chủ thể (`Ego Frame`) và tính thuận/nghịch

Tại khung hình hiện tại $t_0$, tư thế xe chủ thể trong `world frame` là $(x_0, y_0, \psi_0)$. Hệ quy chiếu `ego frame` được định nghĩa như sau:

- **Gốc tọa độ $(0, 0)$:** đặt tại tâm xe chủ thể ở khung hiện tại $t_0$.
- **Trục $+x_e$ (dọc / tiến):** trùng với hướng mũi xe hiện tại, có véc-tơ cơ sở $\hat{u}_x = (\cos\psi_0, \sin\psi_0)$. Một điểm nằm thẳng phía trước mũi xe khoảng cách $d$ có tọa độ `ego` là $(+d, 0)$.
- **Trục $+y_e$ (ngang / phải):** là trục $+y_w$ được quay cùng góc $\psi_0$ theo xe, hướng sang **mạn phải** của xe chủ thể với véc-tơ cơ sở $\hat{u}_y = (-\sin\psi_0, \cos\psi_0)$. Một điểm nằm ngang bên mạn phải cách $d$ có tọa độ $(0, +d)$; bên mạn trái là $(0, -d)$.
- **Tính thuận/nghịch (*Handedness*):** ma trận chuyển cơ sở 2D $R(\psi_0) = \begin{bmatrix}\cos\psi_0 & -\sin\psi_0 \\ \sin\psi_0 & \cos\psi_0\end{bmatrix}$ là phép quay thuần túy thuộc $\mathrm{SO}(2)$ ($\det R = +1$). Trong không gian 3D, bộ ba $(+x \text{ tiến}, +y \text{ phải}, +z \text{ hướng xuống mặt đường})$ tạo thành hệ tọa độ **thuận tay phải** theo quy ước **FRD** (*Forward–Right–Down*); nếu nhìn từ trên xuống với trục $+z$ hướng lên khỏi mặt đường thì mặt phẳng $(+x, +y)$ có chiều quay góc dương từ $+x$ sang $+y$ theo chiều kim đồng hồ (ngược dấu trục ngang với chuẩn ISO 8855 FLU).

```text
  y_w = 0 m  (làn 0 - trái nhất)  ===========================================> +x_w (dọc đường)
  y_w = 4 m  (làn 1)              ------ [ego t_-4] ---> [ego t_0] -------
                                                           (0,0) \  +x_e (mũi xe hiện tại)
  y_w = 8 m  (làn 2)              ------------------------- / ----\---> * waypoint t_+k
                                                       +y_e (mạn phải)
  y_w = 12 m (làn 3 - phải nhất)  ===========================================
                                  |
                                  v +y_w (tăng về làn bên phải)
```

### Công thức biến đổi (`float64`)

Đặt $\Delta x = x_w - x_0$, $\Delta y = y_w - y_0$:

- **Vị trí (`world_to_ego` / `ego_to_world`):**
  $$x_e = \Delta x \cos\psi_0 + \Delta y \sin\psi_0, \qquad y_e = -\Delta x \sin\psi_0 + \Delta y \cos\psi_0$$
  $$x_w = x_0 + x_e \cos\psi_0 - y_e \sin\psi_0, \qquad y_w = y_0 + x_e \sin\psi_0 + y_e \cos\psi_0$$
- **Góc hướng (`heading_world_to_ego` / `heading_ego_to_world`):** $\theta_e = \mathrm{wrap}(\theta_w - \psi_0)$ và $\theta_w = \mathrm{wrap}(\theta_e + \psi_0)$, với $\mathrm{wrap}(\alpha) \in [-\pi, \pi)$.
- **Vận tốc (`vectors_world_to_ego` / `vectors_ego_to_world`):** chỉ áp dụng phép quay $-\psi_0$ (không trừ vị trí, không trừ vận tốc của `ego`), bảo toàn chuẩn tốc độ $\sqrt{v_{x,e}^2 + v_{y,e}^2} = \sqrt{v_{x,w}^2 + v_{y,w}^2}$.

Mọi phép trừ và quay trong `transforms.py` được tính nội bộ bằng `float64` để không mất chữ số có nghĩa khi $x_w$ lớn tới hàng nghìn mét dọc cao tốc.

## 3. Đơn vị các đại lượng

| Đại lượng | Ký hiệu | Đơn vị | Ghi chú |
|---|---|---|---|
| Vị trí | $(x, y)$ | $\text{m}$ | Lưu `float32` trong tệp `.npz`, biến đổi ở `float64` |
| Góc hướng | `heading` ($\psi, \theta$) | $\text{rad}$ | Chuẩn hóa về nửa khoảng $[-\pi, \pi)$ |
| Vận tốc / tốc độ | $(v_x, v_y)$, `speed` | $\text{m/s}$ | Vận tốc quay theo $-\psi_0$, bảo toàn chuẩn Euclid |
| Bước thời gian khung | `dt` | $\text{s}$ | $0,2\text{ s}$ giữa hai khung chính sách ($5\text{ Hz}$) |

## 4. Quy tắc "Tương đối theo tư thế hiện tại" (*Relative to the current pose*)

Một mẫu huấn luyện hoặc suy luận gồm $K = 5$ khung lịch sử $(t_{-4}, t_{-3}, t_{-2}, t_{-1}, t_0)$ và $N = 10$ điểm đích tương lai $(t_{+1}, \dots, t_{+10})$. **Toàn bộ** trạng thái lịch sử (cả `ego` lẫn `M` xe lân cận ở mọi khung $t_{-4 \dots 0}$) **và** toàn bộ $N$ `waypoint` mục tiêu $(t_{+1 \dots +10})$ đều được biến đổi theo **duy nhất một tư thế gốc: tư thế của `ego` tại khung hiện tại $t_0$** (khung lịch sử cuối cùng).

Quy tắc này bắt buộc vì ba lý do kỹ thuật:

1. **Tuyệt đối không rò rỉ thông tin tương lai (*No future leakage*):** Khi chạy vòng lặp đóng (*closed-loop*), tại thời điểm $t_0$ chính sách chỉ quan sát được quá khứ $\le t_0$ và hoàn toàn không biết xe sẽ ở đâu tại $t_{+1 \dots +10}$. Mọi phép quy chiếu dựa trên tư thế tương lai hoặc trung bình cả cửa sổ đều làm rò rỉ nhãn vào đầu vào.
2. **Định nghĩa trực tiếp nhãn `waypoint` cho bộ điều khiển:** $N$ `waypoint` đầu ra chính là chuỗi vị trí tương lai của tâm `ego` nhìn từ buồng lái hiện tại $t_0$. Bộ điều khiển `pure-pursuit` / `PID` ở bước $t_0$ có thể đọc trực tiếp độ lệch dọc $x_e$ và độ lệch ngang $y_e$ mà không cần tọa độ tuyệt đối trên bản đồ.
3. **Giữ nguyên động học trong cửa sổ lịch sử $K$ khung:** Vì mọi khung $t_{-4 \dots 0}$ cùng neo vào hệ tọa độ cố định tại $t_0$ (thay vì mỗi khung tự lấy gốc riêng của khung đó), quỹ đạo tiến tới $(0, 0)$ của chính `ego` lẫn chuyển động tương đối của các xe xung quanh đều nằm chung trong một hệ quy chiếu quán tính cục bộ, giúp mô hình suy ra vận tốc, độ cong quỹ đạo và thao tác chuyển làn một cách nhất quán, đồng thời bất biến với vị trí $(x_0, y_0)$ và hướng $\psi_0$ tuyệt đối trên đường.
