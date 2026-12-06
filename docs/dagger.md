# DAgger trong mô phỏng đường cao tốc

Behavior Cloning (BC) học từ các trạng thái mà chuyên gia đã đi qua. Khi tự lái, một sai lệch nhỏ có thể đưa chính sách đến vị trí hoặc vận tốc ít gặp trong dữ liệu huấn luyện. Các dự đoán tiếp theo ở những trạng thái đó dễ sai hơn và làm sai số tích lũy theo thời gian. DAgger bổ sung các trạng thái mà chính sách đang học thực sự gặp và dùng chuyên gia để gán nhãn ngay tại các trạng thái ấy.

## Vòng lặp thu thập và huấn luyện

1. Vòng 0 dùng dữ liệu IDM/MOBIL `v1` và checkpoint BC. Mỗi vòng sau dùng chính sách thu được từ vòng trước.
2. Khởi tạo episode mô phỏng bằng seed mới. Tại mỗi bước, lưu trạng thái đang quan sát và hỏi chuyên gia về lệnh điều khiển cùng quỹ đạo tương lai từ trạng thái đó. Dùng `mixed_action` với một bộ sinh số ngẫu nhiên có seed để chọn lệnh chuyên gia với xác suất `beta`, hoặc lệnh của chính sách với xác suất `1 - beta`. Lệnh chuyên gia gồm gia tốc theo m/s² và góc lái theo rad. Runner đổi lệnh chuyên gia sang cùng biểu diễn hành động với lệnh của chính sách trước khi trộn.
3. Ghi thêm khung sau bước cuối, gồm cả khung va chạm nếu có, rồi lưu các episode của vòng `i` thành `v1-dagger{i}`. Bộ ghi log các episode va chạm và giữ toàn bộ phần đã quan sát.
4. Huấn luyện Transformer trên tập train của `v1` cùng dữ liệu từ mọi vòng DAgger đã hoàn thành. Khớp lại bộ chuẩn hóa từ tập train gộp, khởi tạo mô hình theo cấu hình huấn luyện và lưu phiên bản của vòng hiện tại trong checkpoint. Dùng các episode val/test gốc của `v1` để so sánh các vòng.

Việc chọn lệnh diễn ra ở từng bước, giúp chuyên gia can thiệp ngay trong episode mà chính sách đã đưa xe tới một trạng thái khó. Với `beta_i = beta0 × decay^i`, cấu hình hiện tại dùng `beta0 = 1`, `decay = 0,5` và ba vòng thu thập. Các giá trị tương ứng là 0,5, 0,25 và 0,125. Mỗi vòng dùng 24 episode, lần lượt có seed 1000–1023, 1024–1047 và 1048–1071. Bộ nạp kiểm tra trùng seed với mọi lần thu thập trước, kể cả episode từng bị loại của `v1`, và dành các seed từ 100000 trở lên cho đánh giá. [Cấu hình DAgger](../configs/dagger.yaml)

## Gán nhãn bằng bản sao mô phỏng

`expert_relabel` sao chép môi trường HighwayEnv bên trong các lớp bọc từ đúng trạng thái tại thời điểm `t`. Bản sao có đường, xe, trạng thái bộ sinh số ngẫu nhiên và đồng hồ riêng. Chuyên gia IDM/MOBIL thay vị trí điều khiển xe chủ trong bản sao, giữ nguyên tư thế và vận tốc. Với xe dùng điều khiển liên tục, chuyên gia khởi đầu với làn hiện tại và giới hạn tốc độ của làn làm tốc độ mục tiêu. Sau 10 bước điều khiển ở 5 Hz, hàm trả các trạng thái từ `t+1` đến `t+10` trong hệ tọa độ thế giới.

`expert_label` trả thêm cặp gia tốc và góc lái ở bước mô phỏng con đầu tiên, sau khi áp dụng giới hạn của xe. Đây là lệnh mà runner có thể dùng cho lựa chọn chuyên gia tại `t`. Nếu xe chuyên gia trong bản sao va chạm trong 10 bước, nhãn được đánh dấu không hợp lệ cho huấn luyện. Một khung mà xe thật trong episode mô phỏng đã va chạm được lưu với mặt nạ nhãn bằng `False`.

## Lưu trữ và tạo cửa sổ

Bên dưới `$HWIL_DATA_ROOT/datasets/`, mỗi phiên bản mới có các tệp episode NPZ và `metadata.json`. Metadata ghi phiên bản cha, số vòng, beta, checkpoint, các seed, commit và số episode, khung, nhãn hợp lệ, va chạm. Tệp NPZ dùng các trường gốc của `v1`, bổ sung `expert_future` có kích thước `(T, N, 6)` và `expert_future_valid` có kích thước `(T,)`. Sáu trường của trạng thái tương lai là `x, y, heading, speed, vx, vy`. Trong dữ liệu DAgger, `expert_action` là lệnh chuyên gia tại điểm bắt đầu nhãn của khung hiện tại.

Mỗi cửa sổ dùng `K = 5` khung thật đến `t` và `N = 10` điểm đích với `dt = 0,2 s`. Đích của cửa sổ DAgger lấy tọa độ `x, y` từ nhánh chuyên gia, quy chiếu về xe chủ của episode sống tại `t`. Vì nhãn được sinh riêng cho từng khung, một khung sát cuối episode vẫn dùng được khi có đủ lịch sử và nhãn hợp lệ. Một episode ngắn hoặc bị va chạm vẫn nằm trên đĩa kể cả khi nó tạo ra ít cửa sổ train.

Runner Phase 6B có thể nối `start_episode`, `record_frame`, `end_episode` và `save` của `DaggerRecorder` vào vòng thu thập. `make_dagger_dataloaders` trả các bộ nạp train, val và test, với bộ chuẩn hóa ở `loaders["train"].dataset.normalizer`. Khi lưu checkpoint, đặt `data.version` theo `normalizer.data_version` để giữ đúng phiên bản dữ liệu gộp.

Một phép đo nhanh với seed 1000 và 50 xe lân cận mất 936,61 ms cho một lần gọi `expert_relabel` sau bước điều khiển đầu tiên. Phép đo gồm sao chép môi trường và mô phỏng đủ 10 bước chuyên gia.

## Chi phí gán nhãn và tối ưu

Hồ sơ `cProfile` gồm 20 lượt `expert_relabel` từ cùng trạng thái sau bước điều khiển đầu tiên của seed 1000, với 50 xe lân cận. Bản gốc mất tổng cộng 46,040 s trong hồ sơ.

| Thao tác gốc | Thời gian tích lũy |
|---|---:|
| Mô phỏng các bước con (`_simulate`) | 44,105 s |
| Tra xe trước/sau (`Road.neighbour_vehicles`) | 22,862 s |
| Xử lý cặp có thể va chạm (`handle_collisions`) | 9,364 s |
| Tìm làn gần nhất (`get_closest_lane_index`) | 2,567 s |
| Tạo quan sát Kinematics | 1,531 s |
| Sao chép môi trường | 0,337 s |

Các thời gian tích lũy bao gồm lời gọi con. Bản tối ưu giữ toàn bộ xe và bộ sinh số ngẫu nhiên độc lập của bản sao. Trên đường thẳng theo trục x, nó chia sẻ tọa độ làn trong mỗi bước con, giữ thứ tự xử lý khi hòa và dùng khoảng cách theo từng trục để lọc các cặp chắc chắn vượt ngoài bán kính kiểm tra của HighwayEnv. Các cặp còn lại đi qua hàm va chạm gốc theo đúng thứ tự. Với quan sát Kinematics sắp xếp, bản sao chỉ thực hiện phần mô phỏng vật lý. Quan sát xáo trộn vẫn chạy bước môi trường đầy đủ để giữ thứ tự tiêu thụ số ngẫu nhiên. Hình học, vật thể và biến thể môi trường ngoài phạm vi trên dùng truy vấn gốc. Có thể chạy đường tham chiếu bằng `expert_relabel(env, optimize=False)`.

| Cảnh | Số lượt mỗi bản | Wall gốc → tối ưu (ms) | CPU gốc → tối ưu (ms) |
|---|---:|---:|---:|
| 50 xe, mật độ 1,0 | 20 | 1.176,12 → 245,55 | 960,99 → 189,31 |
| 75 xe, mật độ 1,6 | 6 | 2.759,29 → 373,04 | 1.955,25 → 290,08 |

Bảng ghi trung bình của các lượt đo xen kẽ hai bản trên cùng một trạng thái sau khi làm nóng. Hồ sơ 20 lượt của bản tối ưu với 50 xe mất 8,431 s. Kiểm thử trên sáu trạng thái đã đi qua ở hai mật độ cho cùng quỹ đạo, lệnh đầu tiên và cờ hợp lệ với bản gốc.

`relabel_every` mặc định là 1 và ghi nhãn tương lai ở mọi khung đủ điều kiện. Khi cần giảm thời gian thu thập, truyền `relabel_every` từ cấu hình vào `DaggerRecorder`. Ví dụ, giá trị 2 chỉ gán nhãn tương lai ở các khung 0, 2, 4, … trong mỗi episode. Các khung xen kẽ vẫn được lưu và vẫn lấy lệnh chuyên gia bằng một bước mô phỏng chính sách để trộn lệnh. Mặt nạ tương lai của chúng là `False`, nên tập train có ít điểm neo hơn mà vẫn giữ lịch sử liên tục.

Với 50 xe, lượt hỏi lệnh một bước mất trung bình 32,99 ms wall và 26,16 ms CPU. Nếu thu 40 episode, mỗi episode 150 bước, phần gán nhãn ước tính mất 24,6 phút wall ở nhịp 1 hoặc 13,9 phút wall ở nhịp 2. Đây là phép ngoại suy từ thời gian mỗi lượt, còn thời gian của cả vòng gồm thu thập, huấn luyện lại và đánh giá.
