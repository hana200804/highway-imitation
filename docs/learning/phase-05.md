# Giai đoạn 5 — Điều khiển và đánh giá vòng lặp đóng

Ở giai đoạn 4, MLP và Transformer dự đoán đường đi từ lịch sử của chuyên gia. Sang giai đoạn 5, mỗi mô hình tự lái trong HighwayEnv. Môi trường áp dụng lệnh điều khiển, cập nhật trạng thái xe, rồi trả lại quan sát cho dự đoán kế tiếp.

## Từ quỹ đạo đến lệnh lái

Một waypoint là tọa độ `(x, y)` tính bằng mét. Mười waypoint dự đoán bao phủ 2 giây, với gốc tọa độ đặt ở tâm xe tại thời điểm quan sát. Trục `+x` hướng về phía trước và `+y` hướng sang phải. Policy mô tả vị trí mong muốn. Controller dùng các vị trí đó để tính hai lệnh vật lý tại bước hiện tại, gồm gia tốc dọc (m/s²) và góc lái bánh trước (rad).

- **Pure pursuit** chọn một điểm trên quỹ đạo cách xe khoảng `max(6 m, 0,5 s × v_ego)`. Xe đi nhanh sẽ nhìn xa hơn. Controller tính góc lái từ góc giữa hướng xe và đường nối tới điểm này. Nếu quỹ đạo ngắn hơn bán kính nhìn trước, nó dùng waypoint cuối.
- **PID dọc** ước lượng tốc độ đích từ khoảng cách giữa các waypoint gần điểm nhìn trước chia cho `0,2 s`. Thành phần tỉ lệ phản ứng với chênh lệch giữa tốc độ đích và tốc độ đo. Tích phân bù sai số kéo dài và có cơ chế chống tích lũy khi bão hòa. Thành phần đạo hàm dùng tốc độ đo để giảm xung gia tốc khi mục tiêu đổi đột ngột.
- **Giới hạn lệnh** chặn gia tốc trong `[-5, 5] m/s²`, góc lái trong `[-π/4, π/4] rad` và giới hạn mức đổi giữa hai bước điều khiển. `to_env_action` ánh xạ hai lệnh vật lý về `[-1, 1]` theo cấu hình `ContinuousAction`. Ở 5 Hz, mỗi lệnh kéo dài ba bước vật lý của bộ mô phỏng chạy ở 15 Hz.

[Chi tiết công thức và giới hạn](../controller-safety.md)

## Safety layer và khởi động

Trước khi controller dùng waypoint, `SafetyLayer.check` kiểm tra kích thước `(10, 2)`, giá trị hữu hạn và tuổi quan sát bằng cùng một đồng hồ đơn điệu trên máy. Nó từ chối quan sát cũ hơn 0,3 s hoặc có mốc thời gian trong tương lai ngoài dung sai. Sau đó, nó duyệt từng đoạn, tính cả đoạn từ tâm xe đến điểm đầu. Quỹ đạo bị từ chối nếu có đoạn lùi quá 0,05 m, bước ngang vượt 3 m, tốc độ đoạn vượt 40 m/s hoặc độ lớn gia tốc suy ra vượt 10 m/s². Mỗi lần kiểm tra ghi đúng một kết quả theo lỗi đầu tiên.

Khi bị từ chối, hệ thống gửi lệnh phanh dự phòng tối đa 2 m/s² theo cấu hình, góc lái 0 rad và giảm mức phanh khi xe gần dừng. Nó đặt lại bộ nhớ PID trước lần điều khiển được chấp nhận tiếp theo. Bốn bước đầu dùng lệnh giữ tốc độ và góc lái 0 rad khi bộ đệm chưa đủ năm khung. Chúng có bộ đếm `warmup_steps` riêng. Bộ lọc đo tính khả thi của các waypoint dựa trên trạng thái ego. Các ngưỡng trên không đánh giá khoảng trống tới xe trước hoặc vị trí mép đường.

## Dùng chung tiền xử lý khi huấn luyện và suy luận

*Train/serve skew* là sai khác trong ý nghĩa hoặc phân phối đầu vào giữa lúc huấn luyện và lúc triển khai. Ví dụ, khi huấn luyện dùng tọa độ neo ở khung mới nhất và chuẩn hóa theo tập train, còn lúc chạy dùng tọa độ thế giới hoặc chuẩn hóa lại theo từng episode, mô hình sẽ nhận các giá trị khác dù tình huống vật lý giống nhau.

Thu thập và đánh giá dùng cùng `capture_world_frame` để ghi tư thế ego và các xe lân cận theo thứ tự khoảng cách. Suy luận giữ năm khung gần nhất trong bộ đệm vòng. MLP chỉ sử dụng khung cuối và Transformer sử dụng cả năm khung. `build_history` dùng cùng phép biến đổi với `WindowDataset`, lấy khung cuối làm mốc và giữ ô đệm bằng 0 theo `nbr_mask`. Hai đường dữ liệu gọi cùng `Normalizer.normalize_batch`. Phiên chạy xác minh thống kê trong checkpoint khớp với split v1. Sau dự đoán, `denormalize_target` đưa waypoint về mét. Kiểm thử lấy lịch sử từ episode có thật trong mô phỏng rồi đối chiếu từng tensor đầu vào với mẫu Dataset tại cùng thời điểm.

## Vì sao ADE open-loop không dự báo được kết quả tự lái

ADE là sai số khoảng cách trung bình của các waypoint dự đoán so với waypoint chuyên gia. Trong open-loop, mỗi mẫu bắt đầu từ trạng thái đã ghi của chuyên gia. Khi tự lái, một lỗi lái nhỏ làm xe lệch tâm làn. Ở bước tiếp theo, chính sách thấy tư thế lệch này và có thể đưa ra một lệnh tiếp tục làm lệch thêm. Đây là **sai số tích lũy**. Phân phối trạng thái do mô hình tự tạo khác phân phối các trạng thái chuyên gia mà mô hình đã học. Đây là **covariate shift**. Tăng mật độ xe còn trực tiếp thay đổi phân phối tình huống giao thông.

DAgger thu thêm trạng thái mà chính sách đang học thực sự đi tới, yêu cầu chuyên gia gán lại hành động hoặc quỹ đạo ở các trạng thái đó, rồi gộp chúng với dữ liệu cũ để huấn luyện tiếp. Kết quả Phase 5 cho thấy loại trạng thái nào đáng xem lại khi triển khai DAgger.

## Đọc bảng kết quả

Mỗi chính sách chạy trên cùng dải seed môi trường `100000–100099` tại mỗi mật độ. Normal giữ cấu hình tạo dữ liệu v1 với 50 xe nền và `vehicles_density = 1,0`. Dense vẫn dùng 50 xe nền, tăng mật độ lên 1,5. Trong HighwayEnv 1.12.2, khoảng cách sinh xe nền dùng hệ số `1 / vehicles_density`. Cả hai cấu hình giới hạn mỗi episode ở 30 giây hoặc 150 bước.

Tỷ lệ va chạm là số episode va chạm chia cho số episode đã chạy. Quãng đường và tốc độ cho biết xe còn tiến được bao xa và nhanh bao nhiêu trước khi tập chạy kết thúc. Đọc chúng cùng tỷ lệ va chạm vì xe có thể tránh va chạm bằng cách dừng lại. Jerk là tốc độ thay đổi gia tốc. CSV tính từ lệnh vật lý cuối mỗi bước chính sách, kể cả bước kết thúc khi bộ mô phỏng có thể áp dụng phanh do va chạm. CSV còn ghi tốc độ đổi góc lái và độ trễ trung bình của lần chạy mô hình theo từng episode. Cột ngoài đường, fallback và từ chối cho biết vấn đề có đến từ quỹ đạo lái lệch hoặc từ việc bộ lọc phải can thiệp thường xuyên hay không.

Trong mỗi lượt mô hình, lấy trung bình qua 100 episode. Ở mỗi mật độ, bảng dùng trung bình và độ lệch chuẩn mẫu giữa ba seed huấn luyện. Expert chạy một lượt ở mỗi mật độ. Tỷ lệ ngoài đường và fallback tính theo số bước đã chạy trong từng episode. Tỷ lệ từ chối dùng số lần kiểm tra waypoint làm mẫu số và có giá trị quy ước 0% khi episode chưa có dự đoán. Vì vậy tỷ lệ fallback và từ chối có thể lệch nhau dù mỗi từ chối tạo đúng một lệnh dự phòng.

[Bảng và biểu đồ closed-loop](../../results/closed_loop_v1.md)

## Ba tình huống thất bại có thể tái hiện

| Seed môi trường | Chính sách và seed huấn luyện | Quan sát |
|---|---|---|
| `100000` normal | Transformer, `1` | Va chạm ở bước 15 (3,0 s) khi ego bắt kịp xe trước. Tại đầu bước này, khoảng cách dọc giữa hai tâm xe là 6,03 m và ego chạy 24,33 m/s so với 18,33 m/s của xe kia. Lệnh gia tốc chỉ khoảng −0,26 m/s². Safety đã chấp nhận cả 11 dự đoán. |
| `100005` normal | Transformer, `0` | Va chạm ở bước 131 (26,2 s). Trước bước cuối, tâm ego đã trôi hơn 1,84 m khỏi tâm làn. Xe gần nhất ở phía trước khoảng 5,03 m và lệch ngang 1,85 m. Mọi dự đoán đều qua bộ lọc, và bộ đếm đổi làn vẫn bằng 0. |
| `100001` dense | MLP, `1` | Chạy đủ 150 bước và hết tập ở gần 0 m/s sau 229,40 m, trong khi Expert đi 555,97 m cùng seed. Có 135 lần fallback, gồm 107 lượt `BACKWARDS` và 28 lượt `INFEASIBLE_ACCEL`. Tập này cho thấy xe có thể sống sót nhưng mất khả năng tiếp tục hành trình. |

Khoảng cách ở hai ví dụ va chạm đo từ trạng thái ngay trước bước va chạm khi phát lại episode. Trường `nearest_crashed_*` trong CSV lưu vị trí tương đối và tốc độ của xe đã va chạm gần ego nhất ở cuối bước, dùng để rà soát kiểu tiếp xúc.

Trong 608 episode va chạm của hai mô hình, 567 episode có xe đã va chạm gần nhất nằm ở phía trước với độ lệch ngang dưới 2 m, dấu hiệu thường gặp khi tông đuôi. Có 40 episode có độ lệch ngang từ 2 m trở lên và 42 episode kết thúc ngoài đường. Ở dense, 128/300 episode MLP chạy đủ thời lượng và kết thúc ở tốc độ dưới 0,1 m/s mà không va chạm.

## Năm câu hỏi phỏng vấn

1. **Waypoint khác lệnh điều khiển như thế nào?**

   Policy dự đoán 10 điểm cho 2 giây tới. Pure pursuit đổi hướng điểm nhìn trước thành góc lái. PID dùng tốc độ dọc ngụ ý từ quỹ đạo để tính gia tốc. Nhánh Transformer trong seed `100000` ở bước 15 đã gửi khoảng −0,26 m/s², một lệnh vật lý áp dụng trong 0,2 s.

2. **Từ chối quỹ đạo có tác dụng gì và có thể làm xe dừng không?**

   Bộ lọc chặn waypoint có bước lùi, gia tốc bất khả thi, số không hữu hạn hoặc quan sát quá cũ, rồi phát lệnh phanh nhẹ. Với MLP seed huấn luyện `1` tại seed môi trường `100001` dense, xe giảm xuống dưới 0,1 m/s từ bước 77 và có tổng cộng 135 lần fallback. Tập train v1 có 27.750 khung chuyên gia và tốc độ nhỏ nhất là 12,38 m/s. Trạng thái gần 0 m/s nằm ngoài miền tốc độ quan sát được trong tập train.

3. **Vì sao vẫn cần closed-loop nếu ADE đã thấp?**

   ADE kiểm thử của Transformer là 0,1332 m, so với 0,1739 m của MLP. Trong normal, tỷ lệ va chạm lần lượt là 32,33 ± 27,65% và 45,33 ± 23,03%. Open-loop đo dự đoán ở các trạng thái chuyên gia. Closed-loop còn đo hệ quả của những hành động trước đó đối với đầu vào mới, ví dụ khi ego đã lệch khỏi tâm làn.

4. **Làm thế nào để phát hiện train/serve skew trong tiền xử lý?**

   Lấy đúng năm khung của một mẫu đã ghi rồi chạy cả đường huấn luyện và suy luận. So sánh tensor ego, tensor xe lân cận và mặt nạ tại cùng khung cuối. Kiểm tra bổ sung trên `episode_000109` của v1 cho kết quả bằng nhau chính xác ở cả 136 cửa sổ.

5. **Diễn giải mật độ cao và độ lệch chuẩn như thế nào?**

   Dense tăng `vehicles_density` từ 1,0 lên 1,5 và giữ cùng dải 100 seed môi trường. Với cùng Transformer seed 2, tỷ lệ va chạm là 13,00% ở normal và 49,00% ở dense, còn quãng đường trung bình là 594,37 m và 403,74 m. Độ lệch chuẩn trong bảng phản ánh khác biệt giữa ba seed huấn luyện sau khi đã lấy trung bình theo episode trong từng lượt.
