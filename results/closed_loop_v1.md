# Đánh giá closed-loop v1

Mỗi lượt dùng 100 seed môi trường (`100000`–`100099`). Seed huấn luyện của mỗi mô hình là 0, 1, 2. Tổng cộng 1400 episode trong 2365.65 s với 6 tiến trình (commit `148590d`).

Các phần chạy dùng cùng mã nguồn, seed và checkpoint. Sau khi hoàn tất normal và các checkpoint tốt nhất ở dense, lượt cuối chạy các checkpoint dense còn thiếu. Thời gian trên tính từ lúc bắt đầu phần đầu tới khi hoàn tất phần cuối, gồm cả thời gian nối lại.

Cấu hình giao thông gồm `normal` 50 xe nền, mật độ 1.0 và `dense` 50 xe nền, mật độ 1.5. Trung bình từng lượt tính trên các episode cùng seed huấn luyện, sau đó lấy trung bình ± độ lệch chuẩn mẫu giữa các lượt. Expert có một lượt chạy.

| Mật độ | Chính sách | Va chạm (%) | Quãng đường (m) | Vận tốc (m/s) | Độ lớn jerk (m/s³) | Ngoài đường (%) | Fallback (%) | Từ chối (%) |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| normal | Expert | 0.00 | 657.75 | 21.91 | 0.20 | 0.00 | 0.00 | 0.00 |
| normal | MLP | 45.33 ± 23.03 | 493.22 ± 14.82 | 22.36 ± 1.40 | 1.76 ± 0.83 | 0.03 ± 0.05 | 11.89 ± 2.25 | 12.76 ± 2.38 |
| normal | Transformer | 32.33 ± 27.65 | 521.89 ± 63.04 | 22.64 ± 1.42 | 0.83 ± 0.41 | 0.10 ± 0.15 | 0.10 ± 0.06 | 0.10 ± 0.06 |
| dense | Expert | 0.00 | 591.96 | 19.71 | 0.22 | 0.00 | 0.00 | 0.00 |
| dense | MLP | 56.67 ± 1.53 | 211.80 ± 9.54 | 17.73 ± 0.66 | 4.05 ± 0.05 | 0.00 ± 0.00 | 45.04 ± 5.86 | 49.66 ± 6.63 |
| dense | Transformer | 68.33 ± 19.50 | 315.86 ± 80.81 | 22.57 ± 1.29 | 2.02 ± 0.23 | 0.01 ± 0.01 | 2.55 ± 1.49 | 2.71 ± 1.65 |

Tỷ lệ va chạm tính theo episode. Tỷ lệ ngoài đường và fallback lấy số bước tương ứng chia cho số bước đã chạy trong từng episode, kể cả bước kết thúc. Tỷ lệ từ chối lấy số dự đoán bị từ chối chia cho số lần kiểm tra (quy ước 0% nếu chưa có dự đoán). Số bước khởi động được ghi riêng. Expert điều khiển trực tiếp bằng IDM/MOBIL nên có 0 fallback và 0 lần từ chối.

Jerk là trị tuyệt đối của sai phân gia tốc điều khiển đã áp dụng giữa hai bước liên tiếp, chia cho thời gian mỗi bước. Quãng đường là tổng dịch chuyển Euclid giữa các vị trí xe ego ở tần số ra quyết định.

![Tỷ lệ va chạm và quãng đường theo mật độ](figures/closed_loop_v1.png)
