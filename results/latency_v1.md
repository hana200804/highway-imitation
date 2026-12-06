# Độ trễ suy luận trên CPU với dữ liệu v1

CPU 11th Gen Intel(R) Core(TM) i5-11400H @ 2.70GHz. PyTorch 2.10.0+cpu.
Mặc định PyTorch dùng 6 luồng trong tiến trình đo.
Mỗi hàng dùng batch 1, 100 lượt làm nóng và 1000 lượt đo cho mỗi phép đo.

| Mô hình | Trọng số | Luồng | Forward (ms) | predict (ms) | Tuổi quan sát (ms) | ADE test (m) |
|---|---|---:|---:|---:|---:|---:|
| mlp | fp32 | 1 | 0.140 / 0.156 / 0.168 | 0.624 / 0.918 / 1.037 | 0.012 / 0.018 / 0.023 | 0.176051 |
| mlp | fp32 | 6 | 0.095 / 0.227 / 1.860 | 0.733 / 1.573 / 3.233 | 0.012 / 0.016 / 0.022 | 0.176051 |
| mlp | qint8 | 1 | 0.173 / 0.203 / 0.286 | 0.778 / 1.057 / 1.184 | 0.014 / 0.019 / 0.024 | 0.249139 |
| mlp | qint8 | 6 | 0.216 / 0.351 / 1.327 | 0.962 / 2.519 / 4.422 | 0.015 / 0.020 / 0.027 | 0.249139 |
| transformer | fp32 | 1 | 0.464 / 0.813 / 1.101 | 1.142 / 1.599 / 1.799 | 0.015 / 0.022 / 0.028 | 0.145830 |
| transformer | fp32 | 6 | 0.589 / 2.156 / 4.507 | 3.832 / 11.121 / 63.966 | 0.019 / 0.031 / 0.043 | 0.145830 |
| transformer | qint8 | 1 | 1.037 / 1.137 / 1.236 | 2.106 / 2.602 / 2.786 | 0.018 / 0.029 / 0.037 | 0.233916 |
| transformer | qint8 | 6 | 0.784 / 10.592 / 53.825 | 2.334 / 6.611 / 10.134 | 0.018 / 0.031 / 0.040 | 0.233916 |

Các cụm số theo thứ tự p50 / p95 / p99.
`Forward` đo riêng lượt chạy PyTorch ở chế độ eager trên tensor đã chuẩn bị.
`predict` gồm kiểm tra đầu vào, biến đổi tọa độ, chuẩn hóa, lượt chạy mô hình và
đổi điểm dự đoán về mét. Tuổi quan sát được đo từ lúc đóng dấu thời gian của
khung mô phỏng phát lại đến khi API đọc đồng hồ, trước khi chạy mô hình.

ADE dùng tất cả cửa sổ của tập test theo phân chia gốc, đánh giá bằng các batch
theo cấu hình bộ dữ liệu để giảm thời gian chạy. Bản qint8 dùng lượng tử hóa
động với máy thực thi ghi trong CSV. MLP áp dụng cho mọi lớp tuyến tính, còn
Transformer áp dụng cho các lớp tuyến tính bên ngoài encoder.

Tái tạo các gói và chạy lại phép đo theo [hướng dẫn phát hành](../release/README.md).
