# Độ trễ suy luận trên CPU với dữ liệu v1

CPU 11th Gen Intel(R) Core(TM) i5-11400H @ 2.70GHz. PyTorch 2.10.0+cpu.
Các hàng Phase 8A dùng Linux và mặc định 6 luồng trong tiến trình đo. Hàng
Phase 8C dùng Windows 11 và giới hạn PyTorch, OpenMP, MKL và OpenBLAS ở một luồng.
Mỗi hàng dùng batch 1, 100 lượt làm nóng và 1000 lượt đo cho mỗi phép đo.

| Mô hình | Trọng số | Luồng | Phạm vi predict | Forward (ms) | predict (ms) | Tuổi quan sát (ms) | ADE test (m) |
|---|---|---:|---|---:|---:|---:|---:|
| mlp | fp32 | 1 | Phase 8A | 0.140 / 0.156 / 0.168 | 0.624 / 0.918 / 1.037 | 0.012 / 0.018 / 0.023 | 0.176051 |
| mlp | fp32 | 6 | Phase 8A | 0.095 / 0.227 / 1.860 | 0.733 / 1.573 / 3.233 | 0.012 / 0.016 / 0.022 | 0.176051 |
| mlp | qint8 | 1 | Phase 8A | 0.173 / 0.203 / 0.286 | 0.778 / 1.057 / 1.184 | 0.014 / 0.019 / 0.024 | 0.249139 |
| mlp | qint8 | 6 | Phase 8A | 0.216 / 0.351 / 1.327 | 0.962 / 2.519 / 4.422 | 0.015 / 0.020 / 0.027 | 0.249139 |
| transformer | fp32 | 1 | Phase 8A | 0.464 / 0.813 / 1.101 | 1.142 / 1.599 / 1.799 | 0.015 / 0.022 / 0.028 | 0.145830 |
| transformer | fp32 | 6 | Phase 8A | 0.589 / 2.156 / 4.507 | 3.832 / 11.121 / 63.966 | 0.019 / 0.031 / 0.043 | 0.145830 |
| transformer | qint8 | 1 | Phase 8A | 1.037 / 1.137 / 1.236 | 2.106 / 2.602 / 2.786 | 0.018 / 0.029 / 0.037 | 0.233916 |
| transformer | qint8 | 6 | Phase 8A | 0.784 / 10.592 / 53.825 | 2.334 / 6.611 / 10.134 | 0.018 / 0.031 / 0.040 | 0.233916 |
| transformer | fp32 | 1 | Phase 8C, SafetyLayer + controller | 1.488 / 3.974 / 6.293 | 3.560 / 10.753 / 20.165 | 0.000 / 0.000 / 1.000 | 0.145829 |

Giữa hai lần đọc bộ đếm trước và sau phép đo Phase 8C, các tiến trình Python đã
chạy sẵn tiêu thụ khoảng 105,67 s CPU, trong đó các tiến trình DAgger nhận diện
được dùng khoảng 0,03 s CPU. Riêng lệnh đo mất 19,33 s thời gian thực. Tải đồng
thời, hệ điều hành và cửa sổ phát lại khác nhau giữa hai lần đo nên chênh lệch
độ trễ gộp cả các yếu tố này.
Hàng Phase 8C phát lại lịch sử được chấp nhận đầu tiên, kết thúc ở khung chỉ số 6 của
`episode_000109` sau hai lịch sử bị từ chối. Lượt thử ban đầu dừng ở lịch sử đầu tiên
với `INFEASIBLE_ACCEL`, trước khi thu đủ mẫu đo. [Số liệu đầy đủ](latency_v1.csv)

Các cụm số theo thứ tự p50 / p95 / p99.
`Forward` đo riêng lượt chạy PyTorch ở chế độ eager trên tensor đã chuẩn bị.
`predict` gồm kiểm tra đầu vào, biến đổi tọa độ, chuẩn hóa, lượt chạy mô hình và
đổi điểm dự đoán về mét. Hàng Phase 8C đo thêm SafetyLayer, bộ điều khiển và chuẩn hóa
action. Tuổi quan sát được đo từ lúc đóng dấu thời gian của khung phát lại đến khi
API đọc đồng hồ, trước khi chạy mô hình. Giá trị 0 ở p50 và p95 của lượt Windows cho
biết hai lần đọc đồng hồ trả về cùng dấu thời gian.

ADE dùng tất cả cửa sổ của tập test theo phân chia gốc, đánh giá bằng các batch
theo cấu hình bộ dữ liệu để giảm thời gian chạy. Bản qint8 dùng lượng tử hóa
động với máy thực thi ghi trong CSV. MLP áp dụng cho mọi lớp tuyến tính, còn
Transformer áp dụng cho các lớp tuyến tính bên ngoài encoder.

Tái tạo các gói và chạy lại phép đo theo [hướng dẫn phát hành](../release/README.md).

## Đo lại hai gói phát hành v1.0

Windows 11 Home Single Language (build 26300), Intel Core i5-11400H và PyTorch 2.10.0+cpu. Mỗi gói dùng batch 1, một luồng, 100 lượt làm nóng và 1.000 lượt đo. Lệnh `--return-command` đo cả SafetyLayer, controller và chuẩn hóa action. Gói ngôn ngữ dùng prefix rỗng cho cả phép đo độ trễ và ADE. [CSV của lượt đo](latency_final.csv)

| Gói fp32 | Forward p50 / p95 (ms) | predict p50 / p95 (ms) | Tuổi quan sát p50 / p95 (ms) | ADE test (m) |
|---|---:|---:|---:|---:|
| Transformer BC seed 0 | 0,460 / 0,745 | 1,162 / 1,982 | 0,000 / 0,000 | 0,145830 |
| Transformer ngôn ngữ seed 0, prefix rỗng | 0,571 / 0,948 | 1,237 / 2,062 | 0,000 / 0,000 | 0,189142 |

Lệnh đo mất 8,17 s. Bộ đếm CPU toàn máy cho 21% ngay trước và 43% ngay sau lệnh. Hai ảnh chụp này chưa mô tả tải trung bình trong cả lượt đo. Tại thời điểm bắt đầu, phép đo chưa thấy tiến trình Python nền. Mỗi gói dùng lịch sử được SafetyLayer chấp nhận đầu tiên của `episode_000109`, kết thúc ở khung chỉ số 6 với BC và 5 với gói ngôn ngữ. Tuổi quan sát p50 và p95 bằng 0 vì hai lần đọc đồng hồ thường trùng mốc. Tập test dùng 5.304 cửa sổ cho mỗi gói. [Lệnh tái lập](../release/README.md#tạo-và-đo-hai-gói-v10)
