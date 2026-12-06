# Đánh giá Transformer có điều kiện ngôn ngữ trên v1

Huấn luyện Behavior Cloning trên dữ liệu chuyên gia v1 với ba seed `0`, `1`, `2`. Đối chứng dùng checkpoint Transformer Phase 4 cùng seed và cùng thống kê chuẩn hóa. Tất cả kết quả trong bảng đều từ mô phỏng.

Open-loop dùng commit `e35fa49` và mất 18.58 s. Closed-loop dùng seed `100000`–`100049` từ commit `4ab0b56` và seed `100050`–`100099` từ commit `e35fa49`. Tổng thời gian từ khi bắt đầu phần đầu tới khi hoàn tất phần sau là 1326.78 s, gồm các tình huống thử từ chối và thời gian hai phần chạy đồng thời.

| Seed huấn luyện | Commit | Epoch tốt nhất | Giây trên CPU |
|---:|---|---:|---:|
| 0 | `4ab0b56` | 30 | 495.46 |
| 1 | `4ab0b56` | 30 | 494.62 |
| 2 | `4ab0b56` | 24 | 457.01 |

## Open-loop (oracle-conditioned)

Các chế độ dùng cùng cửa sổ và mục tiêu. Test dùng cách diễn đạt giữ lại. Lệnh đúng được suy ra từ quỹ đạo chuyên gia tương lai, nên số đo có điều kiện oracle. Mỗi lệnh ngẫu nhiên thuộc lớp khác nhãn gốc. Bảng ghi trung bình ± độ lệch chuẩn mẫu qua ba seed. Nhóm `maneuvers` gộp các cửa sổ đổi làn và đổi tốc độ. CSV có cả tập val.

| Chế độ | Nhãn gốc | Cửa sổ mỗi seed | ADE (m) | FDE (m) |
|---|---|---:|---:|---:|
| Lệnh đúng | `KEEP_LANE` | 4890 | 0.1004 ± 0.0548 | 0.2132 ± 0.1178 |
| Lệnh đúng | `LANE_LEFT` | 107 | 0.8713 ± 0.0508 | 1.1505 ± 0.0475 |
| Lệnh đúng | `LANE_RIGHT` | 103 | 1.0297 ± 0.0352 | 1.6884 ± 0.0848 |
| Lệnh đúng | `SPEED_UP` | 118 | 0.2385 ± 0.0112 | 0.5415 ± 0.0109 |
| Lệnh đúng | `SLOW_DOWN` | 86 | 0.2058 ± 0.0115 | 0.4945 ± 0.0437 |
| Lệnh đúng | `all` | 5304 | 0.1388 ± 0.0514 | 0.2726 ± 0.1076 |
| Lệnh đúng | `maneuvers` | 414 | 0.5921 ± 0.0115 | 0.9745 ± 0.0139 |
| Lệnh khác ngẫu nhiên | `KEEP_LANE` | 4890 | 0.9022 ± 0.0725 | 1.9798 ± 0.1582 |
| Lệnh khác ngẫu nhiên | `LANE_LEFT` | 107 | 1.9119 ± 0.0373 | 3.6978 ± 0.0586 |
| Lệnh khác ngẫu nhiên | `LANE_RIGHT` | 103 | 2.2238 ± 0.0520 | 4.0525 ± 0.0964 |
| Lệnh khác ngẫu nhiên | `SPEED_UP` | 118 | 1.1659 ± 0.0548 | 2.4516 ± 0.0951 |
| Lệnh khác ngẫu nhiên | `SLOW_DOWN` | 86 | 0.9597 ± 0.0782 | 2.1810 ± 0.1449 |
| Lệnh khác ngẫu nhiên | `all` | 5304 | 0.9551 ± 0.0706 | 2.0684 ± 0.1529 |
| Lệnh khác ngẫu nhiên | `maneuvers` | 414 | 1.5791 ± 0.0478 | 3.1158 ± 0.0913 |
| Prefix rỗng | `KEEP_LANE` | 4890 | 0.0941 ± 0.0232 | 0.2137 ± 0.0487 |
| Prefix rỗng | `LANE_LEFT` | 107 | 1.5510 ± 0.0225 | 2.9960 ± 0.0505 |
| Prefix rỗng | `LANE_RIGHT` | 103 | 1.7928 ± 0.0536 | 3.2636 ± 0.1038 |
| Prefix rỗng | `SPEED_UP` | 118 | 0.4393 ± 0.0217 | 1.0694 ± 0.0587 |
| Prefix rỗng | `SLOW_DOWN` | 86 | 0.4814 ± 0.0790 | 1.2294 ± 0.1769 |
| Prefix rỗng | `all` | 5304 | 0.1704 ± 0.0237 | 0.3646 ± 0.0497 |
| Prefix rỗng | `maneuvers` | 414 | 1.0721 ± 0.0305 | 2.1465 ± 0.0699 |
| Transformer Phase 4 | `KEEP_LANE` | 4890 | 0.0543 ± 0.0090 | 0.1230 ± 0.0215 |
| Transformer Phase 4 | `LANE_LEFT` | 107 | 1.5528 ± 0.0138 | 3.0439 ± 0.0492 |
| Transformer Phase 4 | `LANE_RIGHT` | 103 | 1.8111 ± 0.0501 | 3.3157 ± 0.0683 |
| Transformer Phase 4 | `SPEED_UP` | 118 | 0.4565 ± 0.0703 | 1.0966 ± 0.1590 |
| Transformer Phase 4 | `SLOW_DOWN` | 86 | 0.3992 ± 0.0643 | 1.0175 ± 0.1563 |
| Transformer Phase 4 | `all` | 5304 | 0.1332 ± 0.0121 | 0.2801 ± 0.0281 |
| Transformer Phase 4 | `maneuvers` | 414 | 1.0650 ± 0.0490 | 2.1356 ± 0.1063 |

## Closed-loop

400 episode tại mật độ v1, ghép theo seed môi trường `100000`–`100099` và dùng checkpoint seed `0`. Mỗi episode dài tối đa 6 s. Lệnh đến ở lần suy luận đầu, sau khi đủ lịch sử. Cửa sổ phản hồi dài 2 s và ngưỡng thay đổi tốc độ là 1 m/s. Mẫu số tuân thủ là số lệnh đã được chấp nhận. Mẫu số va chạm là số episode của nhóm.

| Chế độ | Lệnh yêu cầu | Episode | Đã theo / hợp lệ | Tuân thủ (%) | Va chạm (%) |
|---|---|---:|---:|---:|---:|
| Lệnh đúng | `all` | 100 | 32/100 | 32.00 | 9.00 |
| Lệnh đúng | `maneuvers` | 80 | 12/80 | 15.00 | 8.75 |
| Lệnh đúng | `KEEP_LANE` | 20 | 20/20 | 100.00 | 10.00 |
| Lệnh đúng | `LANE_LEFT` | 15 | 4/15 | 26.67 | 6.67 |
| Lệnh đúng | `LANE_RIGHT` | 20 | 0/20 | 0.00 | 15.00 |
| Lệnh đúng | `SPEED_UP` | 25 | 0/25 | 0.00 | 8.00 |
| Lệnh đúng | `SLOW_DOWN` | 20 | 8/20 | 40.00 | 5.00 |
| Lệnh khác ngẫu nhiên | `all` | 100 | 31/100 | 31.00 | 12.00 |
| Lệnh khác ngẫu nhiên | `maneuvers` | 80 | 12/80 | 15.00 | 13.75 |
| Lệnh khác ngẫu nhiên | `KEEP_LANE` | 20 | 19/20 | 95.00 | 5.00 |
| Lệnh khác ngẫu nhiên | `LANE_LEFT` | 15 | 0/15 | 0.00 | 0.00 |
| Lệnh khác ngẫu nhiên | `LANE_RIGHT` | 20 | 0/20 | 0.00 | 20.00 |
| Lệnh khác ngẫu nhiên | `SPEED_UP` | 25 | 0/25 | 0.00 | 24.00 |
| Lệnh khác ngẫu nhiên | `SLOW_DOWN` | 20 | 12/20 | 60.00 | 5.00 |
| Prefix rỗng | `all` | 100 | 24/100 | 24.00 | 9.00 |
| Prefix rỗng | `maneuvers` | 80 | 4/80 | 5.00 | 8.75 |
| Prefix rỗng | `KEEP_LANE` | 20 | 20/20 | 100.00 | 10.00 |
| Prefix rỗng | `LANE_LEFT` | 15 | 0/15 | 0.00 | 0.00 |
| Prefix rỗng | `LANE_RIGHT` | 20 | 0/20 | 0.00 | 15.00 |
| Prefix rỗng | `SPEED_UP` | 25 | 0/25 | 0.00 | 12.00 |
| Prefix rỗng | `SLOW_DOWN` | 20 | 4/20 | 20.00 | 5.00 |
| Transformer Phase 4 | `all` | 100 | 21/100 | 21.00 | 11.00 |
| Transformer Phase 4 | `maneuvers` | 80 | 1/80 | 1.25 | 11.25 |
| Transformer Phase 4 | `KEEP_LANE` | 20 | 20/20 | 100.00 | 10.00 |
| Transformer Phase 4 | `LANE_LEFT` | 15 | 0/15 | 0.00 | 0.00 |
| Transformer Phase 4 | `LANE_RIGHT` | 20 | 0/20 | 0.00 | 25.00 |
| Transformer Phase 4 | `SPEED_UP` | 25 | 0/25 | 0.00 | 12.00 |
| Transformer Phase 4 | `SLOW_DOWN` | 20 | 1/20 | 5.00 | 5.00 |

| Chế độ | Từ chối | Episode chưa phát lệnh |
|---|---:|---:|
| Lệnh đúng | 0 | 0 |
| Lệnh khác ngẫu nhiên | 0 | 0 |
| Prefix rỗng | 0 | 0 |
| Transformer Phase 4 | 0 | 0 |

Thử các lệnh không hợp lệ trong những tình huống mô phỏng riêng.

| Mã từ chối | Lệnh vào mô hình | Số lần |
|---|---|---:|
| `NO_SUCH_LANE` | `KEEP_LANE` | 1 |
| `TARGET_LANE_OCCUPIED` | `KEEP_LANE` | 1 |
| `AT_SPEED_LIMIT` | `KEEP_LANE` | 1 |
| `OUT_OF_VOCAB` | `KEEP_LANE` | 1 |
| `EMPTY` | `KEEP_LANE` | 1 |

[CSV đầy đủ](language_v1.csv) · [Cách chạy lại](../docs/language.md)

![ADE theo lớp và tỷ lệ tuân thủ trong mô phỏng](figures/language_v1.png)
