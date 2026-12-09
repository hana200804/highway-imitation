# Đánh giá Transformer có điều kiện ngôn ngữ trên v1 với tối đa 60 epoch (EXP-18)

Lượt này dùng `configs/model_transformer_language_e60.yaml`, chỉ khác lượt chính ở `epochs: 60`. Toàn bộ huấn luyện và đánh giá chạy trên Google Colab, runtime CPU High-RAM 8 vCPU, mỗi tiến trình một luồng PyTorch. Phần cứng này khác Intel Core i5-11400H của [lượt 30 epoch](language_v1.md), nên chỉ so sánh thời gian ở mức tham khảo. Ba seed huấn luyện song song mất 198 / 292 / 256 s tính cả khởi động. Early stopping dừng ở 28 / 42 / 36 epoch, đều trước giới hạn 60.

## So sánh với lượt 30 epoch

| Chỉ số | 30 epoch (EXP-12/13) | 60 epoch (EXP-18) |
|---|---:|---:|
| ADE open-loop `maneuvers`, lệnh đúng (m) | 0.5921 ± 0.0115 | 0.5894 ± 0.0307 |
| ADE open-loop `maneuvers`, lệnh ngẫu nhiên (m) | 1.5791 ± 0.0478 | 1.5972 ± 0.0281 |
| ADE open-loop `all`, lệnh đúng (m) | 0.1388 ± 0.0514 | 0.1333 ± 0.0415 |
| Closed-loop thao tác, lệnh đúng | 12/80 | 18/80 |
| Closed-loop thao tác, lệnh ngẫu nhiên | 12/80 | 16/80 |
| Closed-loop thao tác, prefix rỗng | 4/80 | 10/80 |
| Closed-loop `all`, Transformer Phase 4 | 21/100 | 21/100 |

Đối chứng Phase 4 giữ nguyên 21/100 trên phần cứng mới.


Huấn luyện Behavior Cloning trên dữ liệu chuyên gia v1 với ba seed `0`, `1`, `2`. Đối chứng dùng checkpoint Transformer Phase 4 cùng seed và cùng thống kê chuẩn hóa. Tất cả kết quả trong bảng đều từ mô phỏng.

Open-loop dùng commit `16c3a85` và mất 7.92 s. Closed-loop dùng commit `16c3a85` và mất 690.67 s.

| Seed huấn luyện | Commit | Epoch tốt nhất | Giây trên CPU |
|---:|---|---:|---:|
| 0 | `16c3a85` | 21 | 191.24 |
| 1 | `16c3a85` | 35 | 285.60 |
| 2 | `16c3a85` | 29 | 249.54 |

## Open-loop (oracle-conditioned)

Các chế độ dùng cùng cửa sổ và mục tiêu. Test dùng cách diễn đạt giữ lại. Lệnh đúng được suy ra từ quỹ đạo chuyên gia tương lai, nên số đo có điều kiện oracle. Mỗi lệnh ngẫu nhiên thuộc lớp khác nhãn gốc. Bảng ghi trung bình ± độ lệch chuẩn mẫu qua ba seed. Nhóm `maneuvers` gộp các cửa sổ đổi làn và đổi tốc độ. CSV có cả tập val.

| Chế độ | Nhãn gốc | Cửa sổ mỗi seed | ADE (m) | FDE (m) |
|---|---|---:|---:|---:|
| Lệnh đúng | `KEEP_LANE` | 4890 | 0.0947 ± 0.0450 | 0.2051 ± 0.1112 |
| Lệnh đúng | `LANE_LEFT` | 107 | 0.8642 ± 0.0200 | 1.1135 ± 0.0552 |
| Lệnh đúng | `LANE_RIGHT` | 103 | 1.0429 ± 0.1082 | 1.7052 ± 0.1808 |
| Lệnh đúng | `SPEED_UP` | 118 | 0.2366 ± 0.0114 | 0.5406 ± 0.0303 |
| Lệnh đúng | `SLOW_DOWN` | 86 | 0.1884 ± 0.0128 | 0.4606 ± 0.0233 |
| Lệnh đúng | `all` | 5304 | 0.1333 ± 0.0415 | 0.2642 ± 0.0997 |
| Lệnh đúng | `maneuvers` | 414 | 0.5894 ± 0.0307 | 0.9618 ± 0.0493 |
| Lệnh khác ngẫu nhiên | `KEEP_LANE` | 4890 | 0.9261 ± 0.1003 | 2.0309 ± 0.1786 |
| Lệnh khác ngẫu nhiên | `LANE_LEFT` | 107 | 1.9209 ± 0.0283 | 3.7065 ± 0.0210 |
| Lệnh khác ngẫu nhiên | `LANE_RIGHT` | 103 | 2.2350 ± 0.0423 | 4.0958 ± 0.0858 |
| Lệnh khác ngẫu nhiên | `SPEED_UP` | 118 | 1.2014 ± 0.0351 | 2.5094 ± 0.0961 |
| Lệnh khác ngẫu nhiên | `SLOW_DOWN` | 86 | 0.9735 ± 0.1320 | 2.2191 ± 0.2197 |
| Lệnh khác ngẫu nhiên | `all` | 5304 | 0.9785 ± 0.0946 | 2.1185 ± 0.1692 |
| Lệnh khác ngẫu nhiên | `maneuvers` | 414 | 1.5972 ± 0.0281 | 3.1531 ± 0.0631 |
| Prefix rỗng | `KEEP_LANE` | 4890 | 0.0785 ± 0.0114 | 0.1739 ± 0.0286 |
| Prefix rỗng | `LANE_LEFT` | 107 | 1.5540 ± 0.0207 | 2.9983 ± 0.0594 |
| Prefix rỗng | `LANE_RIGHT` | 103 | 1.7756 ± 0.0616 | 3.2498 ± 0.1536 |
| Prefix rỗng | `SPEED_UP` | 118 | 0.4490 ± 0.0249 | 1.0813 ± 0.0796 |
| Prefix rỗng | `SLOW_DOWN` | 86 | 0.4368 ± 0.0959 | 1.1354 ± 0.2291 |
| Prefix rỗng | `all` | 5304 | 0.1553 ± 0.0133 | 0.3264 ± 0.0326 |
| Prefix rỗng | `maneuvers` | 414 | 1.0621 ± 0.0372 | 2.1275 ± 0.0918 |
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
| Lệnh đúng | `all` | 100 | 38/100 | 38.00 | 7.00 |
| Lệnh đúng | `maneuvers` | 80 | 18/80 | 22.50 | 6.25 |
| Lệnh đúng | `KEEP_LANE` | 20 | 20/20 | 100.00 | 10.00 |
| Lệnh đúng | `LANE_LEFT` | 15 | 0/15 | 0.00 | 0.00 |
| Lệnh đúng | `LANE_RIGHT` | 20 | 0/20 | 0.00 | 15.00 |
| Lệnh đúng | `SPEED_UP` | 25 | 0/25 | 0.00 | 8.00 |
| Lệnh đúng | `SLOW_DOWN` | 20 | 18/20 | 90.00 | 0.00 |
| Lệnh khác ngẫu nhiên | `all` | 100 | 36/100 | 36.00 | 7.00 |
| Lệnh khác ngẫu nhiên | `maneuvers` | 80 | 16/80 | 20.00 | 8.75 |
| Lệnh khác ngẫu nhiên | `KEEP_LANE` | 20 | 20/20 | 100.00 | 0.00 |
| Lệnh khác ngẫu nhiên | `LANE_LEFT` | 15 | 0/15 | 0.00 | 0.00 |
| Lệnh khác ngẫu nhiên | `LANE_RIGHT` | 20 | 0/20 | 0.00 | 15.00 |
| Lệnh khác ngẫu nhiên | `SPEED_UP` | 25 | 0/25 | 0.00 | 12.00 |
| Lệnh khác ngẫu nhiên | `SLOW_DOWN` | 20 | 16/20 | 80.00 | 5.00 |
| Prefix rỗng | `all` | 100 | 30/100 | 30.00 | 9.00 |
| Prefix rỗng | `maneuvers` | 80 | 10/80 | 12.50 | 8.75 |
| Prefix rỗng | `KEEP_LANE` | 20 | 20/20 | 100.00 | 10.00 |
| Prefix rỗng | `LANE_LEFT` | 15 | 0/15 | 0.00 | 0.00 |
| Prefix rỗng | `LANE_RIGHT` | 20 | 0/20 | 0.00 | 15.00 |
| Prefix rỗng | `SPEED_UP` | 25 | 0/25 | 0.00 | 12.00 |
| Prefix rỗng | `SLOW_DOWN` | 20 | 10/20 | 50.00 | 5.00 |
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

[CSV đầy đủ](language_v1_e60.csv) · [Cách chạy lại](../docs/language.md)

![ADE theo lớp và tỷ lệ tuân thủ trong mô phỏng](figures/language_v1_e60.png)
