# EXP-24 — Pixel CNN với tốc độ ego và chỉ dẫn chuẩn hóa

Lượt chạy tại `6c891f4` đạt tiêu chí EXP-24. Trong closed-loop, lệnh đúng hoàn tất **32/80 thao tác (40%)**, so với **19/80** với lệnh ngẫu nhiên và **21/80** với lệnh rỗng. McNemar chính xác hai phía cho **p = 0,000244140625** và **p = 0,0009765625** trên 80 cặp, đều nhỏ hơn 0,05. Closed-loop dùng checkpoint **seed 0** ở mật độ `normal`. Lệnh đúng hoàn tất 12/15 lượt sang trái và 20/20 lượt giảm tốc. Sang phải và tăng tốc đều chưa có lượt thành công.

Mô hình học Behavior Cloning trên `v2-pixels` qua seed `0`, `1`, `2`. Bộ phân tích dựa trên luật quy các cách diễn đạt hợp lệ về một câu đại diện lấy từ tập train trước khi mã hóa. Khả năng xử lý cách diễn đạt đến từ bộ phân tích. Mô hình học điều khiển theo lệnh đã chuẩn hóa. Train dùng xác suất bỏ chỉ dẫn 0,1 để mô hình thấy đầu vào rỗng. Đối chứng EXP-23 dùng cùng seed và cùng thống kê chuẩn hóa.

Lượt đầu tại `3758522` không hợp lệ. Cách diễn đạt giữ lại tạo biểu diễn token khác câu train cùng lệnh, và đầu vào rỗng chưa xuất hiện khi huấn luyện. Lớp an toàn từ chối toàn bộ waypoint của checkpoint EXP-24 trong lượt đó. [PR #23 sửa pipeline](https://github.com/hana200804/highway-imitation/pull/23)

| Seed huấn luyện | Commit | Epoch tốt nhất | Giây trên CPU |
|---:|---|---:|---:|
| 0 | `6c891f4` | 35 | 2775.55 |
| 1 | `6c891f4` | 27 | 2860.02 |
| 2 | `6c891f4` | 19 | 2353.27 |

## Open-loop (oracle-conditioned)

Các chế độ dùng cùng cửa sổ và mục tiêu. Test dùng cách diễn đạt giữ lại. Lệnh đúng được suy ra từ quỹ đạo chuyên gia tương lai, nên số đo có điều kiện oracle. Mỗi lệnh ngẫu nhiên thuộc lớp khác nhãn gốc. Bảng ghi trung bình ± độ lệch chuẩn mẫu qua ba seed. Nhóm `maneuvers` gộp các cửa sổ đổi làn và đổi tốc độ. CSV có cả tập val.

| Chế độ | Nhãn gốc | Cửa sổ mỗi seed | ADE (m) | FDE (m) |
|---|---|---:|---:|---:|
| Lệnh đúng | `KEEP_LANE` | 19064 | 0.0675 ± 0.0020 | 0.1548 ± 0.0082 |
| Lệnh đúng | `LANE_LEFT` | 450 | 0.9269 ± 0.0159 | 1.3474 ± 0.0370 |
| Lệnh đúng | `LANE_RIGHT` | 266 | 0.9130 ± 0.0032 | 1.3621 ± 0.0310 |
| Lệnh đúng | `SPEED_UP` | 395 | 0.2032 ± 0.0184 | 0.4245 ± 0.0327 |
| Lệnh đúng | `SLOW_DOWN` | 225 | 0.2111 ± 0.0034 | 0.5129 ± 0.0103 |
| Lệnh đúng | `all` | 20400 | 0.1017 ± 0.0021 | 0.2061 ± 0.0075 |
| Lệnh đúng | `maneuvers` | 1336 | 0.5896 ± 0.0077 | 0.9369 ± 0.0155 |
| Lệnh khác ngẫu nhiên | `KEEP_LANE` | 19064 | 1.1006 ± 0.0267 | 2.4209 ± 0.0783 |
| Lệnh khác ngẫu nhiên | `LANE_LEFT` | 450 | 2.0704 ± 0.0091 | 3.9954 ± 0.0546 |
| Lệnh khác ngẫu nhiên | `LANE_RIGHT` | 266 | 2.2029 ± 0.0089 | 4.0886 ± 0.0124 |
| Lệnh khác ngẫu nhiên | `SPEED_UP` | 395 | 1.4490 ± 0.0095 | 3.0352 ± 0.0235 |
| Lệnh khác ngẫu nhiên | `SLOW_DOWN` | 225 | 1.2446 ± 0.0142 | 2.8039 ± 0.0355 |
| Lệnh khác ngẫu nhiên | `all` | 20400 | 1.1447 ± 0.0250 | 2.4935 ± 0.0740 |
| Lệnh khác ngẫu nhiên | `maneuvers` | 1336 | 1.7740 ± 0.0060 | 3.5294 ± 0.0279 |
| Lệnh rỗng | `KEEP_LANE` | 19064 | 0.0728 ± 0.0063 | 0.1686 ± 0.0152 |
| Lệnh rỗng | `LANE_LEFT` | 450 | 1.6267 ± 0.0024 | 3.1235 ± 0.0346 |
| Lệnh rỗng | `LANE_RIGHT` | 266 | 1.6649 ± 0.0181 | 3.1500 ± 0.0365 |
| Lệnh rỗng | `SPEED_UP` | 395 | 0.5479 ± 0.0806 | 1.2646 ± 0.2321 |
| Lệnh rỗng | `SLOW_DOWN` | 225 | 0.5903 ± 0.0240 | 1.5145 ± 0.0857 |
| Lệnh rỗng | `all` | 20400 | 0.1427 ± 0.0065 | 0.3087 ± 0.0150 |
| Lệnh rỗng | `maneuvers` | 1336 | 1.1408 ± 0.0170 | 2.3082 ± 0.0381 |
| CNN có tốc độ ego (EXP-23) | `KEEP_LANE` | 19064 | 0.0670 ± 0.0008 | 0.1550 ± 0.0015 |
| CNN có tốc độ ego (EXP-23) | `LANE_LEFT` | 450 | 1.6984 ± 0.0819 | 3.3326 ± 0.2061 |
| CNN có tốc độ ego (EXP-23) | `LANE_RIGHT` | 266 | 1.7269 ± 0.0388 | 3.3070 ± 0.0501 |
| CNN có tốc độ ego (EXP-23) | `SPEED_UP` | 395 | 0.6308 ± 0.0104 | 1.4926 ± 0.0273 |
| CNN có tốc độ ego (EXP-23) | `SLOW_DOWN` | 225 | 0.6178 ± 0.0124 | 1.5889 ± 0.0314 |
| CNN có tốc độ ego (EXP-23) | `all` | 20400 | 0.1416 ± 0.0010 | 0.3079 ± 0.0047 |
| CNN có tốc độ ego (EXP-23) | `maneuvers` | 1336 | 1.2064 ± 0.0244 | 2.4898 ± 0.0598 |

## Closed-loop

400 episode ở mật độ `normal`, ghép theo seed `100000`–`100099` và dùng checkpoint seed `0`. Mỗi episode dài tối đa 6 s. Lệnh đến ở lần suy luận đầu, sau khi đủ lịch sử. Cửa sổ phản hồi dài 4 s và ngưỡng thay đổi tốc độ là 1 m/s. Mẫu số tuân thủ là số lệnh đã được chấp nhận. Mẫu số va chạm là số episode của nhóm.

| Chế độ | Lệnh yêu cầu | Episode | Đã theo / hợp lệ | Tuân thủ (%) | Va chạm (%) |
|---|---|---:|---:|---:|---:|
| Lệnh đúng | `all` | 100 | 50/100 | 50.00 | 8.00 |
| Lệnh đúng | `maneuvers` | 80 | 32/80 | 40.00 | 7.50 |
| Lệnh đúng | `KEEP_LANE` | 20 | 18/20 | 90.00 | 10.00 |
| Lệnh đúng | `LANE_LEFT` | 15 | 12/15 | 80.00 | 13.33 |
| Lệnh đúng | `LANE_RIGHT` | 20 | 0/20 | 0.00 | 15.00 |
| Lệnh đúng | `SPEED_UP` | 25 | 0/25 | 0.00 | 4.00 |
| Lệnh đúng | `SLOW_DOWN` | 20 | 20/20 | 100.00 | 0.00 |
| Lệnh khác ngẫu nhiên | `all` | 100 | 34/100 | 34.00 | 12.00 |
| Lệnh khác ngẫu nhiên | `maneuvers` | 80 | 19/80 | 23.75 | 13.75 |
| Lệnh khác ngẫu nhiên | `KEEP_LANE` | 20 | 15/20 | 75.00 | 5.00 |
| Lệnh khác ngẫu nhiên | `LANE_LEFT` | 15 | 0/15 | 0.00 | 6.67 |
| Lệnh khác ngẫu nhiên | `LANE_RIGHT` | 20 | 0/20 | 0.00 | 20.00 |
| Lệnh khác ngẫu nhiên | `SPEED_UP` | 25 | 0/25 | 0.00 | 16.00 |
| Lệnh khác ngẫu nhiên | `SLOW_DOWN` | 20 | 19/20 | 95.00 | 10.00 |
| Lệnh rỗng | `all` | 100 | 36/100 | 36.00 | 8.00 |
| Lệnh rỗng | `maneuvers` | 80 | 21/80 | 26.25 | 8.75 |
| Lệnh rỗng | `KEEP_LANE` | 20 | 15/20 | 75.00 | 5.00 |
| Lệnh rỗng | `LANE_LEFT` | 15 | 1/15 | 6.67 | 0.00 |
| Lệnh rỗng | `LANE_RIGHT` | 20 | 0/20 | 0.00 | 15.00 |
| Lệnh rỗng | `SPEED_UP` | 25 | 0/25 | 0.00 | 16.00 |
| Lệnh rỗng | `SLOW_DOWN` | 20 | 20/20 | 100.00 | 0.00 |
| CNN có tốc độ ego (EXP-23) | `all` | 100 | 29/100 | 29.00 | 9.00 |
| CNN có tốc độ ego (EXP-23) | `maneuvers` | 80 | 14/80 | 17.50 | 8.75 |
| CNN có tốc độ ego (EXP-23) | `KEEP_LANE` | 20 | 15/20 | 75.00 | 10.00 |
| CNN có tốc độ ego (EXP-23) | `LANE_LEFT` | 15 | 0/15 | 0.00 | 0.00 |
| CNN có tốc độ ego (EXP-23) | `LANE_RIGHT` | 20 | 0/20 | 0.00 | 20.00 |
| CNN có tốc độ ego (EXP-23) | `SPEED_UP` | 25 | 0/25 | 0.00 | 8.00 |
| CNN có tốc độ ego (EXP-23) | `SLOW_DOWN` | 20 | 14/20 | 70.00 | 5.00 |

| Chế độ | Chỉ dẫn bị từ chối | Episode chưa phát lệnh |
|---|---:|---:|
| Lệnh đúng | 0 | 0 |
| Lệnh khác ngẫu nhiên | 0 | 0 |
| Lệnh rỗng | 0 | 0 |
| CNN có tốc độ ego (EXP-23) | 0 | 0 |

Kiểm định McNemar chính xác hai phía trên các cặp thao tác hợp lệ.

| So lệnh đúng với | Số cặp | Chỉ lệnh đúng đạt | Chỉ đối chứng đạt | p |
|---|---:|---:|---:|---:|
| Lệnh khác ngẫu nhiên | 80 | 13 | 0 | 0.000244140625 |
| Lệnh rỗng | 80 | 11 | 0 | 0.0009765625 |

### Can thiệp của lớp an toàn

Bộ kiểm tra chỉ dẫn chấp nhận tất cả yêu cầu trong 400 episode. Lớp an toàn waypoint vẫn từ chối các dự đoán có gia tốc suy ra vượt giới hạn và kích hoạt fallback ở các bước đó.

| Chế độ | Dự đoán được kiểm tra | Dự đoán bị từ chối (`INFEASIBLE_ACCEL`) | Fallback |
|---|---:|---:|---:|
| Lệnh đúng | 2.394 | 559 | 559 |
| Lệnh khác ngẫu nhiên | 2.362 | 498 | 498 |
| Lệnh rỗng | 2.398 | 452 | 452 |
| CNN có tốc độ ego (EXP-23) | 2.225 | 263 | 263 |

### Thử chỉ dẫn không hợp lệ trong các tình huống riêng

| Mã từ chối | Lệnh vào mô hình | Số lần |
|---|---|---:|
| `NO_SUCH_LANE` | `KEEP_LANE` | 1 |
| `TARGET_LANE_OCCUPIED` | `KEEP_LANE` | 1 |
| `AT_SPEED_LIMIT` | `KEEP_LANE` | 1 |
| `OUT_OF_VOCAB` | `KEEP_LANE` | 1 |
| `EMPTY` | `KEEP_LANE` | 1 |

[CSV do harness tổng hợp](language_pixels_v2.csv)

![ADE theo lớp và tỷ lệ tuân thủ trong mô phỏng](figures/language_pixels_v2.png)

## Nguồn số liệu và thời gian chạy

Colab CPU chạy commit sạch `6c891f4ed4e0770789e0dc51018852e0139df35a`. `p10d.log` ghi 2 s thiết lập và khôi phục từ Drive, 2.881 s huấn luyện, 160 s open-loop, 698 s closed-loop và 1 s tổng hợp. Harness đo 157,63 s cho open-loop và 695,59 s cho closed-loop.

Bảng ADE/FDE được kiểm tra lại từ `eval/language_v2-pixels_open_20261209T205511044601Z/open_loop.csv`. Tuân thủ, McNemar và số lần can thiệp được tính lại từ `eval/language_v2-pixels_closed_20261209T205751208705Z/episodes.csv`. Cấu hình hai lượt ghi cùng SHA-256 split v2 `d2de99db3aa9e186a94684ed87f2e78bc61ddd91507db2d738f4cd8c41536443` và cùng hash checkpoint seed 0 của EXP-24 và đối chứng EXP-23. [Lệnh tái lập trên Colab](../docs/colab-phase10.md#exp-24--điều-kiện-hóa-policy-ảnh-bằng-chỉ-dẫn)
