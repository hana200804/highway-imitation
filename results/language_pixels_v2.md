# EXP-24 — Pixel CNN với tốc độ ego và chỉ dẫn trên v2-pixels

Thay đổi chỉ dẫn làm thay đổi ADE open-loop. Lệnh đúng có ADE thấp hơn lệnh ngẫu nhiên và lệnh rỗng ở cả năm lớp test. Trong closed-loop, cả ba chế độ đều đạt **40/100** chỉ dẫn và **20/80** thao tác, với **McNemar p = 1** trong cả hai phép so sánh. EXP-24 chưa đạt tiêu chí cải thiện tuân thủ thao tác. Lớp an toàn đã từ chối toàn bộ waypoint của checkpoint có ngôn ngữ trong lượt closed-loop này.

Huấn luyện Behavior Cloning trên `v2-pixels` với ba seed `0`, `1`, `2`. Đối chứng dùng checkpoint CNN có tốc độ ego của EXP-23 cùng seed và cùng thống kê chuẩn hóa. Nhãn `KEEP_LANE` chiếm 88.421/95.200 cửa sổ train và 19.064/20.400 cửa sổ test, nên ADE toàn tập chủ yếu phản ánh nhóm giữ làn. [Báo cáo EXP-23](pixels_speed_v2.md)

| Seed huấn luyện | Commit | Epoch tốt nhất | Giây trên CPU |
|---:|---|---:|---:|
| 0 | `3758522` | 38 | 5171.07 |
| 1 | `3758522` | 24 | 4276.81 |
| 2 | `3758522` | 14 | 3546.10 |

## Open-loop (oracle-conditioned)

Các chế độ dùng cùng cửa sổ và mục tiêu. Test dùng cách diễn đạt giữ lại. Lệnh đúng được suy ra từ quỹ đạo chuyên gia tương lai, nên số đo có điều kiện oracle. Mỗi lệnh ngẫu nhiên thuộc lớp khác nhãn gốc. Bảng ghi trung bình ± độ lệch chuẩn mẫu qua ba seed. Nhóm `maneuvers` gộp các cửa sổ đổi làn và đổi tốc độ. CSV có cả tập val.

| Chế độ | Nhãn gốc | Cửa sổ mỗi seed | ADE (m) | FDE (m) |
|---|---|---:|---:|---:|
| Lệnh đúng | `KEEP_LANE` | 19064 | 1.2359 ± 0.5977 | 2.1307 ± 1.0761 |
| Lệnh đúng | `LANE_LEFT` | 450 | 1.2951 ± 0.1885 | 1.9171 ± 0.4008 |
| Lệnh đúng | `LANE_RIGHT` | 266 | 1.1800 ± 0.1815 | 1.7983 ± 0.3604 |
| Lệnh đúng | `SPEED_UP` | 395 | 0.8994 ± 0.2497 | 1.3416 ± 0.6041 |
| Lệnh đúng | `SLOW_DOWN` | 225 | 0.8540 ± 0.2740 | 1.3064 ± 0.5709 |
| Lệnh đúng | `all` | 20400 | 1.2258 ± 0.5544 | 2.0972 ± 1.0215 |
| Lệnh đúng | `maneuvers` | 1336 | 1.0809 ± 0.0637 | 1.6204 ± 0.4333 |
| Lệnh khác ngẫu nhiên | `KEEP_LANE` | 19064 | 1.4005 ± 0.0920 | 2.5454 ± 0.2969 |
| Lệnh khác ngẫu nhiên | `LANE_LEFT` | 450 | 2.4774 ± 0.2645 | 4.3713 ± 0.4375 |
| Lệnh khác ngẫu nhiên | `LANE_RIGHT` | 266 | 2.5962 ± 0.0503 | 4.4441 ± 0.2503 |
| Lệnh khác ngẫu nhiên | `SPEED_UP` | 395 | 1.7658 ± 0.1190 | 3.2740 ± 0.4279 |
| Lệnh khác ngẫu nhiên | `SLOW_DOWN` | 225 | 1.5681 ± 0.1168 | 2.9857 ± 0.2469 |
| Lệnh khác ngẫu nhiên | `all` | 20400 | 1.4487 ± 0.0808 | 2.6294 ± 0.2838 |
| Lệnh khác ngẫu nhiên | `maneuvers` | 1336 | 2.1375 ± 0.1091 | 3.8280 ± 0.2734 |
| Lệnh rỗng | `KEEP_LANE` | 19064 | 6.9080 ± 1.7453 | 13.1368 ± 3.9420 |
| Lệnh rỗng | `LANE_LEFT` | 450 | 6.9923 ± 1.4998 | 12.4214 ± 3.4131 |
| Lệnh rỗng | `LANE_RIGHT` | 266 | 6.9111 ± 1.4327 | 12.2486 ± 3.0719 |
| Lệnh rỗng | `SPEED_UP` | 395 | 7.0351 ± 1.5125 | 13.7336 ± 3.2921 |
| Lệnh rỗng | `SLOW_DOWN` | 225 | 6.4764 ± 1.7313 | 11.7868 ± 4.0780 |
| Lệnh rỗng | `all` | 20400 | 6.9076 ± 1.7311 | 13.1061 ± 3.9077 |
| Lệnh rỗng | `maneuvers` | 1336 | 6.9019 ± 1.5289 | 12.6681 ± 3.4196 |
| CNN có tốc độ ego (EXP-23) | `KEEP_LANE` | 19064 | 0.0670 ± 0.0008 | 0.1550 ± 0.0015 |
| CNN có tốc độ ego (EXP-23) | `LANE_LEFT` | 450 | 1.6984 ± 0.0819 | 3.3326 ± 0.2061 |
| CNN có tốc độ ego (EXP-23) | `LANE_RIGHT` | 266 | 1.7269 ± 0.0388 | 3.3070 ± 0.0501 |
| CNN có tốc độ ego (EXP-23) | `SPEED_UP` | 395 | 0.6308 ± 0.0104 | 1.4926 ± 0.0273 |
| CNN có tốc độ ego (EXP-23) | `SLOW_DOWN` | 225 | 0.6178 ± 0.0124 | 1.5889 ± 0.0314 |
| CNN có tốc độ ego (EXP-23) | `all` | 20400 | 0.1416 ± 0.0010 | 0.3079 ± 0.0047 |
| CNN có tốc độ ego (EXP-23) | `maneuvers` | 1336 | 1.2064 ± 0.0244 | 2.4898 ± 0.0598 |

Trên nhóm thao tác, ADE là **1,0809 m** với lệnh đúng, **2,1375 m** với lệnh ngẫu nhiên và **6,9019 m** với lệnh rỗng. So với đối chứng EXP-23, lệnh đúng giảm ADE ở hai lớp đổi làn và có ADE cao hơn ở hai lớp đổi tốc độ và lớp giữ làn. ADE toàn tập với lệnh đúng là 0,0988 ± 0,0080 m trên val dùng cách diễn đạt train và 1,2258 ± 0,5544 m trên test dùng cách diễn đạt giữ lại. Hai tập có episode và cách diễn đạt khác nhau.

## Closed-loop

400 episode ở mật độ `normal`, ghép theo seed `100000`–`100099` và dùng checkpoint seed `0`. Mỗi episode dài tối đa 6 s. Lệnh đến ở lần suy luận đầu, sau khi đủ lịch sử. Cửa sổ phản hồi dài 4 s và ngưỡng thay đổi tốc độ là 1 m/s. Mẫu số tuân thủ là số lệnh đã được chấp nhận. Mẫu số va chạm là số episode của nhóm.

| Chế độ | Lệnh yêu cầu | Episode | Đã theo / hợp lệ | Tuân thủ (%) | Va chạm (%) |
|---|---|---:|---:|---:|---:|
| Lệnh đúng | `all` | 100 | 40/100 | 40.00 | 3.00 |
| Lệnh đúng | `maneuvers` | 80 | 20/80 | 25.00 | 3.75 |
| Lệnh đúng | `KEEP_LANE` | 20 | 20/20 | 100.00 | 0.00 |
| Lệnh đúng | `LANE_LEFT` | 15 | 0/15 | 0.00 | 0.00 |
| Lệnh đúng | `LANE_RIGHT` | 20 | 0/20 | 0.00 | 10.00 |
| Lệnh đúng | `SPEED_UP` | 25 | 0/25 | 0.00 | 4.00 |
| Lệnh đúng | `SLOW_DOWN` | 20 | 20/20 | 100.00 | 0.00 |
| Lệnh khác ngẫu nhiên | `all` | 100 | 40/100 | 40.00 | 3.00 |
| Lệnh khác ngẫu nhiên | `maneuvers` | 80 | 20/80 | 25.00 | 3.75 |
| Lệnh khác ngẫu nhiên | `KEEP_LANE` | 20 | 20/20 | 100.00 | 0.00 |
| Lệnh khác ngẫu nhiên | `LANE_LEFT` | 15 | 0/15 | 0.00 | 0.00 |
| Lệnh khác ngẫu nhiên | `LANE_RIGHT` | 20 | 0/20 | 0.00 | 10.00 |
| Lệnh khác ngẫu nhiên | `SPEED_UP` | 25 | 0/25 | 0.00 | 4.00 |
| Lệnh khác ngẫu nhiên | `SLOW_DOWN` | 20 | 20/20 | 100.00 | 0.00 |
| Lệnh rỗng | `all` | 100 | 40/100 | 40.00 | 3.00 |
| Lệnh rỗng | `maneuvers` | 80 | 20/80 | 25.00 | 3.75 |
| Lệnh rỗng | `KEEP_LANE` | 20 | 20/20 | 100.00 | 0.00 |
| Lệnh rỗng | `LANE_LEFT` | 15 | 0/15 | 0.00 | 0.00 |
| Lệnh rỗng | `LANE_RIGHT` | 20 | 0/20 | 0.00 | 10.00 |
| Lệnh rỗng | `SPEED_UP` | 25 | 0/25 | 0.00 | 4.00 |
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
| Lệnh khác ngẫu nhiên | 80 | 0 | 0 | 1 |
| Lệnh rỗng | 80 | 0 | 0 | 1 |

### Can thiệp của lớp an toàn

Các chỉ dẫn trong bảng trên đã qua bộ kiểm tra chỉ dẫn. Bảng sau đếm các dự đoán waypoint và quyết định của lớp an toàn sau các bước khởi động.

| Chế độ | Dự đoán được kiểm tra | Bị từ chối | Fallback | `INFEASIBLE_ACCEL` | `INFEASIBLE_SPEED` |
|---|---:|---:|---:|---:|---:|
| Lệnh đúng | 2.450 | 2.450 | 2.450 | 2.450 | 0 |
| Lệnh khác ngẫu nhiên | 2.450 | 2.450 | 2.450 | 2.450 | 0 |
| Lệnh rỗng | 2.450 | 2.450 | 2.450 | 485 | 1.965 |
| CNN có tốc độ ego (EXP-23) | 2.225 | 263 | 263 | 263 | 0 |

Lớp an toàn bắt đầu từ chối ở bước 6, ngay lần suy luận đầu của cả 100 episode trong mỗi chế độ có ngôn ngữ. Phanh dự phòng giữ tay lái thẳng và điều khiển toàn bộ các bước sau khởi động. Cả ba chế độ ghi điểm ở 20 episode giữ làn và 20 episode giảm tốc, phù hợp với hành vi phanh thẳng. Tỷ lệ va chạm 3% trong bài đo ngắn phản ánh rollout có fallback toàn phần.

### Thử chỉ dẫn không hợp lệ

Thử các lệnh không hợp lệ trong những tình huống mô phỏng riêng.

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

Colab CPU 8 vCPU chạy commit sạch `375852287ddb1227a93643dee86df323d487669c`. `p10c.log` ghi 5 s gắn nhãn, 5.196 s huấn luyện, 162 s open-loop, 713 s closed-loop và 1 s tổng hợp báo cáo. Huấn luyện chạy chồng thời gian với EXP-23. Harness open-loop đo 159,02 s và harness closed-loop đo 710,71 s.

Phân bố nhãn lấy từ `eval/phase10-language-v2-summary/label_metrics.json`. Bảng ADE/FDE tổng hợp từ `eval/language_v2-pixels_open_20261209T193025509366Z/open_loop.csv`. Tuân thủ, McNemar và số lần can thiệp của lớp an toàn kiểm tra lại từ `eval/language_v2-pixels_closed_20261209T193307115442Z/episodes.csv`. Cả hai `config.yaml` ghi cùng hash split v2 `d2de99db3aa9e186a94684ed87f2e78bc61ddd91507db2d738f4cd8c41536443` và cùng hash checkpoint seed 0 cho EXP-24 và đối chứng EXP-23. Kết quả closed-loop chỉ dựa trên checkpoint này và giao thông `normal`. [Lệnh tái lập](../docs/colab-phase10.md#exp-24--điều-kiện-hóa-policy-ảnh-bằng-chỉ-dẫn)
