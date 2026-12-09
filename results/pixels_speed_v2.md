# EXP-23 — Pixel CNN có tốc độ ego trên v2-pixels

Huấn luyện Pixel CNN có tốc độ ego trên `v2-pixels` giảm ADE trên test v1 xuống **0,16076 ± 0,00049 m**, so với **0,1710 ± 0,0040 m** của cùng kiến trúc huấn luyện trên v1. EXP-23 chưa đạt tiêu chí ADE test v1 nhỏ hơn **0,1332 m** của Transformer Phase 4. [EXP-21](pixels_speed_v1.md) · [Open-loop Phase 4](open_loop_v1.md)

## Open-loop

Train/val/test của `v2-pixels` có 700/150/150 episode và 95.200/20.400/20.400 cửa sổ. Phép so sánh trên v1 dùng 39 episode test gốc với thống kê chuẩn hóa của checkpoint v2. Bảng ghi trung bình ± độ lệch chuẩn mẫu qua ba seed. Trên cùng test v2, mô hình chỉ dùng ảnh ở EXP-22 đạt ADE 0,2609 ± 0,0131 m. [Split và đối chứng EXP-22](pixels_v2.md)

| Tập chấm | ADE (m) | FDE (m) |
| --- | ---: | ---: |
| `v2-pixels` val | 0,13992 ± 0,00113 | 0,30233 ± 0,00555 |
| `v2-pixels` test | 0,14161 ± 0,00099 | 0,30795 ± 0,00466 |
| `v1-pixels` test | 0,16076 ± 0,00049 | 0,35095 ± 0,00367 |

| Seed | ADE/FDE test v2 (m) | ADE/FDE test v1 (m) | Epoch tốt nhất | Thời gian train (s) |
| ---: | ---: | ---: | ---: | ---: |
| 0 | 0,14275 / 0,31272 | 0,16132 / 0,35500 | 8 | 2.790,08 |
| 1 | 0,14110 / 0,30771 | 0,16040 / 0,35000 | 9 | 2.905,88 |
| 2 | 0,14097 / 0,30341 | 0,16056 / 0,34785 | 19 | 3.728,74 |

## Closed-loop

Mỗi seed huấn luyện dùng 100 seed môi trường `100000`–`100099` ở từng mật độ. Mỗi chỉ số được lấy trung bình theo episode trước khi tổng hợp qua seed huấn luyện. Expert có một lượt ở mỗi mật độ.

| Mật độ | Chính sách | Va chạm (%) | Quãng đường (m) | Tốc độ (m/s) | Độ lớn jerk (m/s³) | Ngoài đường (%) | Fallback (%) | Từ chối (%) |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| normal | Expert | 0,00 | 657,75 | 21,91 | 0,20 | 0,00 | 0,00 | 0,00 |
| normal | Pixel CNN + tốc độ | 41,00 ± 19,08 | 425,41 ± 111,00 | 23,46 ± 1,21 | 2,34 ± 0,72 | 0,52 ± 0,86 | 7,26 ± 3,32 | 7,93 ± 4,05 |
| dense | Expert | 0,00 | 591,96 | 19,71 | 0,22 | 0,00 | 0,00 | 0,00 |
| dense | Pixel CNN + tốc độ | 80,00 ± 18,03 | 227,78 ± 37,01 | 24,27 ± 0,67 | 3,40 ± 0,25 | 0,39 ± 0,66 | 4,48 ± 4,25 | 5,38 ± 4,94 |

ADE thấp hơn EXP-21 đi kèm tỷ lệ va chạm trung bình cao hơn và quãng đường trung bình ngắn hơn ở cả hai mật độ. Ở `dense`, va chạm vẫn xảy ra trong 80,00% episode dù fallback chiếm trung bình 4,48% số bước. [CSV đầy đủ](pixels_speed_v2.csv) · [Định nghĩa chỉ số](closed_loop_v1.md)

![Va chạm và quãng đường theo mật độ](figures/pixels_speed_v2.png)

## Nguồn số liệu và thời gian chạy

Colab CPU 8 vCPU chạy commit sạch `375852287ddb1227a93643dee86df323d487669c`. `p10c.log` ghi 3.754 s huấn luyện, 63 s open-loop và 1.151 s cho bước closed-loop. Tiến trình huấn luyện của EXP-23 và EXP-24 chạy chồng thời gian trên cùng runtime. Harness closed-loop xử lý đủ 800 episode với 6 tiến trình trong 1.148,16 s.

Open-loop lấy từ `runs/phase10-speed-v2/pixels_speed/seed{0,1,2}/open_loop.json`, `open_loop_v1_test.json` và `final_metrics.json`. Các chỉ số closed-loop tính từ `eval/closed_loop_v2-pixels_20261209T191114463153Z/episodes.csv` và khớp với CSV của `eval/phase10-speed-v2-summary/`. `config.yaml` của lượt closed-loop lưu hash ba checkpoint và hash split v2 `d2de99db3aa9e186a94684ed87f2e78bc61ddd91507db2d738f4cd8c41536443`. Phép chấm test v1 ghi hash `ef438cd2e03cd157efe21f889eeed883890c2aa49bf20dd309eab17609d9b6d3`. [Lệnh tái lập](../docs/colab-phase10.md#exp-23--kết-hợp-tốc-độ-ego-và-dữ-liệu-v2)
