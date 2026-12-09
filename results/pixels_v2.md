# EXP-22 — Pixel CNN chỉ dùng ảnh trên v2-pixels

Tăng dữ liệu lên 1.000 episode giảm ADE từ **0,3879 ± 0,0312 m** xuống **0,2888 ± 0,0158 m** trên cùng test `v1-pixels`. Mức giảm nhỏ hơn EXP-21 (**0,1710 ± 0,0040 m**) và ADE vẫn trên mốc vận tốc không đổi **0,2199 m**. Trong hai thay đổi đã thử, bổ sung tốc độ ego mang lại cải thiện open-loop lớn hơn. [EXP-20](pixels_v1.md) · [EXP-21](pixels_speed_v1.md) · [Open-loop Phase 4](open_loop_v1.md)

## Open-loop

Các episode chung giữ nguyên phân nhóm của `v1-pixels`. Split v2 có 700/150/150 episode và 95.200/20.400/20.400 cửa sổ train/val/test. Khi chấm test v1, evaluator đọc 39 episode gốc của v1 và dùng thống kê chuẩn hóa của checkpoint v2. Bảng ghi trung bình ± độ lệch chuẩn mẫu qua ba seed.

| Tập chấm | ADE (m) | FDE (m) |
| --- | ---: | ---: |
| `v2-pixels` val | 0,2517 ± 0,0116 | 0,4834 ± 0,0211 |
| `v2-pixels` test | 0,2609 ± 0,0131 | 0,5014 ± 0,0252 |
| `v1-pixels` test | 0,2888 ± 0,0158 | 0,5592 ± 0,0316 |

| Seed | ADE/FDE test v2 (m) | ADE/FDE test v1 (m) | Epoch tốt nhất | Thời gian train (s) |
| ---: | ---: | ---: | ---: | ---: |
| 0 | 0,2528 / 0,4862 | 0,2800 / 0,5409 | 42 | 4.872,03 |
| 1 | 0,2759 / 0,5305 | 0,3070 / 0,5957 | 39 | 4.725,81 |
| 2 | 0,2539 / 0,4875 | 0,2794 / 0,5410 | 54 | 5.542,90 |

## Closed-loop

Mỗi seed huấn luyện dùng 100 seed môi trường `100000`–`100099` ở mỗi mật độ. Các chỉ số được tính trung bình theo episode, rồi tổng hợp qua seed huấn luyện. Expert có một lượt ở mỗi mật độ.

| Mật độ | Chính sách | Va chạm (%) | Quãng đường (m) | Tốc độ (m/s) | Độ lớn jerk (m/s³) | Ngoài đường (%) | Fallback (%) | Từ chối (%) |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| normal | Expert | 0,00 | 657,75 | 21,91 | 0,20 | 0,00 | 0,00 | 0,00 |
| normal | Pixel CNN | 19,67 ± 4,16 | 433,46 ± 46,44 | 18,01 ± 2,54 | 1,90 ± 0,28 | 0,07 ± 0,07 | 36,18 ± 12,57 | 38,06 ± 13,05 |
| dense | Expert | 0,00 | 591,96 | 19,71 | 0,22 | 0,00 | 0,00 | 0,00 |
| dense | Pixel CNN | 60,67 ± 8,39 | 285,71 ± 16,51 | 20,32 ± 1,91 | 3,33 ± 0,34 | 0,02 ± 0,02 | 26,05 ± 10,71 | 31,33 ± 12,40 |

So với EXP-20, tỷ lệ va chạm trung bình giảm và quãng đường trung bình tăng ở cả hai mật độ. Ở `dense`, va chạm vẫn xảy ra trong 60,67% episode. Fallback chiếm khoảng một phần ba số bước ở `normal`, nên cần đọc va chạm cùng quãng đường và số bước có can thiệp. [CSV đầy đủ](pixels_v2.csv) · [Định nghĩa chỉ số](closed_loop_v1.md)

![Va chạm và quãng đường theo mật độ](figures/pixels_v2.png)

## Nguồn số liệu và thời gian chạy

`p10b.log` ghi thu thập 3.126 s (`du -sh` báo `43M`), train ba seed song song 5.566 s và 80 s open-loop gộp hai thí nghiệm. `p10blogs/splits22.log` ghi 3,76 s chia tập. Open-loop dùng `runs/phase10-v2/pixels/seed{0,1,2}/open_loop.json`, `open_loop_v1_test.json` và `final_metrics.json`.

Colab thu hồi runtime trong lượt closed-loop đầu tiên, sau mốc 600/800 episode đã ghi vào `p10blogs/closed22.log`. Sau khi khôi phục từ bản sao Drive, lượt mới chạy lại đủ 800 episode với 6 tiến trình, cùng commit sạch `3d0add3f91b380715f00d6807d11ea61051dd647` và checkpoint. `resume22.log` ghi 1.445 s cho bước chạy lại. Harness đo 1.438,87 s. Toàn bộ bảng closed-loop đến từ lượt hoàn chỉnh `eval/closed_loop_v2-pixels_20261209T171736128257Z/episodes.csv` và khớp với `eval/phase10-v2-summary/closed_loop_v2-pixels.csv`.

SHA-256 split v2 là `d2de99db3aa9e186a94684ed87f2e78bc61ddd91507db2d738f4cd8c41536443`, còn split v1 là `ef438cd2e03cd157efe21f889eeed883890c2aa49bf20dd309eab17609d9b6d3`. `config.yaml` của lượt closed-loop hoàn chỉnh lưu hash các checkpoint. [Lệnh tái lập](../docs/colab-phase10.md#exp-22--tăng-số-episode-huấn-luyện)
