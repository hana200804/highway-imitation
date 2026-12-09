# EXP-21 — Pixel CNN có tốc độ ego trên v1-pixels

Bổ sung tốc độ ego hiện tại giảm ADE kiểm thử từ **0,3879 ± 0,0312 m** xuống **0,1710 ± 0,0040 m** trên cùng tập test. Mô hình đạt tiêu chí **0,2199 m** của mốc vận tốc không đổi. Transformer Phase 4 vẫn đạt ADE thấp hơn ở **0,1332 ± 0,0121 m**. [EXP-20](pixels_v1.md) · [Open-loop Phase 4](open_loop_v1.md)

## Open-loop

EXP-21 tái sử dụng split `v1-pixels` gồm 185/40/39 episode và 25.160/5.440/5.304 cửa sổ train/val/test. Tốc độ tại khung cuối được chuẩn hóa bằng thống kê train. Bảng tổng hợp ghi trung bình ± độ lệch chuẩn mẫu qua ba seed.

| ADE val (m) | FDE val (m) | ADE test (m) | FDE test (m) |
| ---: | ---: | ---: | ---: |
| 0,1588 ± 0,0041 | 0,3388 ± 0,0131 | 0,1710 ± 0,0040 | 0,3690 ± 0,0075 |

| Seed | ADE test (m) | FDE test (m) | Epoch tốt nhất | Thời gian train (s) |
| ---: | ---: | ---: | ---: | ---: |
| 0 | 0,1689 | 0,3694 | 23 | 1.174,31 |
| 1 | 0,1756 | 0,3763 | 23 | 1.162,61 |
| 2 | 0,1685 | 0,3613 | 34 | 1.435,18 |

## Closed-loop

Mỗi seed huấn luyện dùng 100 seed môi trường `100000`–`100099` ở mỗi mật độ. Các chỉ số được tính trung bình theo episode, rồi tổng hợp qua seed huấn luyện. Expert có một lượt ở mỗi mật độ.

| Mật độ | Chính sách | Va chạm (%) | Quãng đường (m) | Tốc độ (m/s) | Độ lớn jerk (m/s³) | Ngoài đường (%) | Fallback (%) | Từ chối (%) |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| normal | Expert | 0,00 | 657,75 | 21,91 | 0,20 | 0,00 | 0,00 | 0,00 |
| normal | Pixel CNN + tốc độ | 35,33 ± 18,15 | 472,09 ± 9,36 | 22,08 ± 1,75 | 2,06 ± 0,42 | 0,10 ± 0,12 | 7,66 ± 4,03 | 8,31 ± 4,29 |
| dense | Expert | 0,00 | 591,96 | 19,71 | 0,22 | 0,00 | 0,00 | 0,00 |
| dense | Pixel CNN + tốc độ | 77,00 ± 12,17 | 272,59 ± 24,47 | 23,27 ± 1,00 | 3,34 ± 0,15 | 0,02 ± 0,02 | 6,27 ± 3,70 | 7,93 ± 4,61 |

So với EXP-20, mô hình dùng fallback ít hơn và đi xa hơn ở cả hai mật độ. Tỷ lệ va chạm trung bình tăng ở cả hai mật độ, với độ lệch chuẩn giữa seed lớn. ADE tốt hơn đi cùng va chạm còn cao, đặc biệt ở `dense`. [CSV đầy đủ](pixels_speed_v1.csv) · [Định nghĩa chỉ số](closed_loop_v1.md)

![Va chạm và quãng đường theo mật độ](figures/pixels_speed_v1.png)

## Nguồn số liệu và thời gian chạy

Huấn luyện và đánh giá dùng commit sạch `3d0add3f91b380715f00d6807d11ea61051dd647` trên Colab CPU. `p10b.log` ghi 1.445 s huấn luyện ba seed song song trong khi EXP-22 thu thập dữ liệu, 80 s open-loop gộp hai thí nghiệm và 1.309 s cho bước closed-loop EXP-21. Harness ghi 1.306,42 s cho 800 episode với 6 tiến trình.

Số liệu open-loop đến từ `runs/pixels_speed/seed{0,1,2}/open_loop.json` và `final_metrics.json`. Chỉ số closed-loop lấy từ `eval/closed_loop_v1-pixels_20261209T124024156738Z/episodes.csv` và khớp với `eval/phase10-speed-summary/closed_loop_v1-pixels.csv`. `config.yaml` của lần đánh giá ghi SHA-256 split `ef438cd2e03cd157efe21f889eeed883890c2aa49bf20dd309eab17609d9b6d3` cùng hash ba checkpoint đã chấm. [Lệnh tái lập](../docs/colab-phase10.md#exp-21--thêm-tốc-độ-hiện-tại-của-ego)
