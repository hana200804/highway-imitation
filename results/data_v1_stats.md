# Thống kê tập dữ liệu chuyên gia v1

Thu thập ngày 2026-12-06 trên Intel Core i5-11400H với 4 tiến trình CPU.
Lần chạy dùng commit `105fc6d088dd53eb61e83f6bda8c3e299c29fe75` và cây làm việc sạch.

```bash
python scripts/collect_expert.py --config configs/data_v1.yaml
```

| Chỉ số | Giá trị |
|---|---:|
| Seed thu thập | 0–239 |
| Tập chạy đã thu | 240 |
| Tập chạy giữ lại | 240 |
| Tập chạy bị loại | 0 |
| Lý do loại | Không có |
| Tổng số khung giữ lại | 9600 |
| Số khung mỗi tập chạy giữ lại | 40 |
| Thời gian thu thập (s) | 169.03567731900148 |
| Tốc độ trung bình (m/s) | 22.37632827192545 |
| Độ lệch chuẩn tốc độ (m/s) | 1.6761447829976877 |
| Số lần đổi làn | 189 |
| Khoảng gia tốc (m/s²) | [−6.0, 2.485959053039551] |
| Khoảng góc lái (rad) | [−0.5863561630249023, 0.7624527812004089] |

Tốc độ được thống kê trên toàn bộ khung giữ lại với độ lệch chuẩn tổng thể.
Một lần đổi làn được tính khi chỉ số làn của ego thay đổi giữa hai khung liên tiếp trong cùng
tập chạy. Thời gian thu thập bao gồm mô phỏng và nén các tệp NPZ.
