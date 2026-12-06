# Thống kê tập dữ liệu chuyên gia v1

Thu thập ngày 2026-12-06 trên Intel Core i5-11400H với 4 tiến trình CPU.
Lần chạy dùng commit `4e9298a781b4d02244f50f02e204b49936c1621a` và cây làm việc sạch.

```bash
python scripts/collect_expert.py --config configs/data_v1.yaml
```

| Chỉ số | Giá trị |
|---|---:|
| Seed thu thập | 0–263 |
| Tập chạy đã thu | 264 |
| Tập chạy giữ lại | 264 |
| Tập chạy bị loại | 0 |
| Tập chạy có va chạm của ego | 0 |
| Lý do loại | Không có |
| Số khung mỗi tập chạy giữ lại | 150 |
| Tổng số khung giữ lại | 39.600 |
| Số cửa sổ có thể tạo với K=5, N=10 | 35.904 |
| Thời gian thu thập (s) | 594,3 |
| Tốc độ trung bình (m/s) | 21,961 |
| Độ lệch chuẩn tốc độ (m/s) | 1,280 |
| Số lần đổi làn | 261 |
| Khoảng gia tốc (m/s²) | Từ −6,000 đến 2,486 |
| Khoảng góc lái (rad) | Từ −0,586 đến 0,762 |

Tốc độ được thống kê trên toàn bộ khung giữ lại với độ lệch chuẩn tổng thể.
Một lần đổi làn được tính khi chỉ số làn của ego thay đổi giữa hai khung liên tiếp trong cùng
tập chạy. Thời gian thu thập bao gồm mô phỏng và nén các tệp NPZ. Số liệu đầy đủ được lưu
trong `$HWIL_DATA_ROOT/datasets/v1/metadata.json`.
