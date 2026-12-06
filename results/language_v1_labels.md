# Phân bố nhãn chỉ dẫn trên dữ liệu v1

Số cửa sổ theo phân chia episode hiện có, với K=5 và N=10.
SHA-256 của `split.json` là `ef438cd2e03cd157efe21f889eeed883890c2aa49bf20dd309eab17609d9b6d3`.

| Nhãn | Train | Val | Test | Tổng |
|---|---:|---:|---:|---:|
| `KEEP_LANE` | 23441 | 5065 | 4890 | 33396 |
| `LANE_LEFT` | 555 | 126 | 107 | 788 |
| `LANE_RIGHT` | 365 | 94 | 103 | 562 |
| `SPEED_UP` | 443 | 114 | 118 | 675 |
| `SLOW_DOWN` | 356 | 41 | 86 | 483 |
| **Tổng** | 25160 | 5440 | 5304 | 35904 |

Tập train và val dùng cách diễn đạt từ nhóm train. Tập test dùng cách diễn đạt
giữ lại. Từ vựng chỉ được xây dựng từ nhóm train.

Nhãn `KEEP_LANE` chiếm 93,17% số cửa sổ train.
Ở Phase 7B, có thể thử lấy mẫu theo lớp trên train với trọng số nghịch đảo
căn bậc hai của tần suất. Giữ nguyên phân bố val/test và báo cáo kết quả theo
từng lớp để thấy rõ hiệu quả đối với các thao tác hiếm.

Tạo lại bảng từ thư mục gốc của dự án sau khi đặt `HWIL_DATA_ROOT`.

```sh
.venv/bin/python scripts/label_instructions.py --config configs/language.yaml
```
