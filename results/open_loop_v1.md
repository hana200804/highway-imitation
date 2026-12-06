# Đánh giá open-loop trên dữ liệu v1

Kết quả mô hình là trung bình ± độ lệch chuẩn mẫu qua ba seed 0, 1 và 2. Mốc vận tốc không đổi được tính một lần trên cùng hai tập dữ liệu. Thời gian bao gồm toàn bộ vòng huấn luyện, đánh giá xác thực và lưu checkpoint.

SHA-256 của `split.json` là `ef438cd2e03cd157efe21f889eeed883890c2aa49bf20dd309eab17609d9b6d3`.

| Mô hình | ADE xác thực (m) | FDE xác thực (m) | ADE kiểm thử (m) | FDE kiểm thử (m) | Tham số | Thời gian huấn luyện/lượt (s) | Epoch tốt nhất |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Vận tốc không đổi | 0.2058 | 0.4603 | 0.2199 | 0.4967 | 0 | — | — |
| MLP | 0.1538 ± 0.0018 | 0.2987 ± 0.0039 | 0.1739 ± 0.0020 | 0.3525 ± 0.0067 | 20756 | 21.52 | 15.00 ± 5.57 |
| Transformer nhân quả | 0.1225 ± 0.0098 | 0.2512 ± 0.0242 | 0.1332 ± 0.0121 | 0.2801 ± 0.0281 | 72340 | 255.74 | 41.67 ± 13.05 |

[Đường cong ADE trên tập xác thực](figures/open_loop_curves.png)
