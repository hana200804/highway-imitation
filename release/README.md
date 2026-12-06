# Gói suy luận trên CPU

Tạo gói từ checkpoint Phase 4 trong môi trường Python của dự án. Đặt `HWIL_DATA_ROOT` đến nơi lưu checkpoint và dữ liệu v1. Ví dụ sau ghi bản Transformer seed 0 vào thư mục này.

```sh
.venv/bin/python scripts/export_release.py \
  --checkpoint "$HWIL_DATA_ROOT/runs/transformer/seed0/best.pt" \
  --out release/
```

| Tệp | Nội dung |
|---|---|
| `model.pt` | Trọng số `state_dict` để nạp với kiến trúc trong cấu hình. |
| `model.torchscript.pt` | Bản TorchScript tạo bằng trace khi trace và kiểm tra đầu ra thành công. Đầu vào là từ điển tensor đã chuẩn hóa cho batch 1. Đầu ra là waypoint đã chuẩn hóa. |
| `config.yaml` | Kiến trúc, kích thước cửa sổ, cấu hình chạy gốc và ngưỡng kiểm tra đầu vào suy luận. |
| `normalizer.json` | Thống kê chuẩn hóa của tập huấn luyện. |
| `tokenizer.json` | Bản sao tokenizer nếu checkpoint có sẵn. Các gói Phase 4 dùng tệp giữ chỗ `{"available": false}`. |
| `manifest.json` | Kiến trúc, số tham số gốc, phiên bản dữ liệu và hợp đồng vào/ra, mã commit huấn luyện, thời điểm tạo gói và băm SHA-256 của từng tệp trong gói. |

Dùng `from hwil.export import Predictor` rồi khởi tạo `Predictor("release")`. Phương thức `predict` nhận lịch sử thô và trả waypoint theo hệ tọa độ xe chủ. [Hợp đồng vào/ra](../docs/io-contract.md)

## Tái tạo phép đo v1

Tạo bốn gói từ hai checkpoint seed 0. Bản lượng tử hóa dùng qint8 động cho lớp tuyến tính của MLP và lớp tuyến tính ngoài encoder của Transformer.
Khi nạp bản qint8, PyTorch cần dùng cùng máy thực thi lượng tử hóa đã lưu trong manifest. Các gói đo dưới đây dùng `x86`.

```sh
for policy in mlp transformer; do
  .venv/bin/python scripts/export_release.py \
    --checkpoint "$HWIL_DATA_ROOT/runs/$policy/seed0/best.pt" \
    --out "$HWIL_DATA_ROOT/releases/v1/${policy}-fp32"
  .venv/bin/python scripts/export_release.py \
    --checkpoint "$HWIL_DATA_ROOT/runs/$policy/seed0/best.pt" \
    --out "$HWIL_DATA_ROOT/releases/v1/${policy}-qint8" --quantize
done

.venv/bin/python scripts/bench_latency.py \
  --release "$HWIL_DATA_ROOT/releases/v1/mlp-fp32" \
  --release "$HWIL_DATA_ROOT/releases/v1/mlp-qint8" \
  --release "$HWIL_DATA_ROOT/releases/v1/transformer-fp32" \
  --release "$HWIL_DATA_ROOT/releases/v1/transformer-qint8"
```

Mặc định dùng một luồng và số luồng mặc định của PyTorch, với 100 lượt làm nóng và 1.000 lượt đo mỗi cấu hình. Có thể đặt số luồng qua `--threads`. [Bảng kết quả](../results/latency_v1.md)
