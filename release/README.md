# Gói suy luận trên CPU

Tạo gói từ checkpoint Phase 4 trong môi trường Python của dự án. Đặt `HWIL_DATA_ROOT` đến nơi lưu checkpoint và dữ liệu v1. Chọn thư mục xuất mới hoặc trống cho mỗi lần tạo gói. Ví dụ sau ghi bản Transformer seed 0 vào `release/transformer-fp32`.

```sh
.venv/bin/python scripts/export_release.py \
  --checkpoint "$HWIL_DATA_ROOT/runs/transformer/seed0/best.pt" \
  --out release/transformer-fp32
```

| Tệp | Nội dung |
|---|---|
| `model.pt` | Trọng số `state_dict` để nạp với kiến trúc trong cấu hình. |
| `model.torchscript.pt` | Bản TorchScript tạo bằng trace khi trace và kiểm tra đầu ra thành công. Đầu vào là từ điển tensor đã chuẩn hóa cho batch 1. Đầu ra là waypoint đã chuẩn hóa. |
| `config.yaml` | Kiến trúc, kích thước cửa sổ, cấu hình chạy gốc và ngưỡng kiểm tra đầu vào suy luận. |
| `controller.yaml` | Cấu hình controller, SafetyLayer và phạm vi action của môi trường, đã giải quyết phần kế thừa từ cấu hình gốc. |
| `normalizer.json` | Thống kê chuẩn hóa của tập huấn luyện. |
| `tokenizer.json` | Tokenizer lấy từ checkpoint hoặc tệp cùng tên đặt cạnh checkpoint. Khi xuất gói, công cụ kiểm tra phiên bản `word-v1`, `max_length` và bảng từ vựng. Các gói Phase 4 dùng tệp giữ chỗ `{"available": false}`. |
| `manifest.json` | Kiến trúc, số tham số gốc, phiên bản dữ liệu và hợp đồng vào/ra, mã commit huấn luyện, thời điểm tạo gói và băm SHA-256 của từng tệp trong gói. |

Dùng `from hwil.export import Predictor` rồi khởi tạo `Predictor("release/transformer-fp32")`. Phương thức `predict` nhận lịch sử thô và trả waypoint theo hệ tọa độ xe chủ khi SafetyLayer chấp nhận. Yêu cầu bị từ chối trả lý do và lệnh dự phòng. Thêm `return_command=True` để nhận cả lệnh actuator và action chuẩn hóa cho môi trường. [Hợp đồng vào/ra](../docs/io-contract.md)

## Tạo và đo hai gói v1.0

Hai gói dùng Transformer fp32 seed 0 từ Phase 4 và Transformer ngôn ngữ fp32 seed 0 từ lượt chính thức của Phase 7. Gói ngôn ngữ nạp trọng số eager và tokenizer, hỗ trợ độ dài prefix thay đổi theo câu. Gói BC có thêm bản TorchScript. Chỉ đóng gói hai thư mục mô hình vào `release.tar.gz` để Colab tìm được hai manifest. [Kết quả đo lại](../results/latency_v1.md#đo-lại-hai-gói-phát-hành-v10)

Linux

```bash
py="$PWD/.venv/bin/python"
mkdir -p "$HWIL_DATA_ROOT/releases"
out=$(mktemp -d "$HWIL_DATA_ROOT/releases/phase8-final-XXXXXX")
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
"$py" scripts/export_release.py --checkpoint "$HWIL_DATA_ROOT/runs/transformer/seed0/best.pt" \
  --out "$out/transformer-fp32"
"$py" scripts/export_release.py \
  --checkpoint "$HWIL_DATA_ROOT/runs/phase7b-windows-compact/transformer_language_v1/seed0/best.pt" \
  --out "$out/transformer-language-fp32"
(cd "$out" && "$py" -m tarfile -c release.tar.gz transformer-fp32 transformer-language-fp32)
"$py" scripts/bench_latency.py --release "$out/transformer-fp32" \
  --release "$out/transformer-language-fp32" --threads 1 --warmup 100 --calls 1000 \
  --return-command --out "$out/latency_final.md"
```

Windows (PowerShell)

```powershell
$py = (Resolve-Path .venv\Scripts\python.exe).Path
$base = Join-Path $env:HWIL_DATA_ROOT 'releases'
New-Item -ItemType Directory -Force -Path $base | Out-Null
$out = Join-Path $base ("phase8-final-" + (New-Guid).ToString('N'))
New-Item -ItemType Directory -Path $out | Out-Null
$env:OMP_NUM_THREADS = $env:MKL_NUM_THREADS = $env:OPENBLAS_NUM_THREADS = '1'
& $py scripts/export_release.py `
  --checkpoint (Join-Path $env:HWIL_DATA_ROOT 'runs/transformer/seed0/best.pt') `
  --out (Join-Path $out 'transformer-fp32')
& $py scripts/export_release.py `
  --checkpoint (Join-Path $env:HWIL_DATA_ROOT 'runs/phase7b-windows-compact/transformer_language_v1/seed0/best.pt') `
  --out (Join-Path $out 'transformer-language-fp32')
Push-Location $out
& $py -m tarfile -c release.tar.gz transformer-fp32 transformer-language-fp32
Pop-Location
& $py scripts/bench_latency.py --release (Join-Path $out 'transformer-fp32') `
  --release (Join-Path $out 'transformer-language-fp32') --threads 1 --warmup 100 --calls 1000 `
  --return-command --out (Join-Path $out 'latency_final.md')
```

## Tái tạo phép đo v1

Các hàng Phase 8A dùng bốn gói từ hai checkpoint seed 0 và bộ đo tại commit `938a68d`. Bản lượng tử hóa dùng qint8 động cho lớp tuyến tính của MLP và lớp tuyến tính ngoài encoder của Transformer. Mỗi gói qint8 yêu cầu backend lượng tử hóa đang hoạt động trong PyTorch khớp với `quantized_engine` trong manifest. Các gói qint8 Phase 8A được xuất trên Linux với `x86`. Bản PyTorch CPU đã kiểm tra trên Windows dùng `onednn`, nên cần dùng gói fp32 hoặc chạy lại `scripts/export_release.py --quantize` với checkpoint fp32 gốc trên Windows.

Chạy các lệnh sau từ commit Phase 8A để tái tạo phép đo đó trong thư mục kết quả riêng.

```sh
out="$HWIL_DATA_ROOT/releases/phase8a-replay"
for policy in mlp transformer; do
  .venv/bin/python scripts/export_release.py \
    --checkpoint "$HWIL_DATA_ROOT/runs/$policy/seed0/best.pt" \
    --out "$out/${policy}-fp32"
  .venv/bin/python scripts/export_release.py \
    --checkpoint "$HWIL_DATA_ROOT/runs/$policy/seed0/best.pt" \
    --out "$out/${policy}-qint8" --quantize
done

.venv/bin/python scripts/bench_latency.py \
  --release "$out/mlp-fp32" \
  --release "$out/mlp-qint8" \
  --release "$out/transformer-fp32" \
  --release "$out/transformer-qint8" \
  --out "$out/latency_phase8a.md"
```

Mặc định dùng một luồng và số luồng mặc định của PyTorch, với 100 lượt làm nóng và 1.000 lượt đo mỗi cấu hình. Có thể đặt số luồng qua `--threads`. [Bảng kết quả](../results/latency_v1.md)

Hàng Phase 8C dùng Transformer fp32, một luồng và `--return-command`. Ví dụ trên Windows với PowerShell và `HWIL_DATA_ROOT` đã được đặt.

```powershell
$env:OMP_NUM_THREADS = "1"
$env:MKL_NUM_THREADS = "1"
$env:OPENBLAS_NUM_THREADS = "1"
$release = Join-Path $env:HWIL_DATA_ROOT "releases/p8c-safety"
.venv/Scripts/python.exe scripts/export_release.py `
  --checkpoint (Join-Path $env:HWIL_DATA_ROOT "runs/transformer/seed0/best.pt") `
  --out (Join-Path $release "transformer-fp32")
.venv/Scripts/python.exe scripts/bench_latency.py `
  --release (Join-Path $release "transformer-fp32") --threads 1 --return-command `
  --out (Join-Path $release "latency-safety.md")
```
