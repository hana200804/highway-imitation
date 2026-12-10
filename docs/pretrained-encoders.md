# EXP-28 — Encoder SigLIP cố định cho ảnh và chỉ dẫn

EXP-28 so sánh biểu diễn SigLIP với CNN và embedding từ của EXP-23/24
trên ảnh xám mô phỏng nhìn từ trên xuống. Nhánh T kiểm tra khả năng theo
cùng một lệnh khi cách diễn đạt trong test nằm ngoài tập câu huấn luyện.
[EXP-23](../results/pixels_speed_v2.md) · [EXP-24](../results/language_pixels_v2.md)

## Thiết kế

- **V** nhân mỗi ảnh xám thành ba kênh rồi dùng bộ tiền xử lý SigLIP.
  Năm embedding ảnh theo thứ tự thời gian đi qua lớp tuyến tính và ReLU.
  Policy nhận cùng tốc độ ego tại khung cuối như EXP-23. Mỗi khung trong tập dữ
  liệu chỉ được mã hóa một lần và được lấy lại theo ID episode và mốc cửa sổ.
- **T** giữ Pixel CNN và phép fusion của EXP-24. Mỗi chỉ dẫn nguyên văn đi qua
  SigLIP, sau đó lớp tuyến tính đưa embedding về cùng kích thước với đầu vào
  fusion của EXP-24. Cache gồm các câu train, các câu test và chuỗi rỗng. Trong
  train, xác suất thay chỉ dẫn bằng chuỗi rỗng là 0,1 và lấy mẫu theo lớp với
  số mũ 0,5. Trong open-loop, lệnh ngẫu nhiên thuộc lớp thao tác khác với nhãn
  gốc. Closed-loop tiếp tục dùng các nhãn thao tác có sẵn trong bộ câu test để
  xét tính khả thi của tình huống và chấm hoàn tất. Policy nhận embedding của
  câu đã thực sự đưa vào, với ánh xạ câu đại diện tắt.
- **V+T** dùng đồng thời hai đầu vào trên. Chạy khi V đạt ngưỡng ADE và T đạt
  cả hai phép so closed-loop đã định trước.

Cả hai encoder dùng `google/siglip-base-patch16-224`, revision
`7fd15f0689c79d79e38b1c2e2e2370a7bf2761ed`. Mã hóa dùng float16 trên T4
và lưu embedding 768 chiều dưới dạng float32. Cache được kiểm tra theo mã
SHA-256 của tập split và metadata ảnh hoặc cấu hình nhãn. Checkpoint lưu tên
mô hình, revision và SHA-256 của từng cache mà policy đã dùng.
[Checkpoint SigLIP](https://huggingface.co/google/siglip-base-patch16-224/tree/7fd15f0689c79d79e38b1c2e2e2370a7bf2761ed)

Giữ nguyên split theo episode của `v2-pixels`, thống kê chuẩn hóa, seed 0–2,
batch 128, tối đa 60 epoch và patience 8. V được xem là cạnh tranh khi ADE
test trung bình qua ba seed nhỏ hơn hoặc bằng `0.14160644024513125` m từ EXP-23.
T chấm closed-loop trên checkpoint seed 0, cùng 100 seed môi trường normal,
cửa sổ phản hồi 4 giây và ngưỡng thay đổi tốc độ 1 m/s như EXP-24. T đạt tiêu
chí khi lệnh đúng hoàn tất nhiều thao tác hơn cả lệnh ngẫu nhiên và lệnh rỗng,
với McNemar chính xác hai phía `p < 0.05` ở cả hai phép so.

## Tái lập trên Colab

Khôi phục `datasets/v2-pixels` cùng thư mục nhãn `language` từ bản sao Drive.
Đặt checkpoint đối chứng EXP-23 vào `runs/phase10-speed-v2/pixels_speed/seed{0,1,2}`
dưới `HWIL_DATA_ROOT`. Cài đặt trong runtime Colab có GPU và PyTorch CUDA.
Extra `pretrained` ghim `transformers==4.51.3` và `sentencepiece==0.2.1`.

```bash
sed '/^torch==/d' requirements.txt > /content/exp28-requirements.txt
python -m pip install -r /content/exp28-requirements.txt transformers==4.51.3 sentencepiece==0.2.1
python -m pip install --no-deps -e .

export HWIL_DATA_ROOT=/content/hwil-exp28-data
export SDL_VIDEODRIVER=offscreen MPLBACKEND=Agg CUBLAS_WORKSPACE_CONFIG=:4096:8
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1

for arm in text vision; do
  python scripts/cache_pretrained.py --config "configs/model_siglip_$arm.yaml" --modality "$arm"
done
for seed in 0 1 2; do
  python scripts/train.py --config configs/model_siglip_text.yaml --seed "$seed" \
    --device cuda --runs-dir "$HWIL_DATA_ROOT/runs/text"
  python scripts/train.py --config configs/model_siglip_vision.yaml --seed "$seed" \
    --device cpu --runs-dir "$HWIL_DATA_ROOT/runs/vision"
done

for section in open closed; do
  python scripts/eval_language.py --config configs/eval_siglip.yaml \
    --runs-dir "$HWIL_DATA_ROOT/runs/text" --section "$section"
done

python -m scripts.report_pretrained --vision-runs "$HWIL_DATA_ROOT/runs/vision" \
  --output "$HWIL_DATA_ROOT/pretrained_vision.csv"
python -m scripts.report_pretrained --open-run "$OPEN_RUN" --closed-run "$CLOSED_RUN" \
  --output "$HWIL_DATA_ROOT/pretrained_text.csv"
```

`OPEN_RUN` và `CLOSED_RUN` lấy từ các đường dẫn mà lệnh đánh giá in ra. Khi
V đạt ngưỡng, dùng `configs/eval_siglip_vision.yaml` với
`scripts/eval_closed_loop.py`. Khi cả hai điều kiện đạt, huấn luyện bằng
`configs/model_siglip_vision_text.yaml` rồi lặp lại chấm điểm theo nhánh T.

Lượt GPU đầu của T dừng ở backward đầu tiên vì PyTorch thiếu kernel xác định
cho adaptive average pooling. Lượt chạy lại dùng cùng các ô pooling, tính
trung bình bằng nhân ma trận trên GPU, và khởi tạo lại seed 0 từ đầu.

## Nguồn số liệu

Các lượt dùng Python 3.13.18 và PyTorch 2.14.1+cu130 trên Colab. SHA-256 của
split là `d2de99db3aa9e186a94684ed87f2e78bc61ddd91507db2d738f4cd8c41536443`.
Thời gian dưới đây gồm nạp encoder, mã hóa và ghi cache cục bộ trong runtime.

| Cache | Giây | SHA-256 |
|---|---:|---|
| Văn bản | 30.93252022599995 | `c0bb2df380cad38b315d28a2d320ccd0ce9aa93e9490de6ce62f5c273b6fb58d` |
| Ảnh | 1531.0537632580001 | `d8f96e5a99ab66fcf855ffedf9ca0e06e580535db6f502a154d7921eaef29564` |
