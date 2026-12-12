# EXP-28 — Encoder SigLIP cố định cho ảnh và chỉ dẫn

## Mục tiêu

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
test trung bình qua ba seed nhỏ hơn hoặc bằng `0,14160644024513125` m từ EXP-23.
T chấm closed-loop trên checkpoint seed 0, cùng 100 seed môi trường normal,
cửa sổ phản hồi 4 giây và ngưỡng thay đổi tốc độ 1 m/s như EXP-24. T đạt tiêu
chí khi lệnh đúng hoàn tất nhiều thao tác hơn cả lệnh ngẫu nhiên và lệnh rỗng,
với McNemar chính xác hai phía `p < 0,05` ở cả hai phép so.

## Kết quả

### Nhánh ảnh V

| Seed | Test ADE (m) | Test FDE (m) | Thời gian huấn luyện (s) |
|---:|---:|---:|---:|
| 0 | 0,19094 | 0,41734 | 150,821 |
| 1 | 0,15937 | 0,34236 | 370,332 |
| 2 | 0,20148 | 0,41935 | 116,335 |

Test ADE trung bình ± độ lệch chuẩn là 0,18393 ± 0,02191 m,
cao hơn ngưỡng EXP-23 là 0,14160644024513125 m. Theo thiết kế, V dừng
ở open-loop và phép thử V+T được bỏ qua.
[CSV nhánh ảnh](../results/pretrained_vision_v1.csv)

### Nhánh văn bản T

Với lệnh đúng, T hoàn tất 27/80 thao tác, so với 20/80 với lệnh ngẫu
nhiên và 7/80 với lệnh rỗng. McNemar chính xác hai phía cho kết quả
p = 0,015625 với lệnh ngẫu nhiên (7 cặp chỉ T đúng hoàn tất, 0 cặp
chiều ngược lại) và p = 0,0000019073486328125 với lệnh rỗng (20 và 0).
Như vậy tiêu chí đăng ký trước **đạt về mặt kỹ thuật**, nhưng kết quả bị
nhiễu nặng bởi phanh dự phòng của `SafetyLayer` (chi tiết ở dưới).
EXP-24 với bộ phân tích chuẩn hóa theo luật hoàn tất 32/80.

| Chế độ | Hoàn tất thao tác | Va chạm trong nhóm thao tác | Fallback / lượt kiểm tra trong nhóm thao tác | Va chạm toàn bộ | Fallback / lượt kiểm tra toàn bộ |
|---|---:|---:|---:|---:|---:|
| Đúng | 27/80 | 4/80 | 1.540/1.900 | 4/100 | 2.040/2.400 |
| Ngẫu nhiên | 20/80 | 9/80 | 1.716/1.873 | 10/100 | 2.083/2.365 |
| Rỗng | 7/80 | 10/80 | 385/1.911 | 12/100 | 480/2.386 |
| Không dùng ngôn ngữ (EXP-23) | 13/80 | 7/80 | 216/1.777 | 9/100 | 256/2.223 |

| Lớp lệnh | Đúng | Ngẫu nhiên | Rỗng | Không dùng ngôn ngữ |
|---|---:|---:|---:|---:|
| `KEEP_LANE` | 20/20 | 18/20 | 18/20 | 15/20 |
| `LANE_LEFT` | 7/15 | 0/15 | 0/15 | 0/15 |
| `LANE_RIGHT` | 0/20 | 0/20 | 0/20 | 0/20 |
| `SPEED_UP` | 0/25 | 0/25 | 0/25 | 0/25 |
| `SLOW_DOWN` | 20/20 | 20/20 | 7/20 | 13/20 |

#### Nhiễu do phanh dự phòng `SafetyLayer` và dịch phân phối trên câu giữ lại

- **Phanh dự phòng tự thỏa mãn `SLOW_DOWN`:** Ở chế độ lệnh đúng, `SafetyLayer`
  kích hoạt fallback **100%** trên `KEEP_LANE` (`500/500`) và `SPEED_UP`
  (`611/611`), và `344/500` (`68,80%`) trên `SLOW_DOWN` (toàn tập `2.040/2.400`,
  tức `85,00%`, so với `559/2.394` ở EXP-24). Vì `SafetyLayer` phanh dự phòng ở
  mức `-2 m/s²`, việc phanh này tự động làm giảm tốc độ và thỏa mãn điều kiện
  hoàn tất của `SLOW_DOWN` (cả chế độ lệnh ngẫu nhiên cũng có fallback
  `474/492` trên `SLOW_DOWN` và đạt `20/20`).
- **Khoảng cách so với lệnh rỗng bị nhiễu nặng:** Trong `20` cặp T đúng thắng
  lệnh rỗng (`27/80` vs `7/80`, `p = 0,0000019073486328125`), có tới **13 cặp**
  đến từ `SLOW_DOWN` (`20/20` vs `7/20`), nơi chế độ rỗng kích hoạt fallback
  thấp hơn hẳn (`480/2.386` = `20,12%` toàn tập; `104/495` trên `SLOW_DOWN`).
  Do đó mức ý nghĩa `p = 1,9073486328125 × 10⁻⁶` trước lệnh rỗng chủ yếu phản
  ánh chênh lệch phanh của `SafetyLayer`, không phải khả năng làm theo lệnh.
- **Bằng chứng tổng quát hóa sạch hẹp hơn nhiều:** Khi so với lệnh ngẫu nhiên
  (vốn cũng có tỷ lệ fallback rất cao `2.083/2.365`), toàn bộ `7` cặp thắng đều
  nằm ở `LANE_LEFT` (`7/15` vs `0/15`, McNemar `p = 0,015625`).
- **Dịch phân phối open-loop giải thích tỷ lệ từ chối 85%:** Ở chế độ lệnh đúng,
  ADE open-loop tăng khoảng **3 lần** từ tập `val` (dùng câu train) sang tập
  `test` (dùng câu giữ lại): toàn tập tăng từ **`0,09977 ± 0,00197 m`** lên
  **`0,30459 ± 0,00864 m`**, còn `KEEP_LANE` tăng từ **`0,06582 ± 0,00183 m`**
  lên **`0,27043 ± 0,01071 m`** (trong khi chế độ rỗng gần như không đổi:
  `0,14472 m` trên `val` và `0,14601 m` trên `test`). Sai lệch đầu ra khi gặp
  câu giữ lại khiến `SafetyLayer` từ chối `85,00%` bước dự đoán.

| Chế độ | Val ADE toàn bộ (m) | Test ADE toàn bộ (m) | Val ADE `KEEP_LANE` (m) | Test ADE `KEEP_LANE` (m) | Test ADE nhóm thao tác (m) |
|---|---:|---:|---:|---:|---:|
| Đúng | 0,09977 ± 0,00197 | 0,30459 ± 0,00864 | 0,06582 ± 0,00183 | 0,27043 ± 0,01071 | 0,79209 ± 0,02340 |
| Ngẫu nhiên | 1,18470 ± 0,02377 | 1,12096 ± 0,05641 | 1,14521 ± 0,02409 | 1,07967 ± 0,05804 | 1,71007 ± 0,03424 |
| Rỗng | 0,14472 ± 0,00220 | 0,14601 ± 0,00267 | 0,07387 ± 0,00275 | 0,07639 ± 0,00298 | 1,13943 ± 0,00314 |
| Không dùng ngôn ngữ (EXP-23) | 0,13992 ± 0,00113 | 0,14161 ± 0,00099 | 0,06474 ± 0,00057 | 0,06698 ± 0,00084 | 1,20645 ± 0,02442 |

Thời gian huấn luyện T lần lượt là 253,763 s, 467,930 s và 305,957 s
cho seed 0–2. Đánh giá open-loop mất 36,554 s và closed-loop mất
930,941 s. CSV ghi số liệu từng lớp, chế độ và kiểm định ghép cặp.
[CSV nhánh văn bản](../results/pretrained_text_v1.csv)

## Kết luận

- **Nhánh ảnh V:** Không đạt ngưỡng cạnh tranh (`0,18393 ± 0,02191 m` so với `0,14160644024513125 m` của EXP-23) nên dừng ở open-loop và bỏ qua tổ hợp `V+T` theo thiết kế.
- **Nhánh văn bản T:** Tiêu chí đăng ký trước đạt về mặt kỹ thuật, nhưng bài toán tổng quát hóa câu nguyên văn với encoder văn bản SigLIP cố định **chưa được giải quyết**; phần lớn chênh lệch trước lệnh rỗng (`13/20` cặp thắng) đến từ phanh dự phòng `-2 m/s²` của `SafetyLayer`, tổng hoàn tất vẫn dưới `32/80` của EXP-24, còn tín hiệu sạch chỉ giới hạn ở `LANE_LEFT` (`7/15` vs `0/15`, `p = 0,015625`) trên checkpoint seed 0 ở mật độ `normal`.

## Tái lập

### Nguồn số liệu

Các lượt dùng Python 3.13.18 và PyTorch 2.14.1+cu130 trên Colab. SHA-256 của
split là `d2de99db3aa9e186a94684ed87f2e78bc61ddd91507db2d738f4cd8c41536443`.
Thời gian dưới đây gồm nạp encoder, mã hóa và ghi cache cục bộ trong runtime.

| Cache | Giây | SHA-256 |
|---|---:|---|
| Văn bản | 30,93252022599995 | `c0bb2df380cad38b315d28a2d320ccd0ce9aa93e9490de6ce62f5c273b6fb58d` |
| Ảnh | 1.531,0537632580001 | `d8f96e5a99ab66fcf855ffedf9ca0e06e580535db6f502a154d7921eaef29564` |

Lượt đo chính chạy tại `a7346a4` trong 2.815 s, từ lúc khởi chạy
đến khi tạo báo cáo. Runtime Colab T4 huấn luyện T trên GPU và V trên CPU,
với `SDL_VIDEODRIVER=offscreen` (`display_driver` là `offscreen`, thiết lập
trong `run-exp28-verified.sh`; `eval_language.py` không ghi trường
`display_driver` vào `config.yaml`).
Sau khi đối chiếu metadata với split, cấu hình nhãn và metadata ảnh, lượt
này dùng lại hai cache trên Drive với tên `text_float16.npz` và
`vision_float16.npz`. SHA-256 vẫn khớp bảng trên. Cả sáu checkpoint
được huấn luyện lại tại `a7346a4` và ghi nguồn gốc của embedding.

SHA-256 của ba checkpoint `best.pt` nhánh T (và đối chứng EXP-23) đọc từ
`eval/language_v2-pixels_open_20261211T003632657004Z/config.yaml` trong
`exp28-colab-a7346a4.tgz` (gói lưu trữ này không chứa tệp trọng số `.pt`
hay hash của ba checkpoint nhánh V do V dừng ở open-loop):

| Seed | Checkpoint nhánh T (`best.pt`) | Tham chiếu EXP-23 (`baseline`) |
|---:|---|---|
| 0 | `15ca483c7c50010f623c50855eec1ae6a11df96e2d929ad6a97c108c6db59511` | `44e129585f9d1f1f9464bed3b094486cd58b7a4a88651c1950871e2e8427bad4` |
| 1 | `8f11cd41be6a8a06272b0d5b781c37243307653f319545dda8797940ffcbe2c0` | `78903f887bb821ac974ad590056763a558a39cc918723db1537455865dccf673` |
| 2 | `e075ec5c6df8b0ec7898174ba95a12381bcf438d78dab1bd0d709fbe304408cf` | `4f9603b47a4eaec17b76fa05908fb698cbf25557d2e56a2e530974fa9bd0aae0` |

Hai CSV tính lại từ hiện vật và khớp từng byte với bản Colab. Bản
`exp28-colab-a7346a4.tgz` trên Drive tại
`MyDrive/hwil-exp28/verified-a7346a4/` có SHA-256
`711a67ba8bcfc3130860763783c16dac596713ae41c238706e39fbaf4f321afe`.

### Lệnh tái lập trên Colab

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
