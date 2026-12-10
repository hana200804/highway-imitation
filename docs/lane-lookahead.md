# EXP-27 — Tăng tầm nhìn trước của Pure Pursuit khi đổi làn

Trong replay của EXP-24, waypoint cuối của một lệnh sang phải có độ lệch
ngang +3,65 m, còn điểm đích Pure Pursuit gần −0,02 m. Với tốc độ 25 m/s và
cấu hình gốc, tầm nhìn trước là 12,5 m, nằm trong phần đầu quỹ đạo dự đoán.
EXP-27 kiểm tra liệu nhìn xa hơn dọc theo chuỗi waypoint có giúp thực hiện
thao tác đổi làn trong cửa sổ phản hồi 4 giây.
[Chẩn đoán và replay EXP-24](exp24-maneuver-diagnostics.md)

## Phương pháp

Dùng ba checkpoint EXP-24 gốc (seed 0, 1 và 2). Chạy Colab CPU High-RAM,
mật độ `normal`, chế độ lệnh đúng. Thay hệ số
`controller.lookahead_gain_s` từ mặc định 0,5 s thành 0,7 hoặc 0,9 s.
Tầm nhìn trước tương ứng ở 25 m/s là 12,5, 17,5 và 22,5 m.
Công thức khoảng cách tối thiểu, lớp an toàn, bộ kiểm tra chỉ dẫn và các
tham số còn lại theo EXP-24. Cả góc lái và đoạn ước lượng tốc độ đích đều
phụ thuộc vào cùng điểm nhìn trước trong bộ điều khiển.

Cả ba cấu hình chạy trên tập chọn `200000–200099`. Chọn một trong hai
hệ số mới theo số lượt đổi làn hoàn tất cộng gộp. Khi bằng nhau, chọn cấu
hình có ít va chạm toàn bộ hơn, rồi ưu tiên hệ số nhỏ hơn nếu vẫn bằng.
Sau khi chọn, chỉ chạy cấu hình đã chọn và mặc định trên tập
`100000–100099`, với cả ba checkpoint. Ghép cặp theo seed huấn luyện
và seed môi trường. Dùng kiểm định McNemar chính xác hai phía cho nhóm
sang trái và sang phải gộp, cùng kết quả riêng cho hai hướng.

## Kết quả

Trên tập chọn, hệ số 0,9 s hoàn tất 91/108 lượt đổi làn, so với
82/108 với 0,7 s và 37/108 với 0,5 s. Số va chạm trên 300 lượt
tương ứng là 12, 14 và 15. Theo tiêu chí đã định, lấy 0,9 s
để đánh giá trên tập xác nhận.

| Nhóm trên tập xác nhận | Hoàn tất 0,5 → 0,9 s | Va chạm 0,5 → 0,9 s | Quãng đường TB (m) 0,5 → 0,9 s | Bước fallback / lượt kiểm tra 0,5 → 0,9 s | McNemar p |
|---|---:|---:|---:|---:|---:|
| Toàn bộ | 153/300 → 204/300 | 23 → 24 | 134,75 → 132,07 | 2.173/7.224 → 2.711/7.124 | — |
| Đổi làn | 39/105 → 90/105 | 13 → 12 | 129,00 → 122,31 | 1.145/2.468 → 1.575/2.371 | 5,645556938604912 × 10⁻¹² |
| `LANE_LEFT` | 12/45 → 43/45 | 3 → 3 | 134,40 → 123,52 | 419/1.103 → 742/1.032 | 9,313225746154785 × 10⁻¹⁰ |
| `LANE_RIGHT` | 27/60 → 47/60 | 10 → 9 | 124,94 → 121,40 | 726/1.365 → 833/1.339 | 0,00032491423189640045 |

Tất cả lệnh đều được chấp nhận. Trong 105 cặp đổi làn, 56 cặp chỉ
hoàn tất ở 0,9 s và 5 cặp chỉ hoàn tất ở 0,5 s. Cả 5 cặp giảm đều
là `LANE_RIGHT` ở seed 2, với số lượt hoàn tất của seed này giảm
từ 18/20 xuống 13/20 cho hướng sang phải.

Tầm nhìn trước 0,9 s cải thiện số lượt đổi làn hoàn tất ở cả hai
hướng khi gộp ba seed. Trên cùng tập xác nhận, tổng số va chạm tăng
một lượt, số bước fallback tăng và quãng đường trung bình giảm.
Kết quả chỉ đo trong mật độ `normal` với các checkpoint EXP-24.

Colab chạy tại commit `23bc55f`. Nhật ký ghi 629 s cho tập chọn,
388 s cho tập xác nhận và 1.017 s tổng cộng. Hai CSV được tính lại
từ 15 tệp `episodes.csv` và khớp từng byte với bản lưu trên Drive.
SHA-256 của ZIP tải trực tiếp từ Drive là
`2af3eedee47aab06cfcc2d13f1bf23cafac5990ba83a7f391bd94ee1ef5b3a5b`.
[Tập chọn](../results/lane_lookahead_selection_v1.csv) ·
[Tập xác nhận](../results/lane_lookahead_test_v1.csv)

## Tái lập trên Colab

Khôi phục các checkpoint EXP-23/24 và `datasets/v2-pixels` theo hướng dẫn
Phase 10. Đặt `HWIL_DATA_ROOT` trỏ tới thư mục khôi phục. Chạy từ checkout
đã cài môi trường Python như trong báo cáo.
[Quy trình khôi phục trên Colab](colab-phase10.md#khôi-phục-dữ-liệu-và-lưu-tiến-độ-trên-drive)

```bash
export SDL_VIDEODRIVER=offscreen MPLBACKEND=Agg
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
py=.venv/bin/python
r="$HWIL_DATA_ROOT/exp27"
runs="$HWIL_DATA_ROOT/runs"
dataset="$HWIL_DATA_ROOT/datasets/v2-pixels"

run_arm() {
    local stage=$1 first=$2 arm=$3 seed
    local -a args=()
    if [[ "$arm" != default ]]; then
        args=(--lookahead-config "configs/lane_lookahead_$arm.yaml")
    fi
    for seed in 0 1 2; do
        initial="$runs/phase10-language-v2-canonical/pixels_speed_language_v2-pixels/seed$seed/best.pt"
        reference="$runs/phase10-speed-v2/pixels_speed/seed$seed/best.pt"
        "$py" scripts/eval_maneuver_ablation.py --dataset "$dataset" \
            --checkpoint "$initial" --no-language-checkpoint "$reference" \
            --seed "$seed" --seed-start "$first" --output "$r/$stage/$arm/seed$seed" "${args[@]}"
    done
}

for arm in default gain07 gain09; do
    run_arm selection 200000 "$arm"
done
chosen=$("$py" -m scripts.report_lane_lookahead --stage selection \
    --eval-dir "$r/selection" --output "$r/selection.csv")
for arm in default "$chosen"; do
    run_arm test 100000 "$arm"
done
"$py" -m scripts.report_lane_lookahead --stage test --candidate "$chosen" \
    --eval-dir "$r/test" --output "$r/test.csv"
```
