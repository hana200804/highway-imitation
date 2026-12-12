# EXP-27 — Tăng tầm nhìn trước của Pure Pursuit khi đổi làn

## Mục tiêu

Trong replay của EXP-24, waypoint cuối của một lệnh sang phải có độ lệch
ngang +3,65 m, còn điểm đích Pure Pursuit gần −0,02 m. Với tốc độ 25 m/s và
cấu hình gốc, tầm nhìn trước là 12,5 m, nằm trong phần đầu quỹ đạo dự đoán.
EXP-27 kiểm tra liệu nhìn xa hơn dọc theo chuỗi waypoint có giúp thực hiện
thao tác đổi làn trong cửa sổ phản hồi 4 giây, đồng thời theo dõi tác động
lên toàn bộ năm lớp lệnh, va chạm, quãng đường và mức can thiệp của
`SafetyLayer`.
[Chẩn đoán và replay EXP-24](exp24-maneuver-diagnostics.md)

## Thiết kế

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
Sau khi chọn, chỉ chạy cấu hình đã chọn và mặc định trên tập xác nhận
`100000–100099`, với cả ba checkpoint. Ghép cặp theo seed huấn luyện
và seed môi trường. Dùng kiểm định McNemar chính xác hai phía cho từng
seed huấn luyện và nhóm cộng gộp, đồng thời tổng hợp riêng cả ba lớp
không đổi làn (`KEEP_LANE`, `SLOW_DOWN`, `SPEED_UP`).

## Kết quả

Trên tập chọn (`200000–200099`), hệ số 0,9 s hoàn tất 91/108 lượt đổi làn,
so với 82/108 với 0,7 s và 37/108 với 0,5 s. Số va chạm trên 300 lượt
tương ứng là 12, 14 và 15. Ở ba lớp không đổi làn trên tập chọn, số lượt
hoàn tất giữ nguyên ở cả ba cấu hình (`KEEP_LANE` 60/60, `SLOW_DOWN` 60/60,
`SPEED_UP` 0/72). Theo tiêu chí đã định, lấy 0,9 s để đánh giá trên tập
xác nhận.

### Tổng hợp theo lớp trên tập xác nhận (`100000–100099`, cộng gộp 3 seed)

Tất cả lệnh đều được chấp nhận. Quãng đường trong bảng cắt đến ba chữ số
thập phân, còn tỷ lệ fallback tính bằng `fallback_steps / safety_checks`.

| Nhóm | Hoàn tất 0,5 → 0,9 s | Va chạm 0,5 → 0,9 s | Quãng đường TB (m) 0,5 → 0,9 s | Fallback / kiểm tra 0,5 → 0,9 s | Tỷ lệ fallback 0,5 → 0,9 s | McNemar p (cộng gộp) |
|---|---:|---:|---:|---:|---:|---:|
| Toàn bộ | 153/300 → 204/300 | 23 → 24 | 134,748 → 132,068 | 2.173/7.224 → 2.711/7.124 | 30,08% → 38,05% | 5,645556938604912 × 10⁻¹² |
| Đổi làn | 39/105 → 90/105 | 13 → 12 | 128,997 → 122,305 | 1.145/2.468 → 1.575/2.371 | 46,39% → 66,43% | 5,645556938604912 × 10⁻¹² |
| `LANE_LEFT` | 12/45 → 43/45 | 3 → 3 | 134,404 → 123,518 | 419/1.103 → 742/1.032 | 37,99% → 71,90% | 9,313225746154785 × 10⁻¹⁰ |
| `LANE_RIGHT` | 27/60 → 47/60 | 10 → 9 | 124,941 → 121,395 | 726/1.365 → 833/1.339 | 53,19% → 62,21% | 0,00032491423189640045 |
| `KEEP_LANE` | 54/60 → 54/60 | 6 → 6 | 138,823 → 139,885 | 189/1.429 → 170/1.429 | 13,23% → 11,90% | 1,0 |
| `SLOW_DOWN` | 60/60 → 60/60 | 0 → 0 | 137,236 → 132,804 | 197/1.500 → 295/1.500 | 13,13% → 19,67% | 1,0 |
| `SPEED_UP` | 0/75 → 0/75 | 4 → 6 | 137,547 → 138,893 | 642/1.827 → 671/1.824 | 35,14% → 36,79% | 1,0 |

### Kiểm định McNemar theo từng seed và cộng gộp

Vì cùng 100 seed môi trường được đánh giá lặp lại qua ba checkpoint huấn
luyện, cần xem kết quả McNemar của từng seed riêng bên cạnh bảng cộng gộp.

| Seed | Đổi làn (hoàn tất, thắng/thua, p) | `LANE_LEFT` (hoàn tất, thắng/thua, p) | `LANE_RIGHT` (hoàn tất, thắng/thua, p) | Va chạm toàn bộ 0,5 → 0,9 s |
|---:|---|---|---|---:|
| 0 | 12/35 → 31/35 (19/0, p = 3,814697265625 × 10⁻⁶) | 12/15 → 15/15 (3/0, p = 0,25) | 0/20 → 16/20 (16/0, p = 3,0517578125 × 10⁻⁵) | 8 → 9 |
| 1 | 9/35 → 33/35 (24/0, p = 1,1920928955078125 × 10⁻⁷) | 0/15 → 15/15 (15/0, p = 6,103515625 × 10⁻⁵) | 9/20 → 18/20 (9/0, p = 0,00390625) | 7 → 9 |
| 2 | 18/35 → 26/35 (13/5, p = 0,09625244140625) | 0/15 → 13/15 (13/0, p = 0,000244140625) | 18/20 → 13/20 (0/5, p = 0,0625) | 8 → 6 |
| Cộng gộp | 39/105 → 90/105 (56/5, p = 5,645556938604912 × 10⁻¹²) | 12/45 → 43/45 (31/0, p = 9,313225746154785 × 10⁻¹⁰) | 27/60 → 47/60 (25/5, p = 0,00032491423189640045) | 23 → 24 |

## Kết luận

Tăng `lookahead_gain_s` lên 0,9 s nâng mạnh tỷ lệ hoàn tất đổi làn cộng
gộp (39/105 → 90/105, đạt ý nghĩa thống kê ở seed 0 và seed 1, chưa đạt
ngưỡng p < 0,05 ở seed 2 với p = 0,09625244140625), nhưng **đây không phải
là một cải thiện miễn phí** mà là sự đánh đổi rõ rệt trên nhiều chỉ số an
toàn và ổn định:

- **Tỷ lệ fallback của `SafetyLayer` tăng vọt:** trên nhóm đổi làn, tỷ lệ
  fallback tăng từ **46,39%** (1.145/2.468, ~46,4%) lên **66,43%**
  (1.575/2.371, ~66,4%); riêng `LANE_LEFT` tăng gần gấp đôi từ **37,99%**
  (419/1.103, ~38,0%) lên **71,90%** (742/1.032, ~71,9%). Trên toàn bộ
  300 episode, số bước fallback tăng từ 2.173 lên 2.711 (30,08% → 38,05%),
  trong khi tổng số lượt kiểm tra an toàn (`safety_checks`) giảm đi đúng
  **100 lượt** (7.224 → 7.124), cho thấy các episode có xu hướng chạy ít
  bước hơn. Vì `SafetyLayer` áp dụng phanh khẩn cấp (`-2,0 m/s²`, góc lái
  0) mỗi khi từ chối waypoint, mức tăng fallback này đồng nghĩa lớp an toàn
  đang phải phanh thường xuyên hơn rất nhiều.
- **Quãng đường trung bình khi đổi làn giảm rõ:** giảm từ 128,997 m xuống
  122,305 m trên nhóm đổi làn (`LANE_LEFT`: 134,404 → 123,518 m;
  `LANE_RIGHT`: 124,941 → 121,395 m), kéo quãng đường trung bình toàn tập
  giảm từ 134,748 m xuống 132,068 m.
- **Va chạm tăng ở 2 trên 3 seed và tăng ở các lớp không đổi làn:** tổng va
  chạm tăng ở seed 0 (8 → 9) và seed 1 (7 → 9), chỉ giảm ở seed 2 (8 → 6),
  đưa tổng cộng gộp từ 23/300 lên 24/300. Trên 195 episode thuộc ba lớp
  không đổi làn (`KEEP_LANE`, `SLOW_DOWN`, `SPEED_UP`), số va chạm tăng từ
  **10/195 lên 12/195** (cả hai ca tăng thêm thuộc `SPEED_UP`: 4/75 → 6/75,
  lần lượt ở seed 0 và seed 1) và tổng fallback tăng từ **1.028/4.756
  (21,61%) lên 1.136/4.753 (23,90%)**, chủ yếu do `SLOW_DOWN` (197/1.500 →
  295/1.500, quãng đường TB giảm 137,236 → 132,804 m) và `SPEED_UP`
  (642/1.827 → 671/1.824).
- **Thoái lui cục bộ theo seed:** ở seed 2, `LANE_RIGHT` giảm từ **18/20
  xuống 13/20** (0 cặp thắng, 5 cặp thua, p = 0,0625); toàn bộ 5 cặp thoái
  lui của tập xác nhận đều rơi vào ô này.

**Kết luận và hướng kiểm tra tiếp theo:** Thay đổi `lookahead_gain_s` từ
0,5 s lên 0,9 s cải thiện mạnh tỷ lệ hoàn tất đổi làn, nhưng đi kèm mức
phanh fallback cao hơn nhiều từ `SafetyLayer`, quãng đường ngắn hơn và va
chạm tăng trên 2/3 seed cũng như trên các lớp không đổi làn. Do đó cần xem
đây là một **sự đánh đổi**, không phải lợi ích một chiều, và chưa nên coi
là thắng lợi trọn vẹn trên mật độ `normal` hay suy rộng sang mật độ `dense`.
Bước tiếp theo cần kiểm tra replay từng bước và mã từ chối của
`SafetyLayer` để xác định liệu policy và bộ điều khiển Pure Pursuit ở
0,9 s có đang **đối kháng với lớp an toàn** (ví dụ lái mạnh hơn khiến quỹ
đạo dự đoán ở bước sau rơi ngoài vùng chấp nhận gia tốc/chuyển động ngang)
trước khi áp dụng hoặc điều chỉnh thêm.

## Tái lập

### Nguồn gốc và hiện vật

Colab chạy tại commit sạch `23bc55f`
(`23bc55f71c74ce01e341923edf6e86977853a702`) với trình điều khiển hiển thị
`display_driver: offscreen` trên toàn bộ 15 lượt đánh giá. Nhật ký
`exp27-run.log` ghi 629 s cho tập chọn, 388 s cho tập xác nhận và 1.017 s
tổng cộng.

- **Tệp nén lưu trữ:** `exp27-drive.zip` (bản sao từ
  `MyDrive/hwil-phase14-exp27`), SHA-256
  `2af3eedee47aab06cfcc2d13f1bf23cafac5990ba83a7f391bd94ee1ef5b3a5b`.
- **SHA-256 split `v2-pixels`:**
  `d2de99db3aa9e186a94684ed87f2e78bc61ddd91507db2d738f4cd8c41536443` — đồng
  nhất trên toàn bộ 15 tệp `config.yaml` và khớp với
  [báo cáo EXP-24](../results/language_pixels_v2.md#nguồn-số-liệu-và-thời-gian-chạy).
- **SHA-256 ba checkpoint EXP-24** (và checkpoint tham chiếu EXP-23) đọc
  từ `config.yaml` của từng lượt, đồng nhất giữa mọi arm trong cùng seed:

| Seed | Checkpoint EXP-24 (`language`) | Tham chiếu EXP-23 (`baseline`) |
|---:|---|---|
| 0 | `b70db50e623297b45e72360906625cbdba1facc97e4214ecfd5309f759b928f5` | `44e129585f9d1f1f9464bed3b094486cd58b7a4a88651c1950871e2e8427bad4` |
| 1 | `a23038786b7e700240daf6d51a1e4e50e3626ea4b0562387ab8ba1ee674ae0a8` | `78903f887bb821ac974ad590056763a558a39cc918723db1537455865dccf673` |
| 2 | `8810b10e587bea1adcaab822ce511d9be4f67fc5e732a16caa44e53fe395204a` | `4f9603b47a4eaec17b76fa05908fb698cbf25557d2e56a2e530974fa9bd0aae0` |

Đối chiếu chéo: [báo cáo EXP-24](../results/language_pixels_v2.md#nguồn-số-liệu-và-thời-gian-chạy)
ghi trực tiếp cùng `split_sha256` và kết quả closed-loop của seed 0 (trùng
nhánh `default` seed 0 ở số lượt hoàn tất theo từng lớp, 8 va chạm và
2.394 lượt kiểm tra), nhưng không in chuỗi hex của từng tệp checkpoint; cả
ba chuỗi SHA-256 checkpoint EXP-24 (và ba checkpoint tham chiếu EXP-23) ở
bảng trên khớp từng ký tự với bảng nguồn gốc của
[EXP-25](maneuver-ablation.md#nguồn-gốc-lượt-chạy-exp-25).

Hai CSV kết quả dưới đây được tổng hợp lại bằng
`scripts/report_lane_lookahead.py` (có kiểm tra `lookahead_gain_s`,
`checkpoint_sha256`, `split_sha256` và `display_driver == "offscreen"`
trên toàn bộ 15 `config.yaml`) để bổ sung `KEEP_LANE`, `SLOW_DOWN` và
`SPEED_UP`; tất cả các hàng cũ khớp từng byte với bản lưu trên Drive.
[Tập chọn](../results/lane_lookahead_selection_v1.csv) ·
[Tập xác nhận](../results/lane_lookahead_test_v1.csv)

### Lệnh tái lập trên Colab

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
