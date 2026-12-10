# Đánh giá lại hai thao tác yếu của EXP-24

EXP-24 chạy đúng lệnh đạt 0/20 lượt sang phải và 0/25 lượt tăng tốc với checkpoint
seed 0. Tập train gốc có 1.726 cửa sổ sang phải và 1.960 cửa sổ tăng tốc trên tổng số
95.200 cửa sổ. Thử nghiệm này kiểm tra liệu tăng tỷ trọng của hai lớp đó khi fine-tune
có cải thiện hành vi closed-loop hay không. [Kết quả EXP-24](../results/language_pixels_v2.md) ·
[Chẩn đoán và replay từng bước](exp24-maneuver-diagnostics.md)

## Phương pháp

- **Baseline** dùng checkpoint EXP-24 gốc cho từng seed 0, 1 và 2.
- **Matched** fine-tune từng checkpoint trên cùng 128 episode train gốc, chọn không
  hoàn lại với seed 42. Lấy mẫu với trọng số nghịch căn bậc hai của tần suất lớp trong
  tập con, theo số mũ 0,5 của EXP-24.
- **Targeted** lặp lại fine-tune với trọng số gấp bốn cho cả `LANE_RIGHT` và
  `SPEED_UP`. Hai lượt fine-tune dùng cùng số bước cập nhật, optimizer, tốc độ học,
  tokenizer và xác suất bỏ chỉ dẫn. Dùng checkpoint cuối sau hai epoch, mỗi epoch
  rút 4.096 cửa sổ với batch 64.
- Cả ba phương án dùng lệnh đúng, cùng 100 seed môi trường `100000–100099` mật độ
  thường, lệnh ở lần suy luận đầu và cửa sổ phản hồi 4 giây của EXP-24. So sánh ghép
  cặp theo seed môi trường trong từng seed huấn luyện.
- Báo số lệnh chấp nhận và hoàn tất, va chạm, quãng đường trung bình, số bước
  fallback trên số lần kiểm tra waypoint và số cặp thắng/thua so với `matched`.

Bộ dữ liệu phục hồi từ bản sao Drive của Colab có 1.000 episode và đủ ba tập nhãn.
SHA-256 của split là `d2de99db3aa9e186a94684ed87f2e78bc61ddd91507db2d738f4cd8c41536443`.
Hai lượt fine-tune chỉ lấy cửa sổ từ các episode train của split đó. Script giữ
thống kê chuẩn hóa và checkpoint đầu vào của EXP-24 theo từng seed.

Trong tập con 128 episode, hai lớp mục tiêu có 366 cửa sổ sang phải và 400 cửa sổ
tăng tốc trên 17.408 cửa sổ. Trọng số bổ sung nâng xác suất lấy mẫu kỳ vọng của
hai lớp gộp từ 19,6% lên 49,4%. Tần suất lớp của tập đánh giá giữ nguyên.

Khi chạy lại seed 0 bằng SDL `windows`, kết quả trùng báo cáo Colab của EXP-24
trên 100 episode về lệnh được chọn, chỉ báo hoàn tất và chỉ báo va chạm.

## Phạm vi tốc độ cho lệnh tăng tốc

Đọc tốc độ ego ở mốc `t` của từng cửa sổ có nhãn `SPEED_UP` từ dữ liệu gốc.

| Tập | Cửa sổ | Tốc độ trung vị (m/s) | Tốc độ cao nhất (m/s) | Từ 24 m/s trở lên |
|---|---:|---:|---:|---:|
| Train | 1.960 | 20,23 | 22,78 | 0 |
| Val | 387 | 20,29 | 22,60 | 0 |
| Test | 395 | 20,24 | 22,59 | 0 |

Trong closed-loop, lệnh tăng tốc đến ở 25 m/s. Phép đo open-loop của EXP-24 chấm
trên các cửa sổ tăng tốc ở dải tốc độ thấp hơn. Tăng trọng số có thể đổi tần suất
nhìn thấy các cửa sổ đó, còn dải tốc độ vốn có của dữ liệu giữ nguyên.

## Kết quả EXP-25

Hoàn tất 900 lượt closed-loop trên Windows CPU với SDL `windows`. Mỗi hàng tổng
hợp ba checkpoint trên cùng 100 kịch bản. Tỷ lệ fallback dùng tổng số bước fallback
chia cho tổng số lượt kiểm tra waypoint. [CSV theo từng seed và lớp](../results/maneuver_ablation_v1.csv)

| Phương án | Sang phải, seed 0 / 1 / 2 | Sang phải, tổng | Tăng tốc | Va chạm | Quãng đường TB (m) | Fallback |
|---|---:|---:|---:|---:|---:|---:|
| Baseline EXP-24 | 0 / 9 / 18 | 27/60 | 0/75 | 23/300 | 134,76 | 30,07% |
| Matched | 8 / 6 / 14 | 28/60 | 0/75 | 21/300 | 136,81 | 28,22% |
| Targeted | 6 / 5 / 17 | 28/60 | 0/75 | 25/300 | 136,54 | 28,88% |

- **Sang phải:** Targeted thắng 5 cặp và thua 5 cặp so với matched. Trên nhóm
  này, va chạm tăng từ 10/60 lên 12/60, quãng đường trung bình giảm từ 126,71 m
  xuống 125,61 m và fallback giảm từ 51,73% xuống 49,59%. Sang trái hoàn tất 3/45
  ở cả hai lượt fine-tune, giảm từ 12/45 ở baseline.
- **Tăng tốc:** Tất cả các checkpoint đều đạt 0/25. Targeted giảm fallback trong
  nhóm từ 37,14% xuống 28,97% và tăng quãng đường trung bình từ 138,28 m lên
  140,10 m. Va chạm là 5/75 so với 4/75 của matched.
- Tăng trọng số gấp bốn trong phép thử này chưa cải thiện tỷ lệ hoàn tất của hai
  thao tác mục tiêu. Mỗi seed dùng một lượt fine-tune ngắn và đánh giá ở một mật độ.
  Các cặp môi trường được tái sử dụng qua các seed huấn luyện, nên số cộng gộp
  ở đây là thống kê mô tả.

## Tái lập

Trong PowerShell ở thư mục repo, đặt `$dataset` là thư mục `datasets/v2-pixels`
đã khôi phục, `$exp24Runs` là thư mục mẹ có `seed0`–`seed2` của EXP-24 đã sửa,
`$exp23Runs` là thư mục mẹ tương ứng của EXP-23, và `$output` là đường dẫn đầu ra mới.
Dùng Python trong môi trường của dự án.

```powershell
$env:PYTHONPATH = Join-Path $PWD 'src'
$env:OMP_NUM_THREADS = '1'
$env:OPENBLAS_NUM_THREADS = '1'
$env:MKL_NUM_THREADS = '1'
Remove-Item Env:SDL_VIDEODRIVER -ErrorAction SilentlyContinue
foreach ($seed in 0..2) {
    $initial = "$exp24Runs/seed$seed/best.pt"
    $reference = "$exp23Runs/seed$seed/best.pt"
    $training = "$output/training/seed$seed"
    python scripts/finetune_maneuver_ablation.py --dataset $dataset `
        --initial-checkpoint $initial --output $training
    foreach ($arm in 'baseline', 'matched', 'targeted') {
        $checkpoint = if ($arm -eq 'baseline') { $initial } else { "$training/$arm/final.pt" }
        python scripts/eval_maneuver_ablation.py --dataset $dataset --checkpoint $checkpoint `
            --no-language-checkpoint $reference --seed $seed --output "$output/$arm/seed$seed"
    }
}
python scripts/report_maneuver_ablation.py --eval-dir $output --output "$output/summary.csv"
```

Mỗi lượt ghi config, hash checkpoint và từng episode ở thư mục riêng. Chạy
baseline và hai phương án fine-tune trên cùng một máy để giữ thống nhất backend
render ảnh. Trên Linux có thể dùng `SDL_VIDEODRIVER=offscreen` nếu bản SDL hỗ trợ.
