# Đánh giá lại hai thao tác yếu của EXP-24

EXP-24 chạy đúng lệnh đạt 0/20 lượt sang phải và 0/25 lượt tăng tốc với checkpoint
seed 0. Tập train gốc có 1.726 cửa sổ sang phải và 1.960 cửa sổ tăng tốc trên tổng số
95.200 cửa sổ. Thử nghiệm này kiểm tra liệu tăng tỷ trọng của hai lớp đó khi fine-tune
có cải thiện hành vi closed-loop hay không. [Kết quả EXP-24](../results/language_pixels_v2.md)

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
