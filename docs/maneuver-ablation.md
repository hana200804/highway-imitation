# EXP-25 — Đánh giá lại hai thao tác yếu của EXP-24

## Mục tiêu

EXP-24 chạy đúng lệnh đạt 0/20 lượt sang phải và 0/25 lượt tăng tốc với checkpoint
seed 0. Tập train gốc có 1.726 cửa sổ sang phải và 1.960 cửa sổ tăng tốc trên tổng số
95.200 cửa sổ. Thử nghiệm này kiểm tra liệu tăng tỷ trọng của hai lớp đó khi fine-tune
có cải thiện hành vi closed-loop hay không. [Kết quả EXP-24](../results/language_pixels_v2.md) ·
[Chẩn đoán và replay từng bước](exp24-maneuver-diagnostics.md)

## Thiết kế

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

## Kết quả

### Phạm vi tốc độ cho lệnh tăng tốc

Đọc tốc độ ego ở mốc `t` của từng cửa sổ có nhãn `SPEED_UP` từ dữ liệu gốc.

| Tập | Cửa sổ | Tốc độ trung vị (m/s) | Tốc độ cao nhất (m/s) | Từ 24 m/s trở lên |
|---|---:|---:|---:|---:|
| Train | 1.960 | 20,23 | 22,78 | 0 |
| Val | 387 | 20,29 | 22,60 | 0 |
| Test | 395 | 20,24 | 22,59 | 0 |

Trong closed-loop, lệnh tăng tốc đến ở 25 m/s. Phép đo open-loop của EXP-24 chấm
trên các cửa sổ tăng tốc ở dải tốc độ thấp hơn. Tăng trọng số có thể đổi tần suất
nhìn thấy các cửa sổ đó, còn dải tốc độ vốn có của dữ liệu giữ nguyên.

### Kết quả closed-loop trên ba seed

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
  xuống 125,62 m và fallback giảm từ 51,73% xuống 49,59%. Sang trái hoàn tất 3/45
  ở cả hai lượt fine-tune, giảm từ 12/45 ở baseline.
- **Tăng tốc:** Tất cả các checkpoint đều đạt 0/25. Targeted giảm fallback trong
  nhóm từ 37,14% xuống 28,97% và tăng quãng đường trung bình từ 138,28 m lên
  140,10 m. Va chạm là 5/75 so với 4/75 của matched.

## Kết luận

Tăng trọng số gấp bốn trong phép thử này cho kết quả âm tính và chưa cải thiện tỷ
lệ hoàn tất của hai thao tác mục tiêu (`LANE_RIGHT` giữ nguyên 28/60 với 5 thắng /
5 thua; `SPEED_UP` giữ 0/75; va chạm toàn bộ tăng từ 21/300 lên 25/300). Dữ liệu
cho thấy toàn bộ 1.960 cửa sổ train `SPEED_UP` có tốc độ đầu không quá 22,78 m/s
(0 cửa sổ ≥ 24 m/s) trong khi đánh giá phát lệnh ở 25 m/s. Mỗi seed dùng một lượt
fine-tune ngắn và đánh giá ở một mật độ; các cặp môi trường được tái sử dụng qua
các seed huấn luyện, nên số cộng gộp ở đây là thống kê mô tả.

## Tái lập

### Nguồn gốc lượt chạy EXP-25

EXP-25 chạy trên CPU của máy Windows cục bộ, với trình điều khiển SDL `windows`
khi đánh giá. Các thí nghiệm tiếp theo từ EXP-26 chạy trên Colab. Lượt EXP-25 gốc
không ghi thời gian thực tính bằng giây cho fine-tune, đánh giá hoặc tổng hợp.

Commit mã nguồn của ablation là `e765c48b37d12b2c9622642cd42ef5c2198213d1`,
trên commit nền `a752093deb1ec9fb250f91ba6f12e858e3b97af8`. Một số lượt đánh giá
chạy sau commit cập nhật tài liệu `33ff8c2ddbc2ea180e63698fd8cc5a36ce08a565`.
Các tệp `config.yaml` lưu cùng từng lượt ghi nhận commit và trạng thái cây làm
việc như sau.

| Seed | Fine-tune matched và targeted | Đánh giá baseline | Đánh giá matched và targeted |
|---:|---|---|---|
| 0 | `e765c48` | `a752093` (có thay đổi chưa commit) | `e765c48` |
| 1 | `e765c48` | `e765c48` (có thay đổi chưa commit) | `33ff8c2` |
| 2 | `e765c48` (có thay đổi chưa commit) | `33ff8c2` | `33ff8c2` |

Kết quả ba seed được đưa vào repo ở commit `c3449b71154114c4423fcc494f20a54b3c7c1c68`.
SHA-256 bên dưới được tính trực tiếp từ các tệp checkpoint trên ổ `D:`
và khớp với config đã lưu của từng lượt đánh giá.

| Seed | Checkpoint | SHA-256 |
|---:|---|---|
| 0 | Baseline EXP-24 | `b70db50e623297b45e72360906625cbdba1facc97e4214ecfd5309f759b928f5` |
| 0 | Matched | `b5198007ad0228b037aefddb5b2d7dcf42ae91be64e1fd7d96bdc3f943ba2861` |
| 0 | Targeted | `a5656f6c0a4948319823c28bddb6fc75e5a50d1d5bb7bf473472f830faaa74a6` |
| 0 | Tham chiếu EXP-23 | `44e129585f9d1f1f9464bed3b094486cd58b7a4a88651c1950871e2e8427bad4` |
| 1 | Baseline EXP-24 | `a23038786b7e700240daf6d51a1e4e50e3626ea4b0562387ab8ba1ee674ae0a8` |
| 1 | Matched | `d4af42cb8c25a79356994bb504f93f5d1522954de9ba70496e2baa8b1d63eb15` |
| 1 | Targeted | `492800b42b610c747f377aa399bd8f78d340d83e33cafab5d4dcd40f9ab68312` |
| 1 | Tham chiếu EXP-23 | `78903f887bb821ac974ad590056763a558a39cc918723db1537455865dccf673` |
| 2 | Baseline EXP-24 | `8810b10e587bea1adcaab822ce511d9be4f67fc5e732a16caa44e53fe395204a` |
| 2 | Matched | `605a1632eb4a85d1bd90ea38cdb88bfaa20209a42d65a9a7226ab1bbe7cd861a` |
| 2 | Targeted | `5f00d0506687d3f145501c21c5822bbfc317df7258feb1a6747ff797f0de05ff` |
| 2 | Tham chiếu EXP-23 | `4f9603b47a4eaec17b76fa05908fb698cbf25557d2e56a2e530974fa9bd0aae0` |

### Các lệnh PowerShell đã chạy

Các lệnh dưới đây được nhóm theo seed và dùng biến cho đường dẫn cục bộ.
`$dataset` trỏ đến bộ dữ liệu `v2-pixels` đã khôi phục, `$exp24Runs` và
`$exp23Runs` trỏ đến các thư mục mẹ có `seed0`–`seed2` của từng thí nghiệm, còn
`$output` trỏ đến thư mục đầu ra. Các lệnh chạy từ thư mục repo bằng Python của
môi trường dự án.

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
