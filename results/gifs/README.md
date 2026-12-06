# Phát lại các tình huống closed-loop

Mỗi khung hiển thị cửa sổ 80 × 20 m quanh xe chủ thể. Ô xanh lam là xe chủ thể, ô xám là xe lân cận, ô vàng là xe chủ thể đang dùng lệnh dự phòng và ô đỏ đánh dấu va chạm. Đường cam là waypoint được policy dự đoán và được bộ lọc chấp nhận. Dấu × đỏ là waypoint bị từ chối. Đường xanh lá nét đứt là 10 waypoint của Expert IDM/MOBIL trong 2 giây tới, tính trên một bản sao của **cùng trạng thái đầu bước**. Các khung trong đoạn Expert chỉ hiện đường xanh lá.

Vị trí các xe và waypoint ứng với đầu bước. Đồng hồ hiển thị thời điểm cuối bước, cùng tốc độ trước và sau khi xe thực hiện lệnh. Tại bước va chạm, nét đứt đỏ đánh dấu vị trí xe chủ thể ở cuối bước.

## Transformer gặp xe chạy chậm hơn

![Transformer seed 1 va chạm với xe phía trước ở seed môi trường 100000](normal_100000_transformer_seed1.gif)

Ở mật độ thường, Transformer seed huấn luyện 1 tông đuôi xe trước ở bước 15 (3,0 s). Đầu bước đó, hai tâm xe cách nhau 6,03 m theo chiều dọc và ego đang thu hẹp khoảng cách với tốc độ 6,00 m/s (24,33 so với 18,33 m/s). Lệnh gia tốc chỉ khoảng −0,26 m/s². Bộ lọc chấp nhận cả 11 dự đoán trong tập vì các kiểm tra waypoint dựa trên động học của ego và không xét khoảng cách tới xe trước. [Phân tích Phase 5](../../docs/learning/phase-05.md#ba-tình-huống-thất-bại-có-thể-tái-hiện)

## Transformer trôi khỏi tâm làn

![Transformer seed 0 lệch khỏi tâm làn rồi va chạm ở seed môi trường 100005](normal_100005_transformer_seed0.gif)

Ở mật độ thường, Transformer seed huấn luyện 0 va chạm ở bước 131 (26,2 s). Đầu bước cuối, ego lệch khỏi tâm làn 1,85 m. Xe gần nhất ở trước khoảng 5,03 m và lệch ngang 1,85 m. Độ lệch ngang tích lũy đưa ego sát ranh giới làn dù bộ đếm đổi làn vẫn bằng 0 và bộ lọc chấp nhận mọi dự đoán. [Phân tích Phase 5](../../docs/learning/phase-05.md#ba-tình-huống-thất-bại-có-thể-tái-hiện)

## MLP phanh dần đến khi dừng

![MLP seed 1 phanh đến khi dừng ở seed môi trường 100001 mật độ cao](dense_100001_mlp_seed1.gif)

Ở mật độ cao, MLP seed huấn luyện 1 xuống dưới 0,1 m/s ở bước 77 (15,4 s). Cả tập kéo dài 150 bước với 135 lần dùng lệnh dự phòng do waypoint có đoạn lùi (107 lần `BACKWARDS`) hoặc gia tốc vượt ngưỡng (28 lần `INFEASIBLE_ACCEL`). Xe đi được 229,40 m, còn Expert đi được 555,97 m ở cùng seed và mật độ. [Phân tích Phase 5](../../docs/learning/phase-05.md#ba-tình-huống-thất-bại-có-thể-tái-hiện)

## Expert ở cùng seed với ca tông đuôi

![Expert IDM/MOBIL chạy qua đoạn đầu ở seed môi trường 100000](normal_100000_expert.gif)

Expert IDM/MOBIL chạy ở mật độ thường với cùng seed môi trường `100000` và cùng cửa sổ bước 1–15 như ca tông đuôi. Xe chạy đủ 150 bước, đi 664,11 m và không va chạm. [Bảng kết quả Phase 5](../closed_loop_v1.md)

## Tạo lại GIF

Từ thư mục gốc của repo, kích hoạt môi trường Python 3.12 và đặt `HWIL_DATA_ROOT` trỏ đến thư mục chứa các checkpoint Phase 4 trong `runs/<policy>/seed<seed>/best.pt`. Các lệnh dùng `configs/eval_closed_loop.yaml`, chọn cả hai đầu của khoảng bước và ghi 5 khung mỗi giây.

```sh
python scripts/render_episode.py --policy transformer --train-seed 1 --env-seed 100000 --density normal --start-step 1 --end-step 15 --out results/gifs/normal_100000_transformer_seed1.gif
python scripts/render_episode.py --policy transformer --train-seed 0 --env-seed 100005 --density normal --start-step 111 --end-step 131 --out results/gifs/normal_100005_transformer_seed0.gif
python scripts/render_episode.py --policy mlp --train-seed 1 --env-seed 100001 --density dense --start-step 65 --end-step 85 --out results/gifs/dense_100001_mlp_seed1.gif
python scripts/render_episode.py --policy expert --env-seed 100000 --density normal --start-step 1 --end-step 15 --out results/gifs/normal_100000_expert.gif
```
