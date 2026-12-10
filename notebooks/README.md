# Demo Google Colab trên CPU

[![Mở trong Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/hana200804/highway-imitation/blob/v1.0/notebooks/demo_colab.ipynb)

Chọn phần cứng **CPU** rồi chạy các ô từ trên xuống. Notebook tải mã nguồn theo `TAG` và tạo môi trường Python 3.12 riêng. Có thể giữ runtime mặc định của Colab. [Phiên bản runtime Colab](https://research.google.com/colaboratory/runtime-version-faq.html)

- Notebook mặc định dùng `TAG = "v1.0"` cùng gói `release.tar.gz` của bản phát hành. Đặt `TAG = "main"` để chạy thử từ nhánh phát triển. Nếu GitHub trả 404 khi tải gói, notebook chuyển sang huấn luyện nhanh. Đặt `USE_RELEASE = False` để chạy thẳng đường huấn luyện.
- Đường huấn luyện thu 12 episode IDM/MOBIL, chia train/val/test theo episode và huấn luyện MLP tối đa tám epoch. Mỗi lượt dùng một thư mục dữ liệu trống. Notebook tạo thư mục tạm khi `HWIL_DATA_ROOT` chưa được đặt.
- Demo hiển thị waypoint dự đoán và waypoint chuyên gia trong hệ tọa độ xe chủ, quyết định SafetyLayer và lệnh phanh cho dữ liệu quá cũ. Sau đó notebook chạy một episode closed-loop riêng và in số lượt dự phòng, số lượt từ chối theo từng mã lý do, va chạm, quãng đường, tốc độ và jerk. Với gói ngôn ngữ, demo còn kiểm tra lệnh bằng `InstructionValidator`.

## Chạy lại cục bộ

Dùng kernel Python từ `.venv` đã cài các phụ thuộc của dự án. Trỏ `HWIL_DEMO_REPO` đến checkout chứa notebook, đặt `HWIL_DEMO_USE_RELEASE=0` và để notebook tạo thư mục dữ liệu tạm hoặc cấp một `HWIL_DATA_ROOT` mới.

Lượt kiểm tra trên Windows với Intel Core i5-11400H, một luồng CPU và môi trường đã cài sẵn chạy toàn bộ các ô trong **40,81 giây**. Thời gian này gồm thu dữ liệu, chia tập, huấn luyện, xuất gói, vẽ biểu đồ và chạy closed-loop. Lượt kiểm tra riêng gồm clone từ checkout cục bộ và cài phụ thuộc vào môi trường Python mới mất **127,29 giây**. Khi chạy Colab lần đầu, thời gian còn phụ thuộc vào mạng và tài nguyên của runtime.

SafetyLayer chấp nhận cửa sổ ở khung 22 của `episode_000001`. Với đồng hồ muộn, cùng cửa sổ trả `STALE_OBSERVATION`. Hai lượt thử ban đầu dùng giao thông dày hơn đều từ chối mọi cửa sổ test. Cấu hình demo sau đó giảm số xe nền và tăng thời lượng episode cùng số lượt cập nhật mô hình.

Mô hình chạy nhanh chỉ được huấn luyện trong vòng vài phút để minh họa quy trình. Trong episode closed-loop seed 100000, SafetyLayer từ chối cả 46 dự đoán đã kiểm tra và xe dùng lệnh phanh dự phòng. Xe đi 165,97 m và không va chạm. Mặc định notebook dùng `USE_RELEASE = True` và `TAG = "v1.0"`, tải gói phát hành chính thức và bỏ qua bước huấn luyện. Lượt chạy trên Colab ngày 2026-12-07 theo đường này mất 35,54 giây. Trong episode closed-loop seed 100000, xe không va chạm, đi 244,91 m và SafetyLayer không từ chối lần nào trong 46 lần kiểm tra.

## Biến thể Phase 10 — Pixel CNN có tốc độ ego và chỉ dẫn ngôn ngữ (EXP-24)

Notebook [`demo_phase10_colab.ipynb`](demo_phase10_colab.ipynb) (gọi [`demo_phase10.py`](demo_phase10.py)) là biến thể riêng cho checkpoint **EXP-24** của Phase 10, giữ nguyên demo v1.0 ở trên:

- Đồng bộ mã nguồn theo `REPO_REF` (mặc định `"main"`, ghi đè qua `HWIL_DEMO_REF`, luôn `git fetch` trước khi checkout), cài môi trường Python 3.12 theo [`docs/colab-phase10.md`](../docs/colab-phase10.md) và đặt `SDL_VIDEODRIVER=offscreen` trên Linux (để trống trên Windows theo [`docs/pixel-observation.md`](../docs/pixel-observation.md)).
- Đọc trực tiếp tệp checkpoint `best.pt` từ đường dẫn Google Drive dưới `MyDrive/hwil-phase10-backup` (cấu hình ở ô đầu tiên, không tải checkpoint từ URL ngoài).
- Chạy **cùng một seed kịch bản hai lần** (`mode="correct"` so với `mode="empty"`) qua `hwil.maneuver_diagnostics.trace_language_episode` và vẽ khung phát lại qua `hwil.replay_plot.render_snapshot_rgb`, rồi hiển thị song song GIF phát lại, waypoint dự đoán trong hệ tọa độ ego, lý do fallback của `SafetyLayer` theo từng bước và kết quả cuối (hoàn tất thao tác hay không, va chạm).
- Demo chỉ minh họa một kịch bản đơn lẻ, không thay thế số liệu chuẩn trong [`results/language_pixels_v2.md`](../results/language_pixels_v2.md); khả năng hiểu các cách diễn đạt đồng nghĩa đến từ bộ phân tích dựa trên luật (`word-canonical-v1`). Xem hướng dẫn chi tiết và giới hạn tại [`docs/demo-phase10.md`](../docs/demo-phase10.md).
