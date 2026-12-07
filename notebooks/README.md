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
