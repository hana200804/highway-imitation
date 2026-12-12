# Học bắt chước để lái xe trên cao tốc theo chỉ dẫn

[Tóm tắt dự án](docs/portfolio.md) · [Hướng dẫn kỹ thuật](README.vi.md) · [Nhật ký thí nghiệm](docs/EXPERIMENTS.md) · [Đầu vào và đầu ra](docs/io-contract.md)

Xe có thể học cách lái từ các tình huống mẫu và làm theo yêu cầu đổi làn hay điều chỉnh tốc độ đến đâu? Dự án dùng PyTorch để học từ cách lái của mô hình chuyên gia IDM/MOBIL trên đường cao tốc mô phỏng trong `highway-env`.

Cứ 0,2 giây, mô hình dùng năm khung quan sát gần nhất để dự đoán mười điểm trên quỹ đạo trong hai giây tiếp theo. Bộ điều khiển Pure Pursuit tính góc lái, còn PID tính gia tốc. Nếu quỹ đạo không vượt qua bước kiểm tra, hệ thống kích hoạt phanh dự phòng. [Xem sơ đồ xử lý](docs/figures/pipeline.png)

## Cùng một tình huống, hai cách xử lý

![Hai lượt lái xe trong mô phỏng, bên trái có lệnh chuyển làn và bên phải để trống](results/gifs/exp24-lane-left.gif)

**Bên trái**, xe nhận lệnh chuyển sang làn trái và hoàn thành thao tác. **Bên phải**, xe không nhận lệnh và giữ nguyên làn. Cả hai lượt đều không va chạm. Đây là một ví dụ trong thí nghiệm EXP-24, với cùng mô hình và cùng tình huống ban đầu (`100001`).

[Xem video 81 giây và tải trọng số](https://github.com/hana200804/highway-imitation/releases/tag/exp24-demo) · [Xem kết quả trên 100 tình huống](results/language_pixels_v2.md)

## Chạy thử trên Google Colab

- **[Bản v1.0](https://colab.research.google.com/github/hana200804/highway-imitation/blob/v1.0/notebooks/demo_colab.ipynb)** dùng dữ liệu vị trí và vận tốc. Chọn CPU rồi chạy các ô theo thứ tự. Nếu máy chủ trả về lỗi 404 khi tải [gói mô hình](https://github.com/hana200804/highway-imitation/releases/tag/v1.0), chương trình sẽ huấn luyện nhanh một mô hình nhỏ. [Hướng dẫn chạy](notebooks/README.md)
- **[Bản dùng ảnh mô phỏng](https://colab.research.google.com/github/hana200804/highway-imitation/blob/main/notebooks/demo_phase10_colab.ipynb)** so sánh hai lượt chạy cùng tình huống, một lượt có lệnh đúng và một lượt để trống lệnh. Mô hình nhận năm ảnh xám `160 × 64`, tốc độ xe và chỉ dẫn tiếng Anh đã chuẩn hóa theo quy tắc. Chọn CPU rồi chạy bốn ô theo thứ tự. Colab tự tải và kiểm tra tệp trọng số EXP-24. [Hướng dẫn chuẩn bị](docs/demo-phase10.md)

## Ba kết quả chính

| Câu hỏi | Kết quả trong mô phỏng |
| --- | --- |
| Mô hình dự đoán quỹ đạo chính xác đến đâu? | Trên tập kiểm tra v1, sai số vị trí trung bình (ADE) của Transformer dùng năm khung là **0,1332 m**, của MLP dùng một khung là **0,1739 m** và của phương pháp giả định vận tốc không đổi là **0,2199 m**. Hai mô hình học máy được lấy trung bình qua ba lần huấn luyện. Chúng khác nhau cả về kiến trúc lẫn số khung đầu vào. [Bảng sai số](results/open_loop_v1.md) |
| Bổ sung dữ liệu từ các tình huống xe tự lái có giúp giảm va chạm? | So với học bắt chước trực tiếp, sau ba vòng DAgger, tỷ lệ va chạm trung bình giảm từ **32,33% xuống 28,33%** khi mật độ bình thường và tăng từ **68,33% lên 78,67%** khi đường đông. Mỗi lần huấn luyện được đánh giá trên cùng 100 tình huống ở mỗi mật độ. Kết quả dao động lớn giữa ba lần huấn luyện. [Kết quả DAgger](results/dagger_v1.md) |
| Xe có làm theo chỉ dẫn khi quan sát ảnh? | Trong bốn giây sau khi nhận lệnh, mô hình EXP-24 hoàn thành **32/80** thao tác với lệnh đúng, **19/80** với lệnh ngẫu nhiên và **21/80** khi để trống. Ngay cả khi nhận lệnh đúng, xe vẫn thất bại ở cả 20 lượt chuyển làn sang phải và 25 lượt tăng tốc. Phép thử dùng một bộ trọng số duy nhất. [Kết quả EXP-24](results/language_pixels_v2.md) |

## Vì sao cần kiểm tra khi xe tự lái?

![Xe do Transformer điều khiển đâm vào đuôi xe phía trước ở bước 15](results/gifs/normal_100000_transformer_seed1.gif)

Ở bước 15, xe đâm vào đuôi xe phía trước dù quỹ đạo đã vượt qua bộ lọc. Bộ lọc chỉ kiểm tra khả năng chuyển động của chính xe đang điều khiển. Để đánh giá nguy cơ va chạm, cần xét cả chuyển động của các xe xung quanh. [Xem lại các tình huống khác](results/gifs/README.md)

## Chạy trên máy cá nhân

Cài Python 3.12 và `uv`. Trên Linux, chạy các lệnh sau.

```bash
git clone https://github.com/hana200804/highway-imitation.git
cd highway-imitation
uv venv --python 3.12
uv pip install --python .venv/bin/python -r requirements.txt -e ".[dev]"
.venv/bin/python -m pytest -q
```

Trên Windows, thay cả hai đường dẫn tới Python bằng `.\.venv\Scripts\python.exe` trong PowerShell. Dữ liệu và trọng số nằm trong thư mục `HWIL_DATA_ROOT`, mặc định là `./data`. [Các lệnh huấn luyện và đánh giá trên Linux và Windows](README.vi.md#tái-lập-trên-linux-và-windows)
