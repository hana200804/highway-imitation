# Mục dự án trong CV

**Học bắt chước để lái xe trên cao tốc theo chỉ dẫn trong mô phỏng**

Python · PyTorch · HighwayEnv · Google Colab

[Mã nguồn](https://github.com/hana200804/highway-imitation) · [Chạy thử trên CPU](https://colab.research.google.com/github/hana200804/highway-imitation/blob/v1.0/notebooks/demo_colab.ipynb) · [Bản phát hành v1.0](https://github.com/hana200804/highway-imitation/releases/tag/v1.0)

- Xây dựng quy trình học bắt chước bằng PyTorch từ dữ liệu lái xe của IDM/MOBIL. Chia dữ liệu theo từng lượt mô phỏng, chỉ dùng tập huấn luyện để tính tham số chuẩn hóa và kiểm thử rò rỉ thông tin tương lai.
- Huấn luyện Transformer nhân quả trên năm khung quan sát. Sai số vị trí trung bình trên tập kiểm tra đạt 0,1332 m qua ba lần huấn luyện, so với 0,2199 m khi giả định vận tốc không đổi.
- So sánh học bắt chước trực tiếp với DAgger trên cùng 100 tình huống ở mỗi mật độ giao thông cho từng lần huấn luyện. Sau ba vòng DAgger, tỷ lệ va chạm trung bình qua ba lần huấn luyện giảm từ 32,33% xuống 28,33% khi mật độ bình thường và tăng từ 68,33% lên 78,67% khi đường đông.
- Huấn luyện mạng tích chập trên ảnh xám mô phỏng, tốc độ xe và chỉ dẫn chuẩn hóa theo quy tắc. Với cùng một bộ trọng số và thời hạn bốn giây, xe hoàn thành 32/80 thao tác với lệnh đúng, 19/80 với lệnh ngẫu nhiên và 21/80 khi để trống lệnh.
- Đóng gói mô hình chạy trên CPU cùng cấu hình, thống kê chuẩn hóa và bộ tách từ cho phiên bản có chỉ dẫn. Kiểm thử việc từ chối dữ liệu quá cũ và chuyển quỹ đạo thành lệnh lái. Với Transformer học bắt chước trực tiếp ở độ chính xác FP32, 95% lượt dự đoán và tạo lệnh mất tối đa 1,982 mili giây khi xử lý từng mẫu trên một luồng Intel Core i5-11400H.
