# Giai đoạn 6 — DAgger

## Vì sao cần thu thập lại

Behavior Cloning (BC) dự đoán waypoint từ các khung quan sát đã được chuyên gia đi qua. Trong vòng lặp đóng, chính sách tự tạo ra quan sát tiếp theo. Một dự đoán khiến xe tiến quá sát xe trước có thể đưa nó tới khoảng cách hiếm gặp trong dữ liệu gốc, khiến sai số ở bước sau tăng thêm.

DAgger thu lại trạng thái mà chính sách gặp trong mô phỏng và hỏi chuyên gia sẽ lái ra sao từ mỗi trạng thái đó. Với cùng trạng thái ở thời điểm `t`, chương trình giữ lịch sử thật tới `t`, rồi cho IDM/MOBIL lái trên bản sao độc lập để tạo 10 waypoint đích. Nếu nhánh chuyên gia va chạm trước khi hoàn tất chân trời, cửa sổ đó bị bỏ khỏi huấn luyện. Chương trình vẫn lưu các khung đã quan sát trong episode sống.

## Trộn lệnh và quản lý dữ liệu

Xác suất để chuyên gia điều khiển tại một bước giảm qua ba vòng, từ 0,5 xuống 0,25 rồi 0,125. Xác suất này điều khiển **hành động được áp dụng**. Chuyên gia vẫn cung cấp lệnh trên các khung xen kẽ mà cấu hình chỉ lấy lệnh một bước để giảm chi phí. Các khung có cả nhãn waypoint hợp lệ và đủ lịch sử mới sinh cửa sổ huấn luyện.

Mỗi vòng thêm 24 episode với dải seed riêng từ 1000 đến 1071. Phiên bản `v1-dagger1`, `v1-dagger2` và `v1-dagger3` lưu từng lô mới dưới `$HWIL_DATA_ROOT/datasets/`. Khi huấn luyện, cửa sổ mới được ghép với train của `v1` và các vòng trước. Thống kê chuẩn hóa được khớp lại trên tập train gộp. Val và test vẫn dùng các episode gốc đã tách, còn vòng lặp đóng dùng dải seed môi trường 100000–100099.

## Đọc kết quả

Kết quả qua các vòng dao động ở cả hai mật độ. Với seed huấn luyện 0, số va chạm trên 100 episode ở mật độ thường và cao lần lượt là 64 và 88 với BC, 16 và 79 ở vòng 1, rồi 71 và 97 ở vòng 2. ADE val giảm từ 0,1323 xuống 0,1269 m giữa hai vòng này, trong khi va chạm tăng ở cả hai mật độ. Trong 166/168 episode va chạm ở vòng 2, xe va chạm gần nhất ở phía trước và lệch ngang dưới 2 m, dấu hiệu thường gặp khi tông đuôi.

Qua ba seed ở vòng 3, tỷ lệ va chạm ở mật độ thường giảm từ 32,33 ± 27,65% xuống 28,33 ± 20,50%. Ở mật độ cao, tỷ lệ tăng từ 68,33 ± 19,50% lên 78,67 ± 21,22%, đồng thời quãng đường trung bình giảm từ 315,86 xuống 287,52 m. Kết quả dense và độ dao động giữa các seed giới hạn kết luận về độ ổn định của chính sách.

Xem [bảng kết quả và đối chiếu từng seed va chạm](../../results/dagger_v1.md). Các nét đứt trên biểu đồ biểu diễn BC. Hai vòng đầu dùng một seed huấn luyện để theo dõi xu hướng. BC và vòng cuối dùng ba seed, và số sau dấu ± là độ lệch chuẩn mẫu qua ba seed đó.

## Câu hỏi phỏng vấn

1. **Vì sao điểm ADE nhỏ chưa bảo đảm lái tốt?** ADE đo trên trạng thái chuyên gia trong tập val hoặc test. Khi chính sách tự lái, sai số có thể đẩy xe sang nhóm trạng thái khác và làm tăng nguy cơ va chạm.
2. **Hệ số beta kiểm soát điều gì?** Beta là xác suất hành động áp dụng đến từ chuyên gia. Việc giảm beta khiến chính sách quyết định nhiều bước hơn, giúp vòng thu thập ghi nhận nhiều tình huống do chính sách tạo ra.
3. **Vì sao lại cần bản sao mô phỏng?** Bản sao cho phép hỏi chuyên gia về 2 giây tương lai từ đúng trạng thái hiện tại trong khi đường đi thật của episode tiếp tục theo hành động đã trộn. Trên đường thực, không thể đưa cả xe chủ và các xe khác về đúng trạng thái ấy để chạy lại hai nhánh.
4. **Làm sao tránh rò rỉ?** Tách theo episode, dùng dải seed riêng cho thu thập và đánh giá, chỉ khớp chuẩn hóa trên train. Đầu vào dừng ở khung hiện tại, còn tương lai chỉ đi vào nhãn.
5. **Chứng cứ nào để kết luận có cải thiện?** Đọc tỷ lệ va chạm và quãng đường trên cùng bộ seed ở từng mật độ, rồi kiểm tra số seed BC va chạm mà DAgger hết va chạm cùng với số va chạm mới. Dùng kết quả vòng cuối qua ba seed để kết luận.
