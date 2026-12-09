# Phase 7 — Điều khiển theo chỉ dẫn ngôn ngữ

## Từ câu tiếng Anh tới waypoint

Chính sách nhận năm khung trạng thái động học của xe chủ và tối đa tám xe lân cận. Người dùng hoặc chương trình thử nghiệm cung cấp một câu như “Move one lane left”. Mô hình dự đoán mười waypoint trong hệ tọa độ của xe chủ ở thời điểm hiện tại. Bộ điều khiển chuyển các waypoint đã qua kiểm tra an toàn thành lệnh ga và lái.

```mermaid
flowchart LR
    A["Câu tiếng Anh"] --> B["Tokenizer từ"]
    B --> C["Embedding từ và vị trí"]
    D["5 khung trạng thái"] --> E["Embedding trạng thái"]
    C --> F["Transformer nhân quả"]
    E --> F
    F --> G["10 waypoint"]
    G --> H["Tầng an toàn và bộ điều khiển"]
```

`WordTokenizer` chuyển chữ thường, tách từ và tra từ vựng xây từ các câu train. Từ lạ thành `[UNK]` với ID 1. Câu ngắn được đệm bằng `[PAD]` với ID 0 đến độ dài 12. Mỗi mẫu có mặt nạ cho biết từ nào thực sự xuất hiện. Transformer đặt các embedding từ trước các embedding khung. Mặt nạ nhân quả cho phép mỗi khung đọc từ trước nó, khung hiện tại và các khung đã qua. Chỉ số vị trí của khung vẫn giữ nguyên khi có prefix. Vector của khung cuối đi vào lớp dự đoán waypoint.

Trước khi tính attention, mô hình bỏ các cột đệm ở cuối mà mọi mẫu trong batch đều che. Các từ thật và vị trí của chúng được giữ nguyên. Batch prefix rỗng đi thẳng vào bộ mã hóa khung.

Đây là chính sách lái có điều kiện ngôn ngữ. Đầu vào cảm nhận là các số biểu diễn trạng thái trong bộ mô phỏng. Hệ VLA còn cần đầu vào thị giác như ảnh camera. Khi tắt tùy chọn ngôn ngữ, Transformer dùng đúng đường xử lý và trọng số Phase 4 cho cùng cấu hình và seed khởi tạo.

## Tạo nhãn và xử lý mất cân bằng

Lệnh gốc được suy ra từ tương lai của quỹ đạo chuyên gia IDM/MOBIL. Nếu xe đổi làn trong mười khung mục tiêu, lần đổi đầu quyết định nhãn trái hoặc phải. Nếu giữ làn, chênh lệch tốc độ đầu và cuối quyết định nhãn tăng tốc, giảm tốc hoặc giữ làn. Tương lai chỉ tạo nhãn và mục tiêu ở phía giám sát. Khi chạy, câu lệnh đến từ bên ngoài.

Train có 23.441 cửa sổ giữ làn trên 25.160 cửa sổ, tương đương 93,17%. Nếu lấy mẫu đều theo cửa sổ, các thao tác hiếm đóng góp ít tín hiệu huấn luyện. Mỗi cửa sổ của lớp có \(n\) mẫu nhận trọng số \(1/\sqrt{n}\). Tổng khối lượng lấy mẫu của lớp đó tỷ lệ với \(\sqrt{n}\). Các epoch vẫn có cùng số lượt lấy mẫu và có thể lặp lại cửa sổ. Val và test dùng toàn bộ cửa sổ theo phân bố gốc. Câu train được chọn lại theo seed và epoch. Val dùng câu cố định từ nhóm train. Test giữ riêng hai cách diễn đạt cho mỗi lớp, với từ vựng quen thuộc.

## Kiểm tra lệnh và đo tuân thủ

Bộ kiểm tra phân tích câu và đối chiếu trạng thái ngay trước lần suy luận đầu tiên. Nó từ chối lệnh rỗng, câu có quá nhiều từ ngoài từ vựng hoặc câu không khớp quy tắc. Nó từ chối trạng thái có giá trị phi hữu hạn. Các điều kiện khác gồm yêu cầu vào làn không tồn tại, vào làn có xe trong phạm vi dọc 10 m, tăng tốc ở giới hạn hoặc giảm tốc dưới ngưỡng cho phép. Khi từ chối, hệ thống ghi lý do và đưa câu giữ làn vào mô hình.

Trong thử nghiệm ghép cặp, cả bốn chế độ nhận cùng lệnh yêu cầu và dùng cùng seed môi trường. Bộ chấm quan sát hướng của lần đổi làn đầu tiên, thay đổi tốc độ ít nhất 1 m/s theo hướng yêu cầu hoặc việc giữ nguyên làn trong cả cửa sổ 2 s. Tỷ lệ tuân thủ chia số lệnh đạt cho số lệnh đã chấp nhận. Tỷ lệ va chạm dùng toàn bộ episode tối đa 6 s. Các tình huống thử từ chối chạy riêng để kiểm tra mã lý do và lệnh dự phòng.

## Đọc thí nghiệm ablation

Ở open-loop *oracle-conditioned*, lệnh đúng được suy ra từ tương lai chuyên gia. Lệnh đúng và lệnh khác ngẫu nhiên được đánh giá trên cùng waypoint chuyên gia. Prefix rỗng kiểm tra ảnh hưởng của việc bỏ thông tin từ khỏi checkpoint ngôn ngữ. Transformer Phase 4 là đối chứng được huấn luyện riêng trên cùng dữ liệu v1. Trong closed-loop, mọi chế độ đều được chấm theo lệnh được yêu cầu ban đầu. ADE/FDE thấp trên quỹ đạo đã thu thập và khả năng làm theo lệnh khi tự lái trả lời hai câu hỏi thực nghiệm khác nhau.

Trên 414 cửa sổ test có thao tác, ADE trung bình theo ba seed là 0,5921 m với lệnh đúng, 1,5791 m với lệnh khác ngẫu nhiên, 1,0721 m với prefix rỗng và 1,0650 m với đối chứng Phase 4. Trên toàn bộ 5.304 cửa sổ, ADE của lệnh đúng là 0,1388 m và của Phase 4 là 0,1332 m. Mức cải thiện tập trung ở các thao tác hiếm.

Phase 7B giữ nguyên các checkpoint huấn luyện trên quỹ đạo chuyên gia `v1`. So với Behavior Cloning, vòng DAgger cuối ở Phase 6 giảm tỷ lệ va chạm 4,00 điểm phần trăm ở mật độ thường và tăng 10,33 điểm phần trăm ở mật độ cao. Nhóm giữ dữ liệu `v1` vì DAgger chưa đạt mục tiêu giảm va chạm tại mật độ cao. [Kết quả DAgger](../../results/dagger_v1.md)

Trong closed-loop, lệnh đúng đạt 32/100 lượt, gồm 20/20 giữ làn và 12/80 thao tác. Lệnh ngẫu nhiên đạt 31/100 và cũng đạt 12/80 thao tác. Lệnh đúng thực hiện được 4/15 lượt sang trái và 8/20 lượt giảm tốc. Cả bốn chế độ đạt 0 lượt sang phải và 0 lượt tăng tốc trong 2 s. Mô hình dùng thông tin lệnh rõ rệt trong dự đoán offline, còn mức tuân thủ khi tự lái cần được kiểm chứng trên nhiều checkpoint và kịch bản hơn.

Lượt bổ sung EXP-18 cho phép tới 60 epoch vì hai seed ở lượt chính chọn epoch cuối 30/30. Early stopping dừng ở 28 / 42 / 36 epoch, ADE thao tác với lệnh đúng gần như không đổi (0,5894 so với 0,5921 m), và closed-loop đạt 18/80 thao tác với lệnh đúng so với 16/80 với lệnh ngẫu nhiên. Huấn luyện lâu hơn không giải quyết khoảng cách giữa open-loop và closed-loop. [Bảng so sánh](../../results/language_v1_e60.md)

Lượt EXP-19 giữ checkpoint cũ nhưng nới cửa sổ phản hồi từ 2 s lên 4 s. Lệnh đúng đạt 33/80 thao tác so với 13/80 của lệnh ngẫu nhiên và 4/80 của prefix rỗng (McNemar p = 1,9 × 10⁻⁶). Khoảng cách open-loop/closed-loop ở EXP-13 chủ yếu do cửa sổ đánh giá quá ngắn, không phải do mô hình bỏ qua chỉ dẫn. Sang phải và tăng tốc vẫn yếu. [Bảng so sánh](../../results/language_v1_r4.md)

## Năm câu hỏi phỏng vấn

1. **Từ câu tiếng Anh tới mô hình đi qua những bước nào?** Tách từ, tra ID, đệm tối đa 12 vị trí, gắn mặt nạ và tạo embedding từ kèm vị trí. Prefix chỉ được đọc cùng các khung hợp lệ theo mặt nạ nhân quả.
2. **Vì sao pipeline này thuộc chính sách có điều kiện ngôn ngữ?** Nó dùng 5 khung động học có cấu trúc và dự đoán 10 waypoint. Khả năng xử lý ảnh camera hay LiDAR nằm ngoài dữ liệu và kiến trúc đã chạy.
3. **Vì sao cần lấy mẫu theo lớp?** 23.441 trong 25.160 cửa sổ train là `KEEP_LANE`. Trọng số nghịch đảo căn bậc hai tăng tần suất gặp thao tác hiếm, đồng thời giữ phân bố test thực tế.
4. **Hệ thống xử lý lệnh không khả thi ra sao?** Kiểm tra điều kiện trước suy luận, ghi mã lý do, rồi đưa `KEEP_LANE` vào mô hình. Cả 5/5 tình huống thử trong HighwayEnv đều ghi đúng mã từ chối và dùng câu giữ làn.
5. **Kết quả nào cho thấy mô hình dùng chỉ dẫn, và giới hạn là gì?** Trên 414 cửa sổ thao tác test, ADE của lệnh đúng là 0,5921 m và của lệnh ngẫu nhiên là 1,5791 m. Closed-loop chấm thao tác từ lệnh cấp bên ngoài và cả hai chế độ cùng đạt 12/80. Các kết quả đo hai khả năng khác nhau của chính sách.

[Bảng và hình kết quả](../../results/language_v1.md) · [Cấu hình và các lệnh tái lập](../language.md)
