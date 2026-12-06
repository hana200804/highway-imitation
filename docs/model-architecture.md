# Kiến trúc dự đoán điểm đường đi

Mỗi mẫu gồm 5 khung quan sát, từ cũ nhất đến khung hiện tại. Mỗi khung chứa 6 đặc trưng của xe chủ, tối đa 8 xe lân cận với cùng 6 đặc trưng, và mặt nạ đánh dấu các xe thực sự xuất hiện. Vị trí, hướng và vận tốc trong cả 5 khung đều được biểu diễn trong hệ tọa độ của xe chủ tại khung hiện tại.

Cả hai mô hình dự đoán 10 điểm `(x, y)` đã chuẩn hóa, cách nhau 0,2 giây. Vòng huấn luyện tính mất mát L1 trên tọa độ đã chuẩn hóa, sau đó hoàn nguyên tọa độ khi tính ADE và FDE theo mét trên tập xác thực.

```mermaid
flowchart TB
    subgraph MLP[MLP cơ sở]
        M0["Khung hiện tại<br/>Xe chủ và mặt nạ xe lân cận"]
        M1["Lấy trung bình các xe lân cận hợp lệ<br/>Ghép với 6 đặc trưng xe chủ"]
        M2["MLP 12 → 128 → 128 → 20<br/>ReLU sau mỗi lớp ẩn"]
        M3["10 điểm đường đi × 2 tọa độ"]
        M0 --> M1 --> M2 --> M3
    end

    subgraph Transformer[Transformer nhân quả]
        T0["5 khung quan sát<br/>Xe chủ và mặt nạ xe lân cận"]
        T1["MLP dùng chung cho từng xe lân cận 6 → 32 → 32<br/>Lấy cực đại theo từng đặc trưng trên các xe hợp lệ"]
        T2["Ghép với 6 đặc trưng xe chủ<br/>Chiếu 38 → 64 và cộng vector thời gian đã học"]
        T3["2 lớp Transformer Encoder, mỗi lớp 4 đầu chú ý<br/>Mặt nạ nhân quả trên chuỗi khung"]
        T4["Chọn token của khung cuối<br/>Chiếu 64 → 20"]
        T5["10 điểm đường đi × 2 tọa độ"]
        T0 --> T1 --> T2 --> T3 --> T4 --> T5
    end
```

MLP chỉ nhận dữ liệu của khung hiện tại. Khi một khung không có xe lân cận hợp lệ, cả hai mô hình dùng vector tổng hợp bằng 0 cho khung đó.

Trong Transformer, token tại vị trí `i` chỉ có thể chú ý đến vị trí `j ≤ i`. Hàm `encode_history` nhận được một tiền tố gồm các vector đã nhúng cho giai đoạn bổ sung chỉ dẫn. Token của mỗi khung giữ nguyên chỉ số thời gian khi có tiền tố. Mặt nạ tiền tố loại các token đệm khỏi các vị trí khóa mà token hợp lệ có thể chú ý đến.

## Số tham số có thể huấn luyện

Số liệu được đếm từ các tensor có `requires_grad=True` của mô hình do `build_model` tạo từ cấu hình mặc định.

| Mô hình | Thành phần | Số tham số |
| --- | --- | ---: |
| `MLPPolicy` | Hai lớp ẩn và lớp đầu ra | 20.756 |
| `CausalTransformerPolicy` | MLP mã hóa xe lân cận | 1.280 |
| | Phép chiếu đặc trưng từng khung | 2.496 |
| | Vector thời gian đã học | 320 |
| | Hai lớp Transformer Encoder | 66.944 |
| | Lớp đầu ra | 1.300 |
| | **Tổng Transformer** | **72.340** |
