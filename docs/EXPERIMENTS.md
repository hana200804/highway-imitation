# Nhật ký thí nghiệm (`EXPERIMENTS.md`)

Tài liệu này ghi nhận toàn bộ các lần chạy thực nghiệm trong dự án `highway-imitation` từ giai đoạn tạo dữ liệu, huấn luyện mô hình **Behavior Cloning** (`MLP`, `Causal Transformer`), đánh giá **closed-loop**, vòng lặp **DAgger**, điều kiện hóa ngôn ngữ cho tới tối ưu độ trễ suy luận.

## Nguyên tắc ghi chép

1. **Chỉ ghi số liệu thực tế:** Mọi con số (`ADE`, `FDE`, tỷ lệ va chạm, quãng đường, `jerk`, thời gian chạy trên CPU, độ trễ `p50`/`p95`...) phải xuất phát từ lần chạy thật. Tuyệt đối không ước lượng, không làm tròn đẹp và không điền số giả định.
2. **Đủ thông tin để tái lập 100%:** Mỗi mục bắt buộc chỉ rõ đường dẫn tệp cấu hình `configs/*.yaml` (kèm mã `git commit` tương ứng), phiên bản tập dữ liệu trong `$HWIL_DATA_ROOT`, các `seed` đã dùng và câu lệnh CLI chính xác.
3. **Giữ lại toàn bộ thí nghiệm thất bại:** Các giả thuyết bị bác bỏ, mô hình không hội tụ, siêu tham số làm giảm chất lượng closed-loop hoặc gây tăng tỷ lệ va chạm **vẫn phải được giữ nguyên trong nhật ký** kèm phân tích nguyên nhân. Kết quả âm tính là bằng chứng kỹ thuật quan trọng giúp tránh lặp lại sai lầm và giải thích lý do lựa chọn thiết kế cuối cùng.

## Định dạng chuẩn cho mỗi thí nghiệm

Khi thêm một thí nghiệm mới vào phần **Nhật ký chi tiết** bên dưới, sao chép mẫu sau và điền đầy đủ các trường:

````markdown
### EXP-XX — <Tên ngắn gọn của thí nghiệm>

| Trường | Nội dung |
|---|---|
| **Ngày** | YYYY-MM-DD |
| **Giả thuyết** | Thay đổi X sẽ giúp cải thiện Y vì lý do Z |
| **Config** | `configs/<ten_config>.yaml` (commit `<short_sha>`, seeds: `...`) |
| **Phiên bản dữ liệu** | `<ví dụ: v1 / v1-dagger1>` |
| **Lệnh chạy** | `uv run python scripts/<script>.py --config configs/<ten_config>.yaml` |
| **Kết quả** | Số liệu thực tế (`mean ± std` nếu chạy nhiều seed) và thời gian chạy thực trên CPU |
| **Kết luận** | Giả thuyết đúng / sai / một phần; nguyên nhân và quyết định cho bước tiếp theo |
````

## Bảng tổng hợp các lần chạy

| Mã | Ngày | Giả thuyết | Config | Phiên bản dữ liệu | Lệnh chạy | Kết quả | Kết luận |
|---|---|---|---|---|---|---|---|

*Chưa có thí nghiệm nào được ghi nhận ở Phase 1 (thiết lập nền tảng). Các bản ghi thực tế sẽ bắt đầu được bổ sung từ Phase 2.*

## Nhật ký chi tiết

*(Các mục `EXP-01`, `EXP-02`, ... sẽ được nối tiếp theo trình tự thời gian tại đây khi chạy thực nghiệm thực tế.)*
