## Mục tiêu

<!-- Nêu ngắn gọn PR này giải quyết giai đoạn / tác vụ nào trong lộ trình 8 phase. -->

## Thay đổi

<!-- Liệt kê các module, script, config, bài test hoặc tài liệu được thêm mới / chỉnh sửa. -->
- 

## Tại sao

<!-- Giải thích lý do lựa chọn thiết kế, kiến trúc hoặc cách xử lý kỹ thuật (đặc biệt với các đánh đổi không hiển nhiên). -->

## Kết quả (số thật)

<!-- Dán số liệu thực tế từ lần chạy trên máy (open-loop ADE/FDE, closed-loop metrics, độ trễ CPU, thời gian chạy thực tế...). Nếu PR chỉ thiết lập hạ tầng hoặc tài liệu, ghi rõ đầu ra của bộ kiểm thử/linter; tuyệt đối không điền số giả định. -->

## Cách kiểm tra

<!-- Các câu lệnh CLI cụ thể để người review tự chạy lại và kiểm chứng PR này. -->
```bash
ruff check .
pytest -q
```

## Checklist

- [ ] **Tests xanh:** `pytest -q` vượt qua toàn bộ bài kiểm thử hiện có và bài kiểm thử mới cho phần thay đổi.
- [ ] **Ruff sạch:** `ruff check .` không còn lỗi hay cảnh báo.
- [ ] **Không leakage:** Chia tập theo `episode` (không chia theo `frame`), thống kê chuẩn hóa chỉ khớp trên tập `train`, đầu vào mô hình không chứa thông tin tương lai.
- [ ] **Config lưu kèm checkpoint:** Mọi siêu tham số nằm trong tệp YAML; nếu PR sinh mô hình/kết quả thì `checkpoint` đã lưu kèm cấu hình, thống kê chuẩn hóa, phiên bản dữ liệu và `git commit hash`.
- [ ] **Docs cập nhật:** Đã cập nhật `README.md`, `docs/EXPERIMENTS.md` hoặc ghi chú học tập trong `docs/learning/` (bằng tiếng Việt) tương ứng với thay đổi.
