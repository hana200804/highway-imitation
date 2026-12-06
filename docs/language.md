# Chỉ dẫn ngôn ngữ cho chính sách lái xe

Mục tiêu là dự đoán các điểm đường đi dựa trên lịch sử trạng thái xe và một chỉ dẫn tiếng Anh. Đây là chính sách có điều kiện theo ngôn ngữ, dùng đặc trưng dạng số của xe chủ và xe lân cận. Một hệ VLA đầy đủ còn cần đầu vào thị giác. Phase 7A tạo nhãn, bộ tách từ và bộ kiểm tra chỉ dẫn. Việc đưa token vào Transformer và đo mức tuân thủ chỉ dẫn thuộc Phase 7B.

## Tập chỉ dẫn

| Nhãn | Ý nghĩa | Ví dụ tiếng Anh |
|---|---|---|
| `KEEP_LANE` | Giữ làn hiện tại. | Keep your lane |
| `LANE_LEFT` | Chuyển sang làn liền kề bên trái. | Move one lane left |
| `LANE_RIGHT` | Chuyển sang làn liền kề bên phải. | Move one lane right |
| `SPEED_UP` | Tăng tốc. | Increase your speed |
| `SLOW_DOWN` | Giảm tốc. | Reduce your speed |

## Gán nhãn từ quỹ đạo chuyên gia

Mỗi cửa sổ v1 lấy 5 khung lịch sử đến thời điểm `t` và 10 khung mục tiêu đến `t+10`, tương đương 2 giây dự đoán. Bộ gán nhãn dùng chỉ số làn và tốc độ thô của xe chủ tại `t` và trong đoạn mục tiêu.

1. Tìm khung tương lai đầu tiên có chỉ số làn khác chỉ số tại `t`. Chỉ số giảm tương ứng với `LANE_LEFT`, chỉ số tăng tương ứng với `LANE_RIGHT`. Chiều này được kiểm thử bằng hai hành động đổi làn trên HighwayEnv đang cài. Lần đổi đầu tiên quyết định nhãn kể cả khi xe quay về làn ban đầu trong cùng cửa sổ.
2. Nếu chỉ số làn giữ nguyên, tính chênh lệch tốc độ giữa `t+10` và `t`. Mặc định, chênh lệch lớn hơn 1 m/s là `SPEED_UP`, còn chênh lệch nhỏ hơn −1 m/s là `SLOW_DOWN`. Các giá trị còn lại, kể cả bằng ngưỡng, là `KEEP_LANE`.

Các trạng thái tương lai chỉ dùng ở phía mục tiêu để suy ra nhãn. Đầu vào mô hình khi huấn luyện gồm quan sát đến `t` và câu chỉ dẫn đóng vai trò lệnh điều hướng tại `t`. Khi chạy, hệ thống phải nhận lệnh đó từ bên ngoài. Đánh giá trên nhãn tự sinh đo mức khớp với hành vi chuyên gia đã quan sát và việc tuân theo lệnh mới cần được đo bằng thử nghiệm closed-loop.

## Cách diễn đạt và bộ tách từ

[`configs/language.yaml`](../configs/language.yaml) có bốn cách diễn đạt huấn luyện và hai cách diễn đạt giữ lại cho mỗi nhãn. Bộ sinh số ngẫu nhiên có seed cố định chọn một câu theo nhãn. Train và val dùng nhóm huấn luyện. Test dùng nhóm câu giữ lại để đo khả năng xử lý cách diễn đạt mới. Các câu giữ lại dùng những từ đã xuất hiện trong nhóm huấn luyện.

`WordTokenizer` chuyển chữ thường, tách từ theo dấu câu và khoảng trắng rồi tra ID trong từ vựng được xây dựng từ nhóm huấn luyện. Chuỗi dài bị cắt còn `L` từ. Chuỗi ngắn được đệm bên phải bằng `[PAD]` (ID `0`), còn từ ngoài từ vựng dùng `[UNK]` (ID `1`). `encode` trả mảng ID `int64` và mặt nạ `bool`, trong đó `True` đánh dấu mọi từ thật, kể cả `[UNK]`. Mặc định `L = 12`. JSON lưu từ vựng, `L` và phiên bản `word-v1`.

## Kiểm tra chỉ dẫn tại thời điểm chạy

`InstructionValidator.check` dùng lệnh, chỉ số làn và tốc độ hiện tại của xe chủ, số làn của đoạn đường, giới hạn tốc độ và vị trí dọc đường của các xe lân cận quy chiếu theo xe chủ. Hàm trả về trạng thái chấp nhận, mã lý do, nhãn đã phân tích nếu có và độ tin cậy. Với câu khớp đúng một quy tắc, độ tin cậy là tỷ lệ từ có trong từ vựng. Mỗi lần từ chối ghi mã lý do qua `logging` và tăng bộ đếm tương ứng.

| Mã lý do | Điều kiện |
|---|---|
| `EMPTY` | Sau khi tách từ, câu rỗng. |
| `OUT_OF_VOCAB` | Tỷ lệ từ ngoài từ vựng trên toàn câu lớn hơn ngưỡng, mặc định 25%. |
| `LOW_CONFIDENCE` | Toàn bộ câu không khớp đúng một quy tắc, ví dụ ghép hai lệnh trong cùng câu. |
| `NO_SUCH_LANE` | Làn liền kề theo hướng yêu cầu nằm ngoài đoạn đường. Làn ngoài cùng bên trái có chỉ số 0. |
| `TARGET_LANE_OCCUPIED` | Có xe ở làn đích với độ lớn khoảng cách dọc nhỏ hơn hoặc bằng ngưỡng, mặc định 10 m. Điều kiện áp dụng cả phía trước và phía sau. |
| `AT_SPEED_LIMIT` | Lệnh tăng tốc khi xe chủ đang ở vận tốc bằng hoặc cao hơn giới hạn. |
| `BELOW_MIN_SPEED` | Lệnh giảm tốc khi vận tốc nhỏ hơn hoặc bằng mức tối thiểu cộng biên, mặc định 5 + 1 m/s. |
| `OK` | Chỉ dẫn hợp lệ theo các quy tắc trên và được chấp nhận. |

## Tạo nhãn cho dữ liệu v1

Đặt `HWIL_DATA_ROOT` tới thư mục chứa `datasets/v1` rồi chạy từ thư mục gốc của dự án.

```sh
.venv/bin/python scripts/label_instructions.py --config configs/language.yaml
```

Thư mục `$HWIL_DATA_ROOT/datasets/v1/language/` chứa `train.npz`, `val.npz`, `test.npz`, `tokenizer.json` và bản chụp `config.yaml` kèm commit và SHA-256 của tệp chia tập. Mỗi dòng trong tệp NPZ gồm `episode_id`, `t`, `instruction` và `text`. Hai trường đầu là khóa ghép với cửa sổ của bộ dữ liệu. Nguồn đầu vào gồm các tệp episode và tệp chia tập đã có từ EXP-03. [Bảng phân bố nhãn](../results/language_v1_labels.md)
