# Phase 4 — Behavior Cloning với MLP và Transformer nhân quả

Phase 4 học cách dự đoán 10 điểm đường đi của xe chủ từ dữ liệu chuyên gia IDM/MOBIL, rồi so sánh hai mô hình với mốc vận tốc không đổi trên cùng tập kiểm thử open-loop.

## 1. Đã xây dựng gì?

1. **Dùng lại mẫu từ Phase 3.** Mỗi mẫu có 5 khung quan sát từ `t-4` đến `t` (trải dài 0,8 s), tối đa 8 xe lân cận mỗi khung và 10 điểm đích từ `t+1` đến `t+10` (xa nhất 2,0 s). Mọi tọa độ cùng quy về hệ của xe chủ tại `t`, với gốc tại xe và trục `+x` hướng về trước. Hai mô hình dùng chung phần chia theo tập chạy của dữ liệu `v1` gồm 25.160 mẫu train, 5.440 mẫu val và 5.304 mẫu test. [Phase 3](phase-03.md) · [Cấu hình dữ liệu](../../configs/dataset_v1.yaml)
2. **Cài đặt hai policy dự đoán waypoint.** MLP lấy riêng khung hiện tại. Transformer mã hóa cả 5 khung thành chuỗi token. Cả hai trả về tensor `(B, 10, 2)`, với `B` là số mẫu trong batch và 2 là tọa độ `(x, y)` đã chuẩn hóa. [Mã mô hình](../../src/hwil/models.py) · [Sơ đồ kiến trúc](../model-architecture.md) · [Cấu hình MLP](../../configs/model_mlp.yaml) · [Cấu hình Transformer](../../configs/model_transformer.yaml)
3. **Huấn luyện và lưu bản tốt nhất.** CLI tạo các bộ nạp dữ liệu, gọi vòng huấn luyện rồi nạp lại `best.pt` để chấm trên val và test. Checkpoint giữ trọng số, cấu hình, thống kê chuẩn hóa, phiên bản dữ liệu, mã băm tệp chia tập và thông tin Git để tái lập phép đo. [CLI huấn luyện](../../scripts/train.py) · [Vòng huấn luyện](../../src/hwil/train.py) · [Hàm mất mát và metric](../../src/hwil/metrics.py)
4. **Đo và tổng hợp kết quả open-loop.** Mỗi mô hình được huấn luyện với seed 0, 1 và 2. Trình tổng hợp kiểm tra cả sáu lượt dùng đúng phiên bản dữ liệu và cùng tệp chia tập, chấm mốc vận tốc không đổi rồi xuất bảng và đường cong ADE xác thực. [Mã baseline](../../src/hwil/open_loop.py) · [Trình tổng hợp](../../scripts/aggregate_open_loop.py) · [Bảng kết quả](../../results/open_loop_v1.md) · [EXP-04 và EXP-05](../EXPERIMENTS.md#exp-04--mlp-dự-đoán-điểm-đường-đi-từ-khung-hiện-tại)

## 2. Các khái niệm cốt lõi

### Behavior Cloning là hồi quy có giám sát

Đầu vào là trạng thái xe chủ và xe lân cận mà chuyên gia đã quan sát. Nhãn là 10 điểm `(x, y)` xe chuyên gia thật sự đi qua sau đó. Mạng học ánh xạ từ quan sát sang 20 giá trị liên tục bằng cách giảm sai số với nhãn, nên đây là hồi quy có giám sát. Ở Phase 5, bộ điều khiển mới chuyển các điểm đường đi thành lệnh tăng tốc và đánh lái.

### MLP một khung và Transformer năm khung

MLP lấy trung bình 6 đặc trưng của những xe lân cận hợp lệ ở khung hiện tại rồi ghép với 6 đặc trưng của xe chủ. Mạng `12 → 128 → 128 → 20` dùng ReLU ở hai lớp ẩn. Đây là mốc học có đầu vào gọn, dùng được vận tốc hiện tại và ngữ cảnh giao thông tức thời.

Transformer trước hết gom thông tin xe lân cận **trong từng khung**. Một MLP dùng chung `6 → 32 → 32` mã hóa mỗi xe. Mã điền `-inf` cho ô đệm sau khi mã hóa, rồi lấy cực đại theo từng chiều qua các xe hợp lệ (*masked max-pool*). Hoán đổi thứ tự các xe cùng mặt nạ của chúng giữ nguyên kết quả vì phép lấy cực đại theo tập xe cho cùng giá trị. Mỗi chiều có thể lấy cực đại từ một xe khác nhau. Khi khung rỗng, vector tổng hợp bằng 0 ở cả hai mô hình.

Với Transformer, vector 32 chiều đó được ghép với 6 đặc trưng của xe chủ và chiếu sang 64 chiều để tạo một token cho mỗi khung. Mạng cộng **embedding thời gian học được** theo vị trí 0 đến 4 để phân biệt cùng một trạng thái xuất hiện ở đầu hay cuối cửa sổ. Chỉ số này biểu diễn vị trí tương đối trong cửa sổ lấy mẫu đều.

### Self-attention và mặt nạ nhân quả

Trong *self-attention* (tự chú ý), mỗi token tạo một query để so với key của các token trong cùng chuỗi. Điểm khớp quyết định trọng số khi trộn các value, như khi khung hiện tại cần lấy thông tin từ một khung cũ cho thấy khoảng cách tới xe trước đang giảm. Các đầu chú ý học những phép chiếu riêng.

**Causal mask** chặn các cột `j > i` đối với token ở hàng `i`, nên token `i` chỉ nhìn các token `j ≤ i`, kể cả chính nó. Với 5 khung, token đầu chỉ nhìn chính mình và token cuối nhìn được cả 5. Cả 5 khung đều đã quan sát tại thời điểm dự đoán `t`. Mặt nạ áp dụng thêm một ràng buộc ở **từng vị trí trong chuỗi**, giúp biểu diễn ở vị trí đó dùng được khi dữ liệu đến lần lượt (*streaming*). Khi cửa sổ trượt, hệ tọa độ neo theo khung hiện tại và vị trí thời gian có thể đổi, nên việc tái sử dụng trạng thái đã tính cần xử lý cả hai thay đổi này.

Ở Phase 7, có thể đặt các token ngôn ngữ đã nhúng trước chuỗi khung. Mỗi token khung khi đó có thể đọc toàn bộ tiền tố hợp lệ, vì tiền tố đứng trước nó. `encode_history` đã nhận tiền tố tùy chọn, giữ nguyên chỉ số thời gian của các khung và che các ô đệm trong tiền tố khỏi token hợp lệ. EXP-05 chạy với chuỗi khung quan sát.

### L1, L2, ADE và FDE đo những gì?

- **L1 khi huấn luyện** lấy trung bình `|sai số|` qua cả hai tọa độ và mọi waypoint trong batch. Phạt bình phương, thường gọi là L2 loss hoặc MSE trong so sánh này, tăng nhanh hơn với sai số lớn. L1 giảm mức chi phối của các điểm lệch xa trong quá trình tối ưu.
- **Chuẩn hóa đích** theo từng tọa độ bằng `z = (p - μ) / σ`, với `μ` và `σ` lấy từ train. Khi tính L1, chuẩn hóa giúp cân bằng thang đo dọc và ngang. Khi đánh giá, hoàn nguyên cả dự đoán lẫn nhãn bằng `p = z × σ + μ` để đo lại theo mét.
- **ADE** (*Average Displacement Error*) là trung bình khoảng cách Euclid `√(Δx² + Δy²)` tại cả 10 điểm của mỗi quỹ đạo, rồi trung bình qua các mẫu. **FDE** (*Final Displacement Error*) lấy cùng khoảng cách ở riêng điểm cuối, tức mốc 2,0 s. Báo cả hai để xem độ lệch trên toàn quỹ đạo và tại điểm kết thúc. [Mã metric](../../src/hwil/metrics.py) · [Chuẩn hóa và hoàn nguyên](../../src/hwil/dataset.py)

### AdamW, dừng sớm và ba seed

**AdamW** dùng trung bình động của gradient và bình phương gradient để điều chỉnh bước cập nhật theo từng tham số, đồng thời tách suy giảm trọng số (*weight decay*) khỏi việc tính các thống kê gradient. Hai mô hình dùng `weight_decay = 0.0001`, batch 128 và tốc độ học lần lượt là 0,001 và 0,0005 cho MLP và Transformer.

**Dừng sớm** (*early stopping*) giữ checkpoint tại epoch có ADE xác thực thấp nhất. Vòng lặp chạy tối đa 60 epoch và dừng nếu 8 epoch liên tiếp không cải thiện ADE xác thực. Cách chọn theo val giúp giữ test cho phép đo sau khi đã chọn checkpoint. Ví dụ, Transformer seed 0 chọn epoch 28 và kết thúc ở epoch 36.

**Ba seed** là cách đo mức dao động giữa các lần huấn luyện với chi phí vừa phải. Seed thay đổi khởi tạo trọng số và thứ tự xáo mẫu, đồng thời ảnh hưởng đến dropout trong Transformer. Split dữ liệu giữ cố định. Trung bình tóm tắt kết quả của ba lượt và độ lệch chuẩn mẫu (`std`, mẫu số `n − 1`) đo mức phân tán giữa các lượt. Với ba lượt, ước lượng độ phân tán còn thô.

### Baseline vận tốc không đổi

**CV** (*constant velocity*) lấy vận tốc hiện tại `(vx, vy)` theo m/s của xe chủ trong hệ ego và dự đoán vị trí `(vx, vy) × i × 0,2 s` ở bước `i = 1…10`. Xe chủ xuất phát ở gốc tọa độ tại `t`. Quy tắc dùng trực tiếp dữ liệu theo đơn vị vật lý, có 0 tham số cần học và được chấm một lần trên cùng val/test. [Mã baseline](../../src/hwil/open_loop.py)

## 3. Lựa chọn thiết kế và phương án thay thế

| Lựa chọn | Đánh đổi |
| --- | --- |
| Transformer nhân quả thay cho GRU/LSTM | GRU/LSTM cập nhật trạng thái theo thứ tự và có thể giữ trạng thái khi quan sát mới đến. Transformer cho token hiện tại truy cập trực tiếp các khung trước và dùng cùng cơ chế chú ý cho các token ngôn ngữ đặt ở đầu. |
| MLP một khung làm mốc học | MLP trên 5 khung xếp chồng là đối chứng hợp lý để đo thêm giá trị của lịch sử với đầu vào có độ dài cố định. MLP một khung trả lời câu hỏi đơn giản hơn là quan sát hiện tại có giúp vượt CV hay không. EXP-04 và EXP-05 so sánh hai hệ thống khác nhau cả về đầu vào, kiến trúc và cấu hình huấn luyện. Muốn quy riêng mức cải thiện cho lịch sử hoặc attention, cần thí nghiệm kiểm soát từng yếu tố. |
| `d_model = 64`, 2 lớp, 4 đầu chú ý trên CPU | Mỗi đầu có 16 chiều, cả mô hình có 72.340 tham số so với 20.756 của MLP. Cấu hình nhỏ giới hạn chi phí cho chuỗi 5 khung và vẫn cho phép học nhiều phép chiếu chú ý. Các con số là cấu hình đã chạy trong EXP-05. |
| Đọc token cuối | Token cuối đại diện cho thời điểm cần dự đoán và đã có thể tổng hợp cả cửa sổ. Lấy trung bình qua các token sẽ trộn biểu diễn của các thời điểm có lượng lịch sử khác nhau, làm giảm vai trò riêng của thời điểm hiện tại. |

## 4. Điều gì đã được sửa?

- Trình tổng hợp CSV từng dùng CRLF mặc định của `csv.DictWriter`. Bản sửa đặt `lineterminator="\n"` để tệp xuất dùng LF theo quy ước của repo. [Commit `75c8212`](https://github.com/hana200804/highway-imitation/commit/75c8212e4fe7734987995881f135e8dfc4fb6e0c)
- Mô tả thời gian cũ dễ hiểu thành chỉ đo đến lần ghi checkpoint tốt nhất. Mã bấm giờ cho toàn bộ lời gọi `train()`, gồm huấn luyện, xác thực và lưu checkpoint, rồi mới nạp lại checkpoint và chấm cuối lượt. Commit cập nhật mô tả của bảng sinh ra. [Commit `a7234f2`](https://github.com/hana200804/highway-imitation/commit/a7234f200285dc0cca748e2f3e1fe2aa7262d8fc)

## 5. Đọc kết quả thực nghiệm

| Mô hình | ADE test (m) | FDE test (m) | Thời gian huấn luyện trung bình mỗi lượt (s) |
| --- | ---: | ---: | ---: |
| Vận tốc không đổi (CV) | 0,2199 | 0,4967 | — |
| MLP | 0,1739 ± 0,0020 | 0,3525 ± 0,0067 | 21,52 |
| Transformer nhân quả | 0,1332 ± 0,0121 | 0,2801 ± 0,0281 | 255,74 |

CV đã đạt ADE 0,2199 m vì trên đường cao tốc mô phỏng thẳng và chân trời chỉ 2,0 s, xe giữ làn với tốc độ gần đều sẽ đi gần đường thẳng mà CV ngoại suy. Khi xe đổi làn, tăng hoặc giảm tốc, giả định này sai dần theo chân trời. FDE 0,4967 m cho thấy độ lệch tại điểm cuối lớn hơn ADE trên toàn quỹ đạo.

MLP giảm ADE test 20,9% so với CV. Transformer giảm thêm 23,4% ADE và 20,6% FDE so với MLP, đổi lại khoảng **255,7 s so với 21,5 s** mỗi lượt, tức khoảng 11,9 lần. Transformer xử lý thêm khung và có nhiều phép tính hơn. Ba lượt Transformer cũng chạy 36, 60 và 51 epoch, so với 17, 28 và 24 của MLP. Mỗi lượt dùng 2 luồng PyTorch, ba seed chạy song song trên cùng CPU. Thời gian đo từ lúc gọi `train()` đến lúc hàm trả về, trước bước nạp lại checkpoint và chấm cuối lượt. [Bảng kết quả](../../results/open_loop_v1.md) · [EXP-04](../EXPERIMENTS.md#exp-04--mlp-dự-đoán-điểm-đường-đi-từ-khung-hiện-tại) · [EXP-05](../EXPERIMENTS.md#exp-05--transformer-nhân-quả-với-lịch-sử-5-khung)

![Đường cong ADE xác thực theo epoch cho ba seed của MLP và Transformer](../../results/figures/open_loop_curves.png)

Trục ngang là epoch, trục dọc là ADE **xác thực** theo mét. Các đường Transformer giảm nhanh ở đầu rồi tiếp tục tách nhau. Các checkpoint được chọn tại epoch 28, 54 và 43, còn MLP tại 9, 20 và 16. Trên test, std của ADE Transformer là 0,0121 m so với 0,0020 m của MLP. Mạng có nhiều tham số hơn, dùng dropout và có thể đi theo các quỹ đạo tối ưu khác nhau khi đổi seed. Đó là các giả thuyết có thể giải thích chênh lệch. Ba lượt chạy quan sát được mức dao động nhưng chưa cô lập được nguyên nhân.

Open-loop chấm dự đoán trên cửa sổ quan sát đã ghi từ chuyên gia. Trong closed-loop, xe đi theo lệnh do policy và bộ điều khiển tạo ra, nên một sai lệch sớm có thể đổi vị trí xe ở bước kế tiếp. Policy gặp những trạng thái ít thấy trong dữ liệu chuyên gia (*covariate shift*) và sai số có thể tích lũy. Vì vậy, ADE test 0,1332 m chưa trả lời được xe sẽ va chạm bao nhiêu lần. Phase 5 đo hành vi khi policy điều khiển xe trong mô phỏng, gồm thử mật độ cao hơn. Phase 6 dùng **DAgger** để lấy nhãn chuyên gia ở những trạng thái policy thực sự gặp và đưa chúng trở lại tập huấn luyện.

## 6. Năm câu hỏi phỏng vấn

### 1. Vì sao gọi bài toán này là hồi quy có giám sát và cần mốc CV?

Nhãn là 10 cặp tọa độ liên tục trong 2,0 s tiếp theo, lấy từ quỹ đạo chuyên gia. CV cho biết chỉ dùng vận tốc hiện tại đã đạt ADE/FDE test 0,2199/0,4967 m trên đường thẳng. MLP một khung đạt 0,1739/0,3525 m, nên mô hình học đã vượt quy tắc ngoại suy trên phép đo này.

### 2. Cả 5 khung đều đã quan sát, vậy mặt nạ nhân quả dùng để làm gì?

Tại vị trí `i`, mask chỉ cho đọc vị trí `j ≤ i`. Token đầu dùng 1 khung, token cuối dùng cả 5. Tính chất này phù hợp với xử lý tuần tự và giúp mỗi khung đọc được các token chỉ dẫn đặt trước nó ở Phase 7. Trong Phase 4, lớp đầu ra lấy token cuối để dự đoán 10 waypoint.

### 3. Vì sao tối ưu L1 nhưng báo cả ADE và FDE?

L1 phạt độ lệch tuyến tính theo từng tọa độ sau chuẩn hóa. ADE và FDE lấy khoảng cách Euclid sau khi đổi về mét. Chẳng hạn Transformer lệch trung bình 0,1332 m trên 10 điểm và 0,2801 m tại riêng điểm thứ 10. Hai con số trả lời hai câu hỏi về quỹ đạo và đích cuối.

### 4. Bạn sẽ bảo vệ lựa chọn Transformer thế nào khi MLP rẻ hơn?

Tôi báo cả lợi ích lẫn chi phí. Sau ba seed, ADE test giảm từ 0,1739 ± 0,0020 xuống 0,1332 ± 0,0121 m, còn thời gian mỗi lượt tăng từ 21,5 lên 255,7 s. Transformer dự đoán chính xác hơn trung bình trong thí nghiệm này, với độ dao động giữa các seed cao hơn. MLP trên 5 khung là một đối chứng để tìm hiểu bao nhiêu lợi ích đến từ việc thêm lịch sử.

### 5. ADE 0,1332 m có đủ để kết luận xe lái an toàn hơn không?

Kết luận an toàn cần đo khi policy điều khiển xe. ADE 0,1332 m đo khoảng cách tới quỹ đạo chuyên gia trên các quan sát đã ghi. Khi xe chạy closed-loop, sai lệch làm đổi quan sát các bước sau. Phase 5 chấm trực tiếp hành vi như va chạm và lệch làn. Phase 6 dùng DAgger để học thêm từ những trạng thái mà policy đưa xe tới.
