# Báo cáo rà soát mã nguồn pixel Phase 10 (PR #16 & PR #17)

Phạm vi rà soát: các diff đã merge vào `origin/main` của PR #16 (`54c55ee`, `feat/10-pixel-policy`) và PR #17 (`b267b4c`, `feat/10b-pixel-results`), đối chiếu trực tiếp trên mã hiện hành tại `src/hwil/{data,dataset,eval,eval_report,models,models_pixels,open_loop,pixels,split,train,config}.py`, `scripts/{eval_closed_loop,eval_open_loop,train,collect_expert}.py` và các cấu hình `configs/*pixels*.yaml`. Chỉ rà soát, không sửa mã nguồn.

## Kết luận nhanh

**Không phát hiện lỗi nghiêm trọng (Critical/High)** về rò rỉ dữ liệu theo thời gian (*temporal leakage*), sai lệch căn chỉnh khung hình giữa thu thập–huấn luyện–đánh giá online, hay chuẩn hóa bên ngoài tập `train`:

- **Không có temporal leakage ở `pixels` và `ego_speed`:** `collect_episode` (`src/hwil/data.py:137-142`) ghi `observation[-1]` và `capture_world_frame(env)` ngay sau cùng một bước `rollout.step(idle)`. `build_pixel_history` (`src/hwil/pixels.py:30-38`) chỉ cắt `frames[t - history_frames + 1 : t + 1]` (tối đa tới khung neo `t`). `WindowDataset` (`src/hwil/dataset.py:594-605, 704-714`) và `build_window` (`src/hwil/dataset.py:348-355`) cùng dùng neo `windows.t` đã qua `assert_no_temporal_leakage` và lấy đúng `ego[t, 3]` (`EGO_SPEED_INDEX = 3`, khớp `ego.speed` tại `src/hwil/data.py:54`).
- **Chuẩn hóa chỉ khớp trên tập `train`:** `Normalizer.fit` (`src/hwil/dataset.py:798-804`) chỉ dùng `datasets["train"]` (bỏ giải nén ảnh bằng `load_pixels=False`). `PixelPolicy.fit_ego_speed_normalizer` (`src/hwil/models.py:174-182`) chỉ được gọi trên `train_loader.dataset.ego_speeds` tại `src/hwil/train.py:102-108` và lưu thống kê vào buffer của `model.state_dict()` trong `best.pt`. `PixelHistoryEncoder` (`src/hwil/models_pixels.py:27`) chuẩn hóa cố định `/ 255.0` và chuyển trục `(W, H) -> (H, W)` đúng yêu cầu `Conv2d`.
- **Logic bảo toàn phân chia v1 trong v2 chính xác:** `split_episodes(..., preserve=...)` (`src/hwil/split.py:192-218`) kiểm tra `assert_no_leakage(preserve)`, xác nhận mọi episode cũ có mặt trong tập mới, giữ nguyên đúng split `train`/`val`/`test`, chia phần còn lại theo hạn ngạch Hamilton bằng RNG cục bộ và kiểm tra lại `assert_no_leakage(result)`.
- **Căn chỉnh online closed-loop khớp offline cho các bước dự đoán (`step >= 6`):** `LearnedDriver._input_batch` (`src/hwil/eval.py:149-162`) bỏ qua ảnh `reset()` (`step == 1`), tích lũy 5 ảnh sau bước `observation[-1]` và đọc `env.vehicle.speed` ở đúng trạng thái sau bước của ảnh mới nhất.

Tuy nhiên, quá trình rà soát phát hiện **4 lỗi/lỗ hổng mức Trung bình (Medium)** và **3 điểm mức Thấp (Low)** liên quan đến ghi đè báo cáo/checkpoint, thiếu xác thực tương thích và lỗ hổng provenance, cùng **1 lưu ý thiết kế (Info)** về độ dài bước làm nóng.

---

## Chi tiết các phát hiện

### 1. [Medium] Ghi đè âm thầm báo cáo closed-loop giữa `pixels` và `pixels_speed`

- **Vị trí:** `src/hwil/eval_report.py:104-108, 157-158`, `configs/eval_closed_loop_pixels.yaml:1-4`, `configs/eval_closed_loop_pixels_speed.yaml:1-3`, `scripts/eval_closed_loop.py:175`
- **Kịch bản lỗi cụ thể:** Cả `configs/eval_closed_loop_pixels.yaml` (`policies: [expert, pixels]`) và `configs/eval_closed_loop_pixels_speed.yaml` (`policies: [expert, pixels_speed]`) đều phân giải `config["data"]["version"] == "v1-pixels"`. Hàm `write_report` đặt tên tệp đầu ra chỉ theo `version` (`closed_loop_{version}.csv`, `closed_loop_{version}.md`, `figures/closed_loop_{version}.png`). Khi chạy lần lượt hai cấu hình với tham số mặc định `--results-dir results` (`scripts/eval_closed_loop.py:175`), lượt đánh giá `pixels_speed` âm thầm ghi đè toàn bộ bảng CSV, Markdown và hình PNG của lượt `pixels` trước đó. (`docs/colab-phase10.md:85, 147` phải né lỗi này bằng cách truyền tay hai thư mục `--results-dir` khác nhau.)

### 2. [Medium] Lỗ hổng provenance trong cấu hình/checkpoint `v2-pixels` và `split.json`

- **Vị trí:** `configs/model_pixels_v2.yaml:1-3`, `configs/dataset_pixels_v2.yaml:1-5`, `src/hwil/dataset.py:766-823`, `src/hwil/split.py:240-244`, `src/hwil/train.py:117-127`
- **Kịch bản lỗi cụ thể:**
  1. `configs/model_pixels_v2.yaml` kế thừa `model_pixels.yaml -> dataset_pixels_v1.yaml -> dataset_v1.yaml -> data_v1.yaml` và chỉ ghi đè `data.version: v2-pixels`. Do đó, snapshot `run_dir/config.yaml` và `checkpoint["run_config"]` do `train()` lưu (`src/hwil/train.py:117-127`) ghi sai `data.episodes: 264` thay vì `1000` (giá trị thực trong `configs/data_pixels_v2.yaml:4`) và thiếu khóa `dataset.preserve_splits_from: v1-pixels`. Tương tự, `configs/dataset_pixels_v2.yaml` cũng kế thừa `data.episodes: 264`. Dù bước chia tập và huấn luyện vẫn đọc đúng toàn bộ episode có trên đĩa từ `metadata.json`/`split.json`, metadata provenance lưu trong checkpoint mâu thuẫn với tập dữ liệu thực tế và với `configs/eval_closed_loop_pixels_v2.yaml`.
  2. `build_splits_and_normalizer` (`src/hwil/dataset.py:781, 818-822`) chỉ trả về `reference_split_sha256` trong dictionary in ra `stdout` của `scripts/build_splits.py`, còn `save_split` (`src/hwil/split.py:240-244`) không ghi `preserve_splits_from` hay `reference_split_sha256` vào `split.json` (và `normalizer.json` cũng không lưu). Sau khi phiên chạy kết thúc, trên đĩa không còn dấu vết xác nhận `v2-pixels/splits/split.json` đã kế thừa từ tệp `v1-pixels/splits/split.json` nào.

### 3. [Medium] `_score_reference_test` không kiểm tra tương thích quan sát và môi trường giữa hai phiên bản dữ liệu

- **Vị trí:** `src/hwil/open_loop.py:116-141`, `src/hwil/models_pixels.py:18, 23-28`
- **Kịch bản lỗi cụ thể:** Khi chạy `scripts/eval_open_loop.py --checkpoint <v2/best.pt> --test-data-version <version>`, `_score_reference_test` chỉ kiểm tra các ID số nguyên trong tập `test` của phiên bản tham chiếu là tập con của `training_split["test"]` (`src/hwil/open_loop.py:128-132`). Hàm không đọc `reference_dir / "metadata.json"` để đối chiếu `env.config.observation` (`observation_shape`, `scaling`, `centering_position`, `weights`, `stack_size`) hay `sequence.dt` với `checkpoint["run_config"]` (trái với `_validate_checkpoints` ở `scripts/eval_closed_loop.py:54-62`). Vì `PixelHistoryEncoder` dùng `nn.AdaptiveAvgPool2d((4, 8))` (`src/hwil/models_pixels.py:18`), mọi kích thước ảnh `(W, H)` khác nhau đều đi qua mạng mà không báo lỗi shape; nếu phiên bản tham chiếu có `scaling`, `centering_position`, `observation_shape` hoặc `dt` khác, lệnh vẫn chạy trót lọt và xuất ra ADE/FDE vô nghĩa.

### 4. [Medium] Thiếu chốt chặn runtime khi backend SDL trả khung hình đen (`SDL_VIDEODRIVER=dummy`)

- **Vị trí:** `src/hwil/data.py:137-140, 173-184`, `src/hwil/eval.py:150-153`
- **Kịch bản lỗi cụ thể:** Theo khảo sát tại `docs/pixel-observation.md:79` (và điều kiện skip ở `tests/test_pixels.py:29-30`), khi SDL dùng driver `dummy`, `EnvViewer` của `highway-env` đặt `enabled=False` và trả toàn bộ ảnh `uint8` bằng 0. Tuy nhiên, `collect_episode` (`src/hwil/data.py:139-140`), `_drop_reason` (`src/hwil/data.py:173-184`, chỉ kiểm tra `t`, `ego`, `expert_action`, `neighbors`) và `LearnedDriver._input_batch` (`src/hwil/eval.py:150-153`) đều không kiểm tra `pygame.display.get_driver() != "dummy"` hay kiểm tra ảnh khác hằng số (`np.ptp(frame) > 0`). Nếu người chạy quên `export SDL_VIDEODRIVER=offscreen` trong một ô Colab/Linux headless mới và SDL rơi về `dummy`, `collect_expert.py` sẽ thu thập trọn bộ dữ liệu toàn khung đen mà không báo lỗi, hoặc `eval_closed_loop.py` sẽ đánh giá mô hình pixel trên đầu vào toàn số 0.

### 5. [Low] `load_data_config` ghi đè tuyệt đối `env.config.observation`, làm mất các override ở YAML con

- **Vị trí:** `src/hwil/data.py:60-70`
- **Kịch bản lỗi cụ thể:** `load_data_config` gọi `load_inherited_config(path, overrides, relative_fields=("pixel_config",))` trước, sau đó luôn gán `config["env"]["config"]["observation"] = observation` đọc từ `pixel_config` (`src/hwil/data.py:69`). Nếu một cấu hình thí nghiệm mới kế thừa `data_pixels_v1.yaml` hoặc `model_pixels.yaml` và muốn ghi đè một trường con như `observation_shape`, `scaling` hoặc `centering_position` (hoặc truyền qua tham số `overrides`) mà không khai báo một tệp `pixel_config` riêng, giá trị ghi đè đó sẽ bị `pixels.yaml` âm thầm xóa mất mà không cảnh báo.

### 6. [Low] `scripts/train.py` có thể âm thầm ghi đè checkpoint `v1-pixels` khi huấn luyện `model_pixels_v2.yaml`

- **Vị trí:** `scripts/train.py:34-44`, `configs/model_pixels_v2.yaml:1-3`
- **Kịch bản lỗi cụ thể:** Với policy ảnh, `run_name = model_type` (`"pixels"`, không gắn `data.version` như nhánh `LanguageWindowDataset` ở `scripts/train.py:41`), đồng thời chốt chặn `exist_ok=False` chỉ chạy khi người dùng truyền `--runs-dir` (`scripts/train.py:43-44`). Nếu chạy `python scripts/train.py --config configs/model_pixels_v2.yaml --seed 0` mà quên `--runs-dir`, chương trình sẽ âm thầm ghi đè toàn bộ `$HWIL_DATA_ROOT/runs/pixels/seed0/{best.pt,config.yaml,metrics.csv,final_metrics.json}` của EXP-20 (`v1-pixels`).

### 7. [Low] `build_splits_and_normalizer` thiếu kiểm tra tên thư mục và tương thích metadata cho `preserve_splits_from`

- **Vị trí:** `src/hwil/dataset.py:766-777`
- **Kịch bản lỗi cụ thể:** Khác với kiểm tra `Path(version).parts != (version,) or version == ".."` ở `src/hwil/data.py:227` và `src/hwil/open_loop.py:121`, `reference_version` đọc từ `ds_cfg.get("preserve_splits_from")` không được xác thực là một tên thư mục đơn, `load_split(reference_path)` không truyền `dataset_dir`, và hàm không đối chiếu `metadata.json` giữa phiên bản tham chiếu và phiên bản mới (`seed_start`, `env.config`, `sequence`). Nếu trỏ nhầm `preserve_splits_from` sang một bộ dữ liệu có `seed_start` hoặc cấu hình môi trường khác, việc giữ lại các ID `episode_000000`… vẫn diễn ra âm thầm dù nội dung episode không giống nhau.

---

## Lưu ý thiết kế (Info — không phải lỗi)

- **Chênh lệch 1 bước làm nóng closed-loop giữa policy pixel và policy kinematics (`src/hwil/eval.py:143-155`):** `LearnedDriver._input_batch` bỏ qua khung `reset()` (`step == 1`) đối với ảnh để trùng với chuỗi khung sau bước của `collect_episode` (`src/hwil/data.py:137-140`), nên policy pixel chạy trôi không điều khiển `warmup_steps = 5` (1,0 s) thay vì `warmup_steps = 4` (0,8 s) như `MLP`/`Transformer` trên cùng dải seed `100000–100099`. Hành vi này đã được chủ đích ghi nhận trong `docs/colab-phase10.md:90-93` và giữ đúng đồng bộ giữa `pixels` và `ego_speed` từ bước 6 trở đi, nhưng cần lưu ý khi so sánh trực tiếp tỷ lệ va chạm ở mật độ `dense` vì xe pixel trôi thêm 0,2 s (~5 m ở 25 m/s) trước khi ra quyết định đầu tiên.
