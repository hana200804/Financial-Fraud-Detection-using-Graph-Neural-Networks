# Phần B (Gemini): Ablation và phân tích

Đọc `docs/tasks/week4/README.md` trước.

## File được sửa

`src/finguard/data/rewire.py`, `scripts/run_ablation.py`, `tests/test_rewire.py`, `tests/test_ablation.py`, `notebooks/04_ablation_analysis.ipynb`

## Việc cần làm

### 1. `rewire.py`

Nhận và trả về bảng cạnh `src`, `dst` (kiểu `tx_id`), không sửa bảng đầu vào.

| Mode | Hành vi trong **từng time step** |
|---|---|
| `none` | Trả về bảng rỗng đúng kiểu dữ liệu |
| `random` | Cùng số cạnh, hai đầu chọn ngẫu nhiên đều trong các node của time step đó |
| `degree` | Hoán vị ngẫu nhiên các đầu `dst`, nên bậc vào và bậc ra của mọi node giữ nguyên |

- Kết quả không có cạnh tự nối và không có cạnh trùng. Với `degree`, sửa các cạnh vi phạm bằng cách đổi chỗ `dst` với một cạnh ngẫu nhiên khác sao cho cả hai cạnh sau khi đổi đều hợp lệ; lặp có giới hạn, quá giới hạn thì báo lỗi, không lặng lẽ bỏ cạnh.
- Cùng seed cho cùng kết quả, dùng `numpy.random.default_rng`.
- Dữ liệu có khoảng 200 nghìn cạnh: dùng phép tính vector cho phần chính, chỉ lặp ở phần sửa lỗi. Mục tiêu dưới vài giây mỗi lần.

### 2. `run_ablation.py`

- Đọc `base` từ `configs/ablation.yaml`. Nếu là `null` thì báo lỗi: "Set base after week 3".
- Với mỗi biến thể và mỗi seed: `params` là tham số chung ghi đè bằng tham số của biến thể; cạnh là cạnh gốc hoặc kết quả `rewire` với cùng seed; rồi gọi `train_neural` và `score`.
- Áp dụng cùng một kiểu cạnh cho cả train và validation. Lý do: câu hỏi là mô hình học được gì từ loại đồ thị đó, không phải mô hình bền tới đâu khi đồ thị bị phá lúc dự đoán.
- Loại dòng test ngay sau khi đọc dữ liệu.
- MLflow experiment `finguard-ablation`, tag `variant`, `split="val"`. In mỗi run một dòng. Có `--variants` để chạy một phần.
- Ghi báo cáo bằng `write_reports` và `metrics_by_step`. Không cần lưu file mô hình.

### 3. Test

- `test_rewire.py`: số cạnh từng time step không đổi; không có cạnh nối hai time step; không tự nối, không trùng; `degree` giữ nguyên bậc vào và ra của từng node; cùng seed cho cùng kết quả, khác seed cho kết quả khác; đầu vào không bị sửa; đồ thị không thể sửa hợp lệ thì báo lỗi.
- `test_ablation.py`: chạy script với config và dữ liệu giả nhỏ trong `tmp_path`; `base: null` báo lỗi; ghi đè tham số đúng và không làm đổi tham số chung giữa các biến thể; đủ 3 file CSV.

### 4. `04_ablation_analysis.ipynb`

Chỉ đọc CSV trong `reports/`: `baseline_val_*`, `neural_val_*`, `hybrid_val_*`, `ablation_val_*`.

1. GAT so với GCN và GraphSAGE, tách local và all, hiệu theo từng seed.
2. Mô hình kết hợp:
   - `in_sample`: so với Random Forest cùng features (E15, E16 với E03; E17 với E04).
   - `holdout`: so với control cùng dữ liệu (E15, E16 với E03H; E17 với E04H).
   - Hai cách có cho cùng kết luận không? Nếu `in_sample` kém hơn hẳn, đó là dấu hiệu embedding trong mẫu gây overfitting.
3. Ablation cạnh: `base`, `no_edges`, `random_edges`, `degree_preserving`. Biểu đồ chấm hiệu AP so với `base` theo từng seed. Cách đọc:
   - `random_edges` thấp hơn `base`: quan hệ thật có giá trị.
   - `degree_preserving` ngang `base`: phần lớn giá trị đến từ bậc của node, không phải từ việc nối với ai.
   - `no_edges` ngang hoặc cao hơn `base`: message passing không giúp gì trên validation.
4. Hướng cạnh, số lớp, loss: mỗi mục một bảng nhỏ và một câu nhận xét chờ số liệu.
5. AP theo time step 30–34 của `base` và ba biến thể cạnh.
6. Bảng tổng hợp mọi mô hình đã thử, sắp theo AP, và danh sách đề xuất đưa vào vòng test ở tuần 5: mô hình tốt nhất của mỗi nhóm (cổ điển, MLP, GNN, kết hợp).
7. Hạn chế: thêm ý đã thử nhiều cấu hình trên cùng một validation, nên cấu hình đứng đầu có phần do may mắn.
8. Kết luận: để dòng "Chờ kết quả Colab".

Quy tắc biểu đồ như các tuần trước. Không viết sẵn kết luận.

## Bằng chứng khi báo xong

Output `py_compile`, kiểm tra JSON và `ast.parse` cho notebook, bảng đối chiếu yêu cầu với số dòng, và điểm chưa chắc.
