# Phần A (Codex): GAT, loss và mô hình kết hợp

Đọc `docs/tasks/week4/README.md` trước, nhất là mục "Vì sao mô hình kết hợp dễ sai".

**Dùng skill:** `mle-workflow` (chống rò rỉ), `ponytail` (code ngắn), `tdd-workflow` (viết test trước, không chạy trên máy này).

## File được sửa

`src/finguard/models/neural.py`, `src/finguard/models/hybrid.py`, `scripts/train_hybrid.py`, `tests/test_neural.py`, `tests/test_hybrid.py`

## Việc cần làm

### 1. `neural.py`

- Thêm `gat`: `GATConv` với `heads = params["heads"]`, mỗi head có `hidden // heads` đơn vị và nối lại, nên đầu ra vẫn là `hidden`. Báo `ValueError` nếu `hidden` không chia hết cho `heads`. Tham số mới của `NodeClassifier` phải có giá trị mặc định, để file mô hình và test của tuần 3 vẫn dùng được.
- Thêm `params["loss"]`:
  - `weighted_bce`: như hiện tại. Thiếu khóa `loss` cũng hiểu là loại này.
  - `bce`: không có `pos_weight`.
  - `focal`: `(1 - p_t)^2 × BCE`, không trọng số lớp, tính từ logit để ổn định số học.
  - Tên khác báo `ValueError`.
- Thêm hàm `embed(artifact, nodes, edges, device)`: đầu ra của `NodeClassifier.embed` ở chế độ `eval()`, dùng scaler đã lưu. Dùng chung phần chuẩn bị với `score`, không chép lại.

### 2. `hybrid.py`

`train_hybrid` làm một lượt:
1. Theo `mode`, chọn time step cho GNN và cho Random Forest từ `config`. `in_sample` dùng cả 1–29 cho hai bên.
2. Train GNN bằng `train_neural` trên phần của GNN, vẫn early stopping trên validation 30–34. Scaler cũng chỉ fit trên phần đó.
3. Lấy embedding cho phần của Random Forest và cho validation, **từ cùng một GNN**.
4. Random Forest học trên feature gốc ghép embedding, chỉ dùng dòng có nhãn, tham số lấy từ `configs/baseline.yaml`.
5. Chọn ngưỡng trên validation bằng `best_f1_threshold`.
6. Trả về mô hình, ngưỡng, tên cột theo thứ tự và artifact của GNN.

Thí nghiệm control (`E03H`, `E04H`) là Random Forest trên time step 21–29, không có embedding. Dùng lại hàm sẵn có nhiều nhất có thể.

### 3. `train_hybrid.py`

- Cấu trúc như `train_neural.py`: loại dòng test ngay, in từng run, tổng thời gian, chọn thiết bị.
- Chạy 3 thí nghiệm × 2 mode × 5 seed, cộng 2 control × 5 seed. Cột `mode` của control ghi `holdout`.
- MLflow experiment `finguard-hybrid`, tag `experiment`, `mode`, `split="val"`.
- Lưu `models/<id>_<mode>_seed<seed>.hybrid.joblib`. Đuôi `.hybrid.joblib` trùng mẫu `*.joblib` của `evaluate.py`, nên lưu vào thư mục con `models/hybrid/` để không bị đọc nhầm.
- Ghi báo cáo bằng `write_reports`, và dùng `metrics_by_step` cho kết quả theo time step.

### 4. Test

- GAT: đổi cạnh làm đổi điểm; `hidden` không chia hết cho `heads` báo lỗi; lưu và đọc lại cho cùng điểm.
- Loss: ba loại cho ba mô hình khác nhau; focal khớp công thức tính tay trên vài giá trị, và hữu hạn khi logit rất lớn.
- `embed`: đúng kích thước và index; đưa qua head rồi sigmoid thì bằng `score`.
- Hybrid `holdout`: đổi nhãn time step 21–29 không làm đổi trọng số GNN; Random Forest không nhận dòng nào của 1–20; đổi dữ liệu test không làm đổi gì.
- Hybrid `in_sample`: cả hai bên dùng 1–29.
- Chuyển mọi test cần mô hình sang tham số rất nhỏ, cả file dưới 30 giây.

## Bằng chứng khi báo xong

Output `py_compile`, bảng đối chiếu yêu cầu với số dòng, và điểm chưa chắc.
