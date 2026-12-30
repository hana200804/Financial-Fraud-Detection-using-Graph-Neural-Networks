# IBM AML — Phần A (Codex): mô hình, huấn luyện, chấm điểm

Đọc [README.md](README.md) trước. Giao thức, hợp đồng file và quy tắc làm việc ở đó là bắt buộc.

**Thư mục làm việc:** `D:\Financial Fraud Detection using Graph Neural Networks\.worktrees\ibm-models`, nhánh `ibm-models`. Gemini làm song song phần dữ liệu ở `.worktrees\ibm-data`.

**Dùng skill:** `mle-workflow` (chống rò rỉ, tái lập), `ponytail` (code ngắn, dùng lại cái có sẵn), `tdd-workflow` (viết test trước). Skill nào không có thì chọn skill gần nhất. Bước nào đòi commit hoặc cài công cụ thì bỏ qua. Nêu tên skill đã dùng trong báo cáo.

**Đọc code:** `src/finguard/ibm/columns.py`, `configs/ibm.yaml`, `configs/ibm_final.yaml`, `src/finguard/models/{baselines,neural}.py`, `src/finguard/evaluation/{metrics,threshold}.py`, `scripts/{train_baselines,train_neural,predict_test}.py`, `tests/test_neural.py`.

**Chỉ tạo:** `src/finguard/ibm/gnn.py`, `scripts/ibm_train.py`, `scripts/ibm_predict.py`, `tests/test_ibm_gnn.py`, `tests/test_ibm_scripts.py`.

## 1. `src/finguard/ibm/gnn.py`

```python
class EdgeClassifier(torch.nn.Module):
    def __init__(self, kind: str, in_features: int, hidden: int, layers: int, dropout: float)
    def forward(self, edge_index, edge_attr, num_nodes: int, scored: slice) -> Tensor  # logit của các cạnh scored
train_edges(tx, features, kind, columns, params, window_days, seed, device) -> dict
score_edges(artifact, tx, features, days: list[int], device) -> pd.Series   # xác suất float64, index theo tx
```

**Kiến trúc.** `kind` là `mlp`, `gine` hoặc `gine_bi`. Tên lạ báo `ValueError`.

- Node không có đặc trưng: trạng thái ban đầu là vector 0. Mọi thông tin đến từ cạnh.
- Mỗi lớp: `GINEConv` của PyG với `edge_dim=in_features`, tổng message, rồi mạng `asinh → Linear → ReLU → Linear`, sau đó ReLU và Dropout. `asinh` nén tổng của các tài khoản có hàng nghìn giao dịch mà vẫn giữ thông tin bậc. Vì vậy không dùng LayerNorm hay BatchNorm trước nó.
- `gine_bi` có thêm một `GINEConv` riêng cho cạnh đảo chiều ở mỗi lớp, cộng hai kết quả trước ReLU.
- Đầu ra: nối `[h_src, h_dst, Linear(edge_attr)]` của cạnh cần chấm, rồi `Linear → ReLU → Dropout → Linear(1)`.
- `mlp` là chính mạng này nhưng bỏ message passing, nên `h_src` và `h_dst` luôn bằng 0. Nhờ vậy I03 và I04 chỉ khác nhau ở message passing.
- Giao dịch tự chuyển (`src == dst`) **không truyền message**, nhưng vẫn được chấm. Đặc trưng đồ thị của phần B cũng loại chúng.

**Đồ thị của ngày `d`.** Cạnh là mọi giao dịch từ ngày `d − window_days + 1` đến `d`, có trong `tx`. Cạnh được chấm là các giao dịch ngày `d`. Bảng `tx` đã sắp theo thời gian, nên mỗi cửa sổ là một đoạn liên tục: đưa ma trận đặc trưng lên GPU một lần rồi cắt lát, đừng sao chép theo từng ngày. Đánh lại số node trong từng cửa sổ.

**Huấn luyện.**

1. Chỉ nhận dòng train và validation. Trong `tx` có dòng test thì báo lỗi.
2. Đặc trưng đã ở thang hợp lý (`amount_z`, 0/1, giờ chia 24), nên không cần scaler.
3. Mỗi epoch đi qua các ngày train theo thứ tự xáo trộn có seed, mỗi ngày một bước Adam. Loss là `BCEWithLogitsLoss(pos_weight)` trên cạnh của ngày đó.
4. Mỗi `eval_every` epoch tính AP gộp trên các ngày validation. Giữ **bản sao** trọng số tốt nhất. Dừng khi `patience` epoch không tốt hơn. Ngưỡng chọn bằng `best_f1_threshold`.
5. Đặt seed như `train_neural`. Nếu tách được hàm đặt seed dùng chung mà không sửa code Elliptic thì gọi, không thì viết lại ngắn gọn.
6. Artifact đọc được bằng `torch.load(..., weights_only=True)`, gồm: `seed`, `kind`, `columns`, `params`, `window_days`, `threshold`, `state_dict`, `best_epoch`, `epochs_run`.

**Bộ nhớ.** Cửa sổ lớn nhất trong train khoảng 2,1 triệu cạnh, `gine_bi` gấp đôi, với T4 16 GB. Chấm điểm phải chạy trong `no_grad`. In `torch.cuda.max_memory_allocated()` sau mỗi run.

## 2. `scripts/ibm_train.py`

- `--experiments` như `train_baselines.py`, thêm `--seeds` (mặc định lấy `seeds` trong `configs/evaluation.yaml`) và `--max-epochs` để Claude đo thời gian trên Colab.
- Đọc parquet với bộ lọc `time_step`, để dòng test không bao giờ vào bộ nhớ. Chỉ đọc các cột cần. `feature_columns` trong `columns.py` cho danh sách cột.
- XGBoost: dùng lại `baselines.train` và `save_model`, thêm `device="cuda"` khi có GPU.
- Lưu mô hình kiểu ghi tạm rồi đổi tên, ghi MLflow experiment `finguard-ibm`, như `train_baselines.py`. Metric dùng `max_fpr` và `top_k` trong `configs/ibm.yaml`.
- Mỗi run in một dòng: ID, seed, AP, F1, số cây hoặc `best_epoch/epochs_run`, thời gian, bộ nhớ GPU cao nhất.

## 3. `scripts/ibm_predict.py`

- `--split val|test` bắt buộc, `--experiments` tùy chọn. Với `test` thì phải có `--unlock-test` **và** `selected` khác null trong `configs/ibm_final.yaml`, nếu không thì dừng trước khi đọc dữ liệu.
- Thiếu mô hình của seed nào thì báo lỗi và liệt kê, không bỏ qua.
- Đọc cả các ngày trước đó để đủ cửa sổ cho GNN, nhưng chỉ ghi điểm của đúng split.
- Ghi `data/predictions/ibm/<split>/<id>.parquet` theo hợp đồng, từng thí nghiệm một để giữ RAM thấp.

## 4. Test

Dữ liệu giả nhỏ, tự tạo theo hợp đồng, chạy trên CPU, mỗi file dưới 30 giây. Phần B chưa có, nên test không được import `finguard.ibm.data` hay `finguard.ibm.features`.

- Điểm của ngày `d` không đổi khi sửa hoặc xóa giao dịch của ngày sau `d`, và khi sửa giao dịch cũ hơn cửa sổ.
- Điểm ngày `d` của `gine` và `gine_bi` đổi khi thêm giao dịch trong cửa sổ có chạm vào tài khoản đó. Điểm của `mlp` không đổi.
- `gine` chỉ nghe chiều đến: thêm giao dịch **đi ra** từ một tài khoản không nhận gì khác thì trạng thái node đó giữ nguyên, còn `gine_bi` thì đổi.
- Sửa nhãn trong cửa sổ không làm đổi điểm. Giao dịch tự chuyển không truyền message nhưng có điểm.
- Một lớp `gine` khớp với phép tính tay viết bằng PyTorch thuần.
- Trọng số lưu là của `best_epoch`. Lưu, đọc lại với `weights_only=True`, cho cùng điểm. Cùng seed cho cùng kết quả trên CPU.
- Có dòng test trong `tx` khi train thì báo lỗi.
- `ibm_predict` từ chối test khi thiếu cờ hoặc `selected` là null, báo lỗi khi thiếu seed. File ghi ra đúng cột, đúng số dòng, không trùng `(seed, tx_id)`.
- `ibm_train` rồi `ibm_predict --split val` chạy trọn vẹn với một XGBoost và một `gine_bi` trên dữ liệu giả, và AP hai nơi bằng nhau.

**Không chạy các test này trên máy người dùng**, vì chúng nạp torch. Chỉ chạy `python -m py_compile`. Claude đẩy lên GitHub Actions và gửi lại log.

## Khi báo xong

- Kết quả `py_compile`, tên skill đã dùng.
- Bảng đối chiếu: mỗi yêu cầu ở mục 1–4 nằm ở file và dòng nào.
- Điểm chưa chắc vì chưa chạy được, nhất là `GINEConv` với node khởi tạo bằng 0 và bộ nhớ GPU.
