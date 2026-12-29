# Phần A (Codex): MLP, GCN, GraphSAGE

Đọc `docs/tasks/week3/README.md` trước. Chữ ký hàm, định dạng file mô hình, luật chống rò rỉ và quy tắc làm việc ở đó là bắt buộc.

**Dùng skill:** `mle-workflow` (chống rò rỉ, tái lập), `ponytail` (code ngắn), `tdd-workflow` (viết test trước, nhưng **không chạy trên máy này**). Bước nào của skill yêu cầu chạy test, commit hoặc cài công cụ thì bỏ qua.

## File được sửa

`src/finguard/models/neural.py`, `scripts/train_neural.py`, `tests/test_neural.py`

## Việc cần làm

### 1. `NodeClassifier`

- `layers` khối giống nhau, mỗi khối là lớp biến đổi, ReLU, rồi Dropout. Sau đó là một `Linear(hidden, 1)`.
- Lớp biến đổi: `mlp` dùng `Linear`, `gcn` dùng `GCNConv`, `graphsage` dùng `SAGEConv` (mean). Tên lạ báo `ValueError`.
- `embed` trả về đầu ra của khối cuối, `forward` bằng head của `embed`.
- MLP nhận `edge_index` nhưng bỏ qua, để mọi mô hình có cùng cách gọi.

### 2. `train_neural`

1. Lấy node của train và của validation theo cột `split`. Mỗi phần dựng đồ thị riêng bằng `build_graph`, chỉ giữ cạnh có cả hai đầu trong phần đó.
2. Chuẩn hóa bằng mean và std của mọi node train. Cột có std bằng 0 thì chia cho 1.
3. Nếu `undirected` là true thì dùng `to_undirected`. Lý do: 72 aggregated features cũng gộp hàng xóm ở cả hai chiều.
4. Đặt seed cho Python, NumPy và Torch (CPU và CUDA).
5. Full batch, Adam, `BCEWithLogitsLoss(pos_weight)`, chỉ tính trên node train có nhãn 0 hoặc 1.
6. Mỗi `eval_every` epoch tính AP trên validation ở chế độ `eval()` và `no_grad()`. Giữ bản sao trọng số tốt nhất. Dừng khi `patience` epoch không cải thiện.
7. Nạp lại trọng số tốt nhất, chọn ngưỡng bằng `best_f1_threshold`, trả về artifact.

Lỗi hay gặp: giữ tham chiếu `state_dict` thay vì bản sao, nên "trọng số tốt nhất" thực ra là trọng số cuối.

### 3. `score`

- Tính cho đúng tập `nodes` được đưa vào, chỉ dùng cạnh có cả hai đầu trong đó, với scaler và cột đã lưu.
- Trả về `float64`, đủ mọi node kể cả unknown, giữ nguyên index.

### 4. `train_neural.py`

- Cùng cấu trúc với `train_baselines.py`: đọc config, loại dòng test ngay sau khi đọc, `--experiments`, in mỗi run một dòng, in tổng thời gian.
- Dùng `cuda` nếu có, không thì `cpu`, và in ra thiết bị đang dùng.
- Tính metric validation từ `score`, không phải từ biến còn sót trong lúc train, để kiểm tra luôn đường lưu và đọc.
- MLflow: experiment `finguard-neural`; params gồm `model`, `features`, `n_features`, `seed`, `threshold`, `device` và siêu tham số; metric thêm `best_epoch`, `epochs_run`; tag `experiment`, `split="val"`.

### 5. `test_neural.py`

Đồ thị giả nhỏ, `cpu`, vài chục epoch, cả file dưới 30 giây.

- Đổi cạnh: điểm MLP giữ nguyên, điểm GCN và GraphSAGE thay đổi.
- Đồ thị không có cạnh vẫn chạy được với cả ba mô hình.
- Cùng seed trên CPU cho cùng điểm và cùng ngưỡng.
- Sửa feature và nhãn của tập test không làm đổi artifact.
- Scaler đúng bằng mean và std của node train.
- Đổi nhãn của một node train từ 1 sang -1 làm đổi mô hình, còn sửa node unknown không nối với ai thì không đổi loss ở epoch đầu.
- Lưu và đọc lại với `weights_only=True` cho cùng điểm.
- `score` trên validation bằng nhau dù có hay không có node của time step khác trong `nodes`.
- Artifact giữ trọng số ở `best_epoch`, không phải epoch cuối.

## Bằng chứng khi báo xong

- Output `py_compile` cho 3 file.
- Bảng đối chiếu: mỗi yêu cầu ở mục 1–4 nằm ở dòng nào.
- Điểm chưa chắc vì chưa chạy được, nhất là API của PyG.
