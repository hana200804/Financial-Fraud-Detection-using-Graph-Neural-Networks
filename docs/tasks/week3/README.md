# Tuần 3: MLP, GCN và GraphSAGE

**Mục tiêu:** đo xem message passing có ích không, bằng cách so các mô hình **chỉ khác nhau ở chỗ có dùng cạnh hay không**.

**Câu hỏi cần trả lời:**
1. Với cùng kiến trúc và cùng features, GCN và GraphSAGE có hơn MLP không? (RQ1)
2. GNN trên local features có thay được 72 aggregated features làm sẵn không? (RQ2)
3. GNN có vượt baseline mạnh nhất của tuần 2 không?

| Phần | Người làm | Đề bài | File phụ trách |
|---|---|---|---|
| A. Mô hình và huấn luyện | Codex | [A-codex-neural.md](A-codex-neural.md) | `src/finguard/models/neural.py`, `scripts/train_neural.py`, `tests/test_neural.py` |
| B. Đánh giá và phân tích | Gemini | [B-gemini-analysis.md](B-gemini-analysis.md) | `scripts/evaluate.py`, `tests/test_evaluate.py`, `notebooks/03_gnn_analysis.ipynb` |
| C. Cấu hình, Colab, nghiệm thu | Claude | (file này) | `configs/neural.yaml`, `colab/`, `docs/`, `README.md` |

## Thí nghiệm

| ID | Mô hình | Features | Dùng cạnh |
|---|---|---|:---:|
| E07 | MLP | 93 local | |
| E08 | MLP | 165 | |
| E09 | GCN | 93 local | ✅ |
| E10 | GraphSAGE | 93 local | ✅ |
| E12 | GCN | 165 | ✅ |
| E13 | GraphSAGE | 165 | ✅ |

6 thí nghiệm × 5 seed = 30 lượt. GAT (E11, E14) và mô hình kết hợp thuộc tuần 4.

## Quy ước chung

```python
# models/neural.py (A)
class NodeClassifier(torch.nn.Module):
    def __init__(self, kind: str, in_features: int, hidden: int, layers: int, dropout: float)
    def embed(self, x, edge_index) -> Tensor      # (N, hidden), tuần 4 dùng cho mô hình kết hợp
    def forward(self, x, edge_index) -> Tensor    # logit, shape (N,)
train_neural(nodes, edges, kind: str, columns: list[str], params: dict, seed: int, device: str) -> dict
score(artifact: dict, nodes, edges, device: str) -> pd.Series   # xác suất illicit, index trùng nodes.index
```

**File mô hình:** `models/<id>_seed<seed>.pt`, lưu bằng `torch.save`, đọc được bằng `torch.load(..., weights_only=True)`. Chỉ chứa tensor và kiểu Python cơ bản:

| Khóa | Nội dung |
|---|---|
| `experiment`, `seed`, `kind`, `columns`, `threshold` | Như tuần 2 |
| `params` | Siêu tham số đã dùng |
| `state_dict` | Trọng số ở epoch tốt nhất, trên CPU |
| `scaler_mean`, `scaler_scale` | Tensor, tính trên train |
| `best_epoch`, `epochs_run` | int |

Định nghĩa 7 metric, cách chọn ngưỡng và quy tắc báo cáo giữ nguyên như [tuần 2](../week2/README.md).

## Chống rò rỉ

- Huấn luyện chỉ thấy node và cạnh của time step 1–29. Validation chỉ dùng để early stopping và chọn ngưỡng.
- Scaler fit trên mọi node của train, gồm cả unknown, vì chúng là đầu vào của message passing. Không dùng nhãn khi fit.
- Unknown nằm trong đồ thị nhưng không vào loss và metric.
- Không dùng BatchNorm, để thống kê không trộn giữa các giai đoạn.
- **Không tính điểm hay metric nào trên time step 35–49.** Luật khóa tập test của tuần 2 vẫn áp dụng.

## Quy tắc làm việc

- **Không chạy tác vụ nặng trên máy của người dùng**, vì máy bị lag. Không chạy `pytest`, train, đánh giá hay notebook. Chỉ sửa file, chạy `python -m py_compile` và linter nếu có.
- Test vẫn phải viết đầy đủ. Claude chạy chúng trên Colab và gửi lại log nếu lỗi. Mỗi vòng sửa tốn công của người dùng, nên hãy đọc lại code thật kỹ trước khi báo xong.
- Chỉ sửa file của mình. Không cài package, không commit, không push.
- Không đổi `configs/`. Tuần này không tuning.
- Code ngắn, theo phong cách `src/finguard/`. Comment tiếng Anh, chỉ giải thích lý do.

## Tiêu chí nghiệm thu

- [x] Toàn bộ test pass (chạy trên GitHub Actions).
- [x] Đủ 30 file `.pt` và 30 run mới trong MLflow.
- [x] Đổi cạnh không làm đổi điểm của MLP, nhưng làm đổi điểm của GCN và GraphSAGE.
- [x] Mọi mô hình có AP trên validation cao hơn 0,168.
- [x] Không quá nửa số run chạm trần 1000 epoch. Nếu chạm thì ghi rõ là chưa hội tụ.
- [x] Notebook không có kết luận nào thiếu số liệu, và có so sánh theo từng seed.
- [x] Không có số liệu dự đoán nào trên time step 35–49.

## Kết quả nghiệm thu (30/12/2026)

Đạt cả 7 tiêu chí. 30 lượt train chạy trên Colab GPU T4.

- 7/30 run chạm trần 1000 epoch, trong đó có cả 5 seed của E09. Notebook ghi rõ E09 chưa hội tụ.
- Claude viết lại phép tính của MLP, GCN và GraphSAGE bằng PyTorch thuần, không dùng PyG hay code của dự án, rồi chấm 5 mô hình đã lưu: AP và F1 khớp với CSV.
- Lần chạy đầu dừng ở bước notebook vì nhánh trên Colab chưa có báo cáo tuần 2. Notebook được chạy lại trên cùng máy ảo, không train lại.
