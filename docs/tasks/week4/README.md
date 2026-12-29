# Tuần 4: GAT, mô hình kết hợp và ablation

**Câu hỏi cần trả lời:**
1. Attention (GAT) có hơn GCN và GraphSAGE không?
2. Ghép embedding của GNN vào Random Forest có hơn từng mô hình riêng lẻ không? (RQ2)
3. Cái gì tạo ra lợi ích của GNN, nếu có: quan hệ thật giữa các giao dịch, hay chỉ là số lượng hàng xóm và việc làm mượt? (RQ1)

| Phần | Người làm | Đề bài | File phụ trách |
|---|---|---|---|
| A. GAT, loss, mô hình kết hợp | Codex | [A-codex-hybrid.md](A-codex-hybrid.md) | `src/finguard/models/{neural,hybrid}.py`, `scripts/train_hybrid.py`, `tests/{test_neural,test_hybrid}.py` |
| B. Ablation và phân tích | Gemini | [B-gemini-ablation.md](B-gemini-ablation.md) | `src/finguard/data/rewire.py`, `scripts/run_ablation.py`, `tests/{test_rewire,test_ablation}.py`, `notebooks/04_ablation_analysis.ipynb` |
| C. Cấu hình, Colab, nghiệm thu | Claude | (file này) | `configs/`, `colab/`, `docs/`, `README.md` |

Nhánh git: `week-4-hybrid-ablation`. Claude commit và mở PR; hai bên không tự commit.

## Vì sao mô hình kết hợp dễ sai

Embedding lấy từ GNN đã học nhãn của chính các giao dịch train thì đẹp bất thường trên train, nên Random Forest tin nó quá mức. Có hai cách chạy để đo ảnh hưởng này:

| Cách | GNN học từ | Random Forest học từ | Ý nghĩa |
|---|---|---|---|
| `in_sample` | 1–29 | 1–29 | Giống paper của Weber, embedding của train đã "thấy" nhãn |
| `holdout` | 1–20 | 21–29 | Embedding của tập học Random Forest là ngoài mẫu |

- **Không cross-fitting bằng nhiều GNN.** Mỗi GNN có không gian embedding riêng, nên ghép embedding của nhiều GNN thành một bảng là vô nghĩa.
- `holdout` cho Random Forest ít dữ liệu hơn, nên phải so với `E03H` và `E04H` (Random Forest cùng học trên 21–29, không có embedding), không so với E03 và E04.

## Quy ước chung

```python
# models/neural.py (A): thêm kind "gat" và params["loss"] thuộc {"weighted_bce", "bce", "focal"}
embed(artifact: dict, nodes, edges, device: str) -> pd.DataFrame   # cột emb_0..emb_{hidden-1}, index trùng nodes.index
# models/hybrid.py (A)
train_hybrid(nodes, edges, spec: dict, mode: str, config: dict, neural_params: dict, forest_params: dict, seed: int, device: str) -> dict
# data/rewire.py (B)
rewire(nodes, edges, mode: str, seed: int) -> pd.DataFrame         # mode thuộc {"none", "random", "degree"}
```

**File kết quả:** mỗi script tự ghi `reports/<tên>_val_{runs,summary,by_step}.csv`, với `<tên>` là `hybrid` hoặc `ablation`, cùng 7 metric như tuần 2. `runs` của hybrid có thêm cột `mode`; của ablation có thêm cột `variant`, `best_epoch`, `epochs_run`.

Hàm tổng hợp mean ± std đang nằm trong `scripts/evaluate.py`. Claude đã chuyển nó sang `src/finguard/evaluation/report.py` để cả ba script dùng chung:

```python
METRIC_NAMES                                                       # 7 metric, đúng thứ tự cột
write_reports(runs, by_step, keys: list[str], reports_dir: Path, name: str) -> pd.DataFrame  # trả về summary
format_summary(summary, keys) -> str                               # bảng mean ± std để in ra
```

`keys` là các cột định danh cấu hình: `["experiment", "mode"]` cho hybrid, `["variant"]` cho ablation. `name` gồm cả split: `"hybrid_val"`, `"ablation_val"`. `runs` và `by_step` phải có đủ cột trong `keys` và cột `seed`.

## Luật chung (như tuần 3)

- **Không tính điểm hay metric nào trên time step 35–49.** Mọi script loại dòng test ngay sau khi đọc dữ liệu.
- **Không chạy gì nặng trên máy của người dùng**: không `pytest`, train hay notebook. Chỉ sửa file và chạy `py_compile`. GitHub Actions chạy test, Colab train.
- Chỉ sửa file của mình. Không commit, không push, không cài package, không đổi `configs/`.
- Code ngắn, theo phong cách `src/finguard/`. Dùng lại hàm sẵn có.

## Tiêu chí nghiệm thu

- [x] Test pass trên GitHub Actions, gồm mọi test cũ.
- [x] Đủ số lượt: 40 neural (E07–E14), 30 hybrid, 10 control, 50 ablation.
- [x] `random` và `degree` giữ nguyên số cạnh của từng time step, không tạo cạnh nối hai time step. `degree` giữ nguyên bậc vào và bậc ra của từng node.
- [x] Biến thể `base` của ablation cho kết quả gần như trùng với thí nghiệm gốc trong `neural_val_runs.csv`.
- [x] Ở chế độ `holdout`, đổi nhãn của time step 21–29 không làm đổi GNN.
- [x] Mọi kết luận đi kèm số liệu và so theo từng seed.

## Kết quả nghiệm thu (30/12/2026)

Đạt cả 6 tiêu chí. 130 lượt train chạy trên Colab GPU T4 với trần 3000 epoch, không lượt nào chạm trần.

- `reports/neural_val_*.csv` giờ là kết quả của lần chạy này. Số liệu lệch nhẹ so với notebook 03 (trần 1000 epoch), nhiều nhất là 0,002 AP trung bình.
- Claude viết lại phép tính của 4 kiến trúc và phần ghép embedding với rừng cây, không dùng PyG hay code của dự án, rồi chấm 16 mô hình đã lưu: AP và F1 khớp với CSV.
- Biến thể `base` của ablation lệch với E10 nhiều nhất 0,0011 AP, do phép cộng song song trên GPU.
- 130 run trong MLflow trùng AP với CSV.
