# Tuần 2: Baseline, cách đánh giá và MLflow

**Mục tiêu:** có bảng kết quả E01–E06 trên validation, chạy 5 seed, tái lập được. Bảng này là mốc để so với GNN từ tuần 3.

**Câu hỏi cần trả lời:** thêm 72 aggregated features (thông tin hàng xóm 1-hop làm sẵn) giúp mỗi mô hình baseline được bao nhiêu? Đây là phần đầu của RQ1.

| Phần | Người làm | Đề bài | File phụ trách |
|---|---|---|---|
| A. Mô hình và metric | Codex | [A-codex-baselines.md](A-codex-baselines.md) | `src/finguard/models/baselines.py`, `src/finguard/evaluation/{metrics,threshold}.py`, `scripts/train_baselines.py`, `tests/{test_metrics,test_baselines}.py` |
| B. Theo dõi, đánh giá, phân tích | Gemini | [B-gemini-evaluation.md](B-gemini-evaluation.md) | `src/finguard/tracking/mlflow_tracker.py`, `src/finguard/evaluation/temporal.py`, `scripts/evaluate.py`, `tests/{test_tracker,test_temporal,test_evaluate}.py`, `notebooks/02_baseline_analysis.ipynb`, `reports/baseline_val_*.csv` |
| C. Cấu hình, nghiệm thu | Claude | (file này) | `configs/`, `docs/`, `README.md`, `.gitignore`, `pyproject.toml`, các `__init__.py` |

Code tuần 1 (`src/finguard/data/`) đã nghiệm thu: dùng lại, không sửa.

## Luồng chạy

```text
nodes.parquet ──> train_baselines.py (A) ──> models/<id>_seed<seed>.joblib ──> evaluate.py (B) ──> reports/baseline_val_*.csv ──> notebook 02 (B)
                          └──> mlflow_tracker.py (B) ──> mlflow.db
```

## Quy ước chung

### Chữ ký hàm

```python
# evaluation/metrics.py (A)
compute_metrics(y_true, score, threshold: float, max_fpr: float, top_k: int) -> dict[str, float]
# evaluation/threshold.py (A)
best_f1_threshold(y_true, score) -> float
# models/baselines.py (A)
build_model(kind: str, params: dict, seed: int)          # estimator có fit và predict_proba
train(nodes, kind: str, columns: list[str], params: dict, seed: int) -> dict
# evaluation/temporal.py (B)
metrics_by_step(time_step, y_true, score, threshold: float) -> pd.DataFrame
# tracking/mlflow_tracker.py (B)
start_experiment(root: Path, name: str) -> None
log_run(run_name: str, params: dict, metrics: dict[str, float], tags: dict[str, str]) -> str   # run_id
```

### File mô hình

`models/<id>_seed<seed>.joblib`, ví dụ `models/E04_seed42.joblib`, là một dict:

| Khóa | Kiểu | Nội dung |
|---|---|---|
| `experiment` | str | `E04`, `E04T`, … |
| `seed` | int | |
| `model` | estimator | Đã fit, có `predict_proba` |
| `columns` | list[str] | Đúng thứ tự cột lúc train |
| `threshold` | float | Chọn trên validation |

### Định nghĩa metric (lớp dương là illicit = 1)

| Tên khóa | Định nghĩa |
|---|---|
| `average_precision` | `sklearn.metrics.average_precision_score`. **Metric chính để chọn mô hình.** Không báo cáo PR-AUC hình thang |
| `f1`, `precision`, `recall` | Dự đoán 1 khi `score >= threshold`, `zero_division=0` |
| `roc_auc` | `roc_auc_score` |
| `recall_at_fpr` | TPR lớn nhất trong các điểm ROC có FPR ≤ `max_fpr`. Không nội suy |
| `precision_at_k` | Precision trong `top_k` điểm cao nhất. Nếu nhiều giao dịch bằng điểm ở vị trí cắt thì lấy giá trị kỳ vọng: `(số illicit nằm trên mức cắt + số chỗ còn lại × tỷ lệ illicit trong nhóm bằng điểm) / k` |

`max_fpr`, `top_k`, seed và khoảng time step lấy từ `configs/evaluation.yaml`. Tham số mô hình và danh sách thí nghiệm lấy từ `configs/baseline.yaml`. Không viết cứng trong code.

## Luật bảo vệ tập test (time step 35–49)

- **Tuần này không ai được tính điểm dự đoán, metric hay biểu đồ nào trên tập test**, kể cả để "xem thử".
- `train_baselines.py` phải loại dòng test ngay sau khi đọc dữ liệu.
- `evaluate.py --split test` phải từ chối nếu thiếu `--unlock-test`. Nhánh này chỉ được chạy với dữ liệu giả trong unit test.
- Không so kết quả validation với con số trong paper của Weber: họ train trên 1–34 và test trên 35–49.

## Quy tắc làm việc

- Chỉ sửa file thuộc phần của mình. Thấy lỗi ở file của bên khác, hoặc thấy quy ước không hợp lý, thì hỏi Claude trước khi làm khác đi.
- **Không chạy tác vụ nặng trên máy của người dùng.** Train, đánh giá, chạy test và notebook đều làm trên Google Colab bằng `colab/week2.sh` (đã xóa, thay bằng `colab/reproduce.ipynb`). Trên máy chỉ sửa file và kiểm tra cú pháp.
- Dùng `.venv/Scripts/python.exe`. Không cài thêm package. Chạy notebook bằng `jupyter-execute`, vì Windows chặn một DLL của `nbconvert` trên máy này; không tìm cách vượt qua chính sách đó. Không `git commit`, không push.
- Không đổi tham số trong `configs/` để kết quả đẹp hơn. Tuần này chưa tuning.
- Code ngắn, theo phong cách của `src/finguard/data/`. Comment tiếng Anh, chỉ giải thích lý do. Không thêm tính năng ngoài đề bài.
- Test dùng dữ liệu giả nhỏ, không cần mạng, không cần dữ liệu thật, cả bộ chạy dưới 1 phút.
- Báo cáo trung thực: dán output thật; phần chưa chạy ghi là chưa chạy; kết quả lạ thì nêu ra, không tự giải thích cho qua.

## Tiêu chí nghiệm thu

Claude sẽ tự kiểm tra lại từng mục:

- [x] Toàn bộ `pytest` pass, gồm cả test của tuần 1.
- [x] Đủ 60 file mô hình (12 thí nghiệm × 5 seed) và 60 run mới trong MLflow.
- [x] Metric trong MLflow khớp `reports/baseline_val_runs.csv` tới 1e-9, vì cùng mô hình và cùng dữ liệu.
- [x] Chạy lại một thí nghiệm với cùng seed cho cùng kết quả.
- [x] Claude tự tính lại AP của E02 và E04 bằng script riêng và ra cùng số.
- [x] Mọi mô hình có AP cao hơn mức đoán ngẫu nhiên trên validation (0,168, bằng tỷ lệ illicit). Thấp hơn là có lỗi.
- [x] Không có số liệu dự đoán nào trên time step 35–49 ở bất kỳ đâu.
- [x] Notebook chạy hết từ đầu đến cuối, mỗi kết luận có con số đi kèm.

## Hạn chế phải ghi trong phần phân tích

1. Ngưỡng được chọn trên validation rồi F1 cũng đo trên chính validation, nên F1 (cùng precision và recall) lạc quan hơn thực tế. Vì vậy mô hình được chọn theo AP.
2. XGBoost còn dùng validation để early stopping, nên có lợi thế nhỏ so với hai mô hình kia.
3. Time step 32 chiếm 342 trong 591 illicit của validation, nên phải xem kèm kết quả từng time step.
4. Độ lệch chuẩn giữa 5 seed chỉ đo độ ngẫu nhiên khi train, không phải khoảng tin cậy về dữ liệu. Logistic Regression gần như không phụ thuộc seed, nên độ lệch bằng hoặc sát 0 là bình thường.
5. Features đã được bên phát hành chuẩn hóa trên cả 49 time step.

## Kết quả nghiệm thu (29/12/2026)

Cả 8 tiêu chí đạt. Toàn bộ lượt train chạy trên Google Colab.

- 60 mô hình, 60 run MLflow hoàn tất, MLflow khớp CSV tới 1e-9. E04 chạy lại cho kết quả giống hệt.
- Claude tính lại AP và F1 bằng script riêng cho E02, E03, E04, và AP cho E05, E06: khớp với CSV.
- `evaluate.py --split test` bị từ chối đúng như thiết kế. Không có số liệu nào trên time step 35–49.

Hai lỗi tìm thấy khi nghiệm thu, đã sửa:

1. **Ngưỡng trùng đúng điểm của một giao dịch.** Mô hình chạy trên máy khác lệch cỡ 1e-8 và đổi dự đoán. Ngưỡng nay nằm giữa hai điểm liền kề.
2. **Mô hình XGBoost lưu trên Colab không mở được trên Windows**, dù cùng phiên bản 3.5.0. Phần cây vẫn đúng, chỉ cấu hình đi kèm hỏng. Mô hình nay được lưu bằng định dạng UBJSON của XGBoost.

Đợt train được nghiệm thu chạy trước khi sửa lỗi 2, nên các file XGBoost của đợt đó chỉ dùng được trên Linux. Tuần 5 train lại baseline và phải ra đúng số liệu đã commit.
