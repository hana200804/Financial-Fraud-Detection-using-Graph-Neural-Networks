# Tuần 5: Đánh giá cuối, drift và phân tích lỗi

**Câu hỏi cần trả lời:**
1. Trên dữ liệu tương lai (time step 35–49), đồ thị có giúp không, và cách dùng đồ thị nào tốt nhất? (RQ1, RQ2)
2. Các mô hình phản ứng thế nào với biến động ở time step 43? (RQ3)
3. Đổi lại chất lượng đó, mỗi mô hình tốn bao nhiêu khi dự đoán? (RQ4)

| Phần | Người làm | Đề bài | File phụ trách |
|---|---|---|---|
| A. Dự đoán trên test, chi phí inference | Codex | [A-codex-final.md](A-codex-final.md) | `scripts/{predict_test,benchmark_inference}.py`, `tests/{test_predict_test,test_benchmark}.py` |
| B. Drift, độ bất định, phân tích lỗi | Gemini | [B-gemini-drift.md](B-gemini-drift.md) | `src/finguard/evaluation/{drift,uncertainty}.py`, `scripts/analyze_final.py`, `tests/{test_drift,test_uncertainty,test_analyze_final}.py`, `notebooks/05_final_analysis.ipynb` |
| C. Khóa cấu hình, Colab, nghiệm thu | Claude | (file này) | `configs/final.yaml`, `colab/`, `docs/`, `README.md` |

Nhánh git: `week-5-final-evaluation`. Claude commit và mở PR; hai bên không tự commit, không đổi nhánh.

## Thứ tự bắt buộc

1. Có đủ kết quả validation của tuần 2, 3, 4.
2. Claude điền `configs/final.yaml`: mô hình được chọn và các cặp so sánh, **chỉ dựa vào validation**, rồi commit.
3. Claude báo người dùng.
4. Mở tập test **một lần**. Sau đó không train lại, không đổi ngưỡng, không đổi mô hình được chọn.

Vì vậy mọi thí nghiệm đều được báo cáo trên test, kể cả khi kết quả xấu. Mô hình được chọn trên validation không đứng đầu trên test cũng là một kết quả cần viết rõ.

## `configs/final.yaml`

```yaml
selected: null            # {experiment: E05, mode: null}, chọn theo AP trung bình trên validation
comparisons: []           # [{name: ..., a: E09, b: E07}], cặp so sánh chốt trước; id của hybrid viết là E15/holdout
drift_step: 43
bootstrap: {samples: 1000, seed: 42}
```

## Quy ước chung

**Bảng dự đoán** `data/predictions/test_scores.parquet` (không đưa lên git), do A ghi, B đọc:

| Cột | Ý nghĩa |
|---|---|
| `run` | `E05` hoặc `E15/holdout` |
| `seed` | seed của mô hình |
| `tx_id`, `time_step`, `label` | giao dịch có nhãn, time step 35–49 |
| `score`, `threshold` | điểm float64 và ngưỡng đã lưu cùng mô hình |

**Báo cáo** (đưa lên git, trong `reports/`):

| File | Người ghi | Nội dung |
|---|---|---|
| `final_test_{runs,summary,by_step}.csv` | A | 7 metric, qua `write_reports` với `keys=["run"]` |
| `inference_cost.csv` | A | chi phí dự đoán của từng `run` |
| `final_drift.csv` | B | drift của feature theo time step |
| `final_comparisons.csv` | B | hiệu AP và F1 của từng cặp, kèm khoảng tin cậy |

## Luật chung

- Cả hai script đọc nhãn hoặc điểm test (`predict_test.py`, `analyze_final.py`) phải dừng nếu thiếu `--unlock-test`, **trước khi** đọc bất kỳ file nào, giống `evaluate.py`. Chúng cũng dừng nếu `selected` là `null`.
- **Không chạy gì nặng trên máy của người dùng**: không `pytest`, train, đánh giá hay notebook. Chỉ sửa file và chạy `py_compile`. GitHub Actions chạy test, Colab chạy phần còn lại.
- Test chỉ dùng dữ liệu giả.
- Chỉ sửa file của mình. Không cài package, không đổi `configs/`. Code ngắn, dùng lại hàm sẵn có.

## Tiêu chí nghiệm thu

- [ ] Test pass trên GitHub Actions.
- [ ] `final.yaml` được commit trước lần chạy có `--unlock-test`, kiểm tra được bằng lịch sử git.
- [ ] 1.083 giao dịch illicit và 15.587 licit cho mỗi mô hình; mỗi thí nghiệm đủ 5 seed.
- [ ] Claude tính lại AP và F1 từ `test_scores.parquet` bằng script riêng, khớp với CSV.
- [ ] Khoảng tin cậy có kiểm tra bằng dữ liệu giả đã biết đáp án.
- [ ] Kết luận nêu cả phần không như mong đợi.
