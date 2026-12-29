# Phần B (Gemini): Drift, độ bất định và phân tích lỗi

Đọc `docs/tasks/week5/README.md` trước.

## File được sửa

`src/finguard/evaluation/drift.py`, `src/finguard/evaluation/uncertainty.py`, `scripts/analyze_final.py`, `tests/test_drift.py`, `tests/test_uncertainty.py`, `tests/test_analyze_final.py`, `notebooks/05_final_analysis.ipynb`

## Việc cần làm

### 1. `drift.py`

```python
psi_by_step(nodes: pd.DataFrame, columns: list[str], bins: int = 10) -> pd.DataFrame  # feature, time_step, psi
```

- Biên của các khoảng lấy theo phân vị trên **train (1–29)**, mở hai đầu ra vô cực. Bỏ biên trùng, vì nhiều feature có rất nhiều giá trị giống nhau; feature chỉ còn một khoảng thì PSI bằng 0.
- Tính cho mọi time step 1–49, dùng mọi giao dịch, không cần nhãn. Cộng một lượng nhỏ vào tỷ lệ để tránh log(0), ghi rõ giá trị đó.
- Có sẵn các time step train làm nền: PSI của time step test chỉ đáng chú ý khi vượt mức dao động thường thấy trong train.

### 2. `uncertainty.py`

```python
paired_bootstrap(frame: pd.DataFrame, a: str, b: str, samples: int, seed: int) -> pd.DataFrame
# mỗi metric một dòng: metric, difference, low, high
```

- Lấy mẫu lại giao dịch **trong từng time step**, cùng một mẫu cho cả hai mô hình và mọi seed. Với mỗi mẫu: tính AP và F1 cho từng seed, lấy trung bình trên seed, rồi lấy hiệu a − b. Khoảng tin cậy 95% theo phân vị.
- Điều này đo độ bất định do giao dịch nào được gán nhãn, trên đúng 15 time step này. Nó **không** đo việc tương lai có thể khác, và notebook phải nói rõ như vậy.
- Mẫu không còn giao dịch illicit nào thì báo lỗi, không bỏ qua.

### 3. `analyze_final.py`

Khóa hai lớp như README. Đọc `test_scores.parquet` và `configs/final.yaml`, ghi `final_drift.csv` và `final_comparisons.csv`. Với mỗi cặp trong `comparisons`, tính trên ba giai đoạn: toàn bộ test, trước `drift_step`, từ `drift_step` trở đi (cột `period`).

### 4. Test

- PSI: phân phối giống hệt train cho giá trị gần 0; dịch hẳn một phía cho giá trị lớn; feature hằng số cho 0; đổi dữ liệu test không làm đổi biên.
- Bootstrap: hai mô hình giống hệt nhau cho hiệu đúng bằng 0; mô hình hoàn hảo so với mô hình ngẫu nhiên có cả khoảng tin cậy nằm trên 0; cùng seed cho cùng kết quả; mỗi mẫu giữ nguyên số giao dịch của từng time step.
- Script: khóa hoạt động trước khi đọc file; đủ ba giai đoạn cho mỗi cặp.

### 5. `05_final_analysis.ipynb`

Chỉ đọc `reports/*.csv` và `test_scores.parquet`.

1. Nhắc lại giao thức và mô hình được chọn trước khi mở test.
2. Bảng mọi thí nghiệm: AP và F1 trên validation cạnh test. Nói rõ mô hình nào tụt nhiều nhất.
3. Đối chiếu với Weber et al. 2019 (RF 0,788; RF + embedding 0,796; GCN 0,628; Skip-GCN 0,705 về F1 illicit). Ghi rõ khác biệt: paper train trên 1–34, ở đây train trên 1–29 và chọn ngưỡng trên 30–34.
4. RQ1 và RQ2: hiệu từng cặp với khoảng tin cậy, tách trước và sau time step 43.
5. RQ3: F1 và AP theo time step 35–49 của mô hình tốt nhất mỗi nhóm; số illicit mỗi bước nằm ở biểu đồ riêng bên dưới, cùng trục x. PSI của nhóm local và nhóm aggregated theo time step.
   - Phân biệt hai cách hỏng: thứ hạng sai (AP giảm) và ngưỡng lỗi thời (AP còn tốt nhưng F1 giảm).
6. Phân tích lỗi của mô hình được chọn: giao dịch illicit bị bỏ sót và licit bị báo nhầm, theo time step, bậc của node, tỷ lệ hàng xóm không nhãn. So với nhóm được đoán đúng, không chỉ mô tả nhóm sai.
7. RQ4: biểu đồ phân tán AP trên test theo `snapshot_ms`, trục x thang log.
8. Hạn chế: feature được nhà phát hành chuẩn hóa trên cả 49 time step; validation chỉ có 5 time step và một bước chiếm hơn nửa số illicit; thời gian thật giữa các bước không được công bố; nhãn licit và illicit không phải mẫu ngẫu nhiên của mọi giao dịch.
9. Kết luận: để dòng "Chờ kết quả Colab".

Quy tắc biểu đồ như các tuần trước. Không viết sẵn kết luận.

## Bằng chứng khi báo xong

Output `py_compile`, kiểm tra JSON và `ast.parse` cho notebook, bảng đối chiếu yêu cầu với số dòng, và điểm chưa chắc. Xác nhận không đọc nhãn hay điểm test thật.
