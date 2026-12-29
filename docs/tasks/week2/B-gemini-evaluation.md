# Phần B (Gemini): MLflow, đánh giá theo thời gian và phân tích

Đọc `docs/tasks/week2/README.md` trước. Chữ ký hàm, định nghĩa metric, định dạng file mô hình và luật tập test ở đó là bắt buộc.

## File được sửa

`src/finguard/tracking/mlflow_tracker.py`, `src/finguard/evaluation/temporal.py`, `scripts/evaluate.py`, `tests/test_tracker.py`, `tests/test_temporal.py`, `tests/test_evaluate.py`, `notebooks/01_eda.ipynb` (chỉ bước 0), `notebooks/02_baseline_analysis.ipynb`, `reports/baseline_val_runs.csv`, `reports/baseline_val_summary.csv`, `reports/baseline_val_by_step.csv`

## Thứ tự làm

Codex cần `mlflow_tracker.py` để chạy script train, nên làm bước 1 đầu tiên. Bước 0 làm trong lúc chờ mô hình.

### 0. Sửa `01_eda.ipynb` của tuần 1

Phần B tuần 1 đã đạt, số liệu khớp với kết quả Claude tự tính. Còn 3 điểm cần sửa:

1. Notebook chép lại hàm chia tập và danh sách cột. Thay bằng `load_processed` và `feature_columns` của `finguard.data.preprocessing`, để chỉ có một nơi định nghĩa cách chia.
2. Kết luận 4 ghi homophily là "cơ sở trực tiếp để khai thác cấu trúc đồ thị bằng GNN". Đổi thành: đây là dấu hiệu cho thấy hàng xóm có thể mang thông tin; GNN có ích hay không phải chờ thí nghiệm. Nêu thêm rằng chỉ 14,37% cạnh trên train có nhãn ở cả hai đầu.
3. Biểu đồ mục 6: chú thích đè lên điểm dữ liệu. Đưa chú thích ra ngoài vùng vẽ.

Chạy lại notebook. Mọi con số phải giữ nguyên.

### 1. `mlflow_tracker.py`

- `start_experiment`: lưu vào SQLite `<root>/mlflow.db`, tạo experiment nếu chưa có. Đường dẫn dự án có dấu cách, phải chạy được, và phải lưu đúng chỗ dù gọi từ thư mục nào.
- `log_run`: mở run, ghi params, metrics, tags, đóng run, trả về `run_id`. Nếu ghi lỗi giữa chừng thì run phải ở trạng thái FAILED, không treo ở RUNNING.
- Không lưu file mô hình vào MLflow, vì mô hình đã nằm trong `models/`.
- `test_tracker.py`: dùng `tmp_path` có dấu cách; ghi một run rồi đọc lại đúng params, metrics, tags; gọi hai lần cùng tên experiment không lỗi; run gặp lỗi có trạng thái FAILED. Test không được ghi vào `mlflow.db` thật. Tạo database SQLite của MLflow khá chậm, nên dùng chung một database cho cả file test.

### 2. `temporal.py`

- Trả về mỗi time step một dòng, tăng dần, gồm các cột: `time_step`, `n`, `illicit`, `precision`, `recall`, `f1`, `average_precision`.
- Dự đoán 1 khi `score >= threshold`, `zero_division=0`.
- Time step không có illicit: cả 4 metric là NaN, không phải 0, vì 0 sẽ bị hiểu là mô hình kém.
- `test_temporal.py`: giá trị tính tay, time step không có illicit, dữ liệu vào không theo thứ tự thời gian.

### 3. `evaluate.py`

- `main(argv=None, root=ROOT)` để test được với thư mục tạm.
- Tùy chọn `--split`, nhận `val` (mặc định) hoặc `test`, và `--unlock-test`.
- `--split test` thiếu `--unlock-test`: thoát với mã khác 0 và thông báo rõ, **trước khi đọc dữ liệu hay mô hình**.
- Đọc mọi file trong `models/`, tính điểm trên split được chọn với đúng `columns` và `threshold` đã lưu. Không chọn lại ngưỡng.
- Không tìm thấy mô hình nào thì báo lỗi rõ ràng.
- Ghi vào `reports/`:

| File | Nội dung |
|---|---|
| `baseline_<split>_runs.csv` | `experiment`, `seed` và 7 metric; mỗi mô hình một dòng |
| `baseline_<split>_summary.csv` | `experiment`, rồi `<metric>_mean` và `<metric>_std` (độ lệch chuẩn mẫu, ddof=1) |
| `baseline_<split>_by_step.csv` | `experiment`, `seed` và các cột của `metrics_by_step` |

- Sắp xếp theo experiment rồi seed, giữ đủ chữ số thập phân. Cuối cùng in bảng mean ± std.
- `test_evaluate.py`: tạo dữ liệu và mô hình giả trong thư mục tạm; kiểm tra ba file CSV; kiểm tra mean và std tính tay; kiểm tra tập test bị khóa khi thiếu `--unlock-test` và mở được khi có (chỉ với dữ liệu giả).

Codex viết `metrics.py` đầu tiên. Nếu chưa có `compute_metrics` thì làm phần khác trước, không tự viết thay.

### 4. Chạy thật và viết notebook

Khi `models/` đủ 60 file thì chạy `evaluate.py` trên validation, rồi viết `02_baseline_analysis.ipynb`. Notebook chỉ đọc 3 file `reports/baseline_val_*.csv`, không train lại và không đọc dữ liệu gốc. Chữ viết tiếng Việt.

1. Bảng E01–E06: mean ± std của cả 7 metric, sắp theo AP.
2. Biểu đồ AP của E01–E06: chấm và thanh sai số ±1 std, gộp theo mô hình, hai màu cho local và all. Kẻ đường tham chiếu 0,168 là mức đoán ngẫu nhiên.
3. Lợi ích của aggregated features: hiệu AP (all − local) của từng mô hình, tính theo từng seed rồi lấy mean ± std. Nói rõ con số này trả lời được phần nào của RQ1: đây là đồ thị đưa vào bằng feature thủ công, chưa phải GNN.
4. AP theo time step 30–34 của E02, E04, E06, kèm số illicit mỗi bước. Mô hình đứng đầu có đổi khi bỏ time step 32, hoặc khi lấy trung bình đều theo time step không?
5. Metric nghiệp vụ: Recall@1% FPR và Precision@100, giải thích ngắn cho người không chuyên.
6. Thí nghiệm phụ: thêm `time_step` làm feature (E01T–E06T) thay đổi AP bao nhiêu? Lưu ý time step ở validation nằm ngoài khoảng đã train.
7. Hạn chế: đủ 5 ý trong README, viết lại theo kết quả thật.
8. Kết luận: baseline mạnh nhất mà GNN phải vượt qua, kèm con số. Nếu chênh lệch giữa hai mô hình nhỏ hơn độ lệch giữa các seed thì nói là chưa phân biệt được.

**Biểu đồ:** matplotlib, mỗi biểu đồ một trục y, có tên trục, tiêu đề và chú thích khi có từ 2 nhóm. Local màu `#257de0`, all màu `#f47230`. Biểu đồ theo mô hình dùng tối đa 3 màu `#257de0`, `#f47230`, `#00b894` và ghi tên ngay cạnh đường. Trục y không cắt để phóng đại chênh lệch; nếu không bắt đầu từ 0 thì ghi rõ. Lưới mờ.

## Lỗi hay gặp

- Tính lại ngưỡng trong `evaluate.py`.
- Gộp điểm của 5 seed rồi tính một metric, thay vì tính từng seed rồi lấy trung bình.
- Viết kết luận trước khi có số, hoặc viết con số không có trong output của notebook.
- Dùng từ "tốt hơn đáng kể" khi chưa có kiểm định.

## Bằng chứng khi báo xong

- Output của `python -m pytest` cho toàn bộ repo.
- Output của `python scripts/evaluate.py` trên validation.
- Output của `python scripts/evaluate.py --split test`, phải bị từ chối.
- Notebook đã chạy hết: `.venv/Scripts/jupyter-execute.exe --inplace notebooks/02_baseline_analysis.ipynb`.
- Xác nhận đã mở xem từng biểu đồ, không chữ nào đè nhau hay bị cắt.
- File đã sửa, điều chưa làm hoặc chưa chắc.
