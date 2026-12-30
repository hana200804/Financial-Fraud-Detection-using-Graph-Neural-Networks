# IBM AML — Phần E2 (Gemini): hình

**Thư mục làm việc:** `D:\Financial Fraud Detection using Graph Neural Networks\.worktrees\ibm-figures`, nhánh `ibm-figures`. Codex viết báo cáo song song ở nhánh `ibm-report` và sẽ dùng đúng hai tên file hình dưới đây.

**Chỉ sửa hoặc tạo:** `scripts/make_figures.py`, `tests/test_make_figures.py`, `docs/figures/ibm_ap.png`, `docs/figures/ibm_patterns.png`.

**Đọc trước:** `scripts/make_figures.py`, `tests/test_make_figures.py`, `configs/ibm.yaml`, bốn hình đang có trong `docs/figures/`.

## Việc cần làm

Thêm hai hình vào `scripts/make_figures.py`, cùng kiểu dáng, màu và hàm trợ giúp với các hình đang có. Đừng viết lại các hình cũ, và bốn hình cũ phải giữ nguyên nội dung.

1. **`ibm_ap.png`**: AP validation và test của 8 thí nghiệm IBM, dạng chấm nối nằm ngang như `test_ap.png`, sắp theo AP test. Dùng lại phần vẽ của `plot_test_ap` nếu tách ra được gọn, đừng chép lại. Nguồn: `ibm_val_summary.csv`, `ibm_test_summary.csv`.
2. **`ibm_patterns.png`**: tỷ lệ giao dịch rửa tiền được phát hiện (`recall`) theo từng kiểu trên test, của I01, I02 và I05. Mỗi kiểu một hàng, ba dấu khác cả màu lẫn hình dạng, nhãn hàng kèm số giao dịch, ví dụ `Fan-out (n = 123)`. Sắp theo recall của I02. Kiểu `NONE` ghi là "Không thuộc kiểu nào" và đặt cuối. Nguồn: `ibm_test_patterns.csv`.

Tên hiển thị:

| ID | Tên |
|---|---|
| I01 | XGBoost, chỉ giao dịch |
| I02 | XGBoost + đặc trưng đồ thị |
| I03 | MLP |
| I04 | GINE, theo dòng tiền |
| I05 | GINE hai chiều |
| I01N, I02N, I05N | tên tương ứng, thêm ", bỏ hình thức" |

Mô hình ở `selected` trong `configs/ibm_final.yaml` có thêm ", được chọn", như E05 ở hình cũ. Tiêu đề hình nêu đúng điều hình cho thấy, đọc số rồi mới viết. Chữ tiếng Việt có dấu, không chữ nào đè nhau, nền trắng.

## Kiểm tra

- Cập nhật `tests/test_make_figures.py`: CSV giả cho ba nguồn mới, đủ 6 hình, thiếu CSV thì báo lỗi nêu tên file.
- Được chạy trên máy: `scripts/make_figures.py` và `pytest tests/test_make_figures.py`, với `$env:PYTHONPATH='src'` và `D:\Financial Fraud Detection using Graph Neural Networks\.venv\Scripts\python.exe`. Không chạy gì khác.
- **Mở từng hình mới ra xem** trước khi báo xong.
- Chạy script sẽ ghi lại cả bốn hình cũ. Nếu chúng chỉ khác metadata thì trả về bản trong git bằng `git checkout -- docs/figures/{test_ap,drift,hybrid_leakage,edge_ablation}.png`.

Không commit, không push. Báo: output `pytest`, mô tả ngắn mỗi hình cho thấy điều gì kèm số, điểm chưa chắc.
