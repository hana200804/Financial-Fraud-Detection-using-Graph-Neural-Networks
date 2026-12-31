# Đợt 5 — Phần hình (Gemini)

**Thư mục làm việc:** `D:\Financial Fraud Detection using Graph Neural Networks\.worktrees\research-figures`, nhánh `research-figures`. Codex viết báo cáo song song ở nhánh `research-report` và sẽ dùng đúng tên hình dưới đây.

**Chỉ tạo:** `scripts/research_figures.py`, `tests/test_research_figures.py`. Hình thật sẽ được vẽ khi có kết quả, lượt này chưa commit hình nào.

**Đọc trước:** `scripts/make_figures.py` (dùng lại `style_axis`, `save`, `STYLE` và các màu, import chứ đừng chép), `tests/test_make_figures.py`, `configs/research.yaml`, phần giao thức trong `docs/tasks/research/README.md`.

## Năm hình

Mọi hình lấy `k` bằng `queue.primary_k` trong `configs/research.yaml` (100), trừ hình 1. File nguồn nằm trong `reports/`.

**1. `research_budget.png`** — Số vụ tìm được theo ngân sách. Trục ngang là `k` (thang log, chỉ ghi nhãn 20, 50, 100, 200, 500), trục dọc là trung bình `attempts` qua các seed. Ba đường `tx`, `minute`, `day_end`, có tên ngay cuối đường. Đường ngang mờ là `attempts_total`.
Nguồn `research_r1_runs.csv`: `run, seed, k, attempts, attempts_total, reviewed, illicit, none, illicit_total, none_total`.

**2. `research_comparisons.png`** — Mọi phép so sánh trên một hình. Mỗi hàng một cặp `a − b`, chấm là chênh lệch tương đối theo phần trăm (`difference / attempts_b`), thanh ngang là khoảng tin cậy (`low / attempts_b`, `high / attempts_b`). Vạch liền ở 0, vạch đứt ở +5%. Hàng có `better` đúng thì chấm đặc, không thì chấm rỗng. Bên phải ghi số vụ dạng `210 so với 195`. Nhóm theo câu hỏi, đúng thứ tự R1, R2, R4, R5, phép thử hình thức.
Nguồn `research_{r1,r4,r5,format}_comparisons.csv`: `a, b, k, attempts_a, attempts_b, difference, low, high, relative, none_a, none_b, better`. Riêng `research_r2_comparisons.csv` có thêm `period` (lấy `confirm`), và `a` có dạng `cap:m=2`. `attempts_b` bằng 0 thì bỏ hàng đó và ghi chú dưới hình.

**3. `research_policies.png`** — R2. Mỗi cách chọn một hàng, mỗi mức `m` một dấu khác cả màu lẫn hình dạng, trục ngang là trung bình `attempts` qua các seed ở `period == "confirm"`. Vạch dọc là đối chứng `transaction` (có `m` trống).
Nguồn `research_r2_policies.csv`: `policy, m, k, seed, period, attempts, attempts_total, illicit, none, none_total`.

**4. `research_blindspot.png`** — R3. Hai khung cạnh nhau, chung trục ngang là phần lượt mở dành cho mô hình phụ (0, 5, 10, 20, 100%, cách đều nhau). Khung trái: trung bình `attempts`. Khung phải: trung bình `none`. Lấy `period == "confirm"`.
Nguồn `research_r3_shares.csv`: `share, k, seed, period, attempts, attempts_total, illicit, none, none_total`.

**5. `research_final.png`** — Kết luận có đứng vững trên LI-Small không. Như hình 2, nhưng mỗi cặp có hai thanh: HI-Small (nguồn như hình 2) và LI-Small (cùng tên file, thay `research_` bằng `research_final_`). Chỉ vẽ các cặp có trong cả hai. Với R2 của LI-Small lấy `period == "all"`. Chưa có file `research_final_*` nào thì bỏ qua hình này và in ra một dòng nói vậy.

Tên hiển thị:

| Tên trong bảng | Trên hình |
|---|---|
| `tx` | Chỉ giao dịch |
| `minute` | Chấm từng phút |
| `day_end` | Chấm cuối ngày |
| `gnn` | GNN chỉ nhìn quá khứ |
| `blend` | GNN + XGBoost |
| `delay_1`, `delay_3` | Nhãn trễ 1 ngày, Nhãn trễ 3 ngày |
| `frozen` | Không cập nhật |
| `full` | Cập nhật, đủ nhãn |
| `reviewed` | Cập nhật, chỉ nhãn đã mở |
| `reviewed_random` | Cập nhật, 5 lượt ngẫu nhiên |
| `minute_noformat` | Bỏ hình thức thanh toán |
| `transaction`, `cap`, `cap_memory` | Theo điểm, Trần mỗi tài khoản, Trần nhớ 3 ngày |
| `account_max`, `account_top3`, `component` | Theo tài khoản (điểm cao nhất), Theo tài khoản (ba điểm cao nhất), Theo cụm |

Tiêu đề hình lúc này chỉ mô tả, chưa kết luận, vì chưa có số. Chữ có dấu, không chữ nào đè nhau, nền trắng, đọc được khi thu còn 800 px. Không chỉ dùng màu để phân biệt.

## Yêu cầu

- `main(root=ROOT)` vẽ mọi hình có đủ nguồn. Thiếu một file (trừ `research_final_*`) thì báo lỗi nêu tên file, đừng vẽ thiếu mà im lặng.
- Hình 2 và 5 dùng chung một hàm vẽ. Cả file khoảng 200 dòng trở xuống.
- Test với CSV giả trong `tmp_path`: đủ năm hình, thiếu file thì báo đúng tên, không có `research_final_*` thì còn bốn hình, và phần đọc bảng cho đúng số phần trăm cùng khoảng tin cậy ở một ví dụ tính tay (kể cả hàng âm và hàng `attempts_b == 0`).
- Được chạy: `pytest tests/test_research_figures.py -p no:cacheprovider` với `$env:PYTHONPATH='src'` và `D:\Financial Fraud Detection using Graph Neural Networks\.venv\Scripts\python.exe`. Vẽ thử bằng CSV giả vào một thư mục tạm **ngoài repo**, rồi **mở từng hình ra xem**. Không để hình hay CSV giả trong repo.

Không commit, không push. Báo: output `pytest`, số dòng, mô tả từng hình thử, điểm chưa chắc.
