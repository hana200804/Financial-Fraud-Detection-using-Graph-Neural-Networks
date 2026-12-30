# Phase 2: IBM AML

**Mục tiêu:** kiểm tra kết luận của Elliptic có đúng trên một bộ dữ liệu khác hẳn hay không. Elliptic có nhãn thiếu và đồ thị giao dịch → giao dịch. IBM AML (HI-Small) là dữ liệu mô phỏng, nhãn đầy đủ, node là **tài khoản** và mỗi giao dịch là một **cạnh** cần phân loại.

**Câu hỏi cần trả lời:**
1. Đặc trưng đồ thị tính tay có giúp XGBoost không?
2. Message passing có giúp mạng nơ-ron không, và truyền thêm chiều ngược có ích không?
3. GNN có vượt XGBoost có đặc trưng đồ thị không?
4. Khi bỏ `payment_format`, cột gần như lộ nhãn, các câu trả lời trên có đổi không?

| Phần | Người làm | Đề bài | File phụ trách |
|---|---|---|---|
| A. Mô hình, huấn luyện, chấm điểm | Codex | [A-codex-models.md](A-codex-models.md) | `src/finguard/ibm/gnn.py`, `scripts/{ibm_train,ibm_predict}.py`, `tests/{test_ibm_gnn,test_ibm_scripts}.py` |
| B. Dữ liệu, đặc trưng | Gemini | [B-gemini-data.md](B-gemini-data.md) | `src/finguard/ibm/{data,features}.py`, `scripts/ibm_prepare.py`, `tests/{test_ibm_data,test_ibm_features}.py` |
| C. Giao thức, cấu hình, Colab, nghiệm thu | Claude | (file này) | `src/finguard/ibm/columns.py`, `configs/ibm*.yaml`, `colab/`, `docs/` |

Sau khi A và B được merge: phần D (đánh giá, recall theo kiểu rửa tiền) và phần E (báo cáo) được giao riêng.

## Dữ liệu

Nguồn: [Altman et al. 2023](https://arxiv.org/abs/2306.16424), file `HI-Small_Trans.csv` và `HI-Small_Patterns.txt` trên [Kaggle](https://www.kaggle.com/datasets/ealtman2019/ibm-transactions-for-anti-money-laundering-aml), tải được không cần tài khoản. Claude đo trên Colab ngày 30/12/2026:

- 5.078.345 giao dịch, 515.088 tài khoản (cặp ngân hàng + số tài khoản), 15 loại tiền, 7 hình thức thanh toán, không có ô trống.
- Ngày 1–10 có 207 nghìn đến 1,1 triệu giao dịch mỗi ngày. Ngày 11–18 chỉ có tổng cộng 1.108 giao dịch, nên bị loại. Quyết định này chỉ dựa trên số giao dịch, không dựa trên nhãn.
- Train (ngày 1–6) có 3.248.921 giao dịch, 2.530 là rửa tiền (0,08%). ACH chiếm 83% số đó. Wire và Reinvestment không có giao dịch rửa tiền nào.
- Nhãn của ngày 7–10 chưa ai xem.

## Giao thức (khóa trước khi train)

- **Chia theo ngày:** train 1–6, validation 7–8, test 9–10, tức 64% / 19% / 17%. Paper chia 60/20/20 theo thời gian.
- **Chấm theo lô cuối ngày.** Điểm của giao dịch ngày `d` được dùng mọi giao dịch từ ngày `d − 2` đến hết ngày `d` (`window_days: 3`), không được dùng ngày sau `d`. Đặc trưng đồ thị của XGBoost và đồ thị của GNN dùng **cùng cửa sổ này**, nên hai bên có cùng lượng thông tin.
- Cửa sổ của ngày validation và test được chạm vào các ngày trước đó, vì lúc vận hành đã có dữ liệu đó. Chỉ dùng đặc trưng, không bao giờ dùng nhãn của giao dịch trong cửa sổ.
- **Không dùng số tài khoản hay mã ngân hàng làm đặc trưng**, giống paper.
- AP trên validation dùng để early stopping mạng nơ-ron và chọn mô hình. XGBoost dừng sớm theo `aucpr` của nó, như ở Elliptic. Ngưỡng là ngưỡng có F1 cao nhất trên validation. 5 seed như Elliptic.
- Metric như Elliptic, riêng `max_fpr` là 0,001 và `top_k` là 1000, vì tỷ lệ rửa tiền chỉ khoảng 0,1%.
- Sáu cặp so sánh trong `configs/ibm_final.yaml` được chốt trước khi train. Mô hình được chọn sẽ điền sau khi có validation và commit **trước** khi chấm test. Test chỉ mở một lần.
- Không tuning. `configs/ibm.yaml` chỉ được sửa `max_epochs` nếu bước đo thời gian trên Colab cho thấy cần, và phải sửa trước khi train chính thức.

**Đo thử trên T4 trước khi train chính thức (30/12/2026, seed 42, chỉ validation).** Dữ liệu khớp cả ba số `expected`, mọi dòng kiểu rửa tiền đều khớp một giao dịch. RAM cao nhất 7,6 GB, GPU cao nhất 5,7 GB. MLP, GINE và GINE hai chiều tự dừng ở epoch 195, 280 và 225 khi trần là 1.000. Trần được nâng từ 300 lên 500 để không cắt sớm seed nào. Không đổi siêu tham số khác.

| ID | Mô hình | Đầu vào | Dùng đồ thị |
|---|---|---|---|
| I01 | XGBoost | giao dịch | |
| I02 | XGBoost | giao dịch + 16 đặc trưng đồ thị | đặc trưng tính tay |
| I03 | MLP | giao dịch | |
| I04 | GINE | giao dịch | message theo chiều dòng tiền |
| I05 | GINE hai chiều | giao dịch | message theo cả hai chiều, trọng số riêng |
| I01N, I02N, I05N | như trên | bỏ 7 cột `format_*` | thí nghiệm phụ |

## Hợp đồng giữa A và B

### `data/processed/ibm/transactions.parquet` (B ghi, A đọc)

Sắp theo `timestamp` rồi `tx_id`, chỉ gồm ngày 1–10, index 0..n−1.

| Cột | Kiểu | Ý nghĩa |
|---|---|---|
| `tx_id` | int64 | Số thứ tự dòng trong CSV gốc, bắt đầu từ 0 |
| `timestamp` | datetime64 | |
| `time_step` | int64 | Ngày 1–10. Giữ tên này để dùng lại code đánh giá của Elliptic |
| `split` | str | `train`, `val`, `test` theo `assign_split` |
| `src`, `dst` | int64 | Mã tài khoản liên tục từ 0 |
| `label` | int64 | 0 hoặc 1 |
| `pattern` | str | Kiểu rửa tiền viết hoa như trong file (`FAN-OUT`, `CYCLE`, ...), `NONE` nếu là rửa tiền nhưng không thuộc kiểu nào, chuỗi rỗng nếu `label` bằng 0. **Không bao giờ là đầu vào của mô hình** |

### `data/processed/ibm/features.parquet` (B ghi, A đọc)

`tx_id`, `time_step` (cả hai int64) và 58 cột `float32` theo đúng thứ tự `TX_FEATURES + GRAPH_FEATURES`, cùng thứ tự dòng với file trên. `time_step` chỉ để lọc theo ngày khi đọc, không phải đặc trưng. Tên cột lấy từ `finguard.ibm.columns`, không gõ lại.

### `data/predictions/ibm/<split>/<id>.parquet` (A ghi, D đọc)

`run`, `seed`, `tx_id`, `time_step`, `label`, `score`, `threshold`, đúng định dạng mà `paired_bootstrap` đang nhận. Mỗi thí nghiệm một file để đủ RAM.

### File mô hình

`models/ibm/<id>_seed<seed>.joblib` cho XGBoost, `.pt` cho mạng nơ-ron.

## Quy tắc làm việc

- **Không chạy tác vụ nặng trên máy của người dùng**, vì máy lag và chỉ còn khoảng 3,5 GB RAM. Không tải dữ liệu IBM, không train. Phần nào được chạy test cục bộ thì ghi trong đề bài.
- Mỗi bên làm trong worktree và nhánh riêng, chỉ sửa file của mình. Không commit, không push, không cài package.
- Không sửa `configs/`, `columns.py` hay code Elliptic. Thấy hợp đồng sai hoặc thiếu thì hỏi Claude, đừng tự đổi.
- Dùng lại code có sẵn trong `src/finguard/`. Code ngắn, comment tiếng Anh và chỉ giải thích lý do.
- Colab có 12,7 GB RAM và GPU T4 16 GB. 5 triệu dòng: không dùng vòng lặp Python theo dòng, không `apply` theo nhóm.

## Tiêu chí nghiệm thu

- [ ] Test pass trên GitHub Actions, gồm toàn bộ test cũ.
- [ ] Dữ liệu khớp ba con số `expected`. Mọi dòng trong file kiểu rửa tiền khớp đúng một giao dịch có nhãn 1.
- [ ] Sửa giao dịch của ngày sau `d` không làm đổi đặc trưng hay điểm của ngày `d`. Sửa nhãn không làm đổi đặc trưng.
- [ ] Claude tính lại độc lập đặc trưng đồ thị của một mẫu giao dịch và phép tính của GINE: khớp.
- [ ] Đủ 8 thí nghiệm × 5 seed. Ghi rõ run nào chạm trần số epoch.
- [ ] Lựa chọn được commit trước khi chấm test.
