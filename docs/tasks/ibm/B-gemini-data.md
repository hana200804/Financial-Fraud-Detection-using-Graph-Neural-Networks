# IBM AML — Phần B (Gemini): dữ liệu và đặc trưng

Đọc [README.md](README.md) trước. Giao thức, hợp đồng file và quy tắc làm việc ở đó là bắt buộc.

**Thư mục làm việc:** `D:\Financial Fraud Detection using Graph Neural Networks\.worktrees\ibm-data`, nhánh `ibm-data`. Codex làm song song phần mô hình ở `.worktrees\ibm-models`.

**Đọc code:** `src/finguard/ibm/columns.py`, `configs/ibm.yaml`, `src/finguard/data/{loader,split,validation}.py`, `scripts/prepare_data.py`, `tests/test_loader.py`.

**Chỉ tạo:** `src/finguard/ibm/data.py`, `src/finguard/ibm/features.py`, `scripts/ibm_prepare.py`, `tests/test_ibm_data.py`, `tests/test_ibm_features.py`.

## Dữ liệu gốc

`HI-Small_Trans.csv` (476 MB), dòng đầu và một dòng mẫu:

```text
Timestamp,From Bank,Account,To Bank,Account,Amount Received,Receiving Currency,Amount Paid,Payment Currency,Payment Format,Is Laundering
2022/09/01 00:20,010,8000EBD30,010,8000EBD30,3697.34,US Dollar,3697.34,US Dollar,Reinvestment,0
```

Hai cột cùng tên `Account`, pandas đọc cột sau thành `Account.1`. File không sắp theo thời gian. Có 9 dòng trùng hoàn toàn với dòng khác: giữ lại.

`HI-Small_Patterns.txt` gồm nhiều khối. Mỗi dòng giao dịch có đúng 11 trường như CSV:

```text
BEGIN LAUNDERING ATTEMPT - FAN-OUT:  Max 16-degree Fan-Out
2022/09/01 00:06,021174,800737690,012,80011F990,2848.96,Euro,2848.96,Euro,ACH,1
END LAUNDERING ATTEMPT - FAN-OUT
```

Claude chỉ thấy phần đầu file. Dòng `END` và phần sau dấu `:` có thể khác ở các kiểu khác, nên hãy viết bộ đọc chịu được điều đó nhưng báo lỗi với dòng không hiểu được.

## 1. `src/finguard/ibm/data.py`

- `download(raw_dir)`: tải từng file từ `https://www.kaggle.com/api/v1/datasets/download/ealtman2019/ibm-transactions-for-anti-money-laundering-aml/<tên file>`. Phản hồi có thể là file zip hoặc file thường, xử lý cả hai. Tải vào file tạm rồi đổi tên. Có sẵn thì bỏ qua. Không cần tài khoản, đừng thêm package.
- `load_transactions(raw_dir, split)`: trả về bảng theo hợp đồng, kèm các cột cần cho đặc trưng (ngân hàng, số tiền, loại tiền, hình thức). `time_step` là số ngày tính từ 2022-09-01, bắt đầu từ 1. Tài khoản là cặp ngân hàng + số tài khoản. Bỏ ngày sau ngày cuối của `split`. Loại tiền hoặc hình thức không có trong `columns.py` thì báo lỗi.
- `load_patterns(raw_dir)`: mỗi giao dịch trong file kiểu một dòng, kèm tên kiểu.
- Gắn `pattern` bằng cách khớp **cả 11 trường**. Mã ngân hàng có thể có số 0 ở đầu. Các dòng trùng nhau hoàn toàn thì khớp lần lượt theo thứ tự xuất hiện. Dòng kiểu nào không khớp đúng một giao dịch nhãn 1 thì báo lỗi, trừ khi nó thuộc những ngày đã bị loại.

## 2. `src/finguard/ibm/features.py`

```python
transaction_features(tx) -> pd.DataFrame   # TX_FEATURES, float32, cùng index với tx
graph_features(tx, amount_z, window_days) -> pd.DataFrame   # GRAPH_FEATURES, float32, cùng index
```

**`transaction_features`**

- `amount_z`: `log1p(Amount Paid)`, trừ trung bình rồi chia độ lệch chuẩn **theo từng loại tiền trả, chỉ tính trên dòng train**. Loại tiền không có trong train hoặc độ lệch bằng 0 thì dùng trung bình và độ lệch chung của train.
- `hour`: giờ và phút trong ngày chia cho 24 giờ, từ 0 đến dưới 1.
- `same_bank`, `same_account`, `same_currency`: 0 hoặc 1.
- Các cột one-hot theo vị trí trong `CURRENCIES` và `PAYMENT_FORMATS`.

**`graph_features`.** Với giao dịch ngày `d`, chỉ dùng các giao dịch từ ngày `d − window_days + 1` đến hết ngày `d`. **Bỏ giao dịch tự chuyển** (`src == dst`) khỏi mọi phép đếm, nhưng bản thân chúng vẫn có đủ 16 đặc trưng.

| Cột | Ý nghĩa trong cửa sổ |
|---|---|
| `src_out_tx`, `src_in_tx`, `dst_out_tx`, `dst_in_tx` | Số giao dịch đi và đến của tài khoản gửi, của tài khoản nhận |
| `src_out_partners`, `src_in_partners`, `dst_out_partners`, `dst_in_partners` | Số tài khoản đối tác khác nhau, theo chiều tương ứng |
| `pair_tx`, `pair_back_tx` | Số giao dịch `src → dst`, số giao dịch `dst → src` |
| `src_out_today`, `dst_in_today` | Số giao dịch đi của `src` và đến của `dst`, chỉ trong ngày `d` |
| `src_out_amount_mean`, `src_out_amount_std` | Trung bình và độ lệch chuẩn tổng thể (`ddof=0`) của `amount_z` các giao dịch đi của `src` |
| `dst_in_amount_mean`, `dst_in_amount_std` | Như trên với giao dịch đến của `dst` |

Không có giao dịch nào để tính thì ghi 0. Không dùng nhãn, `pattern` hay hình thức thanh toán ở đây, vì các thí nghiệm `N` phải thật sự không thấy `payment_format`.

**Tốc độ và RAM:** 5 triệu dòng, 10 ngày, mục tiêu dưới 5 phút và dưới 8 GB trên Colab 2 CPU. Gộp nhóm theo từng ngày bằng thao tác vector của pandas hoặc NumPy.

## 3. `scripts/ibm_prepare.py`

Đọc `configs/ibm.yaml`, tải, kiểm tra ba số `expected` (sai thì dừng, nêu số thực tế), ghi hai file parquet theo hợp đồng bằng cách ghi tạm rồi đổi tên. In số dòng và số tài khoản, số nhãn 1 của **train và validation**, thời gian từng bước. **Không in nhãn hay `pattern` của test.**

## 4. Test

Dữ liệu giả nhỏ, không mạng. Mỗi file dưới 20 giây.

- Đọc CSV mẫu: hai cột `Account`, mã ngân hàng có số 0 ở đầu, thứ tự thời gian, `tx_id` là số dòng gốc, bỏ ngày 11 trở đi.
- Cùng số tài khoản nhưng khác ngân hàng là hai tài khoản.
- Gắn kiểu: đủ tám kiểu, dòng trùng, giao dịch rửa tiền không thuộc kiểu nào (`NONE`), dòng kiểu không khớp thì lỗi.
- 16 đặc trưng khớp với một bản tính bằng vòng lặp Python viết riêng trong test, trên đồ thị ngẫu nhiên có giao dịch lặp, tự chuyển và hai chiều.
- Sửa hoặc xóa giao dịch của ngày sau `d`, hay của ngày cũ hơn cửa sổ, không làm đổi đặc trưng đồ thị của ngày `d`.
- Sửa số tiền ở validation hoặc test không làm đổi `amount_z` của train. Sửa nhãn và `pattern` không làm đổi đặc trưng nào.
- Đúng tên, thứ tự và kiểu cột theo `columns.py`, không có NaN.

Được chạy **đúng hai file test của mình** trên máy này, vì chúng nhẹ:

```powershell
$env:PYTHONPATH='src'; & 'D:\Financial Fraud Detection using Graph Neural Networks\.venv\Scripts\python.exe' -m pytest tests/test_ibm_data.py tests/test_ibm_features.py -q
```

Không chạy cả bộ test, không tải dữ liệu thật.

## Khi báo xong

- Output của lệnh test trên.
- Bảng đối chiếu: mỗi yêu cầu ở mục 1–4 nằm ở file và dòng nào.
- Chỗ nào chưa chắc với dữ liệu thật, nhất là định dạng `HI-Small_Patterns.txt`.
