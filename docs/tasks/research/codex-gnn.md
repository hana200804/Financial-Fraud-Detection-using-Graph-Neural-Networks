# Codex: GNN chỉ nhìn về quá khứ (R4)

**Mục tiêu:** một GNN chấm được từng giao dịch lúc nó tới, dùng đúng những gì bộ đặc trưng `minute` được biết, để trả lời công bằng câu "GNN có thêm gì so với XGBoost".

**Thư mục làm việc:** `D:\Financial Fraud Detection using Graph Neural Networks\.worktrees\research-gnn`, nhánh `research-gnn`.

**Dùng skill:** `mle-workflow`, `pytorch-patterns`, `tdd-workflow`, `ponytail`, `verification-loop`. Skill nào không có thì bỏ qua. Skill yêu cầu commit thì không làm bước đó.

**Chỉ tạo:** `src/finguard/replay/event_gnn.py`, `scripts/research_gnn.py`, `tests/test_event_gnn.py`. **Chỉ sửa:** `colab/research.sh` (thêm chặng `r4`). Không sửa `configs/research.yaml`, không thêm thư viện.

## Đọc trước

- [README.md](README.md): giao thức, đoạn "Thí nghiệm R4" và "File điểm". `configs/research.yaml`: mục `gnn`, `folds`, `replay`.
- `scripts/research_train.py`: cách chia ngày, đọc dữ liệu, ghi điểm. `src/finguard/replay/history.py`: quy ước thời gian.
- `src/finguard/ibm/gnn.py`: GNN của v1, để biết vì sao không dùng lại được. Nó truyền thông tin trên cả ngày.

## Mô hình

Đỉnh của đồ thị là **giao dịch**, không phải tài khoản. Giao dịch `i` từ `a` tới `b` ở phút `t` nhận thông tin từ bốn danh sách:

1. tiền ra trước đó của `a`,
2. tiền vào trước đó của `a`,
3. tiền ra trước đó của `b`,
4. tiền vào trước đó của `b`.

Mỗi danh sách lấy tối đa `neighbours` giao dịch **gần nhất**, có phút trong `[t − 4320, t)`. Giao dịch cùng phút không được vào danh sách. Có nhiều hơn mức đó thì lấy phút lớn nhất, hòa phút thì `tx_id` lớn nhất. Bỏ giao dịch tự chuyển khỏi vai trò hàng xóm, như `history.py`.

Vì hàng xóm luôn ở phút trước, hai lớp truyền tin vẫn không nhìn thấy tương lai: lớp thứ hai dùng trạng thái của `j`, vốn chỉ gồm những gì có trước `j`.

- Đầu vào của mỗi giao dịch: 42 cột trong `tx.parquet`. **Không đưa 45 đặc trưng lịch sử vào.** Nếu đưa vào thì không biết điểm tăng nhờ GNN hay nhờ chúng.
- Mỗi lớp: với từng danh sách, biến đổi (trạng thái hàng xóm, khoảng cách thời gian `log1p(t − t_j)`, có cùng đối tác với `i` hay không), rồi gộp trung bình và lớn nhất. Ghép bốn danh sách với trạng thái của `i`. Danh sách rỗng cho vector 0.
- Hàm mất mát: BCE. Mỗi epoch lấy mọi giao dịch rửa tiền và `negatives` giao dịch hợp pháp cho mỗi giao dịch rửa tiền, chọn lại mỗi epoch.
- Dừng sớm theo AP trên **toàn bộ** ngày kiểm tra, không lấy mẫu.

## Yêu cầu về tốc độ

Chạy trên GPU T4 (15 GB) và RAM 51 GB. Tổng 8 lượt thử cộng 25 lượt chính nên xong trong khoảng 2 giờ, tức khoảng 3–4 phút mỗi lượt. Gợi ý:

- Bảng hàng xóm chỉ tính một lần cho cả 5 triệu giao dịch, bằng `searchsorted` như `history.py`, lưu `int32`.
- Lúc huấn luyện, mỗi lô mở rộng hai lớp hàng xóm.
- Lúc chấm, tính trạng thái lớp 1 cho mọi giao dịch cần tới, rồi lớp 2, theo từng khối. Không mở rộng lại từng lô.

Có cách gọn hơn thì dùng, miễn là kết quả của hai đường tính (huấn luyện và chấm) giống nhau, và có test cho điều đó.

## `scripts/research_gnn.py`

1. Không có GPU thì dừng, trừ khi có `--device cpu`.
2. **Lượt thử:** tám cấu hình trong `gnn.pilot`, chỉ đọc nhãn ngày 1–5. Ghi `reports/research_r4_pilot.csv`. Chọn AP ngày 5 cao nhất, hòa thì lấy cấu hình đứng trước. File đã có thì dùng lại, không thử lần nữa.
3. **Lượt chính:** năm ngày chấm × năm seed, chia ngày như `research_train.py`. Ghi `data/predictions/research/gnn.parquet`.
4. `blend.parquet`: với mỗi seed và mỗi ngày, lấy thứ hạng (`review_rank`) của `gnn` và `minute`, điểm bằng âm trung bình hai thứ hạng.
5. Mất kết nối giữa chừng thì chạy lại phải bỏ qua những lượt đã xong.
6. In thời gian mỗi lượt, epoch tốt nhất, AP ngày kiểm tra, RAM và bộ nhớ GPU cao nhất.

## `tests/test_event_gnn.py`

1. Bảng hàng xóm khớp cách tính trực tiếp, lặp từng dòng, trên dữ liệu ngẫu nhiên có cặp lặp, giao dịch cùng phút, tự chuyển và tài khoản mới. Kiểm tra biên 4320 phút.
2. **Không nhìn thấy tương lai:** đổi, thêm, xóa mọi giao dịch từ phút `t` trở đi thì điểm của giao dịch trước phút `t` không đổi. Kiểm tra trên điểm cuối cùng của mô hình hai lớp, không chỉ trên bảng hàng xóm.
3. Hai đường tính cho cùng một điểm.
4. Mô hình học được một ca nhỏ mà chỉ nhìn giao dịch đơn lẻ thì không giải được, ví dụ "tiền vừa vào `a` từ một nguồn cụ thể".
5. Lượt thử không đọc nhãn sau ngày 5: đổi các nhãn đó thì cấu hình được chọn không đổi.
6. Chạy cả script trên dữ liệu nhỏ với `--device cpu`, rồi chạy lại để thấy các lượt đã xong được bỏ qua.

## Kiểm tra

```powershell
$env:PYTHONPATH = "src"
& "D:\Financial Fraud Detection using Graph Neural Networks\.venv\Scripts\python.exe" -m pytest tests/test_event_gnn.py -q -p no:cacheprovider
```

Bộ test này nên xong trong một phút. Chặng `r4`: thiếu `minute.parquet` thì chạy `research_train.py --views minute` trước, rồi `research_gnn.py`. `bash -n colab/research.sh` không lỗi. Claude chạy thật trên Colab. **Không đụng tới `LI-Small`.**

## Khi báo xong

Không commit, không push. Báo bằng tiếng Việt có dấu: skill đã dùng, output `pytest`, ước lượng thời gian và bộ nhớ trên T4 cùng cách ước lượng, điểm chưa chắc.
