# Codex: GNN học riêng nhóm `NONE` (N7)

**Mục tiêu:** cho GNN của R4 học riêng `NONE`, với đúng thông tin mà XGBoost đã có, để so công bằng.

**Thư mục làm việc:** `D:\Financial Fraud Detection using Graph Neural Networks\.worktrees\none-gnn-train`, nhánh `none-gnn-train`.

**Dùng skill:** `mle-workflow`, `tdd-workflow`, `ponytail`, `verification-loop`. Skill nào không có thì bỏ qua.

**Chỉ tạo:** `scripts/none_gnn.py`, `tests/test_none_gnn.py`. **Chỉ sửa:** `scripts/research_gnn.py` (mở rộng các hàm có sẵn). Không sửa `event_gnn.py`, config hay `colab/research.sh`, không thêm thư viện.

## Đọc trước

- [README.md](README.md), mục **N7** và "Hợp đồng dữ liệu". `configs/none_gnn.yaml`.
- `scripts/research_gnn.py`: gần như mọi thứ đã có ở đây (học, chọn cấu hình, chạy tiếp sau khi bị ngắt, ghi file). `scripts/research_train.py`: `read_block` và cách `only_none` bỏ giao dịch thuộc vụ.

## Việc 1. Mở rộng `research_gnn.py`

Thêm tham số có giá trị mặc định, để R4 và `research_final.py` chạy **đúng như cũ**. Dùng lại `fit`, `run_pilot`, `run_main`, đừng chép.

- **Cột:** đọc thêm các khối ngoài `tx`. Mọi khối phải trùng `tx_id` và `time_step` với `transactions.parquet`. Cột ngoài `tx` đi qua `asinh`, rồi trừ trung bình và chia độ lệch chuẩn tính **chỉ trên ngày 1–4** (`replay.amount_fit`). Cột có độ lệch chuẩn 0 thì chia cho 1. Giá trị không hữu hạn thì báo lỗi kèm tên cột. Cột của `tx` giữ nguyên.
- **Nhãn:** khi chỉ học `NONE`, giao dịch thuộc vụ (`attempt` khác `""` và khác `"NONE"`) không được nằm trong phần học và phần dừng sớm, nhưng vẫn là hàng xóm trong đồ thị và vẫn được chấm điểm ở ngày `d`.
- **File:** tên file điểm và thư mục tạm theo tên lượt, để hai lượt chạy song song trên cùng một máy mà không đụng nhau.

HI-Small có khoảng 4,8 triệu dòng, khối rộng nhất có 116 cột. Ghép cột theo cách không giữ hai bản sao đầy đủ trong RAM cùng lúc. GPU là T4 16 GB và hai lượt sẽ chạy cùng lúc.

## Việc 2. `scripts/none_gnn.py`

`python scripts/none_gnn.py --run none_gnn|none_gnn_both [--device cuda|cpu]`, và `main(argv=None, root=ROOT)`.

1. Đọc `configs/research.yaml` (`gnn`, `folds`, `replay`), `configs/none_gnn.yaml` (`runs`, `pilot`) và các seed trong `configs/evaluation.yaml`. `pilot` của `none_gnn.yaml` thay cho `gnn.pilot`.
2. Dựng đồ thị với `blocks` và `memory` của lượt đó.
3. Chọn cấu hình trên ngày 1–5, ghi `reports/<lượt>_pilot.csv`.
4. Chạy năm ngày, năm seed, ghi `data/predictions/research/<lượt>.parquet`. Bị ngắt thì chạy lại là tiếp tục, xong rồi thì bỏ qua.

Không tính `none_blend` ở đây.

## Việc 3. Bài kiểm tra

Dùng lại cách dựng thư mục thử trong `tests/test_event_gnn.py`.

1. Lượt R4 cho **đúng cùng điểm** trước và sau khi sửa `research_gnn.py` (cùng seed, chạy CPU). Nêu rõ cách bạn kiểm tra trong báo cáo.
2. Đổi nhãn của giao dịch thuộc vụ không làm đổi điểm của lượt `NONE`. Đổi nhãn hay đổi cột của giao dịch từ ngày `d` về sau không làm đổi phần học của ngày `d`.
3. Đổi một giao dịch ở cùng phút hoặc về sau không làm đổi điểm của giao dịch đang xét, với `memory` 14.400 và có đủ bốn khối.
4. Trung bình và độ lệch chuẩn chỉ lấy từ ngày 1–4.
5. Cả hai lượt chạy hết trên CPU với dữ liệu nhỏ, bị ngắt giữa chừng thì chạy tiếp cho cùng kết quả với chạy một mạch.

## Kiểm tra

Hai lệnh dưới chạy song song được. Mỗi lệnh nên xong trong một phút.

```powershell
$env:PYTHONPATH = "src"
& "D:\Financial Fraud Detection using Graph Neural Networks\.venv\Scripts\python.exe" -m pytest tests/test_none_gnn.py -q -p no:cacheprovider
& "D:\Financial Fraud Detection using Graph Neural Networks\.venv\Scripts\python.exe" -m pytest tests/test_event_gnn.py tests/test_research_final.py -q -p no:cacheprovider
```

Không chạy dữ liệu thật. Claude chạy trên Colab.

## Khi báo xong

Commit trên nhánh `none-gnn-train`, không push. Báo bằng tiếng Việt có dấu: skill đã dùng, output `pytest`, ước lượng RAM và bộ nhớ GPU cho 4,8 triệu dòng, điểm chưa chắc. Càng sớm càng tốt vì lượt chạy trên Colab đang chờ phần này.
