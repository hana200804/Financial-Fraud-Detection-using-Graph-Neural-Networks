# Gemini: chấm, so sánh và hình cho GNN (N7)

**Mục tiêu:** biến bốn file điểm thành hai bảng và một hình, trả lời đúng bốn câu hỏi G1–G4.

**Thư mục làm việc:** `D:\Financial Fraud Detection using Graph Neural Networks\.worktrees\none-gnn-evaluate`, nhánh `none-gnn-evaluate`.

**Chỉ tạo:** `scripts/none_gnn_evaluate.py`, `tests/test_none_gnn_evaluate.py`. **Chỉ sửa:** `scripts/none_figures.py`, `tests/test_none_figures.py` (thêm một hình). Không sửa config hay file khác, không thêm thư viện. Không commit hình hay CSV giả.

## Đọc trước

- [README.md](README.md), mục **N7**. `configs/none_gnn.yaml`.
- `scripts/none_evaluate.py`: dùng lại `load_scored_days`, `count_runs`, `compare_none_queues`, `_load_scores`. Đừng chép.

## Việc 1. `scripts/none_gnn_evaluate.py`

`main(root=ROOT)`, không có tham số dòng lệnh.

1. Đọc `configs/research.yaml`, `configs/none.yaml` (`big_payer`) và `configs/none_gnn.yaml` (`runs`, `blends`, `comparisons`).
2. Đọc điểm của `none`, `none_both`, `none_gnn`, `none_gnn_both` từ `data/predictions/research/`. Sai dòng, sai thứ tự hay khác seed thì báo lỗi nêu tên file.
3. Tính `none_blend` theo `blends`: với từng seed, điểm là **số đối của** trung bình hai `review_rank` trong ngày, tính trên mọi giao dịch của ngày đó, kể cả giao dịch thuộc vụ.
4. Ghi `reports/none_gnn_runs.csv`: các cột của `none_runs.csv`, cho năm lượt, cộng `auc_one_off`, `auc_big_payer`, `auc_other`. Mỗi AUC so `NONE` với giao dịch hợp pháp **trong loại đó**, bỏ giao dịch thuộc vụ, tính từng ngày rồi lấy trung bình các ngày, vì mỗi ngày có một mô hình riêng. Ngày nào trong loại đó thiếu một trong hai nhãn thì bỏ qua ngày ấy. Chỉ điền ở dòng `period = all`.
5. Ghi `reports/none_gnn_comparisons.csv`: các cột của `none_comparisons.csv`, cho ba cặp, bốn nhóm loại (`all`, `one_off`, `big_payer`, `other`) và mọi `K`. Khoảng tin cậy dùng `bootstrap` của `research.yaml`.
6. In bảng trung bình theo lượt và `K`, ba phép so ở `primary_k`, và một dòng cho mỗi câu G1–G4: `đạt` hay `không đạt` kèm số. Điều kiện lấy đúng từ README.

Không import `torch` hay `xgboost`, để chạy được trên máy này.

## Việc 2. Hình `none_gnn.png`

Thêm vào `scripts/none_figures.py`, cùng phong cách với `none_found.png`. Một khung cho HI-Small. Trục ngang là `k` (thang log, chỉ ghi các `k` có trong bảng), trục dọc là phần `NONE` tìm được (`none / none_total`, trung bình qua seed, `period == "all"`). Năm đường, tên ghi ở cuối đường và không đè nhau:

| Tên trong bảng | Trên hình |
|---|---|
| `none` | XGBoost, 72 giờ |
| `none_gnn` | GNN, 72 giờ |
| `none_both` | XGBoost, đủ thông tin |
| `none_gnn_both` | GNN, đủ thông tin |
| `none_blend` | Ghép hai mô hình |

Cùng một loại mô hình thì cùng màu, nét liền là đủ thông tin, nét đứt là 72 giờ. Không chỉ dùng màu để phân biệt. Tiêu đề chỉ mô tả, chưa kết luận. Chưa có `none_gnn_runs.csv` thì bỏ qua hình này và in một dòng, ba hình cũ vẫn vẽ như trước.

## Kiểm tra

1. Số đếm, AUC theo loại và điểm ghép khớp cách tính thẳng bằng vòng lặp trên dữ liệu nhỏ, có điểm hòa, có giao dịch thuộc vụ và có ngày thiếu một nhãn trong một loại.
2. Sai thứ tự dòng hoặc thiếu seed thì báo lỗi đúng tên file.
3. Có và không có `none_gnn_runs.csv` thì các hình đều đúng như mô tả.

Hai lệnh dưới chạy song song được. Mỗi lệnh nên xong trong một phút.

```powershell
$env:PYTHONPATH = "src"; $env:MPLBACKEND = "Agg"
& "D:\Financial Fraud Detection using Graph Neural Networks\.venv\Scripts\python.exe" -m pytest tests/test_none_gnn_evaluate.py -q -p no:cacheprovider
& "D:\Financial Fraud Detection using Graph Neural Networks\.venv\Scripts\python.exe" -m pytest tests/test_none_figures.py -q -p no:cacheprovider
```

Vẽ thử bằng CSV giả vào một thư mục tạm ngoài repo, rồi mở hình ra xem.

Commit trên nhánh `none-gnn-evaluate`, không push. Báo bằng tiếng Việt có dấu: output `pytest`, số dòng, mô tả hình thử, điểm chưa chắc.
