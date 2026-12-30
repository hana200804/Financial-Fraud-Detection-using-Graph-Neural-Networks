# IBM AML — Phần E1 (Codex): báo cáo và README

**Mục tiêu:** người đọc hiểu trong một phút bộ dữ liệu thứ hai xác nhận điều gì, bác bỏ điều gì so với Elliptic, và vì sao. Người phỏng vấn kỹ thuật kiểm tra được từng con số.

**Thư mục làm việc:** `D:\Financial Fraud Detection using Graph Neural Networks\.worktrees\ibm-report`, nhánh `ibm-report`. Gemini làm song song phần hình ở nhánh `ibm-figures`.

**Chỉ sửa:** `docs/report.md`, `README.md`.

**Dùng skill:** xem danh sách skill bạn có, dùng skill phù hợp cho viết tài liệu kỹ thuật và kiểm tra số liệu. Nêu tên skill đã dùng khi báo xong.

## Đọc trước

`docs/tasks/ibm/README.md` (giao thức và kết quả nghiệm thu), `configs/ibm.yaml`, `configs/ibm_final.yaml`, `docs/report.md`, `README.md`.

## Nguồn số liệu

| Nội dung | Nguồn |
|---|---|
| Validation, test | `reports/ibm_val_summary.csv`, `reports/ibm_test_summary.csv` |
| Từng ngày, từng seed | `reports/ibm_test_by_step.csv`, `reports/ibm_test_runs.csv` |
| Hiệu và khoảng tin cậy | `reports/ibm_test_comparisons.csv` |
| Theo kiểu rửa tiền | `reports/ibm_test_patterns.csv` |

Chỉ dùng số có trong các file này. Số nào tự tính thì ghi cách tính. CSV và phần nghiệm thu khác nhau thì dừng lại và hỏi.

## 1. `docs/report.md`

Thêm mục mới **"Kiểm chứng trên IBM AML"** ngay trước mục Hạn chế, đánh lại số các mục sau và sửa mọi chỗ trong repo trỏ tới số mục cũ. Khoảng 600 đến 900 từ:

1. Vì sao cần bộ thứ hai, và nó khác Elliptic ở đâu: mô phỏng, nhãn đầy đủ, giao dịch là cạnh, tài khoản là node.
2. Giao thức: chia theo ngày, chấm theo lô cuối ngày, cửa sổ ba ngày chung cho cả XGBoost và GNN, sáu cặp so sánh chốt trước khi train, test mở một lần.
3. Bảng 8 thí nghiệm: AP và F1 trên validation và test, trung bình ± độ lệch chuẩn.
4. Trả lời bốn câu hỏi trong `docs/tasks/ibm/README.md`, mỗi câu kèm hiệu AP và khoảng tin cậy.
5. Theo kiểu rửa tiền: kiểu nào đồ thị giúp nhiều, kiểu nào vẫn bị bỏ sót. Kèm hình `figures/ibm_patterns.png`.
6. Đối chiếu với Elliptic: kết luận nào giữ nguyên, kết luận nào chỉ đúng với Elliptic.
7. Hình `figures/ibm_ap.png`.

Thêm một câu vào phần Tóm tắt, một dòng hạn chế, một dòng trong bảng đối chiếu số liệu và cách chạy lại (`colab/ibm.ipynb`).

## 2. `README.md`

Giữ dưới 170 dòng. Thêm mục ngắn "Kiểm chứng trên bộ dữ liệu thứ hai" sau ba phát hiện chính: hai đến ba câu, bảng tối đa 4 dòng, đường dẫn tới mục mới trong báo cáo. Nếu phát hiện số 1 ("GNN không thắng XGBoost") cần thu hẹp phạm vi vì kết quả mới thì sửa cho đúng.

## Những điều bắt buộc phải nói thẳng

- Dữ liệu IBM là mô phỏng. `payment_format` gần như lộ nhãn: ACH chiếm 83% giao dịch rửa tiền trong train.
- Khoảng tin cậy lấy mẫu lại từng giao dịch, trong khi các giao dịch của một vụ rửa tiền phụ thuộc nhau. Khoảng thật có thể rộng hơn.
- Test chỉ có hai ngày. Mọi mô hình dùng siêu tham số cố định, không tuning.
- GNN dùng cùng cửa sổ dữ liệu với XGBoost nhưng không có 16 đặc trưng tính tay. Đây là so sánh hai cách dùng đồ thị, không phải so cùng đầu vào.
- Số của Altman et al. (F1 lớp rửa tiền: XGBoost với đặc trưng đồ thị 63,23, PNA 56,77 trên HI-Small) chỉ để tham khảo, vì cách chia và đặc trưng khác. Không viết "vượt" hay "thua" paper.
- API và dashboard vẫn chỉ phục vụ Elliptic.
- Không viết gì về việc ai hay công cụ nào viết code.

Không viết: "vượt trội", "tối ưu", "tiên tiến". Khoảng tin cậy chứa 0 thì viết là chưa phân biệt được, không viết là "bằng nhau".

## Khi báo xong

Không chạy gì nặng, không commit, không push. Báo: skill đã dùng, bảng đối chiếu mọi con số mới với file nguồn, mọi link đã kiểm tra, điểm chưa chắc.
