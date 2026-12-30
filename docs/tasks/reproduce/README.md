# Chạy lại toàn bộ trên máy mới

| Phần | Người làm | Đề bài |
|---|---|---|
| Docker Compose với dữ liệu thật | Codex | [codex-compose.md](codex-compose.md) |
| Chạy lại từ dữ liệu gốc đến báo cáo | Gemini | [gemini-colab.md](gemini-colab.md), [vòng 2](gemini-colab-v2.md) |
| Đặt tiêu chí, duyệt code, chạy Colab, nghiệm thu | Claude | (file này) |

Kết quả chạy lại chỉ dùng để đối chiếu. Số liệu chính thức vẫn là các CSV trong `reports/` từ lần mở test ở tuần 5.

## Chạy lại từ đầu trên Colab (30/12/2026)

`colab/reproduce.ipynb` chạy ở commit `1496428` trên một máy Colab mới: GPU T4, 2 CPU, Python 3.13, không có sẵn mô hình hay dữ liệu. Script xóa các CSV kết quả cũ (trừ `api_benchmark.csv`), rồi tải dữ liệu, huấn luyện 5 seed, chấm test và so sánh. Tổng thời gian 3.574 giây, khoảng 60 phút. Tiêu chí được chốt trước khi chạy và không đổi sau đó.

| Nhóm | Tiêu chí | Kết quả |
|---|---|---|
| Random Forest, XGBoost (E03–E06 và bản T) | AP từng seed lệch dưới 0,0001 | Đạt. Lệch 0 trên cả validation và test |
| Logistic Regression (E01, E02 và bản T) | AP từng seed lệch dưới 0,005 | Đạt. Lệch tối đa 0,0027 trên validation, 0 trên test |
| 28 hiệu AP có khoảng tin cậy không chứa 0 | Không đổi dấu | Đạt cả 28 |
| MLP, GNN, mô hình kết hợp, ablation | Chỉ báo cáo | Xem bên dưới |

Claude tính lại độc lập từ CSV của lần chạy mới:

- **E05, mô hình được chọn, không đổi.** Mọi chỉ số test, số liệu từng bước và PSI đều lệch 0.
- **MLP trùng khớp, GNN có dao động.** AP test trung bình 5 seed của GNN lệch tối đa 0,010, của mô hình kết hợp lệch tối đa 0,022 (E16 học chung nhãn). Một seed của E17 học chung nhãn lệch tới 0,115, nên không nên dựa vào một seed đơn lẻ.
- **GAT vẫn là GNN có AP test cao nhất (0,622), GraphSAGE vẫn dẫn đầu nhóm GNN trên validation (0,956).** GraphSAGE thấp hơn E05 0,231 AP.
- **Một kết luận AP yếu đi.** Hiệu E15 tách bước so với E03H vẫn là −0,006, nhưng khoảng tin cậy đổi từ [−0,0122, −0,0002] thành [−0,0119, +0,0002], tức là chứa 0. Báo cáo đã ghi chú điểm này.
- Hai khoảng tin cậy của F1 cũng đổi phía so với 0: E17 học chung nhãn so với E04 trước bước 43, và E10 so với E05 từ bước 43. Báo cáo không dùng hai số này.

## Docker Compose với dữ liệu thật (30/12/2026)

[Lượt chạy GitHub Actions](https://github.com/hana200804/Financial-Fraud-Detection-using-Graph-Neural-Networks/actions/runs/52608066297) mất khoảng 3 phút: tải Elliptic, huấn luyện lại E05, tạo `data/serving/`, dựng hai container và kiểm tra.

- AP và F1 của E05 lệch 0 ở cả 5 seed.
- `/predict` chấm lại 67.504 giao dịch, điểm lệch 0. Cảnh báo của cả 15 bước cho đúng F1 đã công bố.
- Dashboard hiện đủ 507 cảnh báo ở bước 35, trang Đánh giá và Drift hiển thị được.
- Hai container chạy bằng user thường, API không ghi được vào `data/serving/`.

Trên Windows, [GitHub Actions](https://github.com/hana200804/Financial-Fraud-Detection-using-Graph-Neural-Networks/actions/runs/52779924670) cài từ đầu bằng lệnh trong README và chạy đủ 278 test. Phần huấn luyện và chấm trên dữ liệu thật mới chỉ chạy lại trên Linux.
