# Tuần 8 — Codex: báo cáo kỹ thuật, README và hình

**Mục tiêu:** người tuyển dụng đọc README trong 2 phút là hiểu dự án làm gì, kết quả ra sao, và vì sao đáng tin. Người phỏng vấn kỹ thuật đọc báo cáo là kiểm tra được từng con số.

**Thư mục làm việc:** `D:\Financial Fraud Detection using Graph Neural Networks\.worktrees\week-8-report`, nhánh `week-8-report`.

**Chỉ tạo hoặc sửa:** `README.md`, `docs/report.md`, `docs/figures/*.png`, `scripts/make_figures.py`, `tests/test_make_figures.py`.

**Dùng skill:** trước khi làm, xem danh sách skill bạn có và dùng skill phù hợp cho viết tài liệu kỹ thuật và vẽ biểu đồ. Nêu tên skill đã dùng trong báo cáo.

## Nguồn số liệu

Chỉ dùng số có trong repo. Không tự tính ra số mới nếu không ghi rõ cách tính, không làm tròn theo hướng có lợi.

| Nội dung | Nguồn |
|---|---|
| Kết quả validation | `reports/{baseline,neural,hybrid,ablation}_val_summary.csv` |
| Kết quả test | `reports/final_test_summary.csv`, `final_test_by_step.csv` |
| Khoảng tin cậy | `reports/final_comparisons.csv` |
| Drift | `reports/final_drift.csv` |
| Chi phí | `reports/inference_cost.csv`, `reports/api_benchmark.csv` |
| Kết luận đã duyệt | mục Kết luận của notebook 02–05 và phần nghiệm thu trong `docs/tasks/week*/README.md` |

Nếu CSV và kết luận trong notebook khác nhau, dừng lại và hỏi, đừng tự chọn.

## Việc cần làm

### 1. `scripts/make_figures.py`

Đọc `reports/`, ghi bốn hình PNG vào `docs/figures/`. Chỉ dùng pandas và matplotlib, chạy dưới 30 giây.

1. `test_ap.png`: AP trên validation và test của các mô hình chính, dạng chấm nối nằm ngang, sắp theo AP test. Bỏ nhóm đuôi `T` và đối chứng.
2. `drift.png`: AP theo time step 35–49 của E05, E07, E10, E17/holdout. Đánh dấu bước 43. Số illicit ở ô riêng bên dưới.
3. `hybrid_leakage.png`: hiệu AP trên test của mô hình kết hợp so với đối chứng cùng dữ liệu, cho hai cách ghép, kèm khoảng tin cậy.
4. `edge_ablation.png`: AP validation của GraphSAGE với cạnh thật, không cạnh, cạnh ngẫu nhiên, cạnh giữ bậc.

Màu `#2a78d6`, `#eb6834`, `#1baf7a`. Mỗi hình một trục y mỗi ô. Chữ tiếng Việt có dấu, không chữ nào đè nhau. Nền trắng. Mở từng hình ra xem trước khi báo xong.

### 2. `docs/report.md` (tiếng Việt, khoảng 1.800 đến 2.500 từ)

1. Tóm tắt: bài toán, kết quả, ba phát hiện chính.
2. Dữ liệu và cách chia. Vì sao chia theo thời gian.
3. Cách đánh giá: tập test khóa đến khi `configs/final.yaml` được commit, 5 seed, AP để chọn mô hình, bootstrap theo cặp.
4. Mô hình đã thử, và vì sao mỗi mô hình có mặt.
5. Kết quả cho từng câu hỏi RQ1–RQ4, mỗi kết luận kèm số và khoảng tin cậy.
6. Rò rỉ nhãn trong mô hình kết hợp: hiện tượng, cách tách time step, kết quả.
7. Cú sụp ở time step 43 và ý nghĩa khi vận hành.
8. Hệ thống: suy luận trước, API, dashboard, kiểm tra tự động, độ trễ.
9. Hạn chế và việc nên làm tiếp.
10. Phụ lục: bảng đầy đủ mọi mô hình trên test, cách chạy lại.

### 3. `README.md` (dưới 150 dòng)

Thứ tự: một câu giới thiệu; bảng kết quả test của 6 mô hình đại diện; ba phát hiện chính; sơ đồ hệ thống bằng Mermaid; ảnh `drift.png`; cách chạy lại từng bước, gồm cả `docker compose up`; cấu trúc thư mục; hạn chế; đường dẫn tới báo cáo và notebook. Giữ các mục đang đúng, bỏ danh sách tiến độ.

`docker compose up` cần thư mục `data/serving/`, mà thư mục này không có trong git. Ghi rõ phải tạo nó trước bằng cách nào.

## Những điều bắt buộc phải nói thẳng

- E05 không có AP test cao nhất. E06 ngang (khoảng tin cậy chứa 0), E05T cao hơn. Vì sao vẫn giữ E05.
- GNN không thắng XGBoost.
- Mọi mô hình gần như mất tác dụng từ bước 43, và PSI không báo trước.
- Hệ thống chỉ chấm được giao dịch có sẵn trong bộ dữ liệu, vì feature ẩn danh.
- Bước kiểm tra tái lập được nới riêng cho Logistic Regression trước khi mở test.
- Code do AI viết dưới sự điều phối và kiểm tra theo quy trình pull request: chỉ ghi một câu trung tính, dẫn tới `docs/tasks/`. Không phóng đại vai trò của ai.

Không viết: "vượt trội", "tối ưu", "tiên tiến", hay so sánh ngang hàng với Weber et al. khi điều kiện train khác nhau.

## Kiểm tra

- `tests/test_make_figures.py`: tạo CSV giả nhỏ trong thư mục tạm, chạy hàm chính, kiểm tra đủ 4 file; thiếu CSV thì báo lỗi nêu tên file.
- **Được chạy** trên máy: `scripts/make_figures.py` và `pytest tests/test_make_figures.py`, bằng `D:\Financial Fraud Detection using Graph Neural Networks\.venv\Scripts\python.exe`. Không chạy gì khác: không train, không notebook, không Docker, không cài package.
- Tự soát: lập danh sách mọi con số trong README và báo cáo, đối chiếu với file nguồn.

## Khi xong

Commit trên nhánh `week-8-report` với tiêu đề ngắn bằng tiếng Anh, không push. Báo cáo bằng tiếng Việt có dấu: skill đã dùng, output `pytest`, bảng đối chiếu số liệu với nguồn, và điểm chưa chắc.
