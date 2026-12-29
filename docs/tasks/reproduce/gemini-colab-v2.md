# Tái lập — Gemini, vòng 2: chặn kết quả "đạt" giả và rút gọn script

Vòng 1 đúng tiêu chí và test tốt. Còn ba điểm cần sửa. Vẫn làm trên nhánh `reproduce-colab`, vẫn chỉ sửa bốn file của vòng 1, giới hạn trên máy như cũ.

## 1. Xóa CSV cũ trước khi train (quan trọng nhất)

Repo đã có sẵn CSV kết quả. Nếu một bước lỡ không ghi file mới, `compare_reports.py` sẽ so file cũ với chính nó và báo lệch 0. Đề bài vòng 1 thiếu điểm này.

Trong `colab/reproduce.sh`, thêm một bước ngay trước bước train: xóa `reports/*_val_*.csv`, `reports/final_*.csv` và `reports/inference_cost.csv`. Bước này cũng dùng file đánh dấu trong `logs/done/`, để khi chạy tiếp trên cùng máy không xóa mất kết quả mới. Giữ lại `reports/api_benchmark.csv` vì quy trình không tạo lại nó.

Không script train hay đánh giá nào đọc các file này trước khi chúng được tạo lại, mình đã kiểm tra.

## 2. Thêm `benchmark_inference.py`

README có lệnh này ở bước 3, đề bài vòng 1 bỏ sót. Đặt sau `analyze_final.py`, đúng thứ tự README. Không so thời gian chạy với bản cũ, vì phụ thuộc máy.

## 3. Rút `scripts/compare_reports.py` từ 762 dòng xuống tối đa 170 dòng

Người đọc repo phải đọc hết script trong vài phút thì mới tin được chữ PASS. Giữ nguyên tiêu chí, mã thoát, và mọi trường hợp mà 13 test đang kiểm tra. Cách rút:

- Dùng `merge(how="outer", indicator=True)` của pandas cho mọi bảng. Thiếu file, thiếu mô hình, thiếu seed, thừa dòng và NaN đều thành một điều kiện: dòng không có đủ hai số hữu hạn thì không đạt.
- Một hàm cho mọi nhóm, với `tolerance=None` cho nhóm chỉ in độ lệch.
- In bảng bằng `DataFrame.to_string()`, bỏ hàm tự kẻ bảng.
- Bỏ các tùy chọn `--root`, `--ref` và các hàm chuẩn hóa seed, trùng dòng, kiểu số. CSV do chính dự án ghi ra nên không cần. `main(root=ROOT)` là đủ cho test.
- Vẫn in: mô hình, AP đã commit, AP mới, độ lệch, số dòng đã so, số mô hình test và số cặp đã so, và danh sách mục không đạt ở cuối.

Test rút theo tương ứng, nhưng giữ đủ các trường hợp. Dùng `from scripts import compare_reports` như các test khác. Sửa seed giả `2024` thành `2025` cho khớp cấu hình.

## Khi xong

Chạy lại ba lệnh kiểm tra của vòng 1, commit, không push. Báo cáo ngắn: số dòng của script, output `pytest`, và kết quả so trên CSV có sẵn (phải là 28 mô hình, 13 cặp, lệch 0).
