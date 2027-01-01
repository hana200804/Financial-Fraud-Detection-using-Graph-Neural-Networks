# Đợt 5 — Rà soát cả nghiên cứu `NONE` (Gemini)

**Thư mục làm việc:** `D:\Financial Fraud Detection using Graph Neural Networks\.worktrees\none-report`, nhánh `none-report`.

**Chỉ đọc và báo cáo.** Không sửa, không tạo file nào trong repo, không commit. Được viết script thử trong thư mục tạm ngoài repo. Không train, không tải dữ liệu.

Người viết báo cáo là Codex và Claude, nên hãy đọc như một người chưa tin: tìm chỗ sai, đừng khen.

## 1. Số liệu

Đối chiếu **mọi** con số trong ba nơi sau với file trong `reports/`, bằng một script Python đọc CSV:

- `docs/none.md`
- Mục **Kết quả N6** và bảng M1–M7 trong `docs/tasks/none/README.md`
- Mục "Nghiên cứu tiếp: vì sao nhiều khoản rửa tiền bị bỏ sót?" và "Hạn chế" trong `README.md`

Báo đã đối chiếu bao nhiêu số, và từng số sai kèm giá trị đúng. Để ý số nào của HI-Small, số nào của HI-Medium, số nào là một seed (`seed 42`, bảng mô hình trần), số nào là trung bình năm seed.

## 2. Kết luận

- M1–M7 có được chấm đúng theo điều kiện đã khóa trong `git show 9c14087:docs/tasks/none/README.md` không? Bảng giả thuyết có bị sửa sau khi chạy không?
- Câu nào nói mạnh hơn số liệu cho phép? Câu nào thiếu điều kiện quan trọng?
- Phép đếm thêm sau khi thấy số (`none_attempts`, `*_trail_kinds`) có được ghi rõ là thêm sau không?
- Ba nơi trên có nói khác nhau ở đâu không? Có mâu thuẫn với `docs/research.md` hay `docs/report.md` không?

## 3. Code mới

Chỉ xem `git diff origin/main -- scripts tests` (hàm `trail_by_kind` trong `scripts/none_anatomy.py` và test của nó). Chạy `tests/test_none_anatomy.py` bằng `D:\Financial Fraud Detection using Graph Neural Networks\.venv\Scripts\python.exe`, với `PYTHONPATH=src` và `-p no:cacheprovider`.

## 4. Người mới đọc

Đọc mục README và phần mở đầu của `docs/none.md` như một sinh viên năm cuối chưa biết gì về chống rửa tiền. Câu nào không hiểu ngay, từ nào chưa được giải thích? Kiểm tra mọi liên kết tương đối có trỏ tới file có thật không. Ba hình trong `docs/figures/none_*.png` nằm ở nhánh `none-figures` và sẽ được gộp sau.

## Khi báo xong

Liệt kê phát hiện theo mức P0 (sai), P1 (dễ gây hiểu lầm), P2 (nhỏ). Mỗi phát hiện có file, dòng, vấn đề và cách sửa nhỏ nhất. Không có gì ở một mức thì ghi "không có". Cuối cùng ghi điều chưa kiểm tra được.
