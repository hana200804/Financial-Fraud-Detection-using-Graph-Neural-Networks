# Phần A (Codex): Data pipeline

Đọc `docs/tasks/week1/README.md` trước. Quy ước dữ liệu, chữ ký hàm và quy tắc làm việc ở đó là bắt buộc.

**Dùng skill:** `tdd-workflow` để viết test trước, `ponytail` để giữ code ngắn, `verification-loop` trước khi báo xong. Nếu skill yêu cầu commit hoặc thêm công cụ thì bỏ qua bước đó, quy tắc trong README được ưu tiên.

## File được sửa

`src/finguard/data/loader.py`, `validation.py`, `split.py`, `preprocessing.py`, `scripts/prepare_data.py`, `tests/conftest.py`, `tests/test_loader.py`, `tests/test_split.py`, `tests/test_leakage.py`

## Việc cần làm

Làm bước 1–3 trước và chạy ngay `prepare_data.py`, vì notebook của Gemini cần file parquet.

1. **`loader.py`**
   - `download` tải và giải nén 3 file zip vào `raw_dir`, bỏ qua file đã có. Tải bị ngắt giữa chừng không được để lại CSV hỏng.
   - `load_nodes` và `load_edges` trả về đúng bảng trong README. Báo lỗi nếu file features không đủ 167 cột, có nhãn lạ, hoặc có giao dịch thiếu nhãn.
2. **`validation.py`**: `validate` kiểm tra `tx_id` duy nhất, feature hữu hạn, nhãn thuộc {1, 0, -1}, time step liên tục từ 1, cạnh trỏ tới node có thật, không có cạnh trùng, cạnh tự nối hay cạnh nối hai time step. Nếu có `expected` (từ `configs/data.yaml`) thì so cả số lượng. Gom mọi lỗi vào một `ValueError`.
3. **`scripts/prepare_data.py`**: đọc config, tải, đọc, validate, rồi ghi `nodes.parquet` và `edges.parquet`. In bảng số illicit, licit, unknown theo split. Chạy được từ bất kỳ thư mục nào.
4. **`split.py`**: `assign_split` dùng khoảng time step tính cả hai đầu. Báo lỗi nếu các khoảng chồng nhau hoặc có time step không thuộc khoảng nào.
5. **`preprocessing.py`**
   - `feature_columns`: `local` có 93 cột, `all` có 165; `with_time_step=True` thêm `time_step` lên đầu, thành 94 và 166.
   - `load_processed` tính `split` lúc đọc, không lưu vào parquet, để đổi config không bị lệch với file cũ.
   - `labelled` chỉ trả về dòng có nhãn 0 hoặc 1 của split được chọn.
6. **Test** dùng dữ liệu giả nhỏ, không cần mạng và không cần dữ liệu thật:
   - `test_loader.py`: đọc đúng cột và nhãn; mỗi loại lỗi của `validate` đều bị bắt.
   - `test_split.py`: đúng biên 29/30 và 34/35; chồng khoảng và thiếu khoảng đều báo lỗi.
   - `test_leakage.py`: unknown không lọt vào `labelled`; train chỉ có time step 1–29; `time_step` không nằm trong feature mặc định; sửa dữ liệu test không làm đổi dữ liệu train.

## Bằng chứng khi báo xong

- Output của `prepare_data.py` trên dữ liệu thật, khớp bảng "Số liệu nghiệm thu".
- Output của `python -m pytest tests/test_loader.py tests/test_split.py tests/test_leakage.py`.
- Danh sách file đã sửa, skill đã dùng, và điều chưa làm hoặc chưa chắc.
