# Phần B (Gemini): Đồ thị và EDA

Đọc `docs/tasks/week1/README.md` trước. Quy ước dữ liệu, chữ ký hàm và quy tắc làm việc ở đó là bắt buộc.

## File được sửa

`src/finguard/data/graph_builder.py`, `tests/test_graph.py`, `notebooks/01_eda.ipynb`, `data/README.md`

## Việc cần làm

Codex đang viết loader song song, nên làm theo đúng thứ tự dưới đây.

1. **`graph_builder.py`** (không phụ thuộc Codex)
   - `build_graph`: node thứ i là dòng thứ i của `nodes`; đổi `src`, `dst` từ `tx_id` sang chỉ số node; giữ hướng cạnh gốc. `x` là float32 theo đúng thứ tự `columns`; `edge_index`, `y`, `time_step`, `tx_id` là int64. Báo lỗi nếu cạnh trỏ tới `tx_id` không tồn tại.
   - `snapshot`: đồ thị con của một time step, chỉ số node đánh lại từ 0. Báo lỗi nếu time step không có node nào.
2. **`test_graph.py`**: tự tạo DataFrame nhỏ ngay trong file, không dùng `conftest.py`. Kiểm tra ánh xạ node khi `tx_id` không theo thứ tự, hướng cạnh, thứ tự feature, snapshot giữ đúng cạnh và nhãn, và hai trường hợp báo lỗi.
3. **`data/README.md`**: nguồn dữ liệu, cách tạo lại bằng `scripts/prepare_data.py`, bảng ý nghĩa cột, và hai điểm phát hiện trong README của tuần 1.
4. **`01_eda.ipynb`**: đọc `../data/processed/nodes.parquet` và `edges.parquet` (Codex tạo sớm). Viết xong mà chưa có file thì hỏi Claude, không tự tạo dữ liệu giả để thay thế. Phần chữ viết tiếng Việt. Nội dung:
   1. Số lượng illicit, licit, unknown.
   2. Số illicit và licit theo time step.
   3. Tỷ lệ illicit trên số có nhãn theo time step, đánh dấu ranh giới train/validation/test và mốc 43.
   4. Theo time step: số node, số cạnh, số thành phần liên thông yếu, số node cô lập.
   5. Chỉ trên train: số cạnh illicit→illicit, illicit→licit, licit→illicit, licit→licit, so với mức kỳ vọng nếu nối ngẫu nhiên.
   6. Kiểm chứng features đã chuẩn hóa trên toàn bộ dữ liệu.
   7. Chỉ trên train: 10 feature tách illicit và licit tốt nhất theo ROC-AUC từng feature, lấy max(AUC, 1 - AUC), ghi rõ local hay aggregated.
   8. Kết luận ngắn, mỗi ý dẫn tới con số đã tính trong notebook.

**Biểu đồ:** dùng matplotlib, mỗi biểu đồ một trục y, có tên trục và tiêu đề, có chú thích khi từ 2 nhóm trở lên. Illicit màu `#f47230`, licit màu `#257de0`, unknown màu xám. Lưới mờ, không dùng 3D hay biểu đồ tròn.

## Bằng chứng khi báo xong

- Output của `python -m pytest tests/test_graph.py`.
- Notebook đã chạy hết từ đầu đến cuối, có sẵn output: `.venv/Scripts/jupyter-execute.exe --inplace notebooks/01_eda.ipynb`.
- Số node, cạnh và nhãn của `build_graph` trên dữ liệu thật.
- Danh sách file đã sửa và điều chưa làm hoặc chưa chắc.
