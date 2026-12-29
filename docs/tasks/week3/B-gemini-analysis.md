# Phần B (Gemini): Đánh giá và phân tích GNN

Đọc `docs/tasks/week3/README.md` trước. Chữ ký hàm, định dạng file mô hình, luật chống rò rỉ và quy tắc làm việc ở đó là bắt buộc.

## File được sửa

`scripts/evaluate.py`, `tests/test_evaluate.py`, `notebooks/03_gnn_analysis.ipynb`

## Việc cần làm

### 1. `evaluate.py`

- Thêm `--suite`, nhận `baseline` (mặc định, đọc `models/*.joblib`) hoặc `neural` (đọc `models/*.pt`).
- Với `neural`: đọc bằng `torch.load(..., weights_only=True)`, tính điểm bằng `finguard.models.neural.score`, chỉ đưa vào node của split đang xét, rồi lấy điểm của node có nhãn.
- Kết quả ghi vào `reports/<suite>_<split>_{runs,summary,by_step}.csv`. Với `baseline`, tên file và nội dung phải giữ nguyên như tuần 2.
- Với `neural`, file `runs` có thêm cột `best_epoch` và `epochs_run`.
- Khóa tập test vẫn kiểm tra đầu tiên, trước khi đọc bất cứ file nào.
- Chỉ import torch khi `--suite neural`, để đánh giá baseline không phải chờ torch.
- Không viết hai vòng lặp gần giống nhau: tách phần "lấy điểm" riêng, dùng chung phần metric và ghi file.

### 2. `test_evaluate.py`

- Giữ mọi test của tuần 2.
- Thêm test cho `neural` với mô hình nhỏ thật tạo từ `NodeClassifier`: ghi đúng 3 file, điểm khớp với gọi `score` trực tiếp, và tập test vẫn bị khóa.

### 3. `03_gnn_analysis.ipynb`

Chỉ đọc các file CSV trong `reports/` của tuần 2 và tuần 3. Chữ viết tiếng Việt.

1. Bảng E01–E13 (bỏ các bản có đuôi `T`): mean ± std của 7 metric, sắp theo AP.
2. **Giá trị của message passing:** hiệu AP giữa GCN và MLP, giữa GraphSAGE và MLP, tính theo từng seed, tách local và all. Biểu đồ chấm cho từng seed, có đường 0.
3. **GNN thay cho feature làm sẵn:** so 4 cách với cùng dữ liệu gốc: MLP local, MLP all, GNN local, GNN all.
4. So với baseline mạnh nhất của tuần 2, theo AP. GNN tốt nhất hơn hay kém bao nhiêu?
5. AP theo time step 30–34 của mô hình tốt nhất trong mỗi nhóm: baseline, MLP, GNN.
6. Quá trình train: `best_epoch` và số run chạm trần epoch.
7. Hạn chế: 5 ý của tuần 2, thêm ý so sánh giữa các seed không độc lập về dữ liệu, và GPU có thể gây sai khác rất nhỏ giữa các lần chạy.
8. Kết luận: để trống với dòng "Chờ kết quả Colab". Claude gửi số thật thì mới viết.

Biểu đồ theo quy tắc của tuần 2. Mỗi biểu đồ tối đa 3 màu: MLP `#257de0`, GCN `#f47230`, GraphSAGE `#00b894`.

**Không viết sẵn kết luận hay phỏng đoán mô hình nào thắng.** Nếu một file CSV chưa có thì notebook phải báo lỗi rõ ràng, không tự tạo số giả.

## Bằng chứng khi báo xong

- Output `py_compile` cho hai file `.py`; xác nhận JSON của notebook hợp lệ và mọi cell code qua `ast.parse`.
- Bảng đối chiếu yêu cầu với vị trí trong code.
- Điểm chưa chắc vì chưa chạy được.
