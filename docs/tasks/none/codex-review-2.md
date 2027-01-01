# Đợt 6 — Soát lại code nghiên cứu `NONE` (Codex)

**Thư mục làm việc:** `D:\Financial Fraud Detection using Graph Neural Networks\.worktrees\none-review`, nhánh `none-review`.

Bạn soát code do Gemini và Claude viết. Gemini cùng lúc soát phần do Codex viết. Xem toàn bộ thay đổi bằng `git diff 2c10359 origin/main -- scripts src colab configs tests`.

## Phần của bạn

1. **`scripts/none_evaluate.py`, `scripts/research_blindspot.py`, `scripts/research_new_attempts.py`.** Xếp hàng mỗi ngày, đếm `NONE` và đếm vụ, chia lượt mở 5%, ghép seed, lấy mẫu lại (bootstrap), cột `better`. Tự viết một bản tính ngây thơ trên dữ liệu giả nhỏ rồi so kết quả.
2. **`scripts/none_ceiling.py`.** `ceiling` và `within` có học đúng dòng, chấm đúng dòng không. Xáo nhãn có giữ nguyên số nhãn không. So `ceiling` với `past_only` có công bằng không: số cây, cách dừng, giao dịch thuộc vụ bị bỏ khỏi hàng đợi.
3. **`scripts/none_anatomy.py`.** Ba loại, bản sao hợp lệ, dấu vết tiền bẩn (kể cả `trail_by_kind`), kiểm định chi bình phương.
4. **`scripts/none_final.py`, `scripts/research_final.py`, `scripts/research_train.py`, `colab/research.sh`.** Chấm đúng một lần, dùng đúng cấu hình đã khóa, mỗi mô hình chỉ học từ ngày trước ngày chấm.
5. **`scripts/none_figures.py`.** Hình có vẽ đúng số trong CSV không.
6. Lượt soát trước (`docs/tasks/none/codex-review.md`) có 13 phát hiện, báo trước khi chạy. Kiểm tra điểm nào vẫn còn **và** có ảnh hưởng tới số đã công bố.

## Quy tắc chung của lượt soát này

- **Skill:** dùng `ponytail-review` nếu có (hoặc skill review code tương đương). Không có thì làm đúng các mục dưới.
- Thứ tự quan trọng: đúng, an toàn, có test cho chỗ rủi ro, nhanh, gọn.
- **Mỗi phát hiện phải có một trường hợp cụ thể:** "đầu vào này dẫn tới kết quả sai này". Không có thì không báo. Hãy tái hiện bằng dữ liệu giả nhỏ khi làm được.
- Đọc lại dòng code và tìm mọi chỗ gọi hàm trước khi nói một hàm sai hoặc không dùng.
- Không góp ý về kiểu viết. Không có "nên cân nhắc".
- Nêu cách sửa nhỏ nhất, ưu tiên cách bỏ bớt code.
- Với mỗi lỗi, trả lời thêm: **nó có làm đổi con số nào trong `reports/` hoặc kết luận nào trong `docs/none.md` không?** Đây là câu quan trọng nhất.
- Chỉ đọc và báo cáo. Không sửa, không tạo file trong repo, không commit. Script thử đặt ở thư mục tạm ngoài repo.
- Không train, không tải dữ liệu, không cài package, không tìm cách vượt qua việc Windows chặn `xgboost.dll`.
- Python: `D:\Financial Fraud Detection using Graph Neural Networks\.venv\Scripts\python.exe`, với `PYTHONPATH=src` và `pytest -p no:cacheprovider`.

Tải dự kiến: một người chạy script trên một máy Colab. Không phải dịch vụ nhiều người dùng.

## Khi báo xong

Báo ngay trong tin `worker_done`, tối đa 60 dòng, không chỉ dẫn tới file: các phát hiện xếp theo **Phải sửa**, **Nên sửa**, **Có thì tốt**. Mỗi phát hiện có file và dòng, vấn đề, trường hợp tái hiện, cách sửa, và có đổi số hay không. Cuối cùng ghi điều đã kiểm tra mà không thấy lỗi, và điều chưa kiểm tra được.

