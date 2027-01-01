# Đợt 6 — Soát lại đặc trưng và kết luận `NONE` (Gemini)

**Thư mục làm việc:** `D:\Financial Fraud Detection using Graph Neural Networks\.worktrees\none-review`, nhánh `none-review`.

Bạn soát phần do Codex viết, rồi soát các kết luận. Codex cùng lúc soát code của Gemini và Claude. Xem toàn bộ thay đổi bằng `git diff 2c10359 origin/main`.

## Phần của bạn

1. **Rò rỉ tương lai trong `src/finguard/replay/lifetime.py` và `scripts/none_prepare.py`.** Đây là phần quan trọng nhất: kết luận "nhớ lâu hơn giúp tìm gấp đôi" dựa hoàn toàn vào nó. Mỗi cột chỉ được dùng các giao dịch ở phút **nhỏ hơn hẳn** phút chấm. Tự viết một bản tính ngây thơ (vòng lặp) cho **mọi** cột của `lifetime` và `owner` theo hợp đồng dữ liệu trong `docs/tasks/none/README.md`, chạy trên nhiều bộ dữ liệu giả ngẫu nhiên có phút trùng nhau, tự chuyển, tài khoản mới, nhiều đồng tiền, rồi so từng ô.
2. **Các thay đổi trong `src/finguard/ibm/data.py`.** Có làm đổi dữ liệu hay kết quả của v1 và của nghiên cứu trước không.
3. **Test trong `tests/test_lifetime.py`.** Thử sửa hỏng code trong bản sao ở thư mục tạm (ví dụ đổi "nhỏ hơn hẳn" thành "nhỏ hơn hoặc bằng") xem test có bắt được không.
4. **Kết luận.** Đọc `docs/none.md`, mục "Kết quả N6" trong `docs/tasks/none/README.md` và mục NONE trong `README.md`. Các câu này đã được sửa sau lượt soát trước của bạn, nên kiểm tra lại các chỗ vừa sửa: số có đúng không, câu có nói quá không, ba nơi có khớp nhau không. Với mỗi kết luận lớn, thử tìm một cách giải thích khác mà số liệu chưa loại trừ được. Đặc biệt:
   - "Thiếu thông tin, không phải mô hình": mô hình trần có đủ sức để nói điều này không?
   - "Không phân biệt được": bằng chứng có đủ cho cả 15 tài khoản không?
   - "Mỗi tài khoản một giao dịch mỗi ngày": khi nào thì sai?
5. **Hình.** Mở ba hình `docs/figures/none_*.png`, so với CSV và chú thích trong `docs/none.md`.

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

