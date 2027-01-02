# Đợt 8: soát phần học GNN cho N7 (Gemini)

**Thư mục làm việc:** `D:\Financial Fraud Detection using Graph Neural Networks\.worktrees\none-gnn-review`, nhánh `none-gnn-review`.

Bạn soát phần do Codex viết (học GNN) và script chạy trên Colab do Claude viết. Cùng lúc, Codex soát phần chấm và hình do bạn viết. Xem toàn bộ thay đổi của N7 bằng `git diff 1ebe383 origin/main`. Giao thức và kết quả nằm ở mục "N7" trong [README.md](README.md).

Kết luận của N7 là "GNN không tìm thêm được `NONE`". Một lỗi làm GNN yếu đi cũng cho ra đúng kết luận này. Vì vậy câu hỏi lớn nhất của bạn là: **GNN có được một cơ hội công bằng không?**

## Phần của bạn

1. **Rò rỉ tương lai** trong `src/finguard/replay/event_gnn.py` và `scripts/research_gnn.py`. Mọi giao dịch được đọc, kể cả ở bước thứ hai, phải ở phút **nhỏ hơn hẳn** phút chấm. Chuẩn hóa chỉ dùng ngày 1–4. Nhãn của ngày `d` trở đi không được tới được mô hình chấm ngày `d`. Tự viết một bản ngây thơ (vòng lặp) để tìm 8 giao dịch gần nhất trong bốn danh sách, chạy trên nhiều dữ liệu giả có phút trùng nhau, tự chuyển và tài khoản mới, với trí nhớ 4.320 và 14.400 phút, rồi so từng ô.
2. **GNN có bị làm yếu đi do lỗi không.**
   - `read_features`: cột có vào đúng chỗ không, `asinh` rồi chuẩn hóa có làm mất thông tin không (cột gần như không đổi trong ngày 1–4, cột tăng dần theo ngày như các số đếm từ ngày 1).
   - `edge_codes`: khoảng cách thời gian có đúng khi trí nhớ là 14.400 phút không.
   - `model(graph, rows)` lúc học và `model.score(...)` lúc chấm có cho cùng một điểm ở chế độ `eval` không.
   - Cách lấy giao dịch hợp pháp, nhãn `-1` của giao dịch thuộc vụ, dừng sớm, lấy lại trọng số tốt nhất.
3. **So sánh có công bằng không.** Đặt `scripts/research_gnn.py` cạnh `scripts/research_train.py`: hai bên có học trên cùng ngày, cùng dòng, dừng sớm trên cùng dòng không? `none_gnn` và `none` có thật sự cùng thông tin không? Còn `none_gnn_both` và `none_both`?
4. **Bước chọn cấu hình và log.** Log của hai lượt học nằm ở đường dẫn ghi trong lời giao việc. Xem số epoch có chạm trần không, AP có ổn định không. So lượt chọn cấu hình với lượt học chính của ngày 6, seed 42, cùng cấu hình: AP có giống nhau không, vì sao? Chênh lệch đó so với chênh lệch giữa bốn cấu hình nói lên điều gì về bước chọn?
5. **Chạy tiếp sau khi bị ngắt** và `colab/research.sh none_gnn`: có trường hợp nào dùng lại file điểm cũ của cấu hình khác hoặc code khác mà không báo không?
6. **Test** `tests/test_none_gnn.py`. Trong một bản sao ở thư mục tạm, sửa hỏng code từng chỗ một (ví dụ "nhỏ hơn hẳn" thành "nhỏ hơn hoặc bằng", chuẩn hóa bằng mọi ngày, không bỏ giao dịch thuộc vụ khỏi dừng sớm). Chỗ hỏng nào mà test vẫn qua thì báo.

## Quy tắc chung của lượt soát này

- **Skill:** dùng `ponytail-review` nếu có (hoặc skill review code tương đương). Không có thì làm đúng các mục dưới.
- Thứ tự quan trọng: đúng, an toàn, có test cho chỗ rủi ro, nhanh, gọn.
- **Mỗi phát hiện phải có một trường hợp cụ thể:** "đầu vào này dẫn tới kết quả sai này". Không có thì không báo. Hãy tái hiện bằng dữ liệu giả nhỏ khi làm được.
- Đọc lại dòng code và tìm mọi chỗ gọi hàm trước khi nói một hàm sai hoặc không dùng.
- Không góp ý về kiểu viết. Không có "nên cân nhắc".
- Nêu cách sửa nhỏ nhất, ưu tiên cách bỏ bớt code.
- Với mỗi lỗi, trả lời thêm: **nó có làm đổi con số nào trong `reports/` hoặc kết luận nào trong `docs/none.md` không?** Đây là câu quan trọng nhất.
- Chỉ đọc và báo cáo. Không sửa, không tạo file trong repo, không commit. Script thử và bản sao đặt ở thư mục tạm ngoài repo.
- Không học mô hình trên dữ liệu thật, không tải dữ liệu, không cài package, không tìm cách vượt qua việc Windows chặn `xgboost.dll`. Mô hình tí hon trên dữ liệu giả thì được.
- Không đụng tới HI-Medium và LI-Small.
- Python: `D:\Financial Fraud Detection using Graph Neural Networks\.venv\Scripts\python.exe`, với `PYTHONPATH=src`, `MPLBACKEND=Agg` và `pytest -p no:cacheprovider`. Chỉ chạy `tests/test_none_gnn.py`, `tests/test_none_gnn_evaluate.py`, `tests/test_none_figures.py` và `tests/test_event_gnn.py`.

Tải dự kiến: một người chạy script trên một máy Colab. Không phải dịch vụ nhiều người dùng.

## Khi báo xong

Báo ngay trong tin `worker_done`, tối đa 60 dòng, không chỉ dẫn tới file: các phát hiện xếp theo **Phải sửa**, **Nên sửa**, **Có thì tốt**. Mỗi phát hiện có file và dòng, vấn đề, trường hợp tái hiện, cách sửa, và có đổi số hay không. Cuối cùng ghi điều đã kiểm tra mà không thấy lỗi, và điều chưa kiểm tra được.
