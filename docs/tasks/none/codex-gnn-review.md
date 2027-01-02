# Đợt 8: soát phần chấm, hình và báo cáo N7 (Codex)

**Thư mục làm việc:** `D:\Financial Fraud Detection using Graph Neural Networks\.worktrees\none-gnn-review`, nhánh `none-gnn-review`.

Bạn soát phần do Gemini viết (chấm, hình) và phần do Claude viết (giao thức, báo cáo). Cùng lúc, Gemini soát phần học GNN do bạn viết. Xem toàn bộ thay đổi của N7 bằng `git diff 1ebe383 origin/main`. Giao thức và kết quả nằm ở mục "N7" trong [README.md](README.md).

## Phần của bạn

1. **`scripts/none_gnn_evaluate.py`.** Tự viết một bản tính ngây thơ (vòng lặp, không gọi code của dự án) trên dữ liệu giả nhỏ, rồi so từng số với kết quả của script:
   - xếp hàng mỗi ngày và `none_blend` (trung bình hai thứ hạng), kể cả khi điểm trùng nhau;
   - số `NONE` tìm được theo từng ngày, từng loại và từng mức `K`;
   - AUC theo loại: tính từng ngày rồi lấy trung bình, bỏ giao dịch thuộc vụ, bỏ ngày thiếu một trong hai nhãn;
   - hiệu, khoảng tin cậy và cột `better` theo quy tắc N4;
   - dòng G1–G4 in ra màn hình.
2. **Khoảng tin cậy.** Nó lấy mẫu lại theo giao dịch `NONE`. Trả lời rõ: nó có tính tới dao động giữa các seed và giữa các ngày không? Nếu không thì khoảng của G2 hẹp hơn thực tế tới mức nào, và có câu nào trong báo cáo phải sửa không?
3. **Số trong CSV so với chữ trong báo cáo.** Đối chiếu từng con số ở phần N7 của `docs/none.md`, `README.md` và `docs/tasks/none/README.md` với `reports/none_gnn_runs.csv`, `none_gnn_comparisons.csv`, `none_gnn_pilot.csv`, `none_gnn_both_pilot.csv`. Kiểm tra ba nơi có khớp nhau không, và hai lượt `none`, `none_both` có khớp `reports/none_runs.csv` không.
4. **Kết luận có nói quá không.** Với mỗi câu kết luận của N7, hỏi: câu này có theo đúng điều kiện đã chốt trước không, và số liệu có thật sự cho phép nói như vậy không? Đặc biệt:
   - "củng cố kết luận của N2: cái thiếu nhiều khả năng là thông tin";
   - câu nói về mức tăng từ 12,8 lên 35,0 khi có thêm lịch sử dài và chủ tài khoản. Hai lượt GNN khác nhau **đúng những gì**, và câu này có kể đủ không?
5. **`scripts/none_figures.py` và `docs/figures/none_gnn.png`.** Mở hình ra xem. Các điểm có đúng với CSV không, chú thích và chữ trong hình có đúng không.
6. **Test.** Trong một bản sao ở thư mục tạm, sửa hỏng `none_gnn_evaluate.py` và `none_figures.py` từng chỗ một (ví dụ đảo dấu thứ hạng, tính AUC gộp mọi ngày, không bỏ giao dịch thuộc vụ). Chỗ hỏng nào mà test vẫn qua thì báo.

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
