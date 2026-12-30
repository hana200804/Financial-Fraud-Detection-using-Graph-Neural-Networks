# Sửa lỗi sau đợt review toàn bộ dự án

Đợt review ngày 30/12/2026 tìm ra 12 điểm. Đợt 1 sửa 6 điểm ([PR #21](https://github.com/hana200804/Financial-Fraud-Detection-using-Graph-Neural-Networks/pull/21)), đợt 2 sửa 6 điểm còn lại. Không điểm nào đụng tới mô hình hay kết quả.

## Đợt 1

| Số | Điểm cần sửa | Người làm | Đề bài |
|---|---|---|---|
| 1 | Bằng chứng về PSI dùng nhầm nhóm đặc trưng (README, báo cáo) | Codex | [codex-docs-ci.md](codex-docs-ci.md) |
| 1 | Cùng lỗi trên ở trang Drift | Gemini | [gemini-dashboard.md](gemini-dashboard.md) |
| 2 | Dashboard quên bước thời gian khi chuyển trang | Gemini | [gemini-dashboard.md](gemini-dashboard.md) |
| 3 | Bài kiểm tra bằng dữ liệu thật không chạy khi sửa code mô hình | Codex | [codex-docs-ci.md](codex-docs-ci.md) |
| 7 | Dashboard hiện lỗi Python khi API trả lời sai định dạng | Gemini | [gemini-dashboard.md](gemini-dashboard.md) |
| 10 | Báo cáo chưa nói điểm validation hơi lạc quan | Codex | [codex-docs-ci.md](codex-docs-ci.md) |
| 11 | Lời khuyên "train lại" trên trang Drift quá chắc chắn | Gemini | [gemini-dashboard.md](gemini-dashboard.md) |
| | Chia việc, duyệt, ghép nhánh, mở PR, nghiệm thu | Claude | (file này) |

## Đợt 2

| Số | Điểm cần sửa | Người làm | Đề bài |
|---|---|---|---|
| 4 | Thư viện không ghim phiên bản | Codex | [codex-dependencies.md](codex-dependencies.md) |
| 12 | Chưa có file `LICENSE` | Codex | [codex-dependencies.md](codex-dependencies.md) |
| 5 | `evaluate.py` mở được tập test mà không kiểm tra mô hình đã chốt | Gemini | [gemini-cleanup.md](gemini-cleanup.md) |
| 6 | Đóng gói dữ liệu bị kẹt nếu lần trước dừng giữa chừng | Gemini | [gemini-cleanup.md](gemini-cleanup.md) |
| 8 | Script Colab tuần 2–4 đã cũ | Gemini | [gemini-cleanup.md](gemini-cleanup.md) |
| 9 | Hai hàm lấy tên CPU gần giống nhau | Gemini | [gemini-cleanup.md](gemini-cleanup.md) |
| | Chia việc, duyệt, ghép nhánh, mở PR, nghiệm thu | Claude | (file này) |

## Quy ước chung cho cả hai đợt

**Không đổi:** mô hình, ngưỡng, lựa chọn mô hình, các phép so sánh, mọi file trong `reports/`, `configs/` và `notebooks/`. Cả hai tập test đã mở nên kết quả giữ nguyên như đã công bố.

**Cách nói về PSI.** Mô hình đang phục vụ là E05, chỉ dùng 93 đặc trưng cục bộ (`local_*`). Vì vậy mọi chỗ dùng PSI để nói về E05 phải lấy nhóm cục bộ. Hai phần dùng cùng các số sau, tính từ `reports/final_drift.csv` (trung bình `psi` của các dòng `local_*` theo từng bước) và `reports/final_test_by_step.csv` (E05, trung bình 5 seed):

| | Bước 41 | Bước 42 | Bước 43 | Trung bình bước 35–42 | Trung bình bước 43–49 |
|---|---:|---:|---:|---:|---:|
| PSI nhóm cục bộ | 0,237 | 0,129 | 0,149 | 0,181 | 0,172 |
| AP của E05 | 0,947 | 0,868 | 0,031 | 0,900 | 0,094 |

Ý chính: PSI ở bước 41 cao hơn bước 43, nhưng bước 41 mô hình vẫn tốt còn bước 43 thì hỏng. Kết luận "PSI không báo trước cú sụp" không đổi, chỉ đổi bằng chứng.

**Chia file.** Không ai sửa file của người kia. Đợt 2 ghi danh sách ngay trong từng đề bài, đợt 1 chia như sau:

- Codex: `README.md`, `docs/report.md`, `.github/workflows/full-data.yml`.
- Gemini: `dashboard/app.py`, `dashboard/charts.py`, `dashboard/README.md`, `tests/test_dashboard.py`.

**Không chạy việc nặng trên máy này.** Không train, không tải dữ liệu, không chạy Docker hay notebook, không cài package, không chạy cả bộ test. Bộ test đầy đủ chạy trên GitHub Actions.

## Kết quả nghiệm thu đợt 1 (30/12/2026)

Claude đọc từng thay đổi, tính lại số liệu từ CSV và chạy dashboard với gói dữ liệu thật (bộ chấm điểm giả, vì Windows trên máy này chặn `xgboost.dll`).

| Điểm | Kết quả |
|---|---|
| 1 | README, báo cáo và trang Drift đều dùng PSI của nhóm cục bộ. Hai ô trên trang Drift ra 0,181 và 0,172. |
| 2 | Chọn bước 40, sang hai trang khác rồi quay lại: thanh trượt vẫn ở 40. Nút Phát vẫn tự chuyển bước. |
| 3 | So bộ lọc với mọi file trong repo: file dùng cho E05, API và dashboard đều khiến bài kiểm tra chạy, file chỉ của IBM AML thì không. |
| 7 | API trả về HTML ở `/health` hoặc ở trang bên trong: hiện thông báo kèm địa chỉ API, không còn lỗi Python. |
| 10 | Có một gạch đầu dòng mới trong phần hạn chế của báo cáo. |
| 11 | Trang Drift khuyên đánh giá lại mô hình khi có nhãn mới. |

Claude sửa thêm hai chỗ nhỏ khi duyệt: viết lại một câu về PSI trong README cho dễ hiểu, và đổi một ghi chú trong code sang tiếng Anh cho cùng kiểu.
