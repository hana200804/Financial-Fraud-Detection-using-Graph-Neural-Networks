# Gemini: sửa bốn lỗi của dashboard

**Mục tiêu:** người xem demo chuyển trang không mất bước đang xem, trang Drift dẫn đúng bằng chứng, và API trả lời sai thì có thông báo dễ hiểu.

**Thư mục làm việc:** `D:\Financial Fraud Detection using Graph Neural Networks\.worktrees\audit-dashboard`, nhánh `audit-dashboard`. Codex làm song song phần tài liệu và CI ở nhánh `audit-docs`.

**Chỉ sửa:** `dashboard/app.py`, `dashboard/charts.py`, `dashboard/README.md`, `tests/test_dashboard.py`. Không đổi API, không thêm thư viện.

## Đọc trước

`docs/tasks/audit/README.md` (quy ước chung và bảng số), bốn file được phép sửa, `dashboard/client.py`.

## Việc 1. Giữ bước thời gian khi chuyển trang (điểm 2)

**Lỗi:** chọn bước 40 ở trang Phát lại, sang trang Drift hoặc Đánh giá rồi quay lại thì thanh trượt về 35. Streamlit xóa giá trị của một ô điều khiển khi ô đó không hiển thị trong lần chạy.

**Cách sửa đã thử và chạy đúng:** ở đầu `main()`, trước khi vẽ bất cứ trang nào, gán lại giá trị cho chính nó:

```python
st.session_state["time_step"] = st.session_state.get("time_step", MIN_STEP)
```

Kèm một dòng comment nói lý do. Dòng `setdefault("time_step", ...)` trong `_render_replay_page` khi đó thừa thì xóa. Nút Phát, Dừng và việc tự chuyển bước phải chạy như cũ.

## Việc 2. Trang Drift dùng đúng nhóm đặc trưng (điểm 1)

**Lỗi:** hai ô số và câu cảnh báo dùng PSI của nhóm tổng hợp (`psi_aggregated`), trong khi mô hình đang phục vụ (E05) chỉ dùng nhóm cục bộ (`psi_local`).

- `summarize_drift` trong `charts.py` tính từ `psi_local`. Đổi tên khóa trả về cho đúng nghĩa (`psi_local_before`, `psi_local_from`), sửa docstring và mọi chỗ gọi. Giữ nguyên điều kiện: AP giảm hơn một nửa và PSI đổi dưới 10%.
- Hai ô số và câu cảnh báo trong `app.py` ghi rõ đây là PSI của đặc trưng cục bộ, nhóm mà mô hình dùng. Nhãn ô phải đủ ngắn để không bị cắt khi có bốn cột.
- Biểu đồ PSI vẫn giữ cả hai đường, không đổi.
- Không viết cứng con số trong code, mọi số lấy từ API.
- Với dữ liệu thật, hai ô phải ra khoảng 0,181 và 0,172, và câu cảnh báo vẫn hiện.

## Việc 3. Lời khuyên trên trang Drift (điểm 11)

Câu cảnh báo đang kết thúc bằng "và train lại mô hình khi có nhãn mới". Báo cáo dẫn Weber et al. (2019): mô hình được huấn luyện lại sau mỗi bước vẫn không bắt ổn định giao dịch bất hợp pháp mới sau bước 43. Đổi thành lời khuyên đánh giá lại mô hình khi có nhãn mới. Giữ cụm "Theo dõi phân phối đầu vào là chưa đủ".

## Việc 4. API trả lời sai định dạng (điểm 7)

**Lỗi:** một ứng dụng khác chiếm cổng 8000 và trả về trang HTML thì `client.py` ném `ApiError`, nhưng `main()` chỉ bắt hai lớp con `ApiUnavailableError` và `ApiHttpError`, nên người dùng thấy cả đoạn lỗi Python.

Bắt thêm `ApiError` ở **cả hai** khối `try` trong `main()`, đặt sau hai lớp con, hiện bằng `st.error`. Thông báo có nội dung lỗi và địa chỉ API đang gọi, để người dùng biết cần kiểm tra cổng hoặc `FINGUARD_API_URL`. Hai thông báo cũ giữ nguyên.

## `dashboard/README.md`

Sửa dòng mô tả trang Drift cho khớp việc 2. Không đổi phần khác.

## Test

Viết test trước, thấy nó hỏng với code cũ, rồi mới sửa. Thêm vào `tests/test_dashboard.py`, dùng lại các hàm và lớp giả có sẵn:

1. Chọn bước 42, sang Đánh giá, sang Drift, quay lại Phát lại: thanh trượt vẫn là 42.
2. `_make_drift_payload` cho phép đặt PSI cục bộ và PSI tổng hợp khác nhau. Có một test mà PSI tổng hợp không đổi còn PSI cục bộ tăng mạnh: kết luận "chưa đủ" **không** được hiện. Test này phải hỏng nếu ai đổi lại sang nhóm tổng hợp.
3. API trả HTML với mã 200 ở `/health`, và trường hợp `/health` đúng nhưng trang bên trong nhận câu trả lời sai: không có `at.exception`, có một `st.error`.
4. Cập nhật các test cũ bị ảnh hưởng. Không xóa hay nới điều kiện của test nào.

**Được chạy** đúng một file test, vì nó nhẹ:

```powershell
$env:PYTHONPATH = "src"
& "D:\Financial Fraud Detection using Graph Neural Networks\.venv\Scripts\python.exe" -m pytest tests/test_dashboard.py -q -p no:cacheprovider
```

Không chạy test khác, Docker, API thật hay notebook. Không cài package.

## Khi báo xong

Không commit, không push. `git diff --stat` chỉ có bốn file được phép sửa. Báo bằng tiếng Việt có dấu: output `pytest` trước và sau khi sửa, bảng đối chiếu từng việc với file và số dòng, điểm chưa chắc.
