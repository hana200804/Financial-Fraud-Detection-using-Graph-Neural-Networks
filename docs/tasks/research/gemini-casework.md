# Gemini: màn hình điều tra và ghi quyết định

**Mục tiêu:** người điều tra mở hàng đợi của một ngày, xem vì sao một giao dịch đứng ở đó, xem dòng tiền quanh nó, rồi ghi quyết định. Quyết định được lưu lại và không bị mất khi tắt máy.

**Thư mục làm việc:** `D:\Financial Fraud Detection using Graph Neural Networks\.worktrees\research-casework`, nhánh `research-casework`.

**Chỉ sửa:** `src/finguard/api/live.py`, `tests/test_live.py`, `dashboard/app.py`, `dashboard/client.py`, `dashboard/charts.py`, `dashboard/README.md`, `tests/test_dashboard.py`. **Được tạo thêm:** `dashboard/casework.py` nếu `app.py` quá dài. Không thêm thư viện. Dashboard chạy trong container riêng, không import được `finguard`.

## Đọc trước

- `src/finguard/api/live.py`: toàn bộ. Trạng thái chỉ là một bảng SQLite. `tests/test_live.py`: cách dựng API giả bằng mô hình tuyến tính.
- `dashboard/app.py`: trang "Hàng đợi điều tra" là của Elliptic. Trang mới là của IBM, dùng API `/v2`.
- `configs/research.yaml` và [README.md](README.md) để hiểu "ngày", `K`, và vì sao nhãn không được hiện ra.

## Việc 1. API

| Endpoint | Trả về |
|---|---|
| `GET /v2/transactions/{tx_id}` | mọi trường đã nhận, `day`, `score`, `rank` trong ngày, `reasons`, `related`, `decisions` |
| `POST /v2/transactions/{tx_id}/decisions` | nhận `{"decision": ..., "note": ...}`, trả 201 cùng quyết định vừa lưu |
| `GET /v2/queue` | thêm vào mỗi dòng trường `decision` là quyết định mới nhất, hoặc `null` |

- **`decision`** là một trong `suspicious`, `cleared`, `needs_more`. `note` tối đa 500 ký tự, được để trống. Mỗi lần ghi là một dòng mới có thời gian UTC, **không sửa và không xóa dòng cũ**. Lưu trong bảng mới `decisions` của cùng file SQLite.
- **`reasons`**: tối đa 5 đặc trưng đẩy điểm lên nhiều nhất, mỗi dòng gồm `feature`, `value`, `contribution`. Với XGBoost dùng `model.get_booster().predict(DMatrix(features), pred_contribs=True)`, cột cuối là hằng số nên bỏ đi. Mô hình không có `get_booster` thì trả danh sách rỗng. Đặc trưng phải tính bằng `_features` như lúc chấm. Giao dịch tới sau mà có phút sớm hơn sẽ làm lịch sử khác lúc chấm, nên lưu luôn đặc trưng lúc chấm vào bảng `events` (cột mới, `BLOB` `float32`) và đọc lại từ đó.
- **`related`**: tối đa 30 giao dịch gần nhất trong 72 giờ trước đó có chung tài khoản gửi hoặc nhận: `tx_id`, `timestamp`, tài khoản gửi, tài khoản nhận, điểm nếu có. Giao dịch cùng phút hoặc sau đó không được hiện, đúng với những gì mô hình biết lúc chấm.
- Giao dịch chỉ là lịch sử (chưa được chấm) hoặc không tồn tại thì trả 404.
- Mọi truy vấn dùng tham số, không ghép chuỗi giá trị của người dùng vào SQL. Giữ `self.lock` quanh mỗi lần đọc và ghi.

**Không hiện nhãn thật** ở bất kỳ endpoint nào. API này không biết nhãn.

## Việc 2. Trang "Điều tra giao dịch mới"

1. Chọn ngày và `K` (20, 50, 100, 200, 500). API không bật `/v2` (trả 404) thì hiện hướng dẫn đặt `FINGUARD_LIVE_DIR`, không báo lỗi đỏ.
2. Bảng hàng đợi: thứ hạng, mã, điểm, giờ, tài khoản gửi, tài khoản nhận, số tiền, quyết định. Phía trên là tiến độ, ví dụ "Đã xử lý 12 trong 100".
3. Chọn một dòng thì hiện: thông tin giao dịch, lý do bằng câu dễ hiểu, hình dòng tiền, lịch sử quyết định, và ba nút ghi quyết định kèm ô ghi chú.
4. **Lý do bằng câu dễ hiểu:** đổi tên đặc trưng thành câu, ví dụ `src_out_tx_24h = 41` thành "Bên gửi đã chuyển 41 giao dịch trong 24 giờ trước đó". Có đủ câu cho 45 đặc trưng lịch sử và các nhóm trong 42 đặc trưng giao dịch. Dùng mẫu câu theo tên và cửa sổ thời gian, không gõ tay từng câu. Đặt trong một hàm thuần để test.
5. Hình dòng tiền từ `related`: dùng lại cách vẽ mạng lưới đang có nếu hợp lý. Có mũi tên hướng tiền, phân biệt giao dịch đang xem.
6. Ghi quyết định xong thì bảng và tiến độ cập nhật ngay. Gửi lỗi thì giữ nguyên ghi chú đang gõ.
7. Một dòng cố định ở cuối trang: điểm là gợi ý thứ tự mở, không phải kết luận.

Chữ trên trang: tiếng Việt có dấu, câu ngắn, từ thông dụng.

## Việc 3. Test

- API: quyết định còn nguyên sau khi mở lại kho dữ liệu. Ghi hai lần thì giữ cả hai và lấy cái mới nhất cho hàng đợi. `related` không chứa giao dịch cùng phút hoặc sau đó. Đặc trưng đọc lại đúng bằng lúc chấm, kể cả khi có giao dịch tới muộn. 404 và 422 cho đầu vào sai.
- `reasons`: Windows trên máy này chặn `xgboost.dll`, nên test bằng một booster giả có `predict(..., pred_contribs=True)`, và nạp `xgboost` bên trong hàm.
- Dashboard: chạy trang bằng `AppTest` với client giả: chọn dòng, ghi quyết định, tiến độ đổi, API không có `/v2`, API lỗi khi ghi. Hàm đổi lý do thành câu có câu cho **mọi** đặc trưng trong danh sách cột.

```powershell
$env:PYTHONPATH = "src"
& "D:\Financial Fraud Detection using Graph Neural Networks\.venv\Scripts\python.exe" -m pytest tests/test_live.py tests/test_dashboard.py -q -p no:cacheprovider
```

## Khi báo xong

Không commit, không push. Báo bằng tiếng Việt có dấu: output `pytest`, bảng file và số dòng đã sửa, điểm chưa chắc.
