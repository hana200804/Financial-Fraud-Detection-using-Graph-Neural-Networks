# Codex: bộ phát lại IBM theo từng phút

**Mục tiêu:** tính đặc trưng lịch sử của mỗi giao dịch IBM mà không dùng bất cứ thông tin nào từ phút của nó trở đi, và chứng minh được điều đó bằng test.

**Thư mục làm việc:** `D:\Financial Fraud Detection using Graph Neural Networks\.worktrees\research-replay`, nhánh `research-replay`.

**Dùng skill:** `mle-workflow` (chống rò rỉ, tái lập), `tdd-workflow` (viết test trước), `ponytail` (code ngắn, dùng lại cái có sẵn), `verification-loop` (kiểm tra trước khi báo xong). Skill nào không có thì bỏ qua. Skill yêu cầu commit thì không làm bước đó.

**Chỉ tạo:** `src/finguard/replay/__init__.py`, `src/finguard/replay/history.py`, `scripts/replay_prepare.py`, `tests/test_replay.py`, `.github/workflows/research-replay.yml`. Không sửa file có sẵn, không thêm thư viện (kể cả `numba`).

## Đọc trước

- [README.md](README.md): giao thức đã khóa. `configs/research.yaml`: mục `replay`.
- `src/finguard/ibm/features.py`: `transaction_features`, `graph_features`. `src/finguard/ibm/data.py`: `load_transactions`, nay trả thêm cột `attempt`.
- `scripts/ibm_prepare.py`: cách tải, kiểm tra số lượng, ghi Parquet và giữ RAM thấp.
- `.github/workflows/rolling.yml`: khuôn mẫu workflow.

## Việc 1. `history.py`

```python
def history_features(
    minute: np.ndarray, src: np.ndarray, dst: np.ndarray, amount_z: np.ndarray,
    query_minute: np.ndarray, windows: dict[str, int],
) -> pd.DataFrame:
    """45 đặc trưng float32, cùng thứ tự dòng với đầu vào."""

HISTORY_FEATURES: list[str]  # tên cột, đúng thứ tự
```

`minute` là số phút từ 00:00 ngày 01/09/2022, kiểu `int64`. Dòng `i` hỏi về cặp `src[i]`, `dst[i]` tại thời điểm `q = query_minute[i]`. **Lịch sử của dòng đó là các giao dịch có `minute` trong nửa khoảng `[q − W, q)`**, không gồm giao dịch tự chuyển (`src == dst`), giống v1.

Hàm này phục vụ cả hai cách chấm, chỉ khác `query_minute`:

| Cách chấm | `query_minute` | Hệ quả |
|---|---|---|
| `minute` | phút của chính giao dịch | giao dịch cùng phút không thấy nhau, cũng không thấy chính mình |
| `day_end` | `time_step × 1440` | thấy hết ngày đó, kể cả chính mình, như v1 |

**14 đặc trưng cho mỗi cửa sổ** `1h`, `24h`, `72h`, tên như trong `GRAPH_FEATURES` cộng hậu tố, ví dụ `src_out_tx_24h`: `src_out_tx`, `src_in_tx`, `dst_out_tx`, `dst_in_tx`, `src_out_partners`, `src_in_partners`, `dst_out_partners`, `dst_in_partners`, `pair_tx`, `pair_back_tx`, `src_out_amount_mean`, `src_out_amount_std`, `dst_in_amount_mean`, `dst_in_amount_std`. Không có lịch sử thì bằng 0.

**3 đặc trưng về độ gần:** `minutes_since_src_out`, `minutes_since_dst_in`, `minutes_since_pair`: số phút từ lần gần nhất trong lịch sử tới `q`. Không có lần nào trong cửa sổ dài nhất thì bằng độ dài cửa sổ đó. Nhờ vậy trạng thái cần lưu chỉ gồm 72 giờ gần nhất, điều mà API ở đợt 2 sẽ cần.

**Tốc độ.** Có 5 triệu giao dịch, nên phải tính theo mảng, không lặp từng dòng. Gợi ý:

- Đếm số giao dịch: sắp theo (tài khoản, phút), rồi dùng `searchsorted` hai đầu cửa sổ.
- Tổng tiền: tổng dồn trên `float64`. Chú ý sai số khi phương sai gần 0; nhóm có một giao dịch phải cho độ lệch chuẩn đúng bằng 0.
- **Số đối tác khác nhau** trong cửa sổ trượt: mỗi lần cặp `(a, b)` xuất hiện ở phút `s`, nó được tính cho các truy vấn `q` với `s < q ≤ min(s + W, s')`, trong đó `s'` là phút kế tiếp cặp đó xuất hiện lại. Các lần trong cùng một phút gộp làm một. Số đối tác tại `q` bằng số khoảng đã mở trừ số khoảng đã đóng.

Có cách gọn hơn thì dùng, miễn là khớp cách tính trực tiếp.

## Việc 2. `scripts/replay_prepare.py`

1. Đọc `configs/ibm.yaml` (nguồn, `expected`) và `configs/research.yaml`. Tải và đọc dữ liệu bằng các hàm có sẵn, kiểm tra số lượng như `ibm_prepare.py`.
2. `split` truyền cho `load_transactions` lấy từ `replay.amount_fit`: `train` là ngày 1–4, phần còn lại là `score` tới ngày 10. Nhờ vậy `amount_z` chỉ chuẩn hóa theo ngày 1–4 ở mọi lần chia.
3. Ghi vào `data/processed/ibm_replay/`, ghi xong hết mới thay file cũ. Cả bốn file cùng thứ tự dòng, sắp theo `timestamp` rồi `tx_id`:

| File | Cột |
|---|---|
| `transactions.parquet` | `tx_id`, `timestamp`, `minute`, `time_step`, `src`, `dst`, `label`, `pattern`, `attempt` |
| `tx.parquet` | `tx_id`, `time_step`, 42 cột `TX_FEATURES` |
| `minute.parquet` | `tx_id`, `time_step`, 45 cột `HISTORY_FEATURES` |
| `day_end.parquet` | `tx_id`, `time_step`, 45 cột `HISTORY_FEATURES` |

Mã là `int64`, đặc trưng là `float32`. Đây là hợp đồng mà phần huấn luyện của Claude đang đọc, không đổi tên cột.

4. **Đối chiếu với v1 trên toàn bộ dữ liệu, lệch thì dừng và không ghi file:** với `day_end`, 14 đặc trưng `_72h` phải khớp 14 cột cùng tên của `graph_features(..., window_days=3)`, `src_out_tx_24h` khớp `src_out_today`, `dst_in_tx_24h` khớp `dst_in_today`. Số đếm phải bằng nhau tuyệt đối. Số tiền lệch không quá `1e-4`.
5. In ra: số giao dịch, số vụ và số giao dịch thuộc vụ, số giao dịch `NONE`, số vụ có giao dịch bị cắt vì sau ngày 10, số dòng mô tả trùng cả 11 trường (không phân biệt được thuộc vụ nào), thời gian từng bước, RAM cao nhất.

## Việc 3. `tests/test_replay.py`

Dữ liệu nhỏ sinh ngẫu nhiên với seed cố định: ít tài khoản, ít phút, để có nhiều cặp lặp, giao dịch cùng phút, tự chuyển và tài khoản mới.

1. **Khớp cách tính trực tiếp:** một hàm tham chiếu ngắn, lặp từng dòng, viết trong test. So cả 45 cột, cả hai cách chấm, vài trăm dòng và nhiều seed.
2. **Không nhìn thấy tương lai:** xóa, thêm, hoặc đổi số tiền và tài khoản của mọi giao dịch từ phút `t` trở đi thì đặc trưng `minute` của giao dịch trước phút `t` không đổi một bit.
3. **Thứ tự trong cùng phút không quan trọng:** đảo ngẫu nhiên các dòng cùng phút, giá trị theo `tx_id` không đổi.
4. **Biên cửa sổ:** giao dịch cách đúng `W` phút được tính, cách `W + 1` phút thì không, cùng phút thì không.
5. **Ví dụ tính tay:** A gửi B lúc 09:00. B gửi C và D lúc 09:01. Hai giao dịch sau đều thấy A gửi B và không thấy nhau. Thêm C gửi A lúc 15:00 thì ba giao dịch đầu giữ nguyên.
6. **Khớp v1:** `day_end` khớp `graph_features` như ở việc 2.
7. Script: đủ bốn file, đúng cột và kiểu, cùng thứ tự dòng. Lệch với v1 thì không ghi file nào.

## Việc 4. Workflow

`research-replay.yml`: chạy khi `workflow_dispatch` và khi pull request sửa `src/finguard/replay/**`, `scripts/replay_prepare.py`, `src/finguard/ibm/data.py`, `src/finguard/ibm/features.py` hoặc chính nó. Cài như `rolling.yml`, chạy `python scripts/replay_prepare.py`, giới hạn 60 phút. Không tải dữ liệu lên làm artifact.

## Kiểm tra

Chỉ chạy lệnh này trên máy:

```powershell
$env:PYTHONPATH = "src"
& "D:\Financial Fraud Detection using Graph Neural Networks\.venv\Scripts\python.exe" -m pytest tests/test_replay.py -q -p no:cacheprovider
```

Đo thêm thời gian và RAM của `history_features` với 200.000 dòng ngẫu nhiên để ước lượng cho 5 triệu dòng. Máy chỉ còn khoảng 2 GB RAM, không thử lớn hơn. Không tải dữ liệu IBM về máy. **Không đụng tới `LI-Small` ở bất cứ đâu.**

## Khi báo xong

Không commit, không push. `git status --short` chỉ có năm file mới. Báo bằng tiếng Việt có dấu: skill đã dùng, output `pytest`, thời gian và RAM đo được, cách tính số đối tác, điểm chưa chắc.
