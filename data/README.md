# Dữ liệu Elliptic Bitcoin Dataset

## Nguồn dữ liệu

Dự án sử dụng bộ dữ liệu **Elliptic Bitcoin Transaction Graph** (Weber et al., 2019), tải trực tiếp từ mirror công khai của PyTorch Geometric (không cần tài khoản):

`https://data.pyg.org/datasets/elliptic/<tên file>.zip`

Ba file gốc sau khi giải nén vào `data/raw/`:

| File | Cấu trúc |
|---|---|
| `elliptic_txs_features.csv` | Không có header, 167 cột: `tx_id`, `time_step`, 93 local features, 72 aggregated features |
| `elliptic_txs_classes.csv` | Header `txId,class`; nhãn gốc là `1` (illicit), `2` (licit) hoặc `unknown` |
| `elliptic_txs_edgelist.csv` | Header `txId1,txId2`; cạnh có hướng thể hiện dòng tiền từ `txId1` sang `txId2` |

## Cách tạo lại dữ liệu đã xử lý

Dữ liệu thô (`data/raw/`) và dữ liệu đã xử lý (`data/processed/`) không đưa vào Git. Để tải, kiểm tra tính toàn vẹn và xuất lại hai file Parquet, chạy từ bất kỳ thư mục nào:

```powershell
.venv\Scripts\python.exe scripts/prepare_data.py
```

Script đọc cấu hình đường dẫn và số liệu kỳ vọng từ `configs/data.yaml`, khoảng chia tập thời gian từ `configs/evaluation.yaml`, kiểm tra toàn vẹn dữ liệu (`validate`), rồi ghi:

- `data/processed/nodes.parquet`
- `data/processed/edges.parquet`

### Quy mô dữ liệu chuẩn và phân chia theo thời gian

- Tổng số giao dịch (node): **203.769** (4.545 illicit, 42.019 licit, 157.205 unknown)
- Tổng số cạnh có hướng: **234.355** (không có NaN, không trùng `tx_id`, không trùng cạnh, không cạnh tự nối, không có cạnh nối hai `time_step` khác nhau)
- Phân chia theo `time_step` (`configs/evaluation.yaml`, cột `split` được tính lúc đọc thay vì lưu cứng vào Parquet):

| Tập | `time_step` | Illicit | Licit | Tỷ lệ illicit (trên số có nhãn) |
|---|---:|---:|---:|---:|
| Train | 1–29 | 2.871 | 23.510 | 10,88% |
| Validation | 30–34 | 591 | 2.922 | 16,82% |
| Test | 35–49 | 1.083 | 15.587 | 6,50% |

## Ý nghĩa các cột

### `data/processed/nodes.parquet`

Giữ nguyên thứ tự dòng của `elliptic_txs_features.csv`.

| Cột | Kiểu | Ý nghĩa |
|---|---|---|
| `tx_id` | `int64` | Mã định danh giao dịch duy nhất |
| `time_step` | `int64` | Bước thời gian rời rạc từ 1 đến 49 (~2 tuần/bước); là metadata, mặc định không đưa vào feature |
| `local_1` … `local_93` | `float32` | 93 đặc trưng cục bộ của bản thân giao dịch (số input/output, phí, khối lượng giao dịch, v.v., ẩn danh theo công bố gốc) |
| `agg_1` … `agg_72` | `float32` | 72 đặc trưng tổng hợp 1-hop từ các giao dịch láng giềng (min, max, std, tương quan của đặc trưng cục bộ) |
| `label` | `int64` | Nhãn giao dịch: `1` = illicit (bất hợp pháp), `0` = licit (hợp pháp), `-1` = unknown (chưa gán nhãn) |

### `data/processed/edges.parquet`

| Cột | Kiểu | Ý nghĩa |
|---|---|---|
| `src` | `int64` | `tx_id` của giao dịch nguồn |
| `dst` | `int64` | `tx_id` của giao dịch đích (dòng tiền đi từ `src` sang `dst`) |

## Các hạn chế và lưu ý quan trọng của dữ liệu

1. **Features đã được chuẩn hóa trên toàn bộ 49 time step bởi bên phát hành:** toàn bộ 165 cột feature có trung bình ~0 và độ lệch chuẩn ~1 trên cả 203.769 node (bao gồm cả giai đoạn test). Thông tin phân phối của tập test đã lẫn vào từ dữ liệu gốc; việc chỉ fit scaler trên tập train ở bước tiền xử lý không thể loại bỏ hoàn toàn hiện tượng này và phải được ghi rõ trong phần hạn chế của báo cáo.
2. **Mất cân bằng tập trung tại time step 32 trong tập validation:** riêng `time_step = 32` chiếm **342 trên 591** giao dịch illicit của cả tập validation (57,87%). Do đó, việc chọn mô hình và tinh chỉnh ngưỡng phân loại dựa trên validation có xu hướng nghiêng về đặc trưng của bước thời gian này.
