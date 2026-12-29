# Tuần 1: Data pipeline, đồ thị và EDA

Claude giao việc, kiểm tra và ghép kết quả. Codex và Gemini làm song song, mỗi bên chỉ sửa file của mình.

| Phần | Người làm | Đề bài | File phụ trách |
|---|---|---|---|
| A. Data pipeline | Codex | [A-codex-data-pipeline.md](A-codex-data-pipeline.md) | `src/finguard/data/{loader,validation,split,preprocessing}.py`, `scripts/prepare_data.py`, `tests/{conftest,test_loader,test_split,test_leakage}.py` |
| B. Đồ thị và EDA | Gemini | [B-gemini-graph-eda.md](B-gemini-graph-eda.md) | `src/finguard/data/graph_builder.py`, `tests/test_graph.py`, `notebooks/01_eda.ipynb`, `data/README.md` |
| C. Khung repo, nghiệm thu | Claude | (file này) | `pyproject.toml`, `configs/`, `.gitignore`, `README.md`, `docs/` |

## Quy ước chung (cả hai bên phải theo đúng)

**Dữ liệu gốc** nằm ở `https://data.pyg.org/datasets/elliptic/<tên file>.zip`, không cần tài khoản.

| File | Cấu trúc |
|---|---|
| `elliptic_txs_features.csv` | Không có header, 167 cột: `tx_id`, `time_step`, 93 local features, 72 aggregated features |
| `elliptic_txs_classes.csv` | Header `txId,class`; class là `1` (illicit), `2` (licit) hoặc `unknown` |
| `elliptic_txs_edgelist.csv` | Header `txId1,txId2`; dòng tiền đi từ `txId1` sang `txId2` |

**Bảng `nodes`** (`data/processed/nodes.parquet`), giữ nguyên thứ tự dòng của file gốc:

| Cột | Kiểu | Ghi chú |
|---|---|---|
| `tx_id` | int64 | Duy nhất |
| `time_step` | int64 | 1 đến 49, là metadata, mặc định không phải feature |
| `local_1` … `local_93` | float32 | |
| `agg_1` … `agg_72` | float32 | |
| `label` | int64 | 1 = illicit, 0 = licit, -1 = unknown |

**Bảng `edges`** (`data/processed/edges.parquet`): `src`, `dst`, kiểu int64, là `tx_id`.

**Hàm dùng chung:**

```python
# loader.py (A)
LOCAL: list[str]; AGGREGATED: list[str]
download(raw_dir: Path) -> None
load_nodes(raw_dir: Path) -> pd.DataFrame
load_edges(raw_dir: Path) -> pd.DataFrame
# validation.py (A)
validate(nodes, edges, expected: dict | None = None) -> None      # ValueError liệt kê mọi lỗi
# split.py (A)
assign_split(time_step: pd.Series, ranges: dict) -> pd.Series     # "train" | "val" | "test"
# preprocessing.py (A)
feature_columns(feature_set: str, with_time_step: bool = False) -> list[str]   # "local" | "all"
load_processed(processed_dir: Path, ranges: dict) -> tuple[pd.DataFrame, pd.DataFrame]  # nodes có thêm cột split
labelled(nodes, split: str, columns: list[str]) -> tuple[pd.DataFrame, pd.Series]       # bỏ unknown
# graph_builder.py (B)
build_graph(nodes, edges, columns: list[str]) -> torch_geometric.data.Data   # x, edge_index, y, time_step, tx_id
snapshot(graph: Data, step: int) -> Data
```

## Luật bảo vệ tập test

- Train là time step 1–29, validation 30–34, test 35–49 (`configs/evaluation.yaml`).
- Trước tuần 5 chỉ được xem trên tập test: schema, tính toàn vẹn, số lượng node, cạnh và nhãn.
- Không phân tích quan hệ giữa feature và nhãn trên validation hoặc test.

## Quy tắc làm việc

- Chỉ sửa file thuộc phần của mình. Cần sửa file của bên khác thì hỏi Claude.
- Dùng `.venv/Scripts/python.exe`. Không cài thêm package.
- Không `git commit`, không push.
- Code ngắn gọn, comment tiếng Anh và chỉ giải thích lý do. Không thêm tính năng ngoài đề bài.
- Báo cáo đúng sự thật: dán output thật của lệnh, phần nào chưa chạy thì ghi là chưa chạy.

## Số liệu nghiệm thu

Claude đã đếm trực tiếp từ file gốc, độc lập với code của hai bên.

| | Illicit | Licit | Tỷ lệ illicit |
|---|---:|---:|---:|
| Train (1–29) | 2.871 | 23.510 | 10,88% |
| Validation (30–34) | 591 | 2.922 | 16,82% |
| Test (35–49) | 1.083 | 15.587 | 6,50% |

- 203.769 node, 234.355 cạnh, 157.205 unknown.
- Không có NaN, `tx_id` trùng, cạnh trùng, cạnh tự nối, hay cạnh nối hai time step khác nhau.

## Hai điểm phát hiện khi kiểm tra dữ liệu

1. **Features đã được bên phát hành chuẩn hóa trên toàn bộ 49 time step** (mean 0, std 1 trên cả 203.769 node). Thông tin phân phối của giai đoạn test đã lẫn vào từ trước. Chỉ fit scaler trên train không xóa được điều này, nên phải ghi vào phần hạn chế của báo cáo.
2. **Time step 32 chiếm 342 trong 591 giao dịch illicit của validation.** Chọn mô hình và ngưỡng trên validation sẽ nghiêng về bước này.

## Kết quả nghiệm thu (2026-12-29)

| Mục | Kết quả | Claude kiểm tra bằng cách nào |
|---|---|---|
| A. Data pipeline (Codex) | Đạt | So parquet với file gốc tự tải: thứ tự dòng, 165 features, nhãn và cạnh khớp hoàn toàn |
| B. Đồ thị (Gemini) | Đạt | Đổi `edge_index` ngược về `tx_id` khớp file gốc; 49 snapshot cộng lại đủ node và cạnh |
| B. EDA (Gemini) | Đạt, 3 điểm nhỏ sửa trong tuần 2 | Tự tính lại số cạnh theo nhãn, số thành phần liên thông, node cô lập: khớp |
| Test | 34/34 pass | Chạy lại toàn bộ |

**Điều đáng nhớ từ EDA** (quan hệ với nhãn chỉ xét trên train):

- Mỗi time step là một đồ thị liên thông duy nhất, không có node cô lập, và không có cạnh nối các time step với nhau.
- Cạnh illicit → illicit xuất hiện gấp 2,66 lần mức nối ngẫu nhiên. Đây là dấu hiệu hàng xóm có thể mang thông tin, chưa chứng minh GNN có ích.
- Chỉ 14,37% cạnh trên train có nhãn ở cả hai đầu.
- 8 trong 10 feature tách lớp tốt nhất là local.
- Trên tập test, tỷ lệ illicit giảm từ 9,16% (bước 35–42) xuống 2,53% (bước 43–49).
