# FinGuard

Phát hiện giao dịch bất hợp pháp bằng Graph Neural Networks, phục vụ phòng chống rửa tiền (AML). Dữ liệu là [Elliptic Bitcoin Dataset](https://arxiv.org/abs/1908.02591): 203.769 giao dịch, 234.355 dòng tiền, 49 time step.

## Câu hỏi nghiên cứu

- **RQ1.** Cấu trúc đồ thị có cải thiện khả năng phát hiện giao dịch bất hợp pháp không?
- **RQ2.** Cách nào khai thác đồ thị tốt nhất: feature thủ công, GNN hay mô hình kết hợp?
- **RQ3.** Các mô hình phản ứng thế nào khi phân phối dữ liệu thay đổi ở time step 43?
- **RQ4.** Đánh đổi giữa chất lượng dự đoán và chi phí inference ra sao?

## Cách đánh giá

| | Time step | Illicit | Licit |
|---|---|---:|---:|
| Train | 1–29 | 2.871 | 23.510 |
| Validation | 30–34 | 591 | 2.922 |
| Test | 35–49 | 1.083 | 15.587 |

- Chia theo thời gian, không chia ngẫu nhiên. Giao dịch unknown được giữ trong đồ thị nhưng không dùng để tính loss và metric.
- Metric chính: Average Precision và F1 của lớp illicit. Mỗi thí nghiệm chạy 5 seed.
- Kết quả trên tập test chỉ được xem ở tuần 5, sau khi đã khóa cấu hình mô hình.

## Cài đặt

Cần Python 3.12 trở lên.

```powershell
python -m venv .venv
# Có GPU NVIDIA thì cài bản CUDA trước; không có thì bỏ qua dòng này
.venv\Scripts\python.exe -m pip install "torch<2.15" --index-url https://download.pytorch.org/whl/cu130
.venv\Scripts\python.exe -m pip install -e ".[dev]"
```

## Chạy

```powershell
.venv\Scripts\python.exe scripts/prepare_data.py    # tải và kiểm tra dữ liệu, tạo data/processed/
.venv\Scripts\python.exe -m pytest
```

Phần train nặng chạy trên Google Colab: mở `colab/week<N>.ipynb` từ GitHub trên Colab rồi chọn **Runtime > Run all**. Test tự chạy trên GitHub Actions ở mỗi pull request.

## Cấu trúc

| Thư mục | Nội dung |
|---|---|
| `configs/` | Số liệu kỳ vọng của dữ liệu, cách chia tập, tham số mô hình |
| `src/finguard/` | Code chính |
| `scripts/` | Lệnh chạy từng bước |
| `colab/` | Công việc chạy trên Google Colab |
| `notebooks/` | Phân tích dữ liệu và kết quả |
| `tests/` | Kiểm thử, chạy được mà không cần tải dữ liệu |
| `docs/tasks/` | Đề bài và kết quả nghiệm thu từng tuần |

## Tiến độ

- [x] Tuần 1: data pipeline, đồ thị, [EDA](notebooks/01_eda.ipynb)
- [x] Tuần 2: [baseline](notebooks/02_baseline_analysis.ipynb), cách đánh giá, MLflow
- [x] Tuần 3: [MLP, GCN, GraphSAGE](notebooks/03_gnn_analysis.ipynb)
- [x] Tuần 4: [GAT, mô hình kết hợp và ablation](notebooks/04_ablation_analysis.ipynb)
- [x] Tuần 5: [đánh giá cuối trên tập test, drift, phân tích lỗi](notebooks/05_final_analysis.ipynb)
- [x] Tuần 6: FastAPI, Docker, GitHub Actions
- [ ] Tuần 7: Streamlit, phát lại giao dịch theo thời gian
- [ ] Tuần 8: báo cáo, hoàn thiện

## Hạn chế đã biết

- Features đã được bên phát hành chuẩn hóa trên cả 49 time step, nên thông tin phân phối của tập test đã lẫn vào từ trước.
- Time step 32 chiếm 342 trong 591 giao dịch illicit của validation.
- Features ẩn danh, nên hệ thống chỉ chấm điểm được giao dịch có sẵn trong dataset, không chấm được giao dịch mới.
