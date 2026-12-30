# FinGuard

FinGuard đánh giá mô hình dạng cây và mạng nơ-ron đồ thị (GNN) để xếp hạng giao dịch bất hợp pháp trên Elliptic và IBM AML. API và dashboard phát lại cảnh báo lịch sử trên Elliptic.

## Kết quả trên tập test Elliptic

Tập test gồm các bước thời gian 35–49. AP (Average Precision) đo chất lượng xếp hạng giao dịch illicit. F1 đo chất lượng cảnh báo tại ngưỡng chọn trên validation. Bảng dùng trung bình qua 5 seed từ [kết quả test](reports/final_test_summary.csv).

| Mô hình | Đặc trưng | AP | F1 |
|---|---|---:|---:|
| **E05 · XGBoost được chọn trước khi mở test** | Cục bộ | **0,769** | 0,712 |
| E06 · XGBoost | Cục bộ + tổng hợp | 0,773 | 0,651 |
| E05T · XGBoost, thí nghiệm phụ | Cục bộ + bước thời gian | 0,780 | 0,717 |
| E03 · Random Forest | Cục bộ | 0,739 | 0,729 |
| E11 · GAT | Cục bộ | 0,620 | 0,583 |
| E17/holdout · Random Forest + GCN | Cục bộ + tổng hợp + embedding | 0,747 | 0,746 |

## Ba phát hiện chính

1. **Trên Elliptic, XGBoost đạt AP cao hơn các GNN đã thử.** GNN tốt nhất trên test là GAT với 0,620. GraphSAGE, GNN tốt nhất trên validation, thấp hơn E05 0,241 AP (khoảng tin cậy 95% từ 0,211 đến 0,267). E05 dẫn đầu nhóm chính trên validation (0,988), nhưng không có AP test cao nhất. Chưa phân biệt được AP của E06 và E05 qua so sánh cặp (khoảng tin cậy 95% của hiệu AP từ −0,002 đến +0,010). E05T có AP cao hơn, nhưng đã thuộc nhóm phụ vì bước thời gian khi dự đoán nằm ngoài khoảng huấn luyện. Giữ E05 theo lựa chọn đã khóa trước khi xem test. [Cấu hình đã khóa](configs/final.yaml) · [So sánh theo cặp](reports/final_comparisons.csv)
2. **Tách dữ liệu huấn luyện giúp mô hình kết hợp mất ít AP hơn.** Huấn luyện GNN và Random Forest trên các bước riêng giảm rủi ro rò rỉ nhãn qua embedding. Cả hai cách ghép đều giảm AP test: 0,048 đến 0,243 khi học chung nhãn, 0,006 đến 0,038 khi tách bước (mức 0,006 sát 0, chưa chắc chắn), so với Random Forest dùng cùng các bước huấn luyện rừng và cùng bộ đặc trưng gốc. [So sánh theo cặp](reports/final_comparisons.csv)
3. **Mọi mô hình gần như mất tác dụng từ bước 43, và PSI không báo trước.** AP trung bình theo bước của E05 giảm từ 0,900 xuống 0,094. Trước đó E05 bắt được khoảng 756 trong 914 giao dịch illicit, từ bước 43 chỉ còn khoảng 5 trong 169. Phát hiện cú sụp khi vận hành cần phản hồi từ kết quả điều tra cảnh báo. [AP theo bước](reports/final_test_by_step.csv) · [Phân tích cuối](notebooks/05_final_analysis.ipynb)

## Kiểm chứng trên bộ dữ liệu thứ hai

Trên IBM AML (HI-Small) mô phỏng, tài khoản là node và giao dịch là cạnh cần phân loại. Truyền thông điệp cải thiện AP so với MLP, còn XGBoost đạt AP cao nhất khi thêm đặc trưng đồ thị. Bỏ `payment_format` làm giảm AP ở cả ba mô hình được chạy lại, nhưng XGBoost có đặc trưng đồ thị vẫn có AP cao hơn GINE hai chiều. [Giao thức, nguồn số liệu và kết quả đầy đủ](docs/report.md#9-kiểm-chứng-trên-ibm-aml)

| Mô hình | AP test | F1 test |
|---|---:|---:|
| I02 · XGBoost + đặc trưng đồ thị | 0,497 | 0,510 |
| I05 · GINE hai chiều | 0,392 | 0,434 |

## Hệ thống

```mermaid
flowchart LR
    A["Elliptic CSV"] --> B["Kiểm tra và tạo Parquet"]
    B --> C["Huấn luyện và chọn E05 trên validation"]
    C --> D["Chấm điểm test và đóng gói data/serving"]
    D --> E["FastAPI"]
    E --> F["Streamlit · Phát lại, Đánh giá, Drift"]
```

![AP của XGBoost, MLP, GraphSAGE và mô hình kết hợp giảm tại bước 43. Số giao dịch illicit nằm ở ô dưới.](docs/figures/drift.png)

![Dashboard: trang Phát lại ở bước 35 và trang Drift với cảnh báo PSI không báo trước cú sụp.](docs/figures/dashboard.png)

## Cách chạy lại

Cách nhanh nhất là mở `colab/reproduce.ipynb` trên Google Colab có GPU T4 và chọn Run all. Notebook chạy từ dữ liệu gốc đến báo cáo trong khoảng 60 phút, rồi so với số liệu đã công bố. Lần chạy trên máy mới cho E05 trùng khớp hoàn toàn, còn GNN lệch tối đa 0,010 AP trung bình. [Kết quả chạy lại](docs/tasks/reproduce/README.md)

Để chạy từng bước, dùng các lệnh PowerShell sau từ thư mục gốc. Cần Python 3.12 trở lên và Docker Compose cho phần demo.

**1. Cài môi trường và chuẩn bị dữ liệu Elliptic.**

```powershell
python -m venv .venv
$py = '.venv\Scripts\python.exe'
# Với GPU NVIDIA tương thích CUDA 13, cài bản Torch CUDA trước dòng pip tiếp theo.
# & $py -m pip install 'torch<2.15' --index-url https://download.pytorch.org/whl/cu130
& $py -m pip install -e '.[dev]'
& $py scripts/prepare_data.py
```

**2. Huấn luyện và đánh giá trên validation.** Có thể chạy phần huấn luyện nặng trên Google Colab theo các notebook trong `colab/`, rồi đưa `models/` về thư mục gốc để dùng tiếp với cùng bộ artifact.

```powershell
& $py scripts/train_baselines.py
& $py scripts/evaluate.py --suite baseline
& $py scripts/train_neural.py
& $py scripts/evaluate.py --suite neural
& $py scripts/train_hybrid.py
& $py scripts/run_ablation.py
```

**3. Chấm test sau khi xác nhận `configs/final.yaml` đã được commit.** Giao thức gốc nới kiểm tra tái lập riêng cho Logistic Regression trước khi mở test. [Nghiệm thu tuần 5](docs/tasks/week5/README.md#kết-quả-nghiệm-thu-30122026)

```powershell
& $py scripts/predict_test.py --unlock-test
& $py scripts/analyze_final.py --unlock-test
& $py scripts/benchmark_inference.py
& $py scripts/make_figures.py
```

Có thể vẽ lại hình từ các CSV đã commit bằng `scripts/make_figures.py` ngay sau khi cài môi trường.

**4. Tạo `data/serving/` trước khi chạy Compose.** Thư mục này không có trong Git. Script đóng gói cần `data/processed/`, mô hình E05 đã lưu và `data/predictions/test_scores.parquet` được tạo ở các bước trên. Nếu đã có `serving.zip` từ `colab/week6.sh`, có thể giải nén vào thư mục gốc để lấy `data/serving/`.

```powershell
& $py scripts/build_serving.py --unlock-test
docker compose up --build
```

Mở [dashboard](http://127.0.0.1:8501) hoặc [tài liệu API](http://127.0.0.1:8000/docs). Chạy `& $py -m pytest` để kiểm tra cục bộ. GitHub Actions chạy kiểm thử trên pull request. Workflow `full-data` dựng Compose với dữ liệu Elliptic thật và đối chiếu API, dashboard với kết quả đã công bố.

## Cấu trúc thư mục

| Thư mục | Nội dung |
|---|---|
| `configs/` | Phân chia theo thời gian, tham số mô hình, lựa chọn đã khóa |
| `src/finguard/` | Xử lý dữ liệu, mô hình, đánh giá và API |
| `scripts/`, `colab/` | Lệnh chạy và quy trình trên Google Colab |
| `dashboard/` | Ứng dụng Streamlit gọi API qua HTTP |
| `reports/`, `docs/figures/` | CSV kết quả và hình dựng từ CSV |
| `notebooks/`, `docs/tasks/` | Phân tích và nghiệm thu từng giai đoạn |
| `tests/` | Kiểm thử tự động với dữ liệu mẫu |

## Hạn chế

- Hệ thống chỉ chấm được giao dịch có sẵn trong bộ dữ liệu vì đặc trưng đã được ẩn danh.
- Bên phát hành chuẩn hóa đặc trưng trên cả 49 bước, nên dữ liệu chứa thông tin về phân phối của giai đoạn test.
- Bước 32 chứa 342 trong 591 giao dịch illicit của validation. Điểm ở tập này nhạy với một lát cắt thời gian.

## Báo cáo và notebook

- [Báo cáo kỹ thuật, nguồn số liệu và bảng test đầy đủ](docs/report.md)
- [Khám phá dữ liệu](notebooks/01_eda.ipynb) · [Baseline](notebooks/02_baseline_analysis.ipynb) · [GNN](notebooks/03_gnn_analysis.ipynb) · [Hybrid và ablation](notebooks/04_ablation_analysis.ipynb) · [Test và drift](notebooks/05_final_analysis.ipynb)
