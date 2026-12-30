<h1 align="center">FinGuard</h1>

<p align="center"><b>Phát hiện giao dịch rửa tiền bằng học máy, và kiểm chứng xem mạng nơ-ron đồ thị có thật sự giúp ích.</b></p>

<p align="center">
  <a href="https://github.com/hana200804/Financial-Fraud-Detection-using-Graph-Neural-Networks/actions/workflows/tests.yml"><img alt="Trạng thái kiểm thử trên nhánh main" src="https://github.com/hana200804/Financial-Fraud-Detection-using-Graph-Neural-Networks/actions/workflows/tests.yml/badge.svg?branch=main"></a>
  <img alt="Python 3.12 trở lên" src="https://img.shields.io/badge/Python-3.12%2B-3776AB?logo=python&logoColor=white">
  <img alt="PyTorch Geometric" src="https://img.shields.io/badge/PyTorch%20Geometric-GNN-EE4C2C?logo=pytorch&logoColor=white">
  <img alt="XGBoost" src="https://img.shields.io/badge/XGBoost-3.5-1f6f8b">
  <img alt="FastAPI" src="https://img.shields.io/badge/FastAPI-API-009688?logo=fastapi&logoColor=white">
  <img alt="Docker Compose" src="https://img.shields.io/badge/Docker-Compose-2496ED?logo=docker&logoColor=white">
</p>

<p align="center">
  <a href="#kết-quả-chính">Kết quả</a> ·
  <a href="#bốn-phát-hiện">Phát hiện</a> ·
  <a href="#vì-sao-số-liệu-đáng-tin">Độ tin cậy</a> ·
  <a href="#cách-chạy-lại">Chạy lại</a> ·
  <a href="docs/report.md">Báo cáo kỹ thuật</a>
</p>

![Dashboard FinGuard: trang Phát lại liệt kê cảnh báo ở bước 35, trang Drift cho thấy mô hình sụp từ bước 43.](docs/figures/dashboard.png)

## Dự án này làm gì?

Ngân hàng có rất nhiều giao dịch, nhưng chỉ một phần rất nhỏ là rửa tiền và đội điều tra chỉ kiểm tra được một số ít. FinGuard **chấm điểm rủi ro cho từng giao dịch** để những giao dịch đáng ngờ nhất được xem trước.

Tiền bẩn thường đi qua nhiều tài khoản, tạo thành một mạng lưới. Vì vậy dự án đặt câu hỏi: **mạng nơ-ron đồ thị (GNN) có tốt hơn các mô hình quen thuộc như XGBoost không?** Câu trả lời được kiểm chứng trên hai bộ dữ liệu công khai:

| | Elliptic | IBM AML (HI-Small) |
|---|---|---|
| Loại giao dịch | Bitcoin, dữ liệu thật | Ngân hàng, dữ liệu mô phỏng |
| Số giao dịch | 203.769 | 5.077.237 |
| Vai trò | Bộ chính, có API và dashboard | Kiểm chứng kết luận |

## Kết quả chính

**XGBoost đạt điểm cao hơn GNN trên cả hai bộ dữ liệu.** Bảng dùng AP (Average Precision) trên tập test: từ 0 đến 1, càng cao thì giao dịch bất hợp pháp càng được xếp lên đầu.

| Cách làm | Elliptic | IBM AML |
|---|---:|---:|
| **XGBoost, mô hình được chọn** | **0,769** | **0,497** |
| GNN tốt nhất trên test | 0,620 | 0,392 |
| Mạng nơ-ron thường (MLP), không dùng đồ thị | 0,586 | 0,053 |
| Xếp hạng ngẫu nhiên | 0,065 | 0,001 |

Nói cách khác, với mô hình được chọn:

- **Elliptic:** bắt được khoảng 70% giao dịch bất hợp pháp. Trong các cảnh báo có nhãn để đối chiếu, khoảng 72% là đúng.
- **IBM AML:** trong 1.000 giao dịch có điểm cao nhất, khoảng 477 là rửa tiền. Chọn ngẫu nhiên thì chỉ được khoảng 1.

<sub>Số liệu là trung bình 5 lần huấn luyện, lấy từ <a href="reports/final_test_summary.csv">kết quả Elliptic</a> và <a href="reports/ibm_test_summary.csv">kết quả IBM AML</a>. Không so hai cột với nhau, vì tỷ lệ giao dịch bất hợp pháp ở hai bộ rất khác nhau.</sub>

<details>
<summary><b>Giải thích nhanh các thuật ngữ</b></summary>

<br>

| Thuật ngữ | Nghĩa trong dự án này |
|---|---|
| AP | Chất lượng xếp hạng. Xếp ngẫu nhiên cho AP gần bằng tỷ lệ giao dịch bất hợp pháp. |
| Đồ thị | Mạng lưới dòng tiền. Ở Elliptic, mỗi điểm là một giao dịch. Ở IBM AML, mỗi điểm là một tài khoản và mỗi đường nối là một giao dịch. |
| GNN | Mạng nơ-ron học từ cả giao dịch lẫn các giao dịch xung quanh nó trong mạng lưới. |
| Validation, test | Validation dùng để chọn mô hình. Test để riêng, chỉ mở sau khi đã chọn xong. |
| Khoảng tin cậy 95% | Khoảng dao động hợp lý của một con số. Nếu khoảng của một hiệu số chứa 0 thì chưa thể nói bên nào hơn. |
| Drift | Dữ liệu hoặc hành vi thay đổi theo thời gian, làm mô hình cũ kém đi. |
| PSI | Chỉ số đo mức thay đổi của dữ liệu đầu vào, hay dùng để cảnh báo drift. |

</details>

## Bốn phát hiện

### 1. GNN không thắng XGBoost

Trong các cặp so sánh được chốt trước khi mở test, GNN thấp hơn XGBoost 0,241 AP trên Elliptic (khoảng tin cậy 95% từ 0,211 đến 0,267) và 0,105 AP trên IBM AML (từ 0,082 đến 0,126). [So sánh Elliptic](reports/final_comparisons.csv) · [So sánh IBM AML](reports/ibm_test_comparisons.csv)

### 2. Đồ thị có ích hay không tùy vào dữ liệu

Trên IBM AML, thêm 16 đặc trưng tính từ mạng lưới giúp XGBoost **tăng AP từ 0,073 lên 0,497**. Trên Elliptic, thêm đặc trưng tổng hợp từ các giao dịch lân cận chưa cho XGBoost khác biệt rõ (+0,004, khoảng tin cậy chứa 0).

Vẫn còn một điểm mù. Khoảng 39% giao dịch rửa tiền trong tập test của IBM AML không thuộc kiểu nào được mô tả, và cả ba mô hình trong hình gần như bỏ sót nhóm này.

![Tỷ lệ phát hiện theo từng kiểu rửa tiền trên IBM AML. XGBoost có đặc trưng đồ thị dẫn đầu ở cả tám kiểu, nhưng cả ba mô hình bỏ sót nhóm không thuộc kiểu nào.](docs/figures/ibm_patterns.png)

### 3. Mô hình có thể hỏng đột ngột mà không có cảnh báo

Trên Elliptic, mọi mô hình gần như mất tác dụng từ bước thời gian 43. XGBoost được chọn bắt được khoảng 756 trong 914 giao dịch bất hợp pháp trước đó, nhưng chỉ còn khoảng 5 trong 169 từ bước này. **Chỉ số theo dõi dữ liệu PSI không báo trước.** Khi vận hành thật, cần đối chiếu cảnh báo với kết quả điều tra. [Số liệu theo bước](reports/final_test_by_step.csv) · [Phân tích](notebooks/05_final_analysis.ipynb)

![AP của bốn mô hình trên Elliptic theo thời gian, cùng sụp xuống gần 0 tại bước 43.](docs/figures/drift.png)

### 4. Ghép GNN với Random Forest dễ gây rò rỉ nhãn

Khi hai mô hình học chung một tập nhãn, AP trên test giảm từ 0,048 đến 0,243 so với Random Forest học cùng dữ liệu. Khi mỗi mô hình học trên các bước thời gian riêng, mức giảm chỉ còn từ 0,006 đến 0,038 (mức 0,006 sát 0, chưa chắc chắn). Cách ghép nào cũng không cải thiện AP. [So sánh theo cặp](reports/final_comparisons.csv)

## Vì sao số liệu đáng tin?

- **Chọn mô hình trước, mở test sau.** Lựa chọn được commit trước khi chấm test, ở [`ffd833c`](https://github.com/hana200804/Financial-Fraud-Detection-using-Graph-Neural-Networks/commit/ffd833c) cho Elliptic và [`f81e9a2`](https://github.com/hana200804/Financial-Fraud-Detection-using-Graph-Neural-Networks/commit/f81e9a2) cho IBM AML.
- **Giữ nguyên lựa chọn dù test cho thấy bản khác cao hơn.** Trên Elliptic, hai biến thể XGBoost khác đạt 0,773 và 0,780, so với 0,769 của bản được chọn. Đổi sang chúng nghĩa là dùng test để chọn mô hình.
- **Chia dữ liệu theo thời gian.** Mô hình luôn học từ quá khứ và được chấm trên tương lai.
- **Đã chạy lại Elliptic từ đầu trên máy mới.** Mô hình cây trùng khớp, AP trung bình của GNN lệch tối đa 0,010 và của mô hình ghép tối đa 0,022. [Kết quả chạy lại](docs/tasks/reproduce/README.md)
- **Kiểm thử tự động trên mỗi pull request.** Khi phần ứng dụng thay đổi, một quy trình khác dựng cả hệ thống với dữ liệu thật và đối chiếu với kết quả đã công bố.

## Hệ thống hoạt động thế nào?

```mermaid
flowchart TB
    subgraph research["Nghiên cứu"]
        direction LR
        A["Dữ liệu<br>Elliptic"] --> B["Kiểm tra,<br>chia theo thời gian"] --> C["Huấn luyện<br>5 lần mỗi mô hình"] --> D["Chọn mô hình<br>trên validation"] --> E["Mở test"]
    end
    subgraph app["Ứng dụng"]
        direction LR
        F["Gói dữ liệu<br>đã chấm điểm"] --> G["API<br>FastAPI"] --> H["Dashboard<br>Streamlit"]
    end
    research --> app
```

Dashboard có ba trang: **Phát lại** (cảnh báo và mạng lưới dòng tiền theo thời gian), **Đánh giá** (so sánh mô hình) và **Drift** (theo dõi mô hình xuống cấp).

## Cách chạy lại

Cách dễ nhất là dùng Google Colab với GPU T4: mở notebook rồi chọn **Runtime > Run all**.

| Bộ dữ liệu | Notebook | Thời gian |
|---|---|---|
| Elliptic, có so với số liệu đã công bố | [![Mở trên Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/hana200804/Financial-Fraud-Detection-using-Graph-Neural-Networks/blob/main/colab/reproduce.ipynb) | Khoảng 1 giờ |
| IBM AML | [![Mở trên Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/hana200804/Financial-Fraud-Detection-using-Graph-Neural-Networks/blob/main/colab/ibm.ipynb) | Khoảng 2,5 giờ |

<details>
<summary><b>Chạy từng bước trên máy và mở dashboard (PowerShell)</b></summary>

<br>

Cần Python 3.12 trở lên, và Docker Compose cho dashboard. Chạy mọi lệnh từ thư mục gốc.

**1. Cài môi trường và chuẩn bị dữ liệu Elliptic**

```powershell
python -m venv .venv
$py = '.venv\Scripts\python.exe'
# Với GPU NVIDIA tương thích CUDA 13, cài bản Torch CUDA trước dòng pip tiếp theo.
# & $py -m pip install 'torch<2.15' --index-url https://download.pytorch.org/whl/cu130
& $py -m pip install -e '.[dev]'
& $py scripts/prepare_data.py
```

Sau bước cài đặt, chạy `& $py -m pytest` để kiểm tra môi trường. `scripts/make_figures.py` vẽ lại hình từ các CSV đã commit.

**2. Huấn luyện và đánh giá trên validation**

Có thể chạy phần nặng trên Colab bằng các notebook trong `colab/`, rồi đưa `models/` về thư mục gốc.

```powershell
& $py scripts/train_baselines.py
& $py scripts/evaluate.py --suite baseline
& $py scripts/train_neural.py
& $py scripts/evaluate.py --suite neural
& $py scripts/train_hybrid.py
& $py scripts/run_ablation.py
```

**3. Chấm test**

`configs/final.yaml` phải được commit trước. Giao thức gốc nới kiểm tra tái lập riêng cho Logistic Regression trước khi mở test. [Nghiệm thu tuần 5](docs/tasks/week5/README.md#kết-quả-nghiệm-thu-30122026)

```powershell
& $py scripts/predict_test.py --unlock-test
& $py scripts/analyze_final.py --unlock-test
& $py scripts/benchmark_inference.py
& $py scripts/make_figures.py
```

**4. Đóng gói dữ liệu và mở dashboard**

Bước này cần dữ liệu, mô hình E05 và điểm test từ các bước trên. Nếu đã có `serving.zip` từ `colab/week6.sh`, giải nén vào thư mục gốc rồi bỏ qua lệnh đầu.

```powershell
& $py scripts/build_serving.py --unlock-test
docker compose up --build
```

Mở [dashboard](http://127.0.0.1:8501) hoặc [tài liệu API](http://127.0.0.1:8000/docs).

</details>

## Hạn chế

- **Chỉ chấm được giao dịch có sẵn trong bộ dữ liệu.** Đặc trưng của Elliptic đã được ẩn danh, nên không thể tự tạo cho giao dịch mới. API và dashboard chỉ phục vụ Elliptic.
- **Elliptic có thông tin từ tương lai.** Bên phát hành chuẩn hóa đặc trưng trên cả 49 bước thời gian, gồm cả giai đoạn test.
- **Validation của Elliptic nhạy với một thời điểm.** Riêng bước 32 chứa 342 trong 591 giao dịch bất hợp pháp.
- **IBM AML là dữ liệu mô phỏng.** Tập test chỉ có hai ngày và siêu tham số không được tinh chỉnh.

## Tìm hiểu thêm

| Muốn xem | Ở đâu |
|---|---|
| Phương pháp, bảng kết quả đầy đủ, nguồn từng con số | [Báo cáo kỹ thuật](docs/report.md) |
| Kết quả chi tiết trên IBM AML | [Báo cáo, mục 9](docs/report.md#9-kiểm-chứng-trên-ibm-aml) |
| Phân tích từng bước | Notebook [dữ liệu](notebooks/01_eda.ipynb) · [mô hình cây](notebooks/02_baseline_analysis.ipynb) · [GNN](notebooks/03_gnn_analysis.ipynb) · [mô hình ghép](notebooks/04_ablation_analysis.ipynb) · [test và drift](notebooks/05_final_analysis.ipynb) |
| Yêu cầu và nghiệm thu từng giai đoạn | [`docs/tasks/`](docs/tasks) |
| Mã nguồn | [`src/finguard/`](src/finguard) xử lý dữ liệu, mô hình, API · [`dashboard/`](dashboard) giao diện · [`scripts/`](scripts) lệnh chạy · [`configs/`](configs) cấu hình đã khóa · [`tests/`](tests) kiểm thử |
