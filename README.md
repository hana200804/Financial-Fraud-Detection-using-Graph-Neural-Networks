<h1 align="center">FinGuard</h1>

<p align="center"><b>Chấm điểm rủi ro rửa tiền cho từng giao dịch, để giao dịch đáng ngờ nhất được xem trước.</b></p>

<p align="center">
  <a href="https://github.com/hana200804/Financial-Fraud-Detection-using-Graph-Neural-Networks/actions/workflows/tests.yml"><img alt="Trạng thái kiểm thử trên nhánh main" src="https://github.com/hana200804/Financial-Fraud-Detection-using-Graph-Neural-Networks/actions/workflows/tests.yml/badge.svg?branch=main"></a>
  <img alt="Python 3.12 trở lên" src="https://img.shields.io/badge/Python-3.12%2B-3776AB?logo=python&logoColor=white">
  <img alt="PyTorch Geometric" src="https://img.shields.io/badge/PyTorch%20Geometric-GNN-EE4C2C?logo=pytorch&logoColor=white">
  <img alt="XGBoost" src="https://img.shields.io/badge/XGBoost-3.5-1f6f8b">
  <img alt="FastAPI" src="https://img.shields.io/badge/FastAPI-API-009688?logo=fastapi&logoColor=white">
  <img alt="Docker Compose" src="https://img.shields.io/badge/Docker-Compose-2496ED?logo=docker&logoColor=white">
</p>

![Dashboard FinGuard: số liệu tổng quan và danh sách cảnh báo xếp theo điểm rủi ro giảm dần.](docs/figures/dashboard.png)

## Bài toán

Đội chống rửa tiền chỉ kiểm tra được một phần nhỏ số giao dịch, nên cần biết xem cái nào trước. Tiền bẩn lại thường đi vòng qua nhiều tài khoản, nhìn từng giao dịch riêng lẻ thì khó thấy.

Dự án so sánh hai hướng: **XGBoost**, mô hình quen thuộc cho dữ liệu bảng, và **mạng nơ-ron đồ thị (GNN)**, loại mô hình học trực tiếp từ mạng lưới dòng tiền.

## Kết quả

**XGBoost tốt hơn GNN trên cả hai bộ dữ liệu.**

| Điểm AP trên tập test | Elliptic<br>203.769 giao dịch Bitcoin thật | IBM AML<br>5 triệu giao dịch ngân hàng mô phỏng |
|---|:---:|:---:|
| **XGBoost được chọn** | **0,769** | **0,497** |
| GNN tốt nhất | 0,620 | 0,392 |
| Mạng nơ-ron không dùng mạng lưới (MLP) | 0,586 | 0,053 |
| Xếp ngẫu nhiên | 0,065 | 0,001 |

AP chạy từ 0 đến 1, càng cao thì giao dịch xấu càng được xếp lên đầu. Chỉ so các mô hình trong cùng một cột.

Nói dễ hiểu hơn, mô hình được chọn:

- **Trên IBM AML:** trong 1.000 giao dịch điểm cao nhất, khoảng 477 là rửa tiền. Chọn ngẫu nhiên chỉ được khoảng 1.
- **Trên Elliptic:** bắt được khoảng 70% giao dịch bất hợp pháp. Trong các cảnh báo có nhãn để đối chiếu, khoảng 72% là đúng.

Mô hình học từ quá khứ và được chấm trên giai đoạn sau đó, lấy trung bình 5 lần chạy. Mô hình được chọn trước khi mở tập test và giữ nguyên sau đó, dù trên Elliptic có bản XGBoost khác nhỉnh hơn (0,780).

## Hai điều rút ra

### Mạng lưới có ích, dù GNN không thắng

Trên IBM AML, chỉ cần thêm 16 đặc trưng tính từ mạng lưới, như số đối tác gửi và nhận tiền của mỗi tài khoản, AP của XGBoost tăng từ **0,073 lên 0,497**. Trên Elliptic thì chưa thấy khác biệt rõ.

### Mô hình có thể hỏng đột ngột mà không có báo trước

Trên Elliptic, XGBoost bắt được khoảng 756 trong 914 giao dịch bất hợp pháp trước bước thời gian 43, nhưng từ bước đó chỉ còn khoảng 5 trong 169. Theo [Weber et al.](https://arxiv.org/abs/1908.02591), đó là lúc một chợ đen đóng cửa. PSI, chỉ số hay dùng để phát hiện dữ liệu thay đổi, cũng không báo trước: tính trên các đặc trưng mà mô hình dùng, nó chỉ là 0,15 ở bước 43, thấp hơn cả mức 0,24 ở bước 41 khi mô hình vẫn tốt. Vì vậy khi vận hành thật, cần đối chiếu cảnh báo với kết quả điều tra. Khi thử huấn luyện lại mô hình sau mỗi bước với nhãn mới, số giao dịch bất hợp pháp bắt được từ bước 43 tăng từ khoảng 5 lên khoảng 72 trong 169. Tuy nhiên, năm bước đầu hầu như không đổi và sự hồi phục chỉ hiện rõ từ bước 48, có thể vì mô hình cần tích lũy đủ ví dụ mới.

![AP của bốn mô hình trên Elliptic theo thời gian, cùng rơi xuống gần 0 tại bước 43.](docs/figures/drift.png)

## Nghiên cứu tiếp: mỗi ngày chỉ xem được 100 giao dịch

Trong thực tế, câu hỏi của đội điều tra là: **với 100 lượt xem mỗi ngày, tìm ra được bao nhiêu vụ rửa tiền?** Để trả lời, dự án phát lại dữ liệu theo từng phút, như lúc vận hành thật, rồi đếm số vụ tìm được trong 5 ngày.

Mọi thử nghiệm được làm trên bộ HI-Small trước. Sau đó, các kết luận và điều kiện chấm được khóa lại, rồi mới mở bộ **LI-Small** đúng một lần để kiểm tra.

| Câu hỏi | HI-Small<br>276 vụ | LI-Small<br>84 vụ | Kết luận |
|---|:---:|:---:|---|
| Biết lịch sử của tài khoản có giúp không? | **148** so với 74 | **58** so với 26 | **Có, hơn hẳn trên cả hai bộ** |
| Thay XGBoost bằng GNN có hơn không? | 134 so với 148 | 51 so với 58 | Không, với cấu hình GNN đã thử |
| Chấm ngay khi giao dịch đến có thua chờ tới cuối ngày không? | 148 so với 148 | 58 so với 62 | Chưa rõ, có thể mất một ít |
| Cập nhật mô hình mỗi ngày có hơn giữ nguyên không? | 149 so với 162 | 56 so với 50 | Hai bộ trả lời ngược nhau |
| Bỏ thông tin hình thức thanh toán có sao không? | 146 so với 148 | 41 so với 58 | Tùy bộ: LI-Small mất 28% số vụ, HI-Small chỉ mất rõ khi xem từ 200 giao dịch |

**Hai điều rút ra:**

- **Kết luận từ một bộ dữ liệu dễ sai.** Trong bảy kết luận từ HI-Small, ba cái không đạt điều kiện trên LI-Small và một cái đảo chiều. Nếu không giữ riêng một bộ để kiểm tra, dự án đã báo cáo sai.
- **Điểm AP cao hơn chưa chắc tìm được nhiều vụ hơn.** Khi ghép GNN với XGBoost, AP tăng trên cả hai bộ nhưng số vụ không tăng. Mô hình ghép mở nhiều giao dịch hơn của cùng một vụ.

![Chênh lệch số vụ của từng phép so trên hai bộ dữ liệu, kèm khoảng tin cậy.](docs/figures/research_final.png)

Khoảng một phần ba số vụ đã bắt đầu từ trước 5 ngày này. Khi chỉ đếm vụ mới và phải mở ngay trong ngày đầu, lịch sử tài khoản vẫn giúp rõ trên cả hai bộ: 51 so với 35 vụ, và 23 so với 6 vụ.

Cách làm, các thử nghiệm không thành công và nguồn của từng con số nằm trong [báo cáo nghiên cứu](docs/research.md).

## Nghiên cứu tiếp: vì sao nhiều khoản rửa tiền bị bỏ sót?

Nhiều khoản rửa tiền không thuộc vụ nào: tiền bẩn được đem trả lương hoặc mua hàng, trông như mọi giao dịch bình thường. Các mô hình ở trên gần như bỏ sót hết. Dự án tìm nguyên nhân trên HI-Small và khóa lại bảy kết luận. Sau đó mới mở bộ **HI-Medium**, mỗi ngày nhiều giao dịch gấp 4 lần, đúng một lần để kiểm tra. **Cả bảy kết luận đều đạt**, dù có cái lợi ích rất nhỏ.

| Loại giao dịch bị sót | Chiếm | Vì sao bị sót |
|---|:---:|---|
| Từ tài khoản chi trả rất nhiều khoản | 33,6% | **Không phân biệt được với thông tin hiện có.** Khoản nào cũng có ít nhất một khoản sạch y hệt: cùng người gửi, người nhận, số tiền và hình thức. |
| Chuyển khoản ACH một lần, cho người chưa từng giao dịch và với số tiền chưa từng trả | 52,8% | **Thiếu thông tin.** Mô hình học riêng cho các khoản bị sót tìm được gấp đôi khi nhớ lâu hơn 3 ngày, nhưng xem 500 giao dịch mới trúng 20 khoản loại này, trên tổng số 2.051. |
| Còn lại | 13,6% | **Quá hiếm.** Khoảng 15.000 giao dịch mới có một. |

*Số trên HI-Medium, với 100 lượt xem mỗi ngày trong 5 ngày. ACH là hình thức chuyển khoản giữa các ngân hàng ở Mỹ.*

**Ba điều rút ra:**

- **Nên tìm thêm thông tin trước khi chỉnh mô hình.** Một mô hình được học cả đáp án của phần lớn giao dịch trong chính 5 ngày đó cũng chỉ tìm được 30 trong 3.888 khoản. Năm lần chạy chỉ học từ quá khứ tìm được từ 23 đến 35 khoản, tức là ngang nhau. Cái thiếu nhiều khả năng là thông tin, ví dụ nguồn gốc của số tiền.
- **Chưa thấy đổi sang mạng đồ thị (GNN) giúp thêm.** Trên HI-Small, với cùng nguồn dữ liệu và 100 lượt xem mỗi ngày, GNN và XGBoost đều tìm được khoảng 35 trong 960 khoản. Khoảng tin cậy còn rộng nên chưa thể nói hai bên bằng nhau, và phép thử này chưa được kiểm tra lại trên bộ khác.
- **Khi ít lượt xem, mỗi tài khoản chỉ nên xem một giao dịch mỗi ngày.** Với 100 lượt, quy tắc đơn giản này giúp tìm được 334 vụ thay vì 271 trên HI-Medium, và 174 thay vì 148 trên HI-Small. Khi có nhiều lượt xem so với số vụ thì không nên dùng: trên HI-Small, nó làm mất 7% số vụ ở 200 lượt và 13% ở 500 lượt. Trên LI-Small (chỉ có 84 vụ), nó gần như hết tác dụng từ 100 lượt.

Chi tiết nằm trong [báo cáo về các khoản bị bỏ sót](docs/none.md).

## Dashboard và API

Mỗi cảnh báo mở ra được mạng lưới dòng tiền xung quanh. Trong ví dụ này, 38 giao dịch cùng dồn về một điểm, và mô hình cảnh báo 18 giao dịch trong số đó.

![Mạng lưới dòng tiền quanh một giao dịch bị cảnh báo: nhiều giao dịch, gồm cả các cảnh báo khác, cùng đổ về một điểm.](docs/figures/network.png)

- **Dashboard (Streamlit):** xem cảnh báo theo thời gian, so sánh mô hình và theo dõi mô hình xuống cấp.
- **API (FastAPI):** trả về điểm rủi ro, danh sách cảnh báo và mạng lưới quanh một giao dịch.
- **Điều tra giao dịch mới:** API nhận từng giao dịch theo kiểu dữ liệu IBM AML, chấm điểm ngay và nêu lý do. Trên dashboard, người điều tra mở từng giao dịch, xem lý do rồi ghi quyết định. Phần này cần bật riêng, xem bước 5 bên dưới.

## Cách chạy lại

Cách dễ nhất là Google Colab với GPU T4: mở notebook rồi chọn **Runtime > Run all**.

| Bộ dữ liệu | Notebook | Thời gian |
|---|---|---|
| Elliptic | [![Mở trên Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/hana200804/Financial-Fraud-Detection-using-Graph-Neural-Networks/blob/main/colab/reproduce.ipynb) | Khoảng 1 giờ |
| IBM AML | [![Mở trên Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/hana200804/Financial-Fraud-Detection-using-Graph-Neural-Networks/blob/main/colab/ibm.ipynb) | Ước tính 2,5 giờ |
| Nghiên cứu trên HI-Small | [![Mở trên Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/hana200804/Financial-Fraud-Detection-using-Graph-Neural-Networks/blob/main/colab/research.ipynb) | Ước tính 3,5 giờ |

Elliptic đã được chạy lại từ đầu trên máy mới: mô hình được chọn cho kết quả trùng khớp. [Chi tiết](docs/tasks/reproduce/README.md)

<details>
<summary><b>Chạy từng bước trên máy và mở dashboard (PowerShell)</b></summary>

<br>

Cần Python 3.12 trở lên, và Docker Compose cho dashboard. Chạy mọi lệnh từ thư mục gốc.

**1. Cài môi trường và chuẩn bị dữ liệu Elliptic**

```powershell
python -m venv .venv
$py = '.venv\Scripts\python.exe'
# Với GPU NVIDIA tương thích CUDA 13, cài bản Torch CUDA trước dòng pip tiếp theo.
# & $py -m pip install 'torch==2.14.1' --index-url https://download.pytorch.org/whl/cu130
& $py -m pip install -c constraints.txt -e '.[dev]'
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

**5. Bật phần điều tra giao dịch mới (tùy chọn)**

Phần này huấn luyện trên dữ liệu IBM AML nên cần nhiều RAM. Tắt Docker Compose trước, vì API dưới đây dùng cùng cổng 8000.

```powershell
& $py scripts/replay_prepare.py
& $py scripts/build_live.py
& $py scripts/check_live.py
$env:FINGUARD_LIVE_DIR = 'data/live'
& $py -m uvicorn finguard.api.app:app --port 8000
```

`check_live.py` gửi thử 3.000 giao dịch của ngày 10 và so điểm với cách chấm cả lô. Mở cửa sổ khác, chạy `& $py -m streamlit run dashboard/app.py`, rồi chọn trang **Điều tra giao dịch mới**.

</details>

## Dựa trên nghiên cứu có sẵn

Hai kết luận chính đã có nghiên cứu trước cho kết quả cùng hướng:

- [Weber et al. (2019)](https://arxiv.org/abs/1908.02591) công bố bộ Elliptic, cho thấy Random Forest tốt hơn GNN (GCN) và mọi mô hình sụp từ bước 43.
- [Altman et al. (2023)](https://arxiv.org/abs/2306.16424) công bố bộ IBM AML. Trên HI-Small, bản dùng ở đây, XGBoost có đặc trưng đồ thị cũng đạt F1 cao hơn các GNN.

Dự án này kiểm chứng lại bằng một quy trình chung cho cả hai bộ: chọn mô hình trước khi mở tập test, chạy 5 lần và tính khoảng tin cậy. Phần làm thêm là kiểm tra PSI có báo trước cú sụp không, thử nghiệm rò rỉ nhãn khi ghép GNN với Random Forest, và đóng gói thành API cùng dashboard.

## Hạn chế

- **Chỉ chấm được giao dịch mới theo kiểu IBM AML.** Đặc trưng của Elliptic đã bị ẩn danh, nên với bộ này, API và dashboard chỉ phục vụ giao dịch có sẵn.
- **Còn điểm mù.** Khoảng 39% giao dịch rửa tiền trong tập test IBM AML không theo kiểu mẫu nào, và mọi mô hình gần như bỏ sót nhóm này. Mô hình riêng có trí nhớ dài tìm được nhiều hơn, nhưng vẫn sót phần lớn. [Vì sao](docs/none.md)
- **Mới tinh chỉnh ít.** Các mô hình chính dùng tham số cố định. Riêng hai lượt nghiên cứu GNN có thử 8 và 4 cấu hình. Vì vậy GNN thua XGBoost trong điều kiện thử nghiệm này, chưa phải trong mọi trường hợp.
- **Dữ liệu chưa giống hẳn thực tế.** IBM AML là dữ liệu mô phỏng. Elliptic được bên phát hành chuẩn hóa trên cả giai đoạn test.

## Tìm hiểu thêm

- [Báo cáo kỹ thuật](docs/report.md): phương pháp, bảng kết quả đầy đủ và nguồn của từng con số.
- [Báo cáo nghiên cứu](docs/research.md): xếp hàng đợi điều tra khi mỗi ngày chỉ xem được một số ít giao dịch.
- [Báo cáo về các khoản bị bỏ sót](docs/none.md): vì sao nhiều giao dịch rửa tiền không mô hình nào tìm ra.
- [Notebook phân tích](notebooks): dữ liệu, từng nhóm mô hình và kết quả trên tập test.
- [Quá trình làm dự án](docs/tasks): yêu cầu và nghiệm thu từng giai đoạn.

## Giấy phép

Mã nguồn được phát hành theo [giấy phép MIT](LICENSE). Hai bộ dữ liệu không nằm trong kho mã nguồn này và có giấy phép riêng: [Elliptic](https://www.kaggle.com/datasets/ellipticco/elliptic-data-set) theo CC BY-NC-ND 4.0 (phi thương mại, không phát hành bản đã chỉnh sửa), [IBM AML](https://www.kaggle.com/datasets/ealtman2019/ibm-transactions-for-anti-money-laundering-aml) theo CDLA-Sharing 1.0.
