# FinGuard · Báo cáo kỹ thuật

## 1. Tóm tắt

FinGuard xếp hạng giao dịch Bitcoin bất hợp pháp trên đồ thị Elliptic và phát lại cảnh báo lịch sử cho chuyên viên chống rửa tiền. Mô hình được chọn trước khi mở test là XGBoost với đặc trưng cục bộ (E05). Average Precision (AP) của E05 giảm từ 0,988 trên validation xuống 0,769 trên test, với F1 test là 0,712. [Validation](../reports/baseline_val_summary.csv) · [Test](../reports/final_test_summary.csv)

Ba phát hiện chính định hình cách đọc kết quả. Thứ nhất, GNN không thắng XGBoost về AP test, dù có cặp GNN thắng MLP khi dùng cùng bộ đặc trưng. Thứ hai, Random Forest hưởng lợi từ đặc trưng tổng hợp có sẵn, còn thêm embedding của GNN làm giảm AP ở mọi phép so sánh với đối chứng tương ứng. Tách theo bước thời gian giúp mức giảm nhỏ hơn. Thứ ba, mọi mô hình gần như mất tác dụng từ bước 43. Chỉ số ổn định phân phối (PSI) không báo trước cú sụp này. Trong thí nghiệm bổ sung sau khi mở test, huấn luyện lại E05 sau mỗi bước có giúp tăng F1 từ bước 43 (từ 0,037 lên 0,478), nhưng sự hồi phục chỉ hiện rõ từ bước 48. [So sánh theo cặp](../reports/final_comparisons.csv) · [Phân tích cuối](../notebooks/05_final_analysis.ipynb) · [Huấn luyện lại](../reports/rolling_comparisons.csv)

Trên IBM AML mô phỏng, XGBoost với đặc trưng đồ thị cũng đạt AP cao hơn các GNN đã thử, còn truyền thông điệp cải thiện AP so với MLP. [Kiểm chứng trên IBM AML](#9-kiểm-chứng-trên-ibm-aml)

## 2. Dữ liệu và cách chia

Elliptic có 203.769 giao dịch (node) và 234.355 dòng tiền có hướng (cạnh), trải trên 49 bước thời gian. Mỗi cạnh nằm trong một bước. Mỗi giao dịch có 93 đặc trưng cục bộ (`local`) và 72 đặc trưng tổng hợp từ hàng xóm. Nhóm `all` dùng cả hai. Giao dịch `unknown` vẫn xuất hiện trong đồ thị và có thể cung cấp thông tin khi truyền thông điệp. Loss có giám sát và chỉ số đánh giá dùng phần có nhãn. [Mô tả dữ liệu](../data/README.md) · [Nghiệm thu dữ liệu](tasks/week1/README.md)

| Tập | Bước thời gian | Illicit | Licit |
|---|---|---:|---:|
| Train | 1–29 | 2.871 | 23.510 |
| Validation | 30–34 | 591 | 2.922 |
| Test | 35–49 | 1.083 | 15.587 |

Chia theo thời gian mô phỏng việc huấn luyện trên lịch sử rồi chấm giao dịch ở giai đoạn sau. Chia ngẫu nhiên sẽ trộn các giai đoạn và có thể đưa các giao dịch trong cùng snapshot vào những tập khác nhau. Mô hình chính giữ `time_step` dưới dạng metadata. Các bản phụ đuôi `T` thử đưa nó vào vector đầu vào, dù giá trị khi chấm luôn nằm ngoài khoảng huấn luyện. [Cấu hình phân tập](../configs/evaluation.yaml) · [Thí nghiệm baseline](../configs/baseline.yaml)

## 3. Giao thức đánh giá và tái lập

Mỗi thí nghiệm dùng 5 seed. AP đo chất lượng xếp hạng của lớp illicit trên đường precision–recall, phù hợp khi giao dịch illicit ít. Bước chọn mô hình dùng AP trung bình trên validation. Với mỗi lượt chạy, ngưỡng cảnh báo lấy từ điểm làm F1 cao nhất trên validation. F1 trên test dùng lại ngưỡng đó, nên AP và F1 có thể xếp hạng các mô hình khác nhau. [Cấu hình đánh giá](../configs/evaluation.yaml) · [Cách chọn ngưỡng](../src/finguard/evaluation/threshold.py)

Test chỉ được mở khi tệp `configs/final.yaml` đã được commit (`ffd833c`). Tệp này giữ E05 và 13 cặp so sánh. Trước khi mở test, bước kiểm tra tái lập được nới riêng cho Logistic Regression, gồm cả các bản đuôi `T`. AP trên validation có thể lệch tới 0,003 giữa các CPU do L-BFGS dừng theo dung sai hội tụ. Ngưỡng kiểm tra độ lệch AP là dưới 0,005 cho Logistic Regression và dưới 0,0001 cho các baseline dạng cây. Logistic Regression không được chọn và không nằm trong các phép so sánh đã khóa. [Công việc tuần 5](../colab/week5.sh) · [Nghiệm thu tuần 5](tasks/week5/README.md)

Mỗi hiệu số là điểm trung bình qua seed của A trừ B. Bootstrap lấy mẫu có hoàn lại các giao dịch có nhãn trong từng bước, giữ số giao dịch của bước và dùng cùng mẫu cho hai mô hình và mọi seed. KTC 95% lấy từ các phân vị 2,5% và 97,5% của 1.000 mẫu lặp. Quy trình chạy trên toàn test và từng giai đoạn trước/từ bước 43. Khoảng này phản ánh độ bất định có điều kiện trên các bước test đã quan sát. Độ lệch chuẩn giữa các seed trong phụ lục đo sự biến động giữa các lượt huấn luyện. [Cấu hình khóa](../configs/final.yaml) · [Bootstrap](../src/finguard/evaluation/uncertainty.py)

## 4. Các mô hình và đối chứng

| Nhóm | Vai trò trong thí nghiệm |
|---|---|
| E01–E06 · Logistic Regression, Random Forest, XGBoost | So mô hình tuyến tính với cây và boosting. Mỗi kiến trúc thử `local` và `all`. Các bản `T` kiểm tra ảnh hưởng khi thêm bước thời gian. |
| E07–E14 · MLP, GCN, GraphSAGE, GAT | MLP là đối chứng phi tuyến dùng cùng đặc trưng mà không truyền thông điệp. GCN tổng hợp lân cận, GraphSAGE xử lý riêng node và hàng xóm, GAT học trọng số cho hàng xóm. |
| E15–E17 · Random Forest + GNN | Đo đóng góp của embedding khi ghép với đặc trưng sẵn có. E03/E04 và E03H/E04H đối chứng theo bộ đặc trưng và các bước đã dùng để huấn luyện rừng. |
| GraphSAGE ablation | Đổi hoặc bỏ cạnh để đo mức độ phụ thuộc vào quan hệ thật, đồng thời có biến thể giữ bậc vào và bậc ra. |

Notebook 03 phân tích lượt chạy tuần 3 với trần 1.000 epoch. CSV neural hiện tại thuộc lượt tuần 4 với trần 3.000 epoch. Ví dụ, AP validation của E10 lần lượt là 0,957 và 0,956. Báo cáo và hình dùng kết quả tuần 4 cho so sánh với test. [Notebook tuần 3](../notebooks/03_gnn_analysis.ipynb) · [Nghiệm thu tuần 4](tasks/week4/README.md) · [CSV neural hiện tại](../reports/neural_val_summary.csv)

## 5. Kết quả theo câu hỏi nghiên cứu

![Biểu đồ điểm nối AP validation và test của nhóm chính, sắp theo AP test.](figures/test_ap.png)

### RQ1. Cấu trúc đồ thị có giúp phát hiện giao dịch illicit?

**Trên Elliptic, lợi ích phụ thuộc kiến trúc và đối chứng, và XGBoost đạt AP cao hơn các GNN đã thử.** Trên toàn test, GraphSAGE local (E10) kém E05 0,241 AP, với KTC 95% của hiệu E10 − E05 là [−0,267, −0,211]. So với MLP local (E07), trước bước 43, cả GraphSAGE, GAT và GCN đều thấp hơn. Trên toàn test, GAT cao hơn MLP về AP, nhưng thấp hơn ở từng bước trước mốc 43. Notebook 05 ghi nhận MLP chấm điểm rất cao cho nhiều giao dịch hợp pháp từ bước 43, làm thay đổi thứ hạng khi gộp mọi giao dịch. Với `all`, GraphSAGE có lợi thế rõ trước MLP, vốn chỉ đạt AP test 0,310. [So sánh theo cặp](../reports/final_comparisons.csv) · [Phân tích cuối](../notebooks/05_final_analysis.ipynb)

| Cặp A − B | Giai đoạn | Hiệu AP | KTC 95% |
|---|---|---:|---:|
| E09 − E07 · GCN local | Trước 43 | −0,164 | [−0,194, −0,139] |
| E10 − E07 · GraphSAGE local | Trước 43 | −0,090 | [−0,115, −0,067] |
| E11 − E07 · GAT local | Trước 43 | −0,103 | [−0,130, −0,078] |
| E11 − E07 · GAT local | Toàn test | +0,034 | [+0,010, +0,056] |
| E13 − E08 · GraphSAGE all | Toàn test | +0,204 | [+0,180, +0,226] |

Trên validation, ablation cho AP 0,956 với cạnh thật, 0,948 khi bỏ cạnh, 0,918 với cạnh ngẫu nhiên và 0,899 với cạnh giữ bậc. Lợi ích của cạnh thật so với bỏ cạnh là 0,008 khi gộp giao dịch, nhưng trung bình đều theo bước lại nghiêng về bản bỏ cạnh (0,870 so với 0,857). Ablation chỉ chạy trên validation và không có KTC bootstrap trong báo cáo nguồn. [CSV ablation](../reports/ablation_val_summary.csv) · [Notebook ablation](../notebooks/04_ablation_analysis.ipynb)

![GraphSAGE có AP validation 0,956 với cạnh thật và 0,948 khi bỏ cạnh.](figures/edge_ablation.png)

### RQ2. Khai thác thông tin đồ thị bằng cách nào?

**Đặc trưng tổng hợp giúp Random Forest. Với XGBoost, chưa phân biệt được AP của E06 và E05.** Thêm đặc trưng tổng hợp làm AP test của Random Forest tăng 0,026 (KTC 95% [+0,018, +0,035], E04 − E03). Với XGBoost, hiệu E06 − E05 là +0,004 (KTC [−0,002, +0,010]). Trên validation, AP giảm khi thêm nhóm đặc trưng này cho cả hai mô hình. Kết quả phụ thuộc giai đoạn đánh giá. [Validation baseline](../reports/baseline_val_summary.csv) · [So sánh test](../reports/final_comparisons.csv)

**E05 không có AP test cao nhất.** E06 đạt 0,773 và E05 đạt 0,769. E05T đạt 0,780, cao hơn E05 ở cả 5 seed. Bản T là thí nghiệm phụ do đặc trưng thời gian phải ngoại suy. E05 được giữ vì đạt AP validation cao nhất trong nhóm chính theo quy tắc đã khóa. Đổi lựa chọn sau khi nhìn test sẽ dùng chính test để chọn mô hình. Mô hình kết hợp E17/holdout có F1 test cao nhất, 0,746, nhưng AP là 0,747. [Cấu hình khóa](../configs/final.yaml) · [Kết quả test](../reports/final_test_summary.csv) · [Test từng seed](../reports/final_test_runs.csv)

**Đối chiếu với bài báo gốc.** Weber et al. (2019) báo F1 test 0,788 cho Random Forest với đủ đặc trưng, còn E04 ở đây đạt 0,540 ± 0,115. Hai kết quả không cùng điều kiện: bài báo huấn luyện tới bước 34, dự án này chỉ tới bước 29 và lấy ngưỡng từ bước 30–34. AP của E04 ổn định ở 0,765 ± 0,001 trong khi F1 dao động mạnh giữa các seed, nên phần lớn dao động đến từ ngưỡng không còn hợp trên test. [Bài báo](https://arxiv.org/abs/1908.02591) · [Notebook 05](../notebooks/05_final_analysis.ipynb)

### RQ3. Điều gì xảy ra từ bước 43?

**Mọi mô hình gần như mất tác dụng từ bước 43.** AP trung bình đều theo bước của E05 giảm từ 0,900 xuống 0,094. So sánh AP gộp của E10 với E05 cho hiệu −0,148 trước 43 (KTC 95% [−0,172, −0,125]) và +0,001 từ 43 (KTC [−0,007, +0,005]). Sự thu hẹp khoảng cách xảy ra trong giai đoạn cả hai xếp hạng kém. Hai KTC này so mô hình trong từng giai đoạn. CSV không cung cấp KTC cho chính mức giảm AP qua mốc 43. [AP từng bước](../reports/final_test_by_step.csv) · [So sánh theo giai đoạn](../reports/final_comparisons.csv)

### RQ4. Chất lượng đổi lấy bao nhiêu thời gian suy luận?

**Trên CPU một luồng, E05 đạt AP cao hơn các kiến trúc GNN đã thử với chi phí suy luận theo lô cao hơn.** Trên snapshot validation có 4.525 giao dịch, E05 chấm trong trung vị 32,4 ms. GraphSAGE local mất 16,7 ms, nhưng thấp hơn 0,241 AP (KTC 95% [−0,267, −0,211]). E06 cần 45,2 ms và có KTC hiệu AP với E05 chứa 0. Các bản kết hợp mất 43,2–63,8 ms, với AP thấp hơn đối chứng ở cả hai cách ghép. Đây là số đo thời gian trên Intel Xeon 2,00 GHz. CSV benchmark có p95, không có KTC cho độ trễ. [Benchmark suy luận](../reports/inference_cost.csv) · [Phân tích cuối](../notebooks/05_final_analysis.ipynb) · [So sánh AP](../reports/final_comparisons.csv)

## 6. Rò rỉ nhãn qua embedding

Ở chế độ `in_sample`, GNN có giám sát học trên bước 1–29, rồi Random Forest học từ embedding của chính những node có nhãn đã tham gia huấn luyện GNN. Embedding của các node này có thể chứa tín hiệu đặc thù từ quá trình học nhãn, khó tái hiện ở node chưa thấy. Rừng có thể dựa quá mức vào tín hiệu đó. Hiện tượng xảy ra trong cách ghép hai tầng trên train. Cả hai chế độ dùng nhãn train để cập nhật trọng số GNN và dùng validation để chọn checkpoint, trước khi mở test. [Cấu hình hybrid](../configs/hybrid.yaml) · [Huấn luyện GNN](../src/finguard/models/neural.py) · [Notebook ablation](../notebooks/04_ablation_analysis.ipynb)

Ở chế độ `holdout`, GNN học từ bước 1–20, còn rừng học từ bước 21–29. E03H và E04H học trên cùng các bước 21–29, với cùng bộ đặc trưng gốc và không có embedding. Với `in_sample`, đối chứng là E03 hoặc E04 trên bước 1–29. Mỗi ô dưới đây là hiệu AP test so với đối chứng của đúng chế độ, kèm KTC 95%. [So sánh hybrid](../reports/final_comparisons.csv)

| Mô hình | `in_sample` | `holdout` |
|---|---:|---:|
| E15 · RF + GCN local | −0,048 [−0,064, −0,033] | −0,006 [−0,0122, −0,0002] |
| E16 · RF + GraphSAGE local | −0,243 [−0,267, −0,218] | −0,038 [−0,048, −0,029] |
| E17 · RF + GCN all | −0,158 [−0,174, −0,142] | −0,013 [−0,018, −0,008] |

Tách thời gian giảm mức mất AP trong cả ba cặp. Hiệu AP vẫn âm ở cả sáu so sánh. E15 và E17 holdout tăng F1 lần lượt 0,020 (KTC [+0,008, +0,031]) và 0,066 (KTC [+0,055, +0,076]). F1 phản ánh hiệu quả của ngưỡng đã chọn, còn AP cho thấy thứ hạng vẫn kém đối chứng. Việc tách thời gian cũng thay đổi lượng dữ liệu mỗi tầng nhìn thấy, nên kết quả chưa cô lập được mức đóng góp riêng của rò rỉ nhãn. [So sánh AP và F1](../reports/final_comparisons.csv)

Hiệu của E15 `holdout` rất sát 0. Khi huấn luyện lại từ đầu trên máy khác, hiệu vẫn là −0,006 nhưng KTC thành [−0,0119, +0,0002], nên chưa đủ chắc để kết luận E15 `holdout` kém đối chứng. Năm so sánh còn lại giữ nguyên kết luận. [Kết quả chạy lại](tasks/reproduce/README.md)

![Hiệu AP test và khoảng tin cậy của hai cách ghép embedding với Random Forest.](figures/hybrid_leakage.png)

## 7. Cú sụp ở bước 43

![AP theo bước của E05, E07, E10 và E17/holdout, với số giao dịch illicit trong ô bên dưới.](figures/drift.png)

AP của E05 giảm từ 0,868 ở bước 42 xuống 0,031 ở bước 43. Trước bước 43, trung bình một seed phát hiện khoảng 756 trong 914 giao dịch illicit. Từ bước 43, con số giảm còn khoảng 5 trong 169, dù khoảng 127 giao dịch có nhãn mỗi seed vẫn bị gắn cờ. Số phát hiện đúng được tính bằng cách nhân recall với số illicit từng bước rồi cộng theo giai đoạn và lấy trung bình qua seed. Số cảnh báo sau mốc 43 lấy từ phân tích lỗi trong notebook (cảnh báo đúng cộng báo sai). Weber et al. (2019) đã ghi nhận cú sụp này và gắn nó với việc một chợ đen đóng cửa ở bước 43. Trong bài đó, Random Forest được huấn luyện lại sau mỗi bước vẫn không phát hiện ổn định các giao dịch illicit mới. Tiểu mục dưới đây thử lại cách huấn luyện cuốn chiếu trên chính mô hình E05 đang phục vụ để kiểm tra mức hồi phục sau biến động. [Bài báo](https://arxiv.org/abs/1908.02591) · [AP từng bước](../reports/final_test_by_step.csv) · [Phân tích lỗi](../notebooks/05_final_analysis.ipynb)

PSI so phân phối từng đặc trưng với train, dùng các khoảng chia theo phân vị train. Với 93 đặc trưng cục bộ (`local_*`) mà E05 dùng, PSI trung bình ở bước 43 là 0,149, thấp hơn mức 0,237 ở bước 41, trong khi AP của E05 giảm từ 0,947 xuống 0,031 giữa hai bước. PSI trung bình của nhóm tổng hợp (`agg_*`) làm tròn là 1,26 ở cả bước 42 và 43, và đã dao động từ 0,64 đến 1,08 ngay trong các bước train, nên mức cao này không phân biệt được lúc mô hình hỏng. PSI không báo trước cú sụp. Điều chỉnh ngưỡng có thể đổi số cảnh báo, nhưng AP giảm cho thấy thứ hạng đã suy yếu. Khi vận hành, cần theo dõi chất lượng cảnh báo trên nhãn trả về từ điều tra, kiểm tra độ trễ của nhãn và chuẩn bị quy trình đánh giá lại bằng dữ liệu mới. [CSV PSI](../reports/final_drift.csv) · [Cách tính PSI](../src/finguard/evaluation/drift.py) · [Phân tích cuối](../notebooks/05_final_analysis.ipynb)

### Huấn luyện lại sau mỗi bước

Thí nghiệm bổ sung sau khi mở test chấm từng bước `t` từ 35 đến 49 theo ba cách dùng nhãn với cùng đặc trưng, siêu tham số và 5 seed như E05: giữ nguyên `E05` (huấn luyện bước 1–29, chọn ngưỡng trên 30–34), `E05/retrain` (huấn luyện bước 1 đến `t − 6`, dừng sớm và chọn ngưỡng trên `t − 5` đến `t − 1`), và `E05/refit` (huấn luyện bước 1 đến `t − 1`, lấy số cây và ngưỡng từ `E05/retrain`). Cách làm này giả định nhãn của bước trước có ngay trước khi chấm bước sau, là trường hợp thuận lợi nhất cho việc huấn luyện lại. [Giao thức và nghiệm thu](tasks/rolling/README.md) · [Tổng hợp theo lượt](../reports/rolling_runs.csv)

| Giai đoạn | Cách dùng nhãn | F1 | Bắt được | Cảnh báo có nhãn |
|---|---|---:|---:|---:|
| Trước bước 43 (914 illicit) | `E05` | 0,820 | 755,6 | 929,6 |
| Trước bước 43 (914 illicit) | `E05/retrain` | 0,858 | 731,6 | 791,8 |
| Trước bước 43 (914 illicit) | `E05/refit` | 0,885 | 765,2 | 815,0 |
| Từ bước 43 (169 illicit) | `E05` | 0,037 | 5,4 | 126,6 |
| Từ bước 43 (169 illicit) | `E05/retrain` | 0,182 | 23,8 | 91,2 |
| Từ bước 43 (169 illicit) | `E05/refit` | 0,478 | 71,6 | 130,6 |

![Số giao dịch bất hợp pháp theo bước 43–49 và số bắt được trung bình qua 5 seed của E05 so với E05/refit.](figures/rolling.png)

Từ bước 43, hiệu F1 chính của `E05/refit − E05` là +0,441, KTC 95% [+0,373, +0,505], đưa F1 trung bình từ 0,037 lên 0,478. Cả khoảng tin cậy nằm trên 0 nên huấn luyện lại có giúp cải thiện khả năng phát hiện sau biến động. Tuy nhiên, sự hồi phục đến muộn: ở năm bước 43–47 (77 giao dịch illicit), `E05/refit` chỉ bắt được trung bình 4,0 giao dịch, không cao hơn mức 4,4 của `E05` giữ nguyên. Gần như toàn bộ mức tăng đến từ hai bước cuối, khi `E05/refit` bắt được 12,4 trong 36 giao dịch ở bước 48 và 55,2 trong 56 ở bước 49 (tổng 67,6 trong 71,6 giao dịch bắt được từ bước 43). Tới trước bước 48, mô hình mới tích lũy được 77 ví dụ illicit sau biến động; khoảng trễ này có thể vì mô hình cần đủ ví dụ mới, dù thí nghiệm hiện tại chưa chứng minh nguyên nhân đó. [Theo bước](../reports/rolling_by_step.csv) · [So sánh KTC](../reports/rolling_comparisons.csv)

`E05/retrain` và `E05/refit` nhận cùng lượng nhãn quá khứ, chỉ khác ở việc có học các bước gần nhất hay không. Vì `E05/retrain` để riêng 5 bước mới nhất cho tập validation, mô hình chỉ bắt đầu học dữ liệu từ bước 43 khi chấm bước 49, nên F1 từ bước 43 chỉ đạt 0,182 (bắt được 23,8 giao dịch), kém `E05/refit` 0,296 F1 (KTC 95% của `E05/refit − E05/retrain` là [+0,238, +0,355]). Trước bước 43, `E05/refit` cũng đạt F1 cao hơn `E05` (0,885 so với 0,820; hiệu +0,065, KTC 95% [+0,054, +0,076]). Kết quả bổ sung này không làm thay đổi lựa chọn E05 đã khóa trước khi mở test.

## 8. Hệ thống phục vụ và kiểm tra tự động

`build_serving.py` lấy mô hình E05 seed 42, chấm trước các giao dịch test và đối chiếu điểm, ngưỡng và cảnh báo với dự đoán đã lưu trên phần có nhãn. Gói `data/serving/` chứa Parquet cho giao dịch và cạnh, artifact mô hình và JSON cho metadata, đánh giá và drift. FastAPI đọc gói này. `GET /transactions/{tx_id}/risk` trả điểm đã tính, còn `POST /predict` chấm lại các ID có sẵn từ đặc trưng lưu trong gói. Streamlit gọi API để phát lại cảnh báo, xem mạng dòng tiền quanh giao dịch, so sánh mô hình và xem AP, F1, PSI theo thời gian. [Đóng gói](../scripts/build_serving.py) · [API](tasks/week6/README.md) · [Dashboard](../dashboard/README.md)

Nghiệm thu cho thấy API chấm lại 67.504 giao dịch với sai khác điểm bằng 0, và cảnh báo trả về khớp F1 của cả 15 bước test. GitHub Actions chạy pytest và thử container bằng dữ liệu mẫu, kiểm tra `/health`, dự đoán và kết nối giữa dashboard với API. Container API chạy bằng user thường và gắn gói dữ liệu ở chế độ chỉ đọc. [Nghiệm thu API](tasks/week6/README.md) · [Quy trình CI](../.github/workflows/tests.yml)

| Yêu cầu | Kết nối | p50 (ms) | p95 (ms) | Yêu cầu/giây |
|---|---:|---:|---:|---:|
| Tra điểm đã chấm | 1 | 1,0 | 1,3 | 946 |
| Tra điểm đã chấm | 8 | 6,1 | 9,5 | 1.240 |
| Chấm lại 1 ID | 1 | 6,4 | 10,0 | 139 |
| Chấm lại 1 ID | 8 | 50,9 | 74,3 | 150 |
| Chấm lại 100 ID | 1 | 8,4 | 12,5 | 107 |
| Chấm lại 100 ID | 8 | 61,0 | 88,1 | 126 |

Benchmark API đo 800 yêu cầu mỗi dòng, với trình đo và API trên cùng máy Intel Xeon 2,00 GHz. Số đo bao gồm xử lý yêu cầu HTTP. Bảng chi phí suy luận ở RQ4 đo chấm điểm theo snapshot trong tiến trình. [Benchmark API](../reports/api_benchmark.csv)

## 9. Kiểm chứng trên IBM AML

IBM AML (HI-Small) kiểm tra liệu kết quả trên Elliptic có lặp lại khi đồ thị và nhãn thay đổi. Trên Elliptic, node là giao dịch Bitcoin, cạnh nối các giao dịch theo dòng tiền và nhiều giao dịch thiếu nhãn. IBM AML mô phỏng dòng tiền ngân hàng, có nhãn đầy đủ, dùng tài khoản làm node và phân loại từng giao dịch trên cạnh. Trong dữ liệu mô phỏng này, `payment_format` gần như lộ nhãn: ACH chiếm 83% giao dịch rửa tiền trong train. Vì vậy, các bản đuôi `N` bỏ đặc trưng này để kiểm tra mức độ phụ thuộc vào nó. [Mô tả dữ liệu](tasks/ibm/README.md#dữ-liệu)

### Giao thức

Chia theo ngày, với train từ ngày 1–6, validation ngày 7–8 và test ngày 9–10. Mỗi lô được chấm vào cuối ngày. Để chấm ngày `d`, XGBoost và GNN dùng cùng cửa sổ từ ngày `d − 2` đến hết ngày `d`. I02 nhận thêm 16 đặc trưng đồ thị tính tay, còn GNN tổng hợp thông tin từ các giao dịch trong cửa sổ qua truyền thông điệp với đầu vào trên cạnh. Phép thử đối chiếu hai cách khai thác cùng dữ liệu đồ thị với bộ đầu vào khác nhau. [Giao thức IBM AML](tasks/ibm/README.md#giao-thức-khóa-trước-khi-train) · [Cấu hình](../configs/ibm.yaml) · [Danh sách đặc trưng](../src/finguard/ibm/columns.py)

Sáu cặp so sánh được chốt trước khi huấn luyện. Mọi mô hình dùng siêu tham số cố định, không tuning. I02 được chọn theo AP trung bình cao nhất trên validation trong nhóm chính và được khóa trước lần mở test duy nhất. Test có 862.792 giao dịch, trong đó 956 giao dịch được gắn nhãn rửa tiền. Tổng test được tính bằng cách cộng số giao dịch và số nhãn dương theo ngày, mỗi ngày tính một lần. [So sánh đã khóa](../configs/ibm_final.yaml) · [Nghiệm thu](tasks/ibm/README.md#kết-quả-nghiệm-thu-30122026) · [CSV theo ngày](../reports/ibm_test_by_step.csv)

### Kết quả và đối chứng

AP đo chất lượng xếp hạng. F1 test sử dụng ngưỡng tối đa hóa F1 trên validation của từng lượt. Bảng ghi trung bình ± độ lệch chuẩn mẫu qua 5 seed. [CSV validation](../reports/ibm_val_summary.csv) · [CSV test](../reports/ibm_test_summary.csv) · [Từng seed test](../reports/ibm_test_runs.csv)

| Mô hình | AP validation | F1 validation | AP test | F1 test |
|---|---:|---:|---:|---:|
| **I02 · XGBoost + đặc trưng đồ thị, được chọn** | **0,564 ± 0,005** | **0,595 ± 0,005** | **0,497 ± 0,005** | **0,510 ± 0,008** |
| I05 · GINE hai chiều | 0,452 ± 0,014 | 0,495 ± 0,016 | 0,392 ± 0,016 | 0,434 ± 0,020 |
| I02N · I02 bỏ `payment_format` | 0,457 ± 0,006 | 0,480 ± 0,007 | 0,366 ± 0,005 | 0,343 ± 0,012 |
| I04 · GINE theo chiều dòng tiền | 0,369 ± 0,023 | 0,427 ± 0,021 | 0,308 ± 0,037 | 0,366 ± 0,029 |
| I05N · I05 bỏ `payment_format` | 0,333 ± 0,025 | 0,404 ± 0,021 | 0,257 ± 0,016 | 0,320 ± 0,018 |
| I01 · XGBoost, đặc trưng giao dịch | 0,073 ± 0,002 | 0,160 ± 0,002 | 0,073 ± 0,001 | 0,147 ± 0,005 |
| I03 · MLP, đặc trưng giao dịch | 0,054 ± 0,002 | 0,121 ± 0,003 | 0,053 ± 0,002 | 0,110 ± 0,003 |
| I01N · I01 bỏ `payment_format` | 0,008 ± 0,000 | 0,031 ± 0,001 | 0,009 ± 0,000 | 0,034 ± 0,004 |

![AP validation và test của các mô hình IBM AML.](figures/ibm_ap.png)

1. **Đặc trưng đồ thị giúp XGBoost.** I02 − I01 đạt +0,424 AP test, KTC 95% [+0,393, +0,449].
2. **Truyền thông điệp giúp mạng nơ-ron ở cả hai bước.** Thêm chiều dòng tiền (I04 − I03) cho +0,255 AP, KTC 95% [+0,229, +0,279]. Thêm chiều ngược (I05 − I04) cho +0,085 AP, KTC 95% [+0,061, +0,106].
3. **GINE hai chiều có AP thấp hơn XGBoost với đặc trưng đồ thị.** I05 − I02 là −0,105 AP, KTC 95% [−0,126, −0,082].
4. **Bỏ `payment_format` làm AP giảm ở cả ba mô hình được chạy lại.** Lợi ích của đặc trưng đồ thị cho XGBoost vẫn rõ (I02N − I01N là +0,357 AP, KTC 95% [+0,324, +0,386]). GINE hai chiều vẫn thấp hơn XGBoost với đặc trưng đồ thị (I05N − I02N là −0,109 AP, KTC 95% [−0,133, −0,085]). Phép thử phụ kiểm tra lại hai kết luận này.

Mỗi hiệu lấy AP trung bình qua seed của A trừ B. Bootstrap ghép cặp lấy mẫu lại từng giao dịch trong mỗi ngày, dùng chung mẫu cho hai mô hình. Giao dịch trong cùng một vụ rửa tiền phụ thuộc nhau, nên khoảng tin cậy thật có thể rộng hơn. [CSV hiệu AP và KTC](../reports/ibm_test_comparisons.csv) · [Cách tính bootstrap](../src/finguard/evaluation/uncertainty.py)

### Nhóm phát hiện được và nhóm còn bỏ sót

So với XGBoost chỉ dùng đặc trưng giao dịch, I02 cải thiện recall nhiều nhất ở `SCATTER-GATHER` và `FAN-OUT`, lần lượt +53,3 và +52,6 điểm phần trăm. Các mức tăng lấy recall I02 trừ I01 rồi nhân 100. Trong các kiểu được mô tả, recall của I02 trải từ 48% với `RANDOM` đến 91% với `FAN-OUT`. Recall ở đây là tỷ lệ phát hiện tại ngưỡng chọn trên validation, lấy trung bình qua seed. Nhóm `NONE` gồm 371 trong 956 giao dịch rửa tiền (39%, tính từ 371 chia 956), không được gán kiểu trong tệp mô tả. Nhóm này hầu như bị bỏ sót. Recall cao nhất chỉ khoảng 3% (I03 đạt 3,02%). [CSV theo kiểu](../reports/ibm_test_patterns.csv)

![Recall test theo kiểu rửa tiền trên IBM AML, gồm nhóm NONE.](figures/ibm_patterns.png)

### Đối chiếu với Elliptic

Trên từng bộ dữ liệu, cấu hình XGBoost có AP cao nhất trong các mô hình đã thử. Lợi ích của đồ thị phụ thuộc dữ liệu và cách đưa thông tin vào mô hình. Trên Elliptic, KTC của hiệu AP khi thêm đặc trưng tổng hợp vào XGBoost chứa 0, nên chưa phân biệt được hai cấu hình. Trên IBM AML, lợi ích của đặc trưng đồ thị cho XGBoost hiện rõ cả khi bỏ hình thức thanh toán. Kết quả các GNN dùng đặc trưng cục bộ kém MLP trước bước 43 chỉ áp dụng cho lát cắt đó của Elliptic. Trên IBM AML, GINE cải thiện AP so với MLP khi dùng cùng đặc trưng giao dịch. [So sánh Elliptic](../reports/final_comparisons.csv) · [So sánh IBM AML](../reports/ibm_test_comparisons.csv)

Altman et al. báo F1 lớp rửa tiền trên HI-Small là 63,23% cho XGBoost với đặc trưng đồ thị (GFP) và 56,77% cho PNA. Các giá trị này dùng để tham khảo vì cách chia tập và đặc trưng khác với thí nghiệm FinGuard. [Bảng 2 của Altman et al.](https://arxiv.org/abs/2306.16424)

## 10. Hạn chế và hướng tiếp theo

- **Đặc trưng ẩn danh.** Với Elliptic, hệ thống chỉ chấm được giao dịch sẵn có trong bộ dữ liệu. Phần nghiên cứu sau đó đã thêm API chấm giao dịch mới theo kiểu dữ liệu IBM AML, nơi đặc trưng tính lại được tại thời điểm chấm. [Báo cáo nghiên cứu](research.md)
- **Thông tin phân phối có sẵn trong dữ liệu gốc.** Bên phát hành đã chuẩn hóa trên cả 49 bước. Nên kiểm tra lại trên dữ liệu có thể chuẩn hóa chỉ từ giai đoạn huấn luyện.
- **Phạm vi quan sát hẹp.** Bước 32 chứa 342 trong 591 giao dịch illicit của validation, và khoảng 77,15% giao dịch toàn bộ dữ liệu chưa có nhãn. Thí nghiệm huấn luyện lại sau mỗi bước được làm sau khi đã mở test, giả định nhãn có ngay sau từng bước và kết luận hồi phục chủ yếu dựa trên hai bước cuối với 92 giao dịch illicit. KTC hiện tại chỉ dùng các bước test đã quan sát. [Nguồn dữ liệu](../data/README.md) · [Hạn chế trong phân tích cuối](../notebooks/05_final_analysis.ipynb) · [Thí nghiệm huấn luyện lại](tasks/rolling/README.md)
- **Điểm validation có phần lạc quan.** Cùng một tập validation được dùng để chọn ngưỡng, chọn mô hình và dừng sớm khi huấn luyện XGBoost và các mạng nơ-ron, còn Random Forest và Logistic Regression chỉ dùng tập train khi huấn luyện. Vì vậy, mức giảm AP của E05 từ 0,988 xuống 0,769 có thể phản ánh cả việc dùng lại validation lẫn thay đổi dữ liệu.
- **IBM AML chỉ có hai ngày test trên dữ liệu mô phỏng.** Kết quả phản ánh các điều kiện đã quan sát và cần kiểm chứng trên dữ liệu giao dịch thực. Phần nghiên cứu sau đó chấm thêm năm ngày và kiểm tra trên bộ LI-Small. [Báo cáo nghiên cứu](research.md)

## 11. Phụ lục

### Toàn bộ kết quả test

AP và F1 là trung bình ± độ lệch chuẩn qua seed. Các cột còn lại là trung bình. R@1% là recall tại FPR 1%. P@100 là precision trong 100 giao dịch xếp đầu. [CSV đầy đủ, gồm độ lệch chuẩn của mọi chỉ số](../reports/final_test_summary.csv) · [Cấu hình đánh giá](../configs/evaluation.yaml)

| Mô hình | AP | F1 | Precision | Recall | ROC AUC | R@1% | P@100 |
|---|---:|---:|---:|---:|---:|---:|---:|
| E01 | 0,196 ± 0,000 | 0,410 ± 0,000 | 0,286 | 0,726 | 0,836 | 0,006 | 0,050 |
| E01T | 0,176 ± 0,000 | 0,293 ± 0,000 | 0,178 | 0,824 | 0,833 | 0,007 | 0,060 |
| E02 | 0,263 ± 0,000 | 0,360 ± 0,000 | 0,238 | 0,734 | 0,874 | 0,013 | 0,100 |
| E02T | 0,266 ± 0,000 | 0,357 ± 0,000 | 0,235 | 0,741 | 0,875 | 0,013 | 0,100 |
| E03 | 0,739 ± 0,004 | 0,729 ± 0,019 | 0,835 | 0,649 | 0,878 | 0,651 | 1,000 |
| E03H/holdout | 0,751 ± 0,003 | 0,704 ± 0,029 | 0,703 | 0,709 | 0,883 | 0,677 | 0,999 |
| E03T | 0,754 ± 0,002 | 0,729 ± 0,023 | 0,748 | 0,715 | 0,875 | 0,689 | 1,000 |
| E04 | 0,765 ± 0,001 | 0,540 ± 0,115 | 0,445 | 0,743 | 0,888 | 0,707 | 1,000 |
| E04H/holdout | 0,760 ± 0,004 | 0,680 ± 0,065 | 0,654 | 0,722 | 0,879 | 0,702 | 1,000 |
| E04T | 0,763 ± 0,002 | 0,552 ± 0,124 | 0,466 | 0,738 | 0,888 | 0,708 | 1,000 |
| E05 | 0,769 ± 0,002 | 0,712 ± 0,018 | 0,724 | 0,703 | 0,914 | 0,672 | 1,000 |
| E05T | 0,780 ± 0,001 | 0,717 ± 0,036 | 0,716 | 0,724 | 0,916 | 0,704 | 1,000 |
| E06 | 0,773 ± 0,028 | 0,651 ± 0,083 | 0,600 | 0,730 | 0,911 | 0,694 | 1,000 |
| E06T | 0,771 ± 0,032 | 0,670 ± 0,057 | 0,633 | 0,724 | 0,909 | 0,694 | 1,000 |
| E07 | 0,586 ± 0,095 | 0,699 ± 0,064 | 0,739 | 0,679 | 0,887 | 0,481 | 0,400 |
| E08 | 0,310 ± 0,004 | 0,479 ± 0,012 | 0,477 | 0,482 | 0,866 | 0,018 | 0,138 |
| E09 | 0,505 ± 0,024 | 0,469 ± 0,037 | 0,628 | 0,379 | 0,879 | 0,316 | 0,888 |
| E10 | 0,528 ± 0,040 | 0,577 ± 0,027 | 0,631 | 0,535 | 0,866 | 0,424 | 0,782 |
| E11 | 0,620 ± 0,032 | 0,583 ± 0,025 | 0,565 | 0,608 | 0,865 | 0,515 | 0,942 |
| E12 | 0,580 ± 0,030 | 0,587 ± 0,016 | 0,719 | 0,497 | 0,882 | 0,451 | 0,862 |
| E13 | 0,515 ± 0,011 | 0,550 ± 0,008 | 0,543 | 0,557 | 0,872 | 0,328 | 0,830 |
| E14 | 0,415 ± 0,045 | 0,439 ± 0,008 | 0,437 | 0,445 | 0,837 | 0,223 | 0,856 |
| E15/holdout | 0,745 ± 0,003 | 0,723 ± 0,016 | 0,740 | 0,708 | 0,862 | 0,691 | 1,000 |
| E15/in_sample | 0,691 ± 0,014 | 0,697 ± 0,015 | 0,795 | 0,623 | 0,870 | 0,613 | 0,978 |
| E16/holdout | 0,713 ± 0,012 | 0,640 ± 0,055 | 0,599 | 0,695 | 0,881 | 0,641 | 0,996 |
| E16/in_sample | 0,496 ± 0,048 | 0,546 ± 0,022 | 0,519 | 0,580 | 0,841 | 0,094 | 0,741 |
| E17/holdout | 0,747 ± 0,004 | 0,746 ± 0,027 | 0,809 | 0,695 | 0,876 | 0,692 | 1,000 |
| E17/in_sample | 0,607 ± 0,065 | 0,598 ± 0,082 | 0,802 | 0,478 | 0,826 | 0,487 | 0,995 |

### Cách chạy lại

`colab/reproduce.ipynb` chạy toàn bộ từ dữ liệu gốc và so với số liệu trong báo cáo này. Lần chạy ngày 30/12/2026 trên một máy Colab mới cho mọi mô hình cây trùng khớp. AP test trung bình của GNN lệch tối đa 0,010, của mô hình kết hợp tối đa 0,022. Cả 28 hiệu AP có KTC không chứa 0 đều giữ dấu. [Kết quả chạy lại](tasks/reproduce/README.md)

Để tái lập thí nghiệm IBM AML từ dữ liệu HI-Small, mở [notebook IBM AML](../colab/ibm.ipynb) trên Colab và làm theo các bước huấn luyện, kiểm tra lựa chọn đã khóa rồi chấm test.

Thí nghiệm huấn luyện lại sau mỗi bước được chạy lại bằng workflow [rolling](../.github/workflows/rolling.yml) trên GitHub Actions.

Theo [lệnh trong README](../README.md#cách-chạy-lại) để chuẩn bị dữ liệu, huấn luyện, chấm test và tạo `data/serving/` trước khi chạy Compose. Khi dùng Colab, lưu lại môi trường và mang mô hình cùng file dự đoán test của một lượt chạy về chung thư mục gốc. Quy trình gốc kiểm tra sai khác trên validation trước khi mở test. [Huấn luyện lại và chấm test](../colab/week5.sh) · [Đóng gói và đo API](../colab/week6.sh)

Để cập nhật riêng báo cáo từ CSV có sẵn, chạy hai lệnh sau trong môi trường đã cài `.[dev]`.

```powershell
python scripts/make_figures.py
python -m pytest tests/test_make_figures.py
```

### Đối chiếu số liệu

| Số liệu ở README và báo cáo | Nguồn và cách đọc lại |
|---|---|
| Quy mô, số nhãn, phân tập, bước 32 và 77,15% unknown | [Dữ liệu](../data/README.md), [cấu hình phân tập](../configs/evaluation.yaml) và [notebook 05](../notebooks/05_final_analysis.ipynb). |
| Số seed, commit khóa, 13 cặp, dung sai tái lập | [Cấu hình đánh giá](../configs/evaluation.yaml), [cấu hình khóa](../configs/final.yaml), [quy trình Colab](../colab/week5.sh) và [nghiệm thu](tasks/week5/README.md). |
| AP validation E05, E10 và ablation | [Baseline](../reports/baseline_val_summary.csv), [neural](../reports/neural_val_summary.csv), [ablation](../reports/ablation_val_summary.csv) và [notebook 04](../notebooks/04_ablation_analysis.ipynb). CSV E10 tuần 3 có tại `c568d49`. Hình điểm nối còn dùng [CSV hybrid](../reports/hybrid_val_summary.csv). |
| Bảng kết quả test, E05T hơn E05 từng seed | [Tổng hợp test](../reports/final_test_summary.csv) và [từng seed](../reports/final_test_runs.csv). |
| Hiệu AP, F1 và KTC trong RQ1–RQ4 và hybrid | [CSV so sánh](../reports/final_comparisons.csv), lọc theo `a`, `b`, `period` và `metric`, giữ nguyên dấu của A − B. |
| AP và số illicit trước/sau bước 43, số cảnh báo | [CSV theo bước](../reports/final_test_by_step.csv), lấy trung bình AP qua seed rồi qua bước hoặc đếm nhãn một lần mỗi bước. [Notebook 05](../notebooks/05_final_analysis.ipynb) cho số cảnh báo. |
| PSI cục bộ ở bước 41 và 43, PSI tổng hợp ở bước 42 và 43 và trong train | [CSV drift](../reports/final_drift.csv), lấy trung bình `psi` theo `time_step` riêng cho `local_*` và `agg_*`. Khoảng 0,64–1,08 là giá trị nhỏ nhất và lớn nhất của các trung bình theo bước của `agg_*` trong train (bước 1–29). |
| Chi phí snapshot, độ trễ API, số đo nghiệm thu | [Chi phí suy luận](../reports/inference_cost.csv), [benchmark API](../reports/api_benchmark.csv), [nghiệm thu](tasks/week6/README.md) và [notebook 05](../notebooks/05_final_analysis.ipynb). |
| IBM AML trong README và báo cáo | [Giao thức, ACH và nghiệm thu](tasks/ibm/README.md), [validation](../reports/ibm_val_summary.csv), [test](../reports/ibm_test_summary.csv), [seed](../reports/ibm_test_runs.csv), [số giao dịch theo ngày](../reports/ibm_test_by_step.csv), [hiệu AP và KTC](../reports/ibm_test_comparisons.csv), [recall theo kiểu](../reports/ibm_test_patterns.csv) và [F1 tham khảo ở Bảng 2](https://arxiv.org/abs/2306.16424). |
| Thí nghiệm huấn luyện lại trong README và báo cáo | [Giao thức và nghiệm thu](tasks/rolling/README.md), [tổng hợp theo lượt](../reports/rolling_runs.csv), [theo bước](../reports/rolling_by_step.csv) và [hiệu F1 cùng KTC](../reports/rolling_comparisons.csv). |
| Python, phần cài GPU và cổng Compose trong README | [Cấu hình đóng gói Python](../pyproject.toml), [Dockerfile](../Dockerfile) và [cấu hình Compose](../compose.yaml). |

Các giá trị hiển thị được làm tròn đến chữ số gần nhất từ nguồn.
