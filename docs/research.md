# FinGuard · Xếp hàng điều tra theo thời gian

Với 100 lượt mở mỗi ngày, dùng lịch sử giúp tìm ít nhất gấp đôi số vụ trên cả hai bộ mô phỏng. Các GNN đã thử và mô hình phụ dành cho giao dịch ngoài các vụ được mô tả đều chưa đạt tiêu chí cải thiện. Trên tập giữ kín, ba giả thuyết không đạt và hiệu số vụ khi cập nhật bằng đủ nhãn đảo chiều. Khi chỉ đếm vụ mới được mở ngay trong ngày đầu, lịch sử vẫn giúp nhưng mức tăng trên HI-Small giảm còn 48%.

## 1. Bài toán và câu hỏi

Nếu chuyên viên chống rửa tiền chỉ mở được 100 giao dịch mỗi ngày, cách xếp hàng nào giúp họ tìm ra nhiều vụ khác nhau nhất?

AP (Average Precision, độ chính xác trung bình) tóm tắt khả năng đưa giao dịch có nhãn bất hợp pháp lên đầu bảng qua nhiều ngưỡng. Để biết 100 lượt mở đem lại gì, cần xem riêng các giao dịch đứng đầu. Trên Elliptic ở v1, từ bước 43, 700 lượt mở của E05 với seed 42 (giá trị khởi tạo ngẫu nhiên) không có giao dịch bất hợp pháp nào đã được xác nhận. Trong số đó, 689 giao dịch chưa có nhãn và 11 giao dịch có nhãn hợp pháp. [Giao thức nghiên cứu](tasks/research/README.md)

Thời điểm chấm quyết định mô hình biết được gì. Một điểm tính cuối ngày có thể dùng giao dịch buổi chiều để nhận xét giao dịch buổi sáng. Khi chấm lúc giao dịch đến, thông tin ấy chưa có. Nếu nhiều giao dịch được mở đều thuộc cùng một vụ, mỗi giao dịch vẫn tốn một lượt mở và vụ đó chỉ được tính một lần.

| Mã | Câu hỏi |
| --- | --- |
| R1 | Chấm khi giao dịch đến mất bao nhiêu phát hiện so với chấm cuối ngày? |
| R2 | Xếp theo giao dịch, tài khoản hay cụm giao dịch giúp tìm nhiều vụ hơn với cùng số lượt mở? |
| R3 | Dành một phần lượt mở cho mô hình phụ có giúp phát hiện nhóm bị bỏ sót? |
| R4 | Mạng nơ-ron đồ thị (GNN) giúp thêm gì khi so với XGBoost, mô hình dùng tập hợp cây quyết định, với cùng thông tin quá khứ? |
| R5 | Nên cập nhật mô hình thế nào khi nhãn về trễ hoặc chỉ có phản hồi cho giao dịch đã mở? |
| R6 | Kết luận có đứng vững trên bộ dữ liệu được giữ kín khi chọn phương pháp? |

## 2. Nghiên cứu đã có

Weber và cộng sự giới thiệu Elliptic, một đồ thị ghi lại dòng tiền giữa các giao dịch Bitcoin. Họ ghi nhận các mô hình thử nghiệm hoạt động kém sau khi một chợ đen đóng cửa ở bước 43. Báo cáo v1 của FinGuard phân tích lại giai đoạn này. [Weber và cộng sự, KDD Workshop 2019, mục 2, mục 4 và Hình 2](https://arxiv.org/pdf/1908.02591) · [Báo cáo v1](report.md)

Altman và cộng sự xây dựng bộ sinh giao dịch mô phỏng IBM AML, đưa các mẫu rửa tiền vào dữ liệu có nhãn đầy đủ và so sánh các mô hình bằng F1 của lớp rửa tiền. FinGuard dùng bộ mô phỏng này để đánh giá các hàng đợi dưới ngân sách điều tra. [Altman và cộng sự, NeurIPS 2023, tóm tắt, mục 3.2 và Bảng 2](https://arxiv.org/html/2306.16424v3)

### R1. Chấm khi giao dịch đến

Blanuša và cộng sự trích đặc trưng từ đồ thị được cập nhật theo dòng giao dịch rồi đưa chúng vào mô hình dựa trên cây để phát hiện giao dịch bất hợp pháp. Trong phát hiện gian lận thẻ, Bach Nguyen và cộng sự so sánh mô hình dùng lịch sử với mô hình dùng cả các giao dịch về sau để phát hiện hồi cứu. FinGuard giữ XGBoost và cách lập hàng đợi cố định. Ba đầu vào giúp đo riêng giá trị của lịch sử và giá trị của thông tin chỉ có vào cuối ngày. [Blanuša và cộng sự, ICAIF 2024](https://arxiv.org/abs/2402.08593) · [Bach Nguyen và cộng sự, AISTATS 2022](https://proceedings.mlr.press/v151/bach-nguyen22a.html)

### R2. Đơn vị xếp hàng

Malik dùng Elliptic++ để so hai danh sách địa chỉ Bitcoin có cùng ngân sách. Một danh sách gộp điểm từ giao dịch, còn danh sách kia dùng mô hình chấm trực tiếp địa chỉ. Hai cách chọn ra những địa chỉ khác nhau. Elliptic++ của Elmougy và Liu mở rộng Elliptic bằng dữ liệu địa chỉ ví. Elliptic2 của Bellei và cộng sự cung cấp các cụm Bitcoin có nhãn ở cấp đồ thị con. FinGuard thử dùng tài khoản và cụm để phân bổ cùng số lượt mở giao dịch, rồi đếm số vụ mô phỏng khác nhau. [Malik, bản thảo, chưa qua bình duyệt, tóm tắt](https://arxiv.org/html/2604.23494v1) · [Elmougy và Liu, KDD 2023](https://arxiv.org/abs/2306.06108) · [Bellei và cộng sự, KDD MLF Workshop 2024](https://arxiv.org/abs/2404.19109)

### R3. Lượt mở dành cho nhóm bị bỏ sót

Labanca và cộng sự kết hợp mô hình đã học từ nhãn với mô hình dò bất thường không cần nhãn. Amaretto chọn các mục gửi cho chuyên viên với số lượt xem mỗi ngày có giới hạn. Nhóm tác giả còn thử riêng khả năng phát hiện mẫu bất thường mới. FinGuard dành một phần ngân sách cho mô hình phụ học từ giao dịch rửa tiền ngoài các vụ được mô tả. Phép thử đo cả số giao dịch nhóm này tìm thêm và số vụ có thể mất đi. [Labanca và cộng sự, IEEE Access 2022, Hình 1 và mục VI-E](https://doi.org/10.1109/ACCESS.2022.3167699)

### R4. Giá trị của mạng nơ-ron đồ thị

Egressy và cộng sự điều chỉnh cách GNN trao đổi thông tin trên đồ thị có hướng, nơi nhiều giao dịch có thể nối cùng hai tài khoản. Rossi và cộng sự xây dựng GNN có bộ nhớ cho chuỗi sự kiện có thời điểm. Trên dữ liệu IBM AMLWorld, Hong và cộng sự cho thấy GNN có thể tăng AP ở cấp giao dịch trong khi làm giảm số tài khoản dương tính được chọn ở ngân sách nhỏ. FinGuard đặt GNN và XGBoost dưới cùng giới hạn về thông tin theo thời gian, rồi đo số vụ tìm được khi dùng GNN riêng hoặc gộp hai thứ hạng. [Egressy và cộng sự, AAAI 2024](https://arxiv.org/abs/2306.11586) · [Rossi và cộng sự, ICML GRL+ Workshop 2020](https://arxiv.org/abs/2006.10637) · [Hong và cộng sự, ICAIF 2026, mục 4.1 và Hình 3](https://arxiv.org/html/2611.27809v1)

### R5. Nhãn về trễ và phản hồi có chọn lọc

Dal Pozzolo và cộng sự mô tả hai nguồn nhãn trong phát hiện gian lận thẻ. Phản hồi nhanh đến từ các cảnh báo mà chuyên viên kiểm tra. Nhãn cho các giao dịch khác đến muộn hơn. Họ huấn luyện riêng trên hai nguồn rồi gộp dự đoán. FinGuard tách phép thử nhãn về trễ khỏi phép thử chỉ biết nhãn của giao dịch đã mở. Các cách cập nhật được so với mô hình giữ nguyên, và một biến thể dành vài lượt mở ngẫu nhiên để lấy phản hồi. [Dal Pozzolo và cộng sự, IEEE TNNLS, mục II và V](https://boracchi.faculty.polimi.it/docs/2017_FraudsTNNLS.pdf)

### Phạm vi đối chiếu

Project Aurora của BIS Innovation Hub dùng dữ liệu mô phỏng để thử phân tích mạng giao dịch trong từng tổ chức, ở cấp quốc gia và xuyên biên giới. Bộ sinh Tide của van den Beukel và cộng sự mô tả các mẫu rửa tiền bằng cả cấu trúc đồ thị lẫn thời điểm giao dịch. Hai nguồn cho thấy các cách mô phỏng khác nhau cho nghiên cứu chống rửa tiền. [BIS Innovation Hub, Project Aurora, tóm tắt chính thức](https://www.bis.org/publications/project-aurora-power-data-technology-and-collaboration-combat-money-laundering-across-institutions-and-borders) · [van den Beukel và cộng sự, bản thảo, chưa qua bình duyệt, tóm tắt](https://arxiv.org/abs/2603.01863)

Phần kiểm chứng lại là đo giá trị của lịch sử, cách gom hàng đợi, GNN và nhãn cập nhật trong điều kiện đánh giá của dự án. Các phép thử mới trên lát cắt IBM AML này gồm đối chiếu chấm từng phút với chấm cuối ngày bằng cùng đặc trưng lịch sử, đếm vụ theo tệp mô tả khi thay cách xếp hàng, và dành lượt mở riêng cho nhóm ngoài các vụ được mô tả.

## 3. Cách làm

| Dữ liệu | Vai trò |
| --- | --- |
| Elliptic, bước 35–49 | Các bước đã xem ở v1, dùng để thăm dò hàng đợi. |
| IBM HI-Small, ngày 1–10 | Giao dịch ngân hàng mô phỏng, dùng để phát triển và chọn phương pháp. |
| IBM LI-Small | Tập giữ kín dành cho R6. Giao thức chỉ cho phép chấm một lần sau khi cấu hình cuối được ghi vào lịch sử Git. |

**Chấm giao dịch.** Khi chấm ở phút `t`, mô hình nhận thông tin của chính giao dịch đó. Nếu dùng lịch sử, mô hình chỉ lấy các giao dịch ở những phút trước `t`. Các giao dịch khác cùng phút chỉ có thể góp vào lịch sử của phút sau. Riêng đối chứng `day_end` cố ý lấy lịch sử đến hết ngày.

**Chia theo ngày.** Trên HI-Small, ngày chấm `d` lần lượt là 6–10. Theo cách chia chuẩn, mô hình học trên ngày 1 đến `d − 2` và dùng ngày `d − 1` để quyết định lúc dừng huấn luyện. R2 và R3 chọn cách làm trên ngày 6–8 và rút kết luận từ ngày 9–10. R5 thay đổi thời điểm và phạm vi nhãn được dùng theo từng đối chứng.

**Lập hàng đợi.** Cuối mỗi ngày, sắp điểm từ cao xuống thấp. Nếu hòa điểm, mã giao dịch (`tx_id`) nhỏ hơn đứng trước. Hàng đợi chuẩn lấy `K` giao dịch đầu. Mức chính là 100, với các mức 20, 50, 200 và 500 để xem kết quả thay đổi ra sao theo ngân sách. Hàng đợi của ngày nào chỉ dùng thông tin có đến hết ngày đó.

**Đếm phát hiện.** Một vụ mô phỏng là một khối `BEGIN … END` trong tệp mô tả IBM. Một vụ được tính nếu có ít nhất một giao dịch của vụ được mở. Đếm mỗi vụ một lần trên toàn kỳ chấm, rồi lấy trung bình qua 5 seed. Báo thêm số giao dịch rửa tiền được mở, số giao dịch rửa tiền `NONE` (nằm ngoài các vụ được mô tả), và AP từng ngày. Mã vụ, kiểu vụ và nhãn thật không nằm trong các đặc trưng đầu vào.

**So sánh.** Để tính khoảng tin cậy (KTC), lấy mẫu lại các vụ có mặt trong kỳ chấm với cùng mẫu cho hai cách xếp hàng (bootstrap ghép cặp). Giữ nguyên các danh sách đã mở, lặp 1.000 lần với seed 42. Báo kết quả theo từng ngày vì khoảng này không đo biến động giữa các ngày. Một cách được gọi là tốt hơn nếu số vụ tăng ít nhất 5%, cận dưới KTC 95% của hiệu lớn hơn 0, và số giao dịch `NONE` tìm được không giảm quá 5%. Nếu thiếu một điều kiện thì ghi “chưa đủ bằng chứng”. R3 áp dụng quy tắc riêng trong bảng.

| Mã | Thí nghiệm và đối chứng |
| --- | --- |
| R1 | Cùng XGBoost và cách lập hàng đợi cuối ngày. `tx` có 42 đặc trưng của giao dịch. `minute` thêm 45 đặc trưng tính từ các phút trước. `day_end` tính 45 đặc trưng ấy đến hết ngày. So `minute` với `day_end` để đo ảnh hưởng của thời điểm chấm và với `tx` để đo giá trị của lịch sử. |
| R2 | Giữ điểm `minute`. So hàng đợi theo giao dịch với các cách phân bổ lượt mở theo tài khoản hoặc cụm giao dịch. Mỗi lượt vẫn mở một giao dịch. Chọn trên ngày 6–8, so với đối chứng trên ngày 9–10. |
| R3 | Dành 5%, 10% hoặc 20% số lượt mở cho mô hình phụ tìm `NONE`. Chọn tỷ lệ trên ngày 6–8, so với `minute` trên ngày 9–10. Đạt yêu cầu khi số `NONE` tăng ít nhất 5%, cận dưới KTC 95% lớn hơn 0 và số vụ giảm tối đa 5%. Với phép so này, lấy mẫu lại theo từng giao dịch `NONE`. Thử thêm `minute_noformat` để đo mức phụ thuộc vào hình thức thanh toán. |
| R4 | GNN chỉ nhận thông tin từ các phút trước. Thử 8 cấu hình trên ngày 1–5 với seed 42, chọn theo AP ngày 5. So `gnn` và `blend` với `minute`. `blend` lấy trung bình hai thứ hạng trong ngày với trọng số bằng nhau. |
| R5 | Dùng đầu vào `minute`. So nhãn trễ 1 hoặc 3 ngày với đối chứng không trễ. Mô hình giữ nguyên (`frozen`) học đến ngày 3 và dừng sớm ở ngày 4. Từ ngày 5 đến trước ngày chấm, `full` cập nhật bằng toàn bộ nhãn, còn `reviewed` chỉ nhận nhãn thật của 100 giao dịch được mở mỗi ngày. Với `reviewed`, giao dịch chưa mở được tạm coi là hợp pháp. So thêm `reviewed_random` với `reviewed`, khi 5 trong 100 lượt được chọn ngẫu nhiên. |
| R6 | Chấm tập giữ kín một lần theo cấu hình đã khóa để kiểm tra kết luận sau khi chọn phương pháp. |

[Giao thức đã khóa](tasks/research/README.md) · [Cấu hình](../configs/research.yaml)

## 4. Kết quả

| Phép so ở K = 100 (A so với B) | Số vụ A / B | Hiệu [KTC 95%] | Kết luận theo giao thức |
| --- | ---: | --- | --- |
| R1 · `minute` so với `day_end` | 147,6 / 147,8 | −0,2 vụ [−10,8 đến +11,0] | Chưa đủ bằng chứng |
| R1 · `minute` so với `tx` | 147,6 / 73,8 | +73,8 vụ [+56,6 đến +90,8] | Tốt hơn |
| R2 · `cap_memory` mức 1 so với xếp theo điểm | 80,2 / 76,0 | +4,2 vụ [−10,0 đến +18,4] | Chưa đủ bằng chứng |
| R3 · Dành 5% cho mô hình phụ so với `minute` | 74,0 / 76,0 | +0,4 giao dịch `NONE` [0,0 đến +1,0] | Chưa đủ bằng chứng |
| R3 · Bỏ hình thức thanh toán so với `minute` | 146,4 / 147,6 | −1,2 vụ [−8,2 đến +4,6] | Chưa đủ bằng chứng |
| R4 · `gnn` so với `minute` | 133,6 / 147,6 | −14,0 vụ [−27,6 đến −1,0] | Chưa đủ bằng chứng tốt hơn |
| R4 · `blend` so với `minute` | 136,2 / 147,6 | −11,4 vụ [−20,6 đến −3,2] | Chưa đủ bằng chứng tốt hơn |
| R5 · `delay_1` so với `minute` | 152,4 / 147,6 | +4,8 vụ [+0,6 đến +8,8] | Chưa đủ bằng chứng |
| R5 · `delay_3` so với `minute` | 147,2 / 147,6 | −0,4 vụ [−10,2 đến +9,4] | Chưa đủ bằng chứng |
| R5 · `full` so với `frozen` | 149,2 / 162,2 | −13,0 vụ [−21,6 đến −4,6] | Chưa đủ bằng chứng tốt hơn |
| R5 · `reviewed` so với `frozen` | 161,6 / 162,2 | −0,6 vụ [−6,8 đến +5,6] | Chưa đủ bằng chứng |
| R5 · `reviewed_random` so với `reviewed` | 156,8 / 161,6 | −4,8 vụ [−8,0 đến −1,8] | Chưa đủ bằng chứng tốt hơn |

Bảng lấy trung bình qua các seed. Phép xác nhận cách xếp hàng R2 và tỷ lệ dành cho mô hình phụ R3 dùng ngày 9–10. Các phép so còn lại dùng ngày 6–10. Ở hàng R3 dành lượt mở cho mô hình phụ, cột hiệu dùng số giao dịch `NONE`, chỉ số chính của phép thử đó. Hình dưới đây biểu diễn các hiệu số vụ theo phần trăm so với đối chứng. [R1](../reports/research_r1_comparisons.csv) · [R2](../reports/research_r2_comparisons.csv) · [R3](../reports/research_r3_comparisons.csv) · [Hình thức thanh toán](../reports/research_format_comparisons.csv) · [R4](../reports/research_r4_comparisons.csv) · [R5](../reports/research_r5_comparisons.csv)

![Hiệu tương đối và khoảng tin cậy của các phép so số vụ ở ngân sách chính.](figures/research_comparisons.png)

Trên Elliptic, với E05 và 100 lượt mở mỗi bước, hàng đợi chỉ gồm giao dịch có nhãn tìm được trung bình 602,8 giao dịch bất hợp pháp đã biết ở các bước 35–42. Khi xếp cả giao dịch chưa có nhãn, con số giảm còn 363,2. Ở các bước 43–49, số tìm được giảm từ 30,8 xuống 0,8. Những giao dịch chưa có nhãn chiếm chỗ trong hàng đợi và tình trạng thật của chúng vẫn chưa rõ. [Hàng đợi Elliptic](../reports/queue_elliptic.csv)

### R1. Chấm khi giao dịch đến

Lịch sử có sẵn ở phút chấm giúp tìm gấp đôi số vụ so với chỉ dùng thông tin của giao dịch. So với chấm cuối ngày, hiệu số quan sát chỉ là −0,2 vụ. KTC tương đối trải từ −7,3% đến +7,4%, nên số liệu còn phù hợp với cả một mức giảm lẫn một mức tăng đáng kể. [So sánh R1](../reports/research_r1_comparisons.csv)

Trên LI-Small, mức giảm quan sát khi chấm từng phút vượt giới hạn đã khóa. [Kết quả R6](#r6-kiểm-chứng-trên-li-small)

Ngày 9 cho thấy chênh lệch AP có thể lớn dù số vụ tìm được khá sát nhau. AP của `minute` thấp hơn `day_end` ở cả 5 seed, trung bình 0,336 so với 0,470. Số vụ tìm được trong ngày khá sát nhau, 50,6 và 52,8. Bảng đếm riêng từng ngày, nên vụ xuất hiện ở nhiều ngày có thể góp vào nhiều hàng. [R1 theo ngày](../reports/research_r1_daily.csv)

| Ngày | Vụ với `tx` | Vụ với `minute` | Vụ với `day_end` |
| ---: | ---: | ---: | ---: |
| 6 | 17,6 | 49,2 | 51,0 |
| 7 | 15,8 | 48,6 | 49,4 |
| 8 | 15,6 | 47,6 | 44,6 |
| 9 | 19,8 | 50,6 | 52,8 |
| 10 | 25,6 | 53,0 | 51,0 |

![Số vụ tìm được theo ngân sách khi chỉ dùng giao dịch, chấm từng phút và chấm cuối ngày.](figures/research_budget.png)

### R2. Đơn vị xếp hàng

Ở ngân sách chính, xếp theo điểm mở trung bình 480,2 giao dịch rửa tiền, chạm 147,6 vụ khác nhau trong cả kỳ. `cap_memory` mức 1 được chọn trên ngày 6–8. Quy tắc này giới hạn lượt mở của mỗi tài khoản và tính cả những ngày trước. Ở ngày 9–10, mức tăng 5,5% về số vụ đạt ngưỡng tăng của giao thức, còn KTC chứa 0. Riêng ngày 9, cách này chạm 36,0 vụ, dưới mức 50,6 của xếp theo điểm. [Các cách chọn hàng đợi](../reports/research_r2_policies.csv) · [So sánh R2](../reports/research_r2_comparisons.csv)

`cap` mức 1 áp trần theo từng ngày. Phương án này đứng đầu theo số vụ trên cả kỳ (173,8 so với 147,6 khi xếp theo điểm) và trên ngày xác nhận (93,8 so với 76,0). Đây là quan sát sau khi xem kết quả HI-Small và là phương án đem sang R6. Với phương án đã chọn `cap_memory` mức 1, trên ngày xác nhận, hiệu đổi dấu ở ngân sách 200 và 500 lượt mở, lần lượt là −21,0 và −42,2 vụ. [Các cách chọn hàng đợi](../reports/research_r2_policies.csv) · [So sánh R2](../reports/research_r2_comparisons.csv)

Trần theo từng ngày tăng ít vụ hơn khi thử trên LI-Small và chưa đạt tiêu chí tốt hơn ở mức 100 lượt. [Kết quả R6](#r6-kiểm-chứng-trên-li-small)

**Khi lượt mở ít hơn 100.** Trần theo từng ngày tìm nhiều vụ hơn trên cả hai bộ khi mỗi ngày chỉ mở 20 hoặc 50 giao dịch. Trên LI-Small, cả hai mức này đạt đủ ba điều kiện "tốt hơn". Từ 200 lượt trở lên, lợi ích biến mất trên LI-Small và đảo chiều trên HI-Small. Giả thuyết đã khóa chỉ nói về mức 100, nên bảng dưới là thăm dò. [HI-Small](../reports/research_r2_policies.csv) · [LI-Small](../reports/research_final_r2_comparisons.csv)

| Lượt mở mỗi ngày | HI-Small, trần / xếp theo điểm | LI-Small, trần / xếp theo điểm | LI-Small, hiệu [KTC 95%] |
| ---: | ---: | ---: | --- |
| 20 | 68,0 / 56,6 | 39,6 / 29,6 | +10,0 [+6,6 đến +13,6] |
| 50 | 124,8 / 100,8 | 52,4 / 49,0 | +3,4 [+1,2 đến +5,8] |
| 100 | 173,8 / 147,6 | 58,6 / 57,6 | +1,0 [−0,2 đến +2,2] |
| 200 | 198,4 / 213,2 | 63,8 / 63,4 | +0,4 [−1,6 đến +2,2] |
| 500 | 220,6 / 254,6 | 72,0 / 72,2 | −0,2 [−3,4 đến +2,4] |

Bảng lấy cả kỳ ngày 6–10. HI-Small không có KTC vì phép so đã khóa của R2 dành cho `cap_memory`, nhưng ở mức 20, 50 và 100 cả 5 seed đều tăng. Một cách giải thích là khi lượt mở ít, nhiều lượt đầu bảng rơi vào cùng một tài khoản. Khi lượt mở nhiều, trần lại chặn các giao dịch đáng xem của những tài khoản đã mở.

![Số vụ theo chính sách và mức trần trong hai ngày xác nhận R2.](figures/research_policies.png)

### R3. Lượt mở dành cho nhóm bị bỏ sót

Tỷ lệ được chọn là 5%. Trong các ngày xác nhận, số `NONE` tăng từ 0,0 lên 0,2 ở mỗi ngày. Qua cả hai ngày, cận dưới KTC của hiệu vẫn là 0. Hai tỷ lệ dành nhiều lượt hơn, 10% và 20%, cùng tìm được 0,4 giao dịch `NONE` trên ngày xác nhận và chạm ít vụ hơn tỷ lệ đã chọn. Trên cả kỳ, kể cả khi giao toàn bộ lượt mở cho mô hình phụ, mô hình chỉ tìm được trung bình 13,4 trong 960 giao dịch `NONE`. [Kết quả theo tỷ lệ](../reports/research_r3_shares.csv) · [So sánh R3](../reports/research_r3_comparisons.csv)

![Hai chỉ số của R3 trên ngày xác nhận. Số vụ giảm khi dành thêm lượt cho mô hình phụ.](figures/research_blindspot.png)

Bỏ hình thức thanh toán làm số vụ giảm 1,2 (−0,8%) ở mức ngân sách chính. KTC trong bảng vẫn cho phép mức giảm lớn hơn ước tính này. AP trung bình giảm từ 0,482 xuống 0,345. Ở mức 100 lượt, hình thức thanh toán ảnh hưởng rõ hơn đến AP so với số vụ chạm được. Ở mức 200 và 500 lượt, số vụ giảm rõ: −15,4 (KTC từ −23,4 đến −7,6) và −25,6 (KTC từ −34,6 đến −16,8). [So sánh hình thức thanh toán](../reports/research_format_comparisons.csv) · [AP từng ngày](../reports/research_format_daily.csv)

Trên LI-Small, bỏ hình thức thanh toán làm giảm rõ số vụ tìm được. [Kết quả R6](#r6-kiểm-chứng-trên-li-small)

### R4. Giá trị của mạng nơ-ron đồ thị

Ở K = 100, cả `gnn` và `blend` tìm ít vụ hơn `minute`. Riêng `blend` mở được 484,2 giao dịch rửa tiền, so với 480,2 của `minute`, và AP trung bình cao hơn (0,514 so với 0,482). Ngày 9 là một ngoại lệ về số vụ, với 51,4 vụ của `blend` và 50,6 của `minute`. Ở K = 200 và 500, hiệu của `gnn` thu hẹp còn −5,2 và −0,6 vụ, còn `blend` đổi dấu thành +7,4 và +3,0. Các cặp ở hai mức này đều chưa đủ bằng chứng tốt hơn. [So sánh R4](../reports/research_r4_comparisons.csv) · [R4 theo ngày](../reports/research_r4_daily.csv) · [R4 theo seed](../reports/research_r4_runs.csv)

Điểm chung với Hong và cộng sự là AP giao dịch có thể tăng trong khi hàng đợi nhỏ bỏ sót nhiều đối tượng điều tra hơn. Hong đo số tài khoản dương tính được chọn. Ở đây lượt mở dành cho giao dịch và kết quả đo số vụ mô phỏng khác nhau. [Hong và cộng sự, mục 4.1 và Hình 3](https://arxiv.org/html/2611.27809v1)

Lượt thử GNN so 8 cấu hình bằng một seed, chọn cấu hình có AP ngày 5 cao nhất. Ngân sách tìm tham số nhỏ nên kết quả đánh giá chỉ áp dụng cho cấu hình được chọn. [Bảng lượt thử GNN](../reports/research_r4_pilot.csv)

| Số chiều ẩn | Tốc độ học | Mẫu âm trên mỗi mẫu dương | AP ngày 5 |
| ---: | ---: | ---: | ---: |
| 32 | 0,001 | 20 | 0,218 |
| 32 | 0,001 | 100 | 0,299 |
| 32 | 0,003 | 20 | 0,248 |
| 32 | 0,003 | 100 | 0,199 |
| 64 | 0,001 | 20 | 0,139 |
| **64** | **0,001** | **100** | **0,312** |
| 64 | 0,003 | 20 | 0,213 |
| 64 | 0,003 | 100 | 0,161 |

### R5. Nhãn về trễ và phản hồi có chọn lọc

Với nhãn trễ một ngày, mức tăng số vụ ở ngân sách chính là 3,3%, dưới ngưỡng của giao thức. Với nhãn trễ ba ngày, tổng số vụ gần mức `minute`, nhưng ngày 6 chỉ tìm được 27,6 vụ so với 49,2. Ở các mức 50, 200 và 500 lượt, trễ ba ngày làm mất từ 6% đến 9% số vụ và KTC đều nằm dưới 0. Cập nhật từ nhãn đã xem cho kết quả sát `frozen` ở mức 100 lượt, nhưng ít hơn 7,8 vụ ở mức 50 (KTC từ −14,0 đến −2,2). Dành lượt mở ngẫu nhiên làm giảm số vụ tìm được so với chỉ mở theo điểm ở mức ngân sách chính. [So sánh R5](../reports/research_r5_comparisons.csv) · [R5 theo ngày](../reports/research_r5_daily.csv)

`full` tìm ít hơn `frozen` 13,0 vụ ở K = 100. Ở K = 500, `full` tìm thêm 11,2 vụ với KTC 95% từ +3,8 đến +18,6, nhưng mức tăng 4,6% vẫn dưới ngưỡng của giao thức. Giá trị của việc cập nhật trong phép thử này phụ thuộc vào số lượt mở. [So sánh R5](../reports/research_r5_comparisons.csv)

Trên LI-Small, ở cùng ngân sách chính, cập nhật bằng đủ nhãn tìm nhiều vụ hơn mô hình giữ nguyên. [Kết quả R6](#r6-kiểm-chứng-trên-li-small)

**Vì sao AP có thể tăng trong khi tìm ít vụ hơn?** Ở K = 100, cả `blend` và `full` có AP cao hơn đối chứng và mở nhiều giao dịch thuộc cùng một vụ hơn. Bảng tính số giao dịch rửa tiền có mã vụ chia cho số vụ khác nhau. Cột cuối lấy tổng số vụ đếm riêng từng ngày trừ số vụ khác nhau của cả kỳ, để đếm lượt gặp lại một vụ đã thấy ở ngày trước đó. [R4 theo seed](../reports/research_r4_runs.csv) · [R4 theo ngày](../reports/research_r4_daily.csv) · [R5 theo seed](../reports/research_r5_runs.csv) · [R5 theo ngày](../reports/research_r5_daily.csv)

| Hàng đợi | AP trung bình | Giao dịch có mã vụ trên mỗi vụ | Lượt gặp lại vụ qua các ngày |
| --- | ---: | ---: | ---: |
| `minute` | 0,482 | 3,25 | 101,4 |
| `blend` | 0,514 | 3,56 | 100,6 |
| `frozen` | 0,422 | 2,83 | 99,6 |
| `full` | 0,491 | 3,21 | 98,0 |

Số lượt gặp lại qua các ngày gần như giữ nguyên trong từng cặp. Cách giải thích phù hợp với số liệu là giao dịch được mở tập trung hơn vào một số vụ, làm giảm độ phủ ở ngân sách nhỏ. Đây là diễn giải từ các hàng đợi quan sát được. Phép thử chưa xác định quan hệ nhân quả.

### R6. Kiểm chứng trên LI-Small

Nhật ký chuẩn bị ghi nhận 6.923.826 giao dịch được giữ lại trên LI-Small. Trong ngày 6–10 có 84 vụ và 1.818 giao dịch rửa tiền, trong đó 1.296 thuộc nhóm `NONE`. Cùng kỳ trên HI-Small có 276 vụ và 2.523 giao dịch rửa tiền, trong đó 960 thuộc nhóm `NONE`. [Tổng số trên LI-Small](../reports/research_final_r1_runs.csv) · [Tổng số trên HI-Small](../reports/research_r1_runs.csv)

Giao thức và cấu hình được khóa ở commit `9c02ab7` lúc 18:25 ngày 31/12/2026, trước khi tải LI-Small. Cả năm ngày 6–10 đều dùng để kiểm chứng, với 100 lượt mở mỗi ngày và 5 seed. Lần bấm chạy đầu trên Colab dùng mã cũ và dừng vì lỗi `Unknown stage: final` trước khi tải dữ liệu, nên chỉ sửa lệnh chuyển sang phiên bản mã đã khóa rồi chạy lại với cùng cấu hình. [Giao thức R6](tasks/research/README.md) · [Cấu hình cuối](../configs/research_final.yaml)

Các số trong bảng là trung bình qua seed. Mỗi cặp ghi phương án thử trước, đối chứng sau. Hiệu và KTC 95% tính theo số vụ, riêng G4 tính theo số giao dịch `NONE`. Ở HI-Small, G3 là quan sát trên cả kỳ và G4 lấy hai ngày xác nhận.

| Giả thuyết và điều kiện đã khóa | HI-Small | LI-Small, hiệu [KTC 95%] | Đạt điều kiện? |
| --- | --- | --- | --- |
| G1 · `minute` tốt hơn `tx` theo giao thức | 147,6 / 73,8 vụ | 57,6 / 26,4 vụ. +31,2 [+23,2 đến +39,6] | Đạt cả ba điều kiện |
| G2 · `minute` giảm tối đa 5% số vụ so với `day_end` | 147,6 / 147,8 vụ | 57,6 / 62,0 vụ. −4,4 [−11,0 đến +1,6] | Không đạt. Ước tính giảm 7,1%, KTC chứa 0 |
| G3 · Trần một lượt mỗi tài khoản trong ngày tốt hơn xếp theo điểm | 173,8 / 147,6 vụ | 58,6 / 57,6 vụ. +1,0 [−0,2 đến +2,2] | Không đạt. Tăng 1,7%, KTC chứa 0 |
| G4 · Dành 5% lượt mở cho mô hình phụ chưa đạt tiêu chí tăng phát hiện `NONE` | 0,4 / 0,0 `NONE`, 74,0 / 76,0 vụ | 7,4 / 7,6 `NONE`, 57,0 / 57,6 vụ. −0,2 `NONE` [−0,6 đến 0,0] | Đạt. Số `NONE` tìm được giảm |
| G5 · `gnn` và `blend` đều chưa tốt hơn `minute` theo giao thức | `gnn` 133,6 / 147,6 vụ. `blend` 136,2 / 147,6 vụ | `gnn` 51,0 / 57,6 vụ. −6,6 [−14,4 đến +1,2]. `blend` 56,0 / 57,6 vụ. −1,6 [−7,4 đến +3,4] | Đạt ở cả hai cặp |
| G6 · `full` chưa tốt hơn `frozen` theo giao thức | 149,2 / 162,2 vụ | 56,0 / 50,2 vụ. +5,8 [+1,2 đến +10,4] | Đạt theo quy tắc vì `NONE` giảm. Hiệu số vụ đảo chiều |
| G7 · Bỏ hình thức thanh toán làm giảm tối đa 5% số vụ | 146,4 / 147,6 vụ | 41,4 / 57,6 vụ. −16,2 [−22,8 đến −10,6] | Không đạt. Giảm 28,1% |

[Kết quả G1–G2](../reports/research_final_r1_comparisons.csv) · [G3](../reports/research_final_r2_comparisons.csv) · [G4](../reports/research_final_r3_comparisons.csv) · [G5](../reports/research_final_r4_comparisons.csv) · [G6](../reports/research_final_r5_comparisons.csv) · [G7](../reports/research_final_format_comparisons.csv)

Hai hàng R2 trong hình dùng hai cách xếp đã chọn ở từng giai đoạn. Hàng G3 trong bảng trên đối chiếu cùng cách đặt trần theo ngày trên cả hai bộ.

![Chênh lệch tương đối về số vụ trên HI-Small và LI-Small, kèm khoảng tin cậy.](figures/research_final.png)

**G6 và G7.** Trên LI-Small, `full` tìm được nhiều vụ hơn `frozen`. Mức tăng vượt ngưỡng và KTC của hiệu số vụ hoàn toàn dương. Điều kiện duy nhất `full` không đạt là giữ số `NONE` tìm được, từ 10,0 xuống 7,6. Vì vậy điều kiện đã khóa của G6 đạt về mặt hình thức, còn nhận xét trên HI-Small rằng cập nhật bằng đủ nhãn tìm ít vụ hơn đã đảo chiều. Với G7, hình thức thanh toán giúp tìm được nhiều vụ hơn trên LI-Small. Mức thay đổi nhỏ khi bỏ đặc trưng này ở R3 chỉ quan sát thấy trên HI-Small. [Cập nhật nhãn](../reports/research_final_r5_comparisons.csv) · [Hình thức thanh toán](../reports/research_final_format_comparisons.csv)

**AP và ngân sách.** Xu hướng AP cao hơn nhưng tìm ít vụ hơn chỉ lặp lại một phần. Trên LI-Small, AP trung bình của `blend` là 0,174 so với 0,159 của `minute`. Ở K = 100, số vụ của `blend` thấp hơn một chút và KTC chứa 0. Ở K = 50, mức hụt là 7,2 vụ, KTC từ −13,2 đến −1,4. Với `full`, AP cũng tăng (0,162 so với 0,105 của `frozen`) và số vụ tăng ở K = 100. [Hiệu số vụ R4](../reports/research_final_r4_comparisons.csv) · [AP của R4](../reports/research_final_r4_daily.csv) · [Hiệu số vụ R5](../reports/research_final_r5_comparisons.csv) · [AP của R5](../reports/research_final_r5_daily.csv)

Một phỏng đoán sau khi xem kết quả là cùng 100 lượt mở mỗi ngày, ngân sách tương đối lớn hơn trên LI-Small vì có 84 vụ so với 276 trên HI-Small. Trên HI-Small, `full` cũng vượt `frozen` về số vụ khi K = 500. Trên LI-Small ở K = 20, `full` tìm ít hơn 2,6 vụ, KTC từ −7,2 đến +1,8. Cần kiểm tra trực tiếp vai trò của ngân sách tương đối. [Độ nhạy trên HI-Small](../reports/research_r5_comparisons.csv) · [Độ nhạy trên LI-Small](../reports/research_final_r5_comparisons.csv)

### Kiểm tra thêm: chỉ đếm vụ mới

Chỉ số chính đếm cả những vụ đã bắt đầu trước kỳ chấm. Trên HI-Small, 92 trong 276 vụ (33%) đã có giao dịch từ ngày 1–5, và nhãn của những ngày đó đã được dùng để huấn luyện. Trên LI-Small là 32 trong 84 vụ (38%). Mở được một vụ như vậy chưa chắc là phát hiện mới.

Phép đếm lại dưới đây dùng đúng các điểm đã lưu, làm sau khi có mọi kết quả ở trên, nên chỉ là thăm dò. "Bắt đầu trong kỳ chấm" chỉ giữ các vụ có giao dịch đầu tiên từ ngày 6. "Mở ngay ngày đầu" còn đòi vụ đó được mở đúng trong ngày nó bắt đầu, khi chưa có nhãn nào của vụ được biết.

| Phép so ở K = 100 | HI-Small, bắt đầu trong kỳ (184 vụ) | HI-Small, mở ngay ngày đầu | LI-Small, bắt đầu trong kỳ (52 vụ) | LI-Small, mở ngay ngày đầu |
| --- | --- | --- | --- | --- |
| `minute` / `tx` | 91,4 / 52,0 [+25,8 đến +53,6] | 51,2 / 34,6 [+4,2 đến +28,8] | 37,0 / 17,2 [+13,2 đến +26,2] | 23,0 / 6,0 [+11,4 đến +23,0] |
| `minute` / `day_end` | 91,4 / 97,4 [−15,8 đến +3,6] | 51,2 / 51,6 [−8,8 đến +8,8] | 37,0 / 39,2 [−6,8 đến +2,8] | 23,0 / 28,2 [−10,2 đến −0,6] |
| `gnn` / `minute` | 79,0 / 91,4 [−23,6 đến −2,2] | 42,8 / 51,2 [−17,6 đến +1,4] | 31,8 / 37,0 [−11,8 đến +1,6] | 15,8 / 23,0 [−13,2 đến −1,2] |
| `full` / `frozen` | 93,2 / 104,6 [−19,6 đến −3,6] | 52,8 / 62,6 [−16,6 đến −3,2] | 36,2 / 30,4 [+2,4 đến +9,8] | 22,4 / 17,4 [+1,8 đến +8,8] |
| `minute_noformat` / `minute` | 90,6 / 91,4 [−6,6 đến +5,2] | 50,6 / 51,2 [−5,4 đến +4,2] | 24,8 / 37,0 [−18,2 đến −7,2] | 12,6 / 23,0 [−14,6 đến −6,4] |

Trong ngoặc là KTC 95% của hiệu số vụ. Hướng của các kết luận chính không đổi, nhưng có hai chỗ cần đọc lại cho đúng mức. Lịch sử vẫn đạt tiêu chí "tốt hơn" ở cả bốn cột, còn mức tăng trên HI-Small khi đòi mở ngay ngày đầu là 48%, không phải gấp đôi. Trên LI-Small, chấm từng phút mở được ít vụ mới ngay trong ngày đầu hơn chấm cuối ngày, và lần này KTC không chứa 0. [Bảng đầy đủ](../reports/research_new_attempts.csv)

## 5. Hạn chế

- HI-Small là dữ liệu mô phỏng và đã được xem ở v1. Phân tích dùng mười ngày dữ liệu. Trong khoảng này không quan sát thấy cú sụp như trên Elliptic.
- LI-Small do cùng bộ sinh dữ liệu với HI-Small tạo ra. Đây chưa phải kiểm chứng trên dữ liệu ngân hàng thật. LI-Small chỉ có 84 vụ trong kỳ chấm nên KTC của nhiều phép so còn rộng so với mức chênh lệch quan sát.
- Bootstrap ghép cặp giữ nguyên các ngày chấm. KTC chỉ phản ánh việc lấy mẫu lại vụ hoặc giao dịch `NONE` trong kỳ đã quan sát. Biến động giữa các ngày cần đọc từ bảng theo ngày.
- Mọi hàng đợi, kể cả của `minute`, đều được lập vào cuối ngày. Phép so chỉ đo phần thông tin mất đi khi chấm sớm, chưa đo lợi ích của việc cảnh báo sớm.
- Khoảng một phần ba số vụ đã bắt đầu trước kỳ chấm. Mục "chỉ đếm vụ mới" cho thấy kết quả thay đổi thế nào khi bỏ các vụ này.
- Một vụ được tính khi mở được ít nhất một giao dịch của vụ. Chỉ số này chưa đo khả năng điều tra viên dựng lại cả vụ.
- Có nhiều phép so và KTC chưa hiệu chỉnh cho việc so nhiều lần. Kết quả HI-Small của `cap` mức 1 là quan sát sau khi xem số liệu.
- Phần hàng đợi Elliptic chỉ dùng E05. E02 được loại vì AP theo từng bước khi huấn luyện lại trên máy khác lệch so với kết quả v1. [Ghi chú về hàng đợi Elliptic](tasks/research/gemini-queue.md)

## 6. Kết luận

**Điều lặp lại trên cả hai bộ.** Với 100 lượt mở mỗi ngày, hàng đợi theo điểm XGBoost có lịch sử từng phút tìm ít nhất gấp đôi số vụ so với chấm chỉ bằng thông tin của giao dịch. Đây là cách xếp hàng có bằng chứng nhất quán nhất trong các phép so đã khóa. GNN đã thử và cách ghép điểm chưa đạt tiêu chí tốt hơn XGBoost. Dành 5% lượt mở cho mô hình phụ vẫn chưa giải được điểm mù `NONE`.

**Điều phụ thuộc bộ dữ liệu.** Các nhận xét sau đều ở mức 100 lượt mỗi ngày. Trên HI-Small, số vụ khi chấm từng phút gần với chấm cuối ngày, bỏ hình thức thanh toán ít ảnh hưởng đến số vụ và trần theo tài khoản cho kết quả thăm dò khả quan. Trên LI-Small, cả ba nhận xét đó đều không đạt điều kiện đã khóa. Cập nhật bằng đủ nhãn tìm ít vụ hơn mô hình giữ nguyên trên HI-Small và nhiều vụ hơn trên LI-Small, cùng ở ngân sách chính. Giữ kín LI-Small giúp thấy rằng ba trong bảy giả thuyết không đạt và hướng chênh lệch số vụ của một giả thuyết khác đã đảo chiều.

**Điều phụ thuộc số lượt mở.** Trần một lượt mỗi tài khoản trong ngày giúp trên cả hai bộ khi chỉ có 20 hoặc 50 lượt, rồi mất tác dụng từ 200 lượt. Ngược lại, tác hại của việc bỏ hình thức thanh toán trên HI-Small chỉ hiện rõ từ 200 lượt. Đây là quan sát ngoài giả thuyết đã khóa.

**Điều chưa biết.** Kết quả trên hai bộ mô phỏng chưa cho biết hàng đợi sẽ hoạt động ra sao với dữ liệu ngân hàng thật, điều tra viên có dựng được cả vụ sau lượt mở hay mức ngân sách tương đối có giải thích sự đảo chiều khi cập nhật mô hình.

- Giữ XGBoost có lịch sử từng phút làm đối chứng và kiểm tra cách cập nhật nhãn ở nhiều mức ngân sách, đo đồng thời số vụ và số giao dịch `NONE`.
- Phân tích các giao dịch `NONE` bị bỏ sót trước khi thử mô hình phụ khác. Chọn tỷ lệ lượt mở trên tập phát triển rồi xác nhận trên tập giữ kín. Việc này đã làm sau đó, kèm phép thử lại trần theo tài khoản trên HI-Medium. [Báo cáo về nhóm `NONE`](none.md)
- Kiểm chứng trên dữ liệu ngân hàng độc lập có nhãn vụ và đo xem điều tra viên dựng lại được bao nhiêu vụ.
