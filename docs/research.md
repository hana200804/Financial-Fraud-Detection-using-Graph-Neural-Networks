# FinGuard · Xếp hàng điều tra theo thời gian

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

![Số vụ theo chính sách và mức trần trong hai ngày xác nhận R2.](figures/research_policies.png)

### R3. Lượt mở dành cho nhóm bị bỏ sót

Tỷ lệ được chọn là 5%. Trong các ngày xác nhận, số `NONE` tăng từ 0,0 lên 0,2 ở mỗi ngày. Qua cả hai ngày, cận dưới KTC của hiệu vẫn là 0. Hai tỷ lệ dành nhiều lượt hơn, 10% và 20%, cùng tìm được 0,4 giao dịch `NONE` trên ngày xác nhận và chạm ít vụ hơn tỷ lệ đã chọn. Trên cả kỳ, kể cả khi giao toàn bộ lượt mở cho mô hình phụ, mô hình chỉ tìm được trung bình 13,4 trong 960 giao dịch `NONE`. [Kết quả theo tỷ lệ](../reports/research_r3_shares.csv) · [So sánh R3](../reports/research_r3_comparisons.csv)

![Hai chỉ số của R3 trên ngày xác nhận. Số vụ giảm khi dành thêm lượt cho mô hình phụ.](figures/research_blindspot.png)

Bỏ hình thức thanh toán làm số vụ giảm 1,2 (−0,8%) ở mức ngân sách chính. KTC trong bảng vẫn cho phép mức giảm lớn hơn ước tính này. AP trung bình giảm từ 0,482 xuống 0,345. Hình thức thanh toán ảnh hưởng rõ hơn đến AP so với số vụ chạm được trong hàng đợi. [So sánh hình thức thanh toán](../reports/research_format_comparisons.csv) · [AP từng ngày](../reports/research_format_daily.csv)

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

Với nhãn trễ một ngày, mức tăng số vụ ở ngân sách chính là 3,3%, dưới ngưỡng của giao thức. Với nhãn trễ ba ngày, tổng số vụ gần mức `minute`, nhưng ngày 6 chỉ tìm được 27,6 vụ so với 49,2. Cập nhật từ nhãn đã xem cho kết quả sát `frozen`. Dành lượt mở ngẫu nhiên làm giảm số vụ tìm được so với chỉ mở theo điểm ở mức ngân sách chính. [So sánh R5](../reports/research_r5_comparisons.csv) · [R5 theo ngày](../reports/research_r5_daily.csv)

`full` tìm ít hơn `frozen` 13,0 vụ ở K = 100. Ở K = 500, `full` tìm thêm 11,2 vụ với KTC 95% từ +3,8 đến +18,6, nhưng mức tăng 4,6% vẫn dưới ngưỡng của giao thức. Giá trị của việc cập nhật trong phép thử này phụ thuộc vào số lượt mở. [So sánh R5](../reports/research_r5_comparisons.csv)

**Vì sao AP có thể tăng trong khi tìm ít vụ hơn?** Ở K = 100, cả `blend` và `full` có AP cao hơn đối chứng và mở nhiều giao dịch thuộc cùng một vụ hơn. Bảng tính số giao dịch rửa tiền có mã vụ chia cho số vụ khác nhau. Cột cuối lấy tổng số vụ đếm riêng từng ngày trừ số vụ khác nhau của cả kỳ, để đếm lượt gặp lại một vụ đã thấy ở ngày trước đó. [R4 theo seed](../reports/research_r4_runs.csv) · [R4 theo ngày](../reports/research_r4_daily.csv) · [R5 theo seed](../reports/research_r5_runs.csv) · [R5 theo ngày](../reports/research_r5_daily.csv)

| Hàng đợi | AP trung bình | Giao dịch có mã vụ trên mỗi vụ | Lượt gặp lại vụ qua các ngày |
| --- | ---: | ---: | ---: |
| `minute` | 0,482 | 3,25 | 101,4 |
| `blend` | 0,514 | 3,56 | 100,6 |
| `frozen` | 0,422 | 2,83 | 99,6 |
| `full` | 0,491 | 3,21 | 98,0 |

Số lượt gặp lại qua các ngày gần như giữ nguyên trong từng cặp. Cách giải thích phù hợp với số liệu là giao dịch được mở tập trung hơn vào một số vụ, làm giảm độ phủ ở ngân sách nhỏ. Đây là diễn giải từ các hàng đợi quan sát được. Phép thử chưa xác định quan hệ nhân quả.

### R6. Kiểm chứng trên LI-Small

Đang chờ kết quả

## 5. Hạn chế

- HI-Small là dữ liệu mô phỏng và đã được xem ở v1. Phân tích dùng mười ngày dữ liệu. Trong khoảng này không quan sát thấy cú sụp như trên Elliptic.
- Bootstrap ghép cặp giữ nguyên các ngày chấm. KTC chỉ phản ánh việc lấy mẫu lại vụ hoặc giao dịch `NONE` trong kỳ đã quan sát. Biến động giữa các ngày cần đọc từ bảng theo ngày.
- Một vụ được tính khi mở được ít nhất một giao dịch của vụ. Chỉ số này chưa đo khả năng điều tra viên dựng lại cả vụ.
- Có nhiều phép so và KTC chưa hiệu chỉnh cho việc so nhiều lần. Các quan sát sau khi xem kết quả HI-Small, như `cap` mức 1, cần được kiểm chứng trên tập giữ kín.
- Phần hàng đợi Elliptic chỉ dùng E05. E02 được loại vì AP theo từng bước khi huấn luyện lại trên máy khác lệch so với kết quả v1. [Ghi chú về hàng đợi Elliptic](tasks/research/gemini-queue.md)

## 6. Kết luận
