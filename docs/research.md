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

## 5. Hạn chế

## 6. Kết luận
