# Nghiên cứu: vì sao giao dịch rửa tiền ngoài các vụ bị bỏ sót?

**Câu hỏi chính:** khoảng một phần ba đến hai phần ba giao dịch rửa tiền không thuộc vụ nào trong tệp mô tả (gọi là `NONE`), và mọi mô hình của dự án gần như bỏ sót hết. Vì mô hình kém, vì thiếu thông tin, hay vì không thể tìm được?

Phần này nối tiếp [nghiên cứu xếp hàng điều tra](../research/README.md). Mọi quy ước về chia ngày, xếp hàng, file điểm và khoảng tin cậy giữ nguyên. Số liệu đã công bố không đổi.

## Nhóm `NONE` là gì

Theo [bài gốc của bộ dữ liệu](https://arxiv.org/html/2306.16424v3) (mục 3.3, 3.4 và phụ lục, Bảng 8), đây là bước cuối của rửa tiền: tiền bẩn được tiêu dưới vỏ bọc bình thường, như trả lương hoặc mua hàng. Nhãn rửa tiền đi theo dòng tiền, nên một khoản trả lương bằng tiền bẩn cũng mang nhãn này.

## Những gì đã thấy khi thăm dò

Ngày 01/01/2027, Claude chạy thử trên HI-Small, seed 42, trước khi viết giao thức này. HI-Small đã mở từ v1 nên đây là bộ phát triển. Các số dưới đây tính trên ngày 6–10, có 960 giao dịch `NONE`.

- **Có hai loại khác hẳn nhau.** 304 giao dịch nằm trong 15 tài khoản chi trả khổng lồ (trên 1.000 khoản mỗi tài khoản). 528 giao dịch là một khoản ACH một lần: người gửi chưa từng trả cho người nhận này và chưa từng trả đúng số tiền này.
- **Loại thứ nhất giống xổ số.** Tỷ lệ bị gắn nhãn gần như bằng nhau ở cả 15 tài khoản, khoảng 0,14%. Mô hình học riêng cho nhóm này có AUC 0,47, còn học trên nhãn xáo trộn được 0,50.
- **Loại thứ hai thiếu thông tin.** Thêm trí nhớ dài hơn 72 giờ và chủ tài khoản, mô hình phụ tìm được 34 thay vì 16 giao dịch `NONE` ở 100 lượt mỗi ngày, và 336 thay vì 111 ở 1.000 lượt.
- **Lần theo các vụ đã biết không giúp nhiều.** Chỉ khoảng 2% giao dịch `NONE` có người gửi từng nhận tiền bẩn trước đó.

Đây là một seed và một bộ dữ liệu. Phần dưới làm lại cho đúng cách, rồi kiểm tra trên một bộ chưa ai mở.

## Câu hỏi

| Mã | Câu hỏi |
|---|---|
| N1 | Nhóm `NONE` gồm những loại nào? |
| N2 | Loại nào không thể tìm được, dù mô hình tốt đến đâu? |
| N3 | Dấu vết tiền bẩn trước đó có tố cáo giao dịch này không? |
| N4 | Trí nhớ dài và chủ tài khoản giúp tìm thêm bao nhiêu? |
| N5 | Với thông tin mới, dành một phần lượt mở cho mô hình phụ có đáng không? |
| N6 | Kết luận có đứng vững trên một bộ chưa ai mở không? |
| N7 | Mạng đồ thị (GNN) có tìm thêm được `NONE` so với XGBoost không? (thêm sau N6) |

## Giao thức

**Vai trò của dữ liệu**

| Dữ liệu | Vai trò |
|---|---|
| IBM HI-Small, ngày 1–10 | Phát triển. N1–N5. |
| IBM LI-Small | Đã dùng hết ở R6. Không dùng để chọn hay xác nhận gì nữa. |
| **IBM HI-Medium** | **Niêm phong.** Không ai tải về, kể cả để xem thử, cho tới khi `configs/none_final.yaml` được commit. Chấm đúng một lần, cho N6. |

**Loại giao dịch.** Mỗi giao dịch thuộc đúng một loại, chỉ dựa trên những gì biết ở phút chấm, không dựa vào nhãn:

| Loại | Điều kiện, xét theo thứ tự |
|---|---|
| `big_payer` | Người gửi đã trả hơn 1.000 khoản kể từ ngày 1 (`src_out_n > big_payer`) |
| `one_off` | Hình thức ACH, người gửi chưa từng trả cho người nhận này (`pair_n = 0`) và chưa từng trả đúng số tiền này (`src_same_n = 0`) |
| `other` | Còn lại |

**Hai khối đặc trưng mới.** Giống `minute`, chỉ dùng các giao dịch ở phút trước phút chấm.

- `lifetime`: lịch sử của tài khoản từ ngày 1, không giới hạn 72 giờ.
- `owner`: chủ tài khoản, từ tệp `HI-Small_accounts.csv`. Chủ được nhận ra trên mọi ngân hàng. Một ngân hàng thật chỉ biết chủ các tài khoản của mình, nên đây là tình huống thuận lợi.

**Các lượt chạy.** Năm seed, cùng XGBoost và cách chia ngày như `minute`:

| Lượt | Học từ | Đầu vào |
|---|---|---|
| `minute`, `none` | mọi nhãn; chỉ `NONE` | như cũ |
| `minute_life`, `none_life` | như trên | thêm `lifetime` |
| `minute_owner`, `none_owner` | như trên | thêm `owner` |
| `minute_both`, `none_both` | như trên | thêm cả hai |

**N2, mức trần.** Mô hình `ceiling` cố ý học và chấm trên cùng những ngày 6–10 (chia 5 phần ngẫu nhiên), nên nó biết nhiều hơn mô hình thật. Nếu cả nó cũng không tìm được thì lỗi nằm ở thông tin. Mô hình `within` học riêng trong từng loại, đặt cạnh chính nó học trên nhãn xáo trộn.

**N4.** Số giao dịch `NONE` tìm được, theo từng loại, ở mọi `K`. Khoảng tin cậy lấy mẫu lại theo giao dịch `NONE`. Một lượt được gọi là tốt hơn khi số `NONE` tăng ít nhất 5% và cận dưới KTC 95% lớn hơn 0. Mô hình phụ không có nhiệm vụ tìm vụ, nên số vụ chỉ báo kèm.

**N5.** Đúng quy tắc của R3: chọn tỷ lệ trên ngày 6–8, kết luận trên ngày 9–10, số `NONE` tăng ít nhất 5%, cận dưới KTC 95% lớn hơn 0, số vụ giảm không quá 5%.

**Câu hỏi thêm sau khi chạy.** Tám lượt trên cho thấy `minute_life` tìm được nhiều vụ hơn `minute`, điều mà giao thức không hỏi. Phép so này được thêm vào `configs/none.yaml` (mục `attempts`) sau khi đã thấy số, nên trên HI-Small nó chỉ là thăm dò.

**N6.** Khóa trong `configs/none_final.yaml` sau khi có N1–N5 và trước khi tải HI-Medium. Cả năm ngày 6–10 đều là phép thử, năm seed như trước.

HI-Medium có 32 triệu giao dịch trong 16 ngày theo bài gốc, tức mỗi ngày nhiều gấp khoảng 4 lần HI-Small. Vì vậy 100 lượt mở mỗi ngày trên HI-Medium gần với 20 đến 25 lượt trên HI-Small, và 500 lượt thì gần với 100. Mức `K` của từng giả thuyết được chọn theo đó.

| | Kết luận từ HI-Small | Số trên HI-Small | Đứng vững khi trên HI-Medium |
|---|---|---|---|
| M1 | Khoản `NONE` của người trả lớn là xổ số | AUC 0,488, cả 304 khoản đều có bản sao hợp lệ | AUC của `within` trong khoảng 0,45–0,55 **và** ít nhất 90% có bản sao hợp lệ |
| M2 | Thiếu thông tin, không phải mô hình học chưa tới | mô hình trần `none_both` có AP 0,055 | AP của mô hình trần `none_both` dưới 0,10 |
| M3 | Trí nhớ dài giúp mô hình phụ tìm thêm `NONE` (`none_life − none`) | 35,2 so với 13,4 | đạt quy tắc N4 ở K = 100 |
| M4 | Thêm cả chủ tài khoản cũng vậy (`none_both − none`) | 35,2 so với 13,4 | đạt quy tắc N4 ở K = 100 |
| M5 | Dành 5% lượt mở cho `none_both` tìm thêm `NONE` mà không mất quá 5% số vụ | ngày 9–10: `NONE` 1,2 so với 0, số vụ 74,0 so với 76,0 | đạt quy tắc N5 ở K = 100, trên cả năm ngày |
| M6 | Trí nhớ dài giúp mô hình chính tìm thêm vụ khi có đủ lượt mở (`minute_life − minute`) | K = 100: 168,8 so với 147,6 | số vụ tăng ít nhất 5% và cận dưới KTC 95% lớn hơn 0 ở K = 500 |
| M7 | Khi ít lượt mở, mỗi tài khoản tối đa một giao dịch mỗi ngày thì tìm nhiều vụ hơn (`cap`, mức 1) | tăng 20%, 24% và 18% ở K = 20, 50, 100 | số vụ tăng ít nhất 5% và cận dưới KTC 95% lớn hơn 0 ở cả K = 20, 50 và 100 |

- M6 và M7 chỉ xét số vụ. Điều kiện thứ ba của R (`NONE` không giảm quá 5%) bỏ đi vì mô hình chính tìm được gần như không khoản `NONE` nào, và 0,2 giảm còn 0 đã đủ làm nó trượt. Số `NONE` vẫn được báo kèm.
- M6 được báo thêm ở K = 100 và theo cách chỉ đếm vụ bắt đầu từ ngày 6. Trên HI-Small ở K = 20, `minute_life` tìm ít vụ hơn `minute` (50,2 so với 56,6), nên M6 không đòi hỏi gì ở mức thấp.
- M7 là phép thử lại của một quan sát trên LI-Small: trần theo tài khoản đạt ở 20 và 50 lượt, không đạt ở 100.
- Kiểm định chi bình phương trên 15 người trả lớn của HI-Small cho p = 0,036, tức tỷ lệ giữa họ có thể không bằng nhau tuyệt đối. M1 vì vậy hỏi điều có ích hơn: có mô hình nào tách được hay không.
- Nếu lượt chạy gặp lỗi kỹ thuật thì chỉ sửa lỗi, không đổi cấu hình, và ghi lại trong báo cáo.

**Kết quả N6** (thêm ngày 02/01/2027, sau lượt chạy duy nhất trên HI-Medium; bảng giả thuyết phía trên giữ nguyên). Ngày 6–10 có 9,24 triệu giao dịch, trong đó 3.888 khoản `NONE` và 1.431 vụ. M3–M7 là trung bình năm seed. M1 và M2 chỉ dùng một seed (42), chia 5 phần.

| | Số trên HI-Medium | Đứng vững |
|---|---|---|
| M1 | AUC 0,502 (nhãn xáo trộn 0,499 và 0,494). Cả 1.307 khoản có bản sao hợp lệ | có |
| M2 | AP của mô hình trần `none_both` là 0,048 (chỉ học từ ngày trước: 0,045) | có |
| M3 | 31,0 so với 17,0, hiệu +14,0 [+6,2 đến +21,4] | có |
| M4 | 29,2 so với 17,0, hiệu +12,2 [+4,2 đến +20,4] | có |
| M5 | `NONE` 1,8 so với 0,2, hiệu +1,6 [+0,6 đến +3,0]. Số vụ 260,4 so với 270,8, tức −3,8% | có |
| M6 | K = 500: 892,0 so với 828,6 vụ, hiệu +63,4 [+38,6 đến +86,0], tức +7,7%. `NONE`: 0,8 so với 1,4 | có |
| M7 | K = 20: 80,2 so với 71,0, +13,0% [+3,2 đến +15,6]. K = 50: 181,2 so với 163,0, +11,2% [+9,2 đến +27,8]. K = 100: 333,8 so với 270,8, +23,3% [+48,2 đến +78,2]. `NONE`: 0,2 so với 0,2 ở cả ba mức | có |

Khoảng trong ngoặc vuông là KTC 95% của hiệu, tính bằng số giao dịch `NONE` hoặc số vụ.

Ba điều cần đọc kèm:

- **M5 đạt quy tắc nhưng lợi ích rất nhỏ:** thêm 1,6 khoản `NONE` trên tổng 3.888, đổi lấy khoảng 10 vụ bị mất.
- **M6 yếu hơn khi chỉ đếm vụ mới.** Với các vụ bắt đầu từ ngày 6, K = 500 tăng 4,7% [+2,0 đến +40,2 vụ], tức dưới mức 5%. Ở K = 100, mức tăng chung là 7,2% nhưng cận dưới là −0,8. Ở K = 20, 50 và 100, `minute_life` còn mở được **ít** vụ hơn ngay trong ngày vụ bắt đầu. Cột `better` trong `none_final_attempts.csv` là `False` vì nó tính cả điều kiện `NONE` mà M6 đã bỏ từ trước.
- **Dấu vết tiền bẩn (N3) đổi hẳn số:** 22,9% khoản `NONE` có người gửi từng nhận tiền bẩn, so với 2,0% trên HI-Small. N3 không có giả thuyết khóa trước. Sau khi thấy số này, dấu vết được đếm lại theo từng loại (`trail_by_kind`, các file `*_trail_kinds.csv`). Gần hết phần tăng nằm ở các tài khoản trả lớn: chúng nhận tiền bẩn một lần là mọi khoản trả sau đó đều "có dấu vết", sạch hay bẩn như nhau (62,4% và 61,8%). Với khoản ACH một lần, hai bộ gần như trùng nhau (3,2% và 3,7%).

**Thêm sau lượt soát thứ hai (02/01/2027).** Không giả thuyết nào đổi kết quả.

- `minute_life` chạm trần 1.000 cây mà chưa tự dừng ở 20 trong 25 lần học trên HI-Medium, còn `minute` là 3 trong 25. M6 vì vậy so hai mô hình có thể chưa học xong như nhau (`none_final_trees.csv`, lấy từ log).
- Mô hình trần của M2 luôn dùng 200 cây, còn mô hình chỉ học từ ngày trước tự dừng. Phần chênh giữa hai bên không chỉ do nhãn cùng kỳ.
- Cách tính khoảng tin cậy từng cộng số lẻ nên biến cận dưới 0 thành một số dương rất nhỏ. Sau khi sửa, một ô đạt/không đạt đổi từ đạt sang không đạt: `none_both` so với `none`, nhóm `other`, K = 200 trên HI-Small. Ô này không thuộc M1–M7.

Lượt chạy mất khoảng 4,6 giờ trên Colab T4 High-RAM, đỉnh RAM 28,7 GB, không gặp lỗi kỹ thuật, cấu hình đúng bản khóa ở commit `9c14087`. HI-Medium từ nay đã dùng hết.

## N7: thử mạng đồ thị cho nhóm `NONE`

Thêm ngày 02/01/2027, sau khi N1–N6 đã xong. N2 kết luận rằng mô hình bỏ sót `NONE` chủ yếu vì thiếu thông tin, nhưng mới thử XGBoost. Một loại mô hình khác có thể nhìn ra điều XGBoost không thấy. Phần này và `configs/none_gnn.yaml` được commit **trước** lượt chạy GNN đầu tiên trên `NONE`.

**Mô hình.** Dùng lại GNN của R4 (`src/finguard/replay/event_gnn.py`). Với mỗi giao dịch, nó đọc 8 giao dịch gần nhất trong bốn danh sách (người gửi trả và nhận, người nhận trả và nhận), rồi đọc tiếp các giao dịch trước của những giao dịch đó. Mọi giao dịch được đọc đều ở phút nhỏ hơn hẳn. Giao dịch thuộc vụ vẫn nằm trong đồ thị vì ngân hàng nhìn thấy chúng, nhưng không được dùng làm ví dụ để học hay để dừng sớm, và nhãn không bao giờ là đầu vào.

| Lượt | Cột của mỗi giao dịch | Đồ thị nhớ | Đối thủ cùng thông tin |
|---|---|---|---|
| `none_gnn` | `tx` | 72 giờ | `none` |
| `none_gnn_both` | `tx`, `minute`, `lifetime`, `owner` | từ ngày 1 | `none_both` |
| `none_blend` | trung bình thứ hạng trong ngày của `none_gnn_both` và `none_both` | | `none_both` |

- Cột ngoài `tx` có giá trị rất lớn nên được đưa qua `asinh`, rồi trừ trung bình và chia độ lệch chuẩn của ngày 1–4 (`amount_fit`). XGBoost không cần bước này.
- Cách chia ngày, năm seed, hàng đợi và cách đếm giữ như các lượt khác. Dừng sớm theo AP của `NONE` so với giao dịch hợp pháp ở ngày `d − 1`.
- **Chọn cấu hình** cho từng lượt trên ngày 1–5, seed 42: `hidden` 32 hoặc 64, mỗi khoản `NONE` đi với 100 hoặc 500 khoản hợp pháp. `lr` giữ 0,001, mức tốt nhất ở R4 khi có nhiều khoản hợp pháp. XGBoost giữ tham số từ v1, không được chỉnh riêng cho `NONE`, nên GNN có chút lợi thế ở bước này.
- `none` và `none_both` phải học lại vì file điểm cũ không được lưu. Số đếm phải khớp `reports/none_runs.csv`.

**Điều kiện, chốt trước khi chạy.** K = 100, trung bình năm seed, quy tắc N4 (số `NONE` tăng ít nhất 5% **và** cận dưới KTC 95% lớn hơn 0). Các mức `K` khác được báo kèm.

| | Câu hỏi | Đạt khi |
|---|---|---|
| G1 | Cùng thông tin 72 giờ, đồ thị có hơn không? | `none_gnn − none` đạt quy tắc N4 |
| **G2** | Có đủ thông tin, đồ thị có thêm được gì không? (câu hỏi chính) | `none_gnn_both − none_both` đạt quy tắc N4 |
| G3 | Ghép hai mô hình có hơn XGBoost không? | `none_blend − none_both` đạt quy tắc N4 |
| G4 | Nhóm trả nhiều có còn là xổ số với GNN không? | AUC của `none_gnn_both` trong `big_payer`, tính từng ngày rồi lấy trung bình, nằm trong 0,45–0,55 |

**Cách đọc, cũng chốt trước:**

- G2 và G3 đều trượt: đổi sang loại mô hình này không gỡ được điểm mù, và kết luận của N2 chắc hơn. Khoảng tin cậy chứa 0 chỉ có nghĩa là chưa thấy khác, không có nghĩa là bằng nhau.
- G2 hoặc G3 đạt: mô hình cũng là một phần nguyên nhân. Phải sửa lại kết luận trong `docs/none.md` và README.
- G1 đạt còn G2 trượt: đồ thị thay được phần trí nhớ làm bằng tay, nhưng không thêm gì khi đã có phần đó.
- Kết quả nào cũng chỉ là **thăm dò trên HI-Small**. HI-Medium và LI-Small đã dùng hết, và phần này không mở thêm bộ nào.
- Gặp lỗi kỹ thuật thì chỉ sửa lỗi, không đổi cấu hình, và ghi lại.

**File.** `scripts/none_gnn.py --run <lượt>` ghi `data/predictions/research/<lượt>.parquet` (`tx_id`, `time_step`, `seed_<seed>`, như mọi lượt khác) và `reports/<lượt>_pilot.csv`. `scripts/none_gnn_evaluate.py` đọc bốn file điểm `none`, `none_both`, `none_gnn`, `none_gnn_both`, tự tính `none_blend`, rồi ghi:

| File | Nội dung |
|---|---|
| `reports/none_gnn_runs.csv` | như `none_runs.csv`, cho năm lượt, thêm `auc_one_off`, `auc_big_payer`, `auc_other` ở các dòng `period = all` |
| `reports/none_gnn_comparisons.csv` | như `none_comparisons.csv`, cho ba cặp |

**Kết quả N7** (thêm ngày 02/01/2027, sau lượt chạy; các điều kiện phía trên giữ nguyên). HI-Small, ngày 6–10, 960 khoản `NONE`, K = 100, trung bình năm seed.

| | Số trên HI-Small | Đạt |
|---|---|---|
| G1 | 12,8 so với 13,4, hiệu −0,6 [−6,4 đến +5,6] | không |
| **G2** | 35,0 so với 35,2, hiệu −0,2 [−10,0 đến +9,4] | không |
| G3 | 34,4 so với 35,2, hiệu −0,8 [−6,8 đến +5,8] | không |
| G4 | AUC 0,501 trong nhóm trả nhiều | có |

- **Đọc theo quy tắc đã chốt:** G2 và G3 đều trượt, nên đổi sang loại mô hình này không gỡ được điểm mù, và kết luận của N2 chắc hơn. Khoảng tin cậy của G2 còn rộng, từ −28% đến +27% so với XGBoost, nên đây là "chưa thấy khác", không phải "bằng nhau".
- **Các mức `K` khác:** không phép so nào đạt. Ở K = 20, `none_gnn_both` còn kém `none_both`: 4,6 so với 8,6, hiệu −4,0 [−7,4 đến −0,8].
- **Cấu hình được chọn:** `none_gnn` dùng `hidden` 32 và 500 khoản hợp pháp cho mỗi khoản `NONE`, `none_gnn_both` dùng 64 và 100.
- **Kiểm tra:** `none` và `none_both` học lại cho đúng mọi số trong `reports/none_runs.csv`. Số tìm được và hiệu được đếm lại bằng một đoạn code riêng, không dùng code chấm của dự án, và khớp hoàn toàn. Khoảng tin cậy tính lại với cách lấy mẫu khác cho cùng kết luận.

**Thêm sau lượt soát chéo của Codex và Gemini (đợt 8).** Không số nào trong `reports/` và không kết luận G1–G4 nào đổi. Các câu dưới đây giới hạn lại cách đọc.

- **"Cùng thông tin 72 giờ" ở G1 chưa chính xác.** Mốc 72 giờ của GNN tính cho từng bước đọc, nên hai bước có thể nhìn xa tới 144 giờ. XGBoost chỉ nhìn 72 giờ từ giao dịch đang chấm.
- **"Kết luận của N2 chắc hơn" là cách đọc chốt trước, nhưng bằng chứng yếu hơn câu đó.** Khoảng của G2 vẫn chứa mức tăng 27%. Báo cáo vì vậy chỉ viết là phù hợp với N2.
- **Khoảng tin cậy giữ nguyên năm ngày và năm seed.** Lấy mẫu lại cả hai từ 25 ô ngày × seed trong `none_gnn_runs.csv` (liệt kê mọi mẫu có hoàn lại), G2 thành [−13,0 đến +14,4]. Ở K = 20, hiệu của `none_gnn_both` thành [−10,8 đến +1,2], nên phần kém hơn ở mức này không chắc.
- **Hai bản GNN khác nhau nhiều thứ cùng lúc:** các cột `minute`, `lifetime`, `owner`, độ dài trí nhớ, `hidden` và tỷ lệ mẫu hợp pháp. Mức tăng từ 12,8 lên 35,0 không quy được cho riêng phần nào.
- **Bước chọn cấu hình khá nhiễu, nhất là với `none_gnn`.** Theo log, học lại cấu hình được chọn với cùng seed 42 và cùng ngày 5 để dừng sớm cho AP 0,0114 thay vì 0,0146 (`none_gnn`) và 0,0441 thay vì 0,0477 (`none_gnn_both`). Hai cấu hình đứng đầu chênh 0,0003 ở `none_gnn`, nhỏ hơn mức lệch này, và 0,0059 ở `none_gnn_both`, lớn hơn mức lệch này. Trên CPU với dữ liệu giả, hai lần chạy khớp nhau tuyệt đối, nên phần lệch nhiều khả năng đến từ GPU. Lần sau nên chọn bằng trung bình vài seed.
- **Không tìm thấy lỗi làm GNN yếu đi hoặc rò rỉ tương lai.** Phần tìm giao dịch gần nhất khớp từng ô với một bản viết riêng bằng vòng lặp, và không lượt học nào chạm trần 60 vòng.
- **Đã sửa trong code:** chạy tiếp sau khi bị ngắt sẽ từ chối điểm của cấu hình khác, script chấm từ chối file thiếu seed, và test bắt thêm 12 kiểu lỗi mà trước đây lọt qua.

Hai lượt GNN chạy song song khoảng 2 giờ trên Colab T4 High-RAM, không gặp lỗi kỹ thuật, cấu hình đúng bản khóa ở commit `731c2bc`.

## Hợp đồng dữ liệu

`scripts/none_prepare.py` chạy sau `replay_prepare.py` và ghi ba file vào `replay.processed_dir`. Cả ba có `tx_id`, `time_step` ở đầu, cùng dòng và cùng thứ tự với `transactions.parquet`.

**`extra.parquet`** (để phân tích, không phải đầu vào của mô hình): `amount_paid` (float64), `payment_format`, `from_kind`, `to_kind` (chuỗi), `from_owner`, `to_owner` (int64).

**`lifetime.parquet`** (float32). "Trước đó" là ở phút nhỏ hơn hẳn. Giao dịch tự chuyển (`src == dst`) chỉ được đếm trong các cột `self`.

| Cột | Nghĩa |
|---|---|
| `amount_rel` | `amount_paid` chia cho trung vị của đồng tiền đó trong `amount_fit` (ngày 1–4). Đồng tiền không có trong các ngày đó thì chia cho trung vị chung. |
| `src_out_n`, `src_in_n`, `dst_out_n`, `dst_in_n` | số khoản người gửi (người nhận) đã trả hoặc đã nhận trước đó |
| `src_out_sum`, `src_in_sum`, `dst_out_sum`, `dst_in_sum` | tổng `amount_rel` của các khoản ấy |
| `src_net` | `src_in_sum − src_out_sum` |
| `src_self_n`, `src_self_sum`, `dst_self_n` | số khoản và tổng `amount_rel` tự chuyển |
| `pair_n` | số khoản `src` đã trả cho `dst` |
| `pair_same_n` | như trên, cùng `amount_paid` và cùng hình thức |
| `src_same_n` | số khoản `src` đã trả đúng `amount_paid` này, cho bất kỳ ai |
| `src_out_ach_n`, `dst_in_ach_n` | số khoản ACH người gửi đã trả, người nhận đã nhận |
| `since_src_out`, `since_src_in` | số phút từ khoản trả (nhận) gần nhất của người gửi. Chưa có thì 14.400. |
| `ratio_last_out`, `ratio_last_in` | `amount_rel` chia cho `amount_rel` của khoản gần nhất đó. Chưa có, hoặc khoản đó bằng 0, thì −1. Nhiều khoản cùng phút thì lấy `tx_id` lớn nhất. |

**`owner.parquet`** (float32):

| Cột | Nghĩa |
|---|---|
| `from_kind`, `to_kind` | loại chủ, mã 0–5 theo thứ tự `Corporation`, `Country`, `Direct`, `Individual`, `Partnership`, `Sole Proprietorship` |
| `from_owner_accounts`, `to_owner_accounts` | số tài khoản của chủ **đã xuất hiện trước đó**, không lấy tổng trong tệp vì tệp có thể chứa tài khoản mở sau |
| `same_owner` | hai bên cùng chủ |
| `owner_out_n`, `owner_in_n` | số khoản mọi tài khoản của chủ bên gửi đã trả, đã nhận trước đó, bỏ các khoản tự chuyển |

## Các phần và nhánh

| Đợt | Phần | Nhánh | Người làm | Đề bài |
|---|---|---|---|---|
| 1 | Giao thức | `none-plan` | Claude | (file này) |
| 2 | Hai khối đặc trưng và các lượt chạy mới | `none-features` | Codex | [codex-features.md](codex-features.md) |
| 2 | Giải phẫu nhóm `NONE` (N1, N3, bản sao) | `none-anatomy` | Gemini | [gemini-anatomy.md](gemini-anatomy.md) |
| 2 | Mức trần, so sánh, chia lượt mở (N2, N4, N5) | `none-evaluate` | Claude | (file này) |
| 3 | Chạy trên Colab, khóa và mở HI-Medium (N6) | `none-final` | Claude | (file này) |
| 4 | Hình | `none-figures` | Gemini | [gemini-figures.md](gemini-figures.md) |
| 4 | Báo cáo | `none-report` | Codex | [codex-report.md](codex-report.md) |
| 5 | Rà soát cả nghiên cứu | `none-report` | Gemini | [gemini-review.md](gemini-review.md) |
| 6 | Soát lại code của Gemini và Claude | `none-review` | Codex | [codex-review-2.md](codex-review-2.md) |
| 6 | Soát lại đặc trưng, test và kết luận | `none-review` | Gemini | [gemini-review-2.md](gemini-review-2.md) |
| 6 | Soát phần thống kê và sửa các điểm tìm được | `none-fixes` | Claude | (file này) |
| 7 | Giao thức N7, chạy trên Colab, báo cáo | `none-gnn-plan`, `none-gnn`, `none-gnn-report` | Claude | (file này) |
| 7 | GNN học riêng `NONE` | `none-gnn-train` | Codex | [codex-gnn.md](codex-gnn.md) |
| 7 | Chấm, so sánh và hình cho N7 | `none-gnn-evaluate` | Gemini | [gemini-gnn.md](gemini-gnn.md) |
| 8 | Soát phần chấm, hình và báo cáo N7 | `none-gnn-review` | Codex | [codex-gnn-review.md](codex-gnn-review.md) |
| 8 | Soát phần học GNN | `none-gnn-review` | Gemini | [gemini-gnn-review.md](gemini-gnn-review.md) |

Ba phần của đợt 2 chạy song song vì chỉ nói chuyện với nhau qua hợp đồng dữ liệu ở trên.

## Quy ước chung

- Không sửa `configs/none.yaml`, `configs/none_gnn.yaml` và `configs/research.yaml`. Muốn đổi thì hỏi Claude, trước khi chạy.
- Không chạy dữ liệu thật hay huấn luyện trên máy người dùng. Claude chạy trên Colab hoặc GitHub Actions.
- Windows chặn `xgboost.dll` trên máy này. Không tìm cách vượt qua.
- Không tải HI-Medium, không tải LI-Small.
- Commit trên nhánh của mình, không push. Claude duyệt, push và mở pull request.
