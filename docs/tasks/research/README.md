# Nghiên cứu: xếp hàng điều tra theo thời gian

**Câu hỏi chính:** khi mỗi ngày chỉ mở được 100 giao dịch, và lúc chấm chỉ biết những gì đã xảy ra trước đó, cách xếp hạng nào giúp tìm ra nhiều vụ rửa tiền khác nhau nhất?

Phiên bản 1 (`v1.0`) trả lời "mô hình nào xếp hạng tốt hơn". Phiên bản này đi tiếp ba chỗ mà v1 chưa làm:

- **Ngân sách điều tra.** AP và F1 không cho biết người điều tra mở 100 giao dịch thì thấy gì. Từ bước 43 trên Elliptic, 700 cảnh báo đầu của E05 (seed 42, 100 mỗi bước) không có giao dịch illicit đã biết nào: 689 chưa có nhãn, 11 hợp pháp.
- **Thời điểm chấm.** IBM AML ở v1 chấm cuối ngày, nên giao dịch lúc 9 giờ được dùng cả thông tin của buổi chiều. Hệ thống chấm ngay khi giao dịch tới không có thông tin đó.
- **Đơn vị điều tra.** Mười giao dịch của cùng một vụ là một phát hiện, không phải mười.

Mọi số, mô hình và kết luận của v1 giữ nguyên.

## Câu hỏi nghiên cứu

| Mã | Câu hỏi |
|---|---|
| R1 | Chấm ngay từng phút mất bao nhiêu phát hiện so với chấm cuối ngày? |
| R2 | Xếp theo giao dịch, tài khoản hay cụm giao dịch thì tìm ra nhiều vụ hơn với cùng số lượt mở? |
| R3 | Dành một phần lượt mở cho mô hình phụ có bù được điểm mù không? |
| R4 | GNN có thêm gì khi so với XGBoost có cùng lịch sử? |
| R5 | Nhãn về trễ và mô hình cũ dần thì nên cập nhật thế nào? |
| R6 | Kết luận có đứng vững trên một bộ dữ liệu chưa từng mở không? |

## Giao thức (khóa trước lượt chạy đầu tiên)

**Vai trò của dữ liệu**

| Dữ liệu | Vai trò |
|---|---|
| Elliptic bước 35–49 | Đã mở ở v1. Chỉ dùng để thăm dò. |
| IBM HI-Small ngày 1–10 | Đã mở ở v1. Dùng để phát triển và chọn phương pháp. |
| **IBM LI-Small** | **Niêm phong.** Không ai tải về, kể cả để xem thử, cho tới khi `configs/research_final.yaml` được commit. Chấm đúng một lần, cho R6. |

**Chia theo thời gian (HI-Small).** Chấm từng ngày `d` từ 6 đến 10. Huấn luyện trên ngày 1 đến `d − 2`, dừng sớm trên ngày `d − 1`. Có năm ngày chấm thay vì hai như v1.

**Xếp hàng.** Trong mỗi ngày, xếp mọi giao dịch theo điểm giảm dần, hòa điểm thì `tx_id` nhỏ đứng trước, lấy `K` giao dịch đầu. `K` chính là 100, các mức 20, 50, 200, 500 để xem độ nhạy. Danh sách của một ngày không dùng thông tin của ngày sau.

**Chỉ số chính:** số vụ khác nhau có ít nhất một giao dịch được mở, cộng qua năm ngày chấm, mỗi vụ đếm một lần, trung bình 5 seed. Một vụ là một khối `BEGIN … END` trong tệp mô tả của IBM.

**Chỉ số đi kèm:** số giao dịch rửa tiền được mở, riêng nhóm `NONE` (không thuộc vụ nào trong tệp mô tả), AP từng ngày. Mã vụ, kiểu vụ và nhãn chỉ dùng để chấm, không bao giờ là đầu vào.

**Khoảng tin cậy.** Bootstrap ghép cặp theo vụ: lấy mẫu lại các vụ có mặt trong năm ngày chấm, 1.000 lần, seed 42, giữ nguyên danh sách đã mở. Khoảng này không đo được biến động giữa các ngày, nên luôn ghi kèm kết quả từng ngày.

**Khi nào gọi là "tốt hơn".** Đủ cả ba điều kiện, nếu không thì ghi "chưa đủ bằng chứng":

1. Số vụ tăng ít nhất 5% so với đối chứng.
2. Cận dưới KTC 95% của hiệu lớn hơn 0.
3. Số giao dịch `NONE` tìm được không giảm quá 5%.

Kết quả âm được báo như kết quả dương. Siêu tham số XGBoost và GNN giữ như v1, trừ khi đề bài của một phần ghi rõ ngân sách tìm tham số trước khi chạy.

**Thí nghiệm R1.** Ba bộ đầu vào, cùng mô hình XGBoost, cùng xếp hàng một lần vào cuối ngày để chỉ khác nhau ở thông tin lúc chấm:

| Tên | Đầu vào |
|---|---|
| `tx` | 42 đặc trưng của riêng giao dịch |
| `minute` | thêm 45 đặc trưng lịch sử, chỉ tính từ các phút trước phút của giao dịch |
| `day_end` | thêm chính 45 đặc trưng đó, tính tới hết ngày |

So `minute − day_end` (cái giá của việc chấm sớm) và `minute − tx` (giá trị của lịch sử).

**Thí nghiệm R2.** Giữ nguyên điểm của `minute`, chỉ đổi cách chọn 100 giao dịch. Sáu cách và các mức trần nằm trong `configs/research.yaml`, mục `policies`. Vì thử nhiều cách, cấu hình được chọn trên ngày 6–8 rồi mới so với đối chứng trên ngày 9–10. Kết luận chỉ dựa trên ngày 9–10.

**Thí nghiệm R3.** 44% giao dịch rửa tiền trong mười ngày đầu là `NONE`, không thuộc vụ nào. Một mô hình phụ chỉ học nhóm này, và nhận 5%, 10% hoặc 20% lượt mở. Mục tiêu ở đây là `NONE`, nên ba điều kiện đảo vai: số `NONE` tìm được tăng ít nhất 5%, cận dưới KTC 95% lớn hơn 0 (bootstrap theo từng giao dịch `NONE`), và số vụ không giảm quá 5%. Tỷ lệ được chọn trên ngày 6–8, kết luận trên ngày 9–10. Kèm theo là phép thử `minute_noformat`: bỏ hình thức thanh toán để xem kết quả có dựa vào dấu vết của bộ sinh dữ liệu không.

**Thí nghiệm R4.** GNN của v1 truyền thông tin trên cả ngày, nên thấy cả giao dịch xảy ra sau. GNN mới chỉ nhận thông tin từ các giao dịch ở phút trước đó, đúng bằng những gì `minute` được biết. So `gnn − minute` và `blend − minute`, trong đó `blend` là trung bình thứ hạng trong ngày của hai mô hình, không có tham số nào để chỉnh. Tám cấu hình được thử một lần trên ngày 1–5 với seed 42, lấy AP cao nhất ở ngày 5, rồi giữ cho mọi ngày và mọi seed.

**Thí nghiệm R5.** Hai câu hỏi tách riêng, đều dùng đầu vào `minute`:

| Tên | Nhãn dùng để huấn luyện khi chấm ngày `d` |
|---|---|
| `delay_1`, `delay_3` | như `minute`, nhưng mọi nhãn về trễ 1 hoặc 3 ngày: học tới ngày `d − 2 − trễ`, dừng sớm ở ngày `d − 1 − trễ` |
| `frozen` | chỉ ngày 1–3, dừng sớm ở ngày 4, không cập nhật nữa |
| `full` | thêm nhãn thật của mọi giao dịch từ ngày 5 tới `d − 1` |
| `reviewed` | thêm ngày 5 tới `d − 1`, nhưng chỉ 100 giao dịch được mở mỗi ngày có nhãn thật, phần còn lại bị coi là hợp pháp |
| `reviewed_random` | như trên, trong đó 95 mở theo điểm và 5 mở ngẫu nhiên |

**Thí nghiệm R6.** Khóa trong `configs/research_final.yaml` sau khi có kết quả R1–R5 và trước khi tải LI-Small. Cả năm ngày 6–10 đều là phép thử, vì không còn gì để chọn. Mọi phép so dùng 100 lượt mở mỗi ngày và 5 seed.

| | Kết luận từ HI-Small | Đứng vững khi trên LI-Small |
|---|---|---|
| G1 | Lịch sử giúp tìm nhiều vụ hơn (`minute − tx`) | đạt cả ba điều kiện "tốt hơn" |
| G2 | Chấm từng phút không mất nhiều so với cuối ngày (`minute − day_end`) | số vụ giảm không quá 5% |
| G3 | Mỗi tài khoản tối đa một giao dịch mỗi ngày thì tìm nhiều vụ hơn xếp theo điểm (`cap`, mức 1) | đạt cả ba điều kiện "tốt hơn" |
| G4 | Dành 5% lượt mở cho mô hình phụ không bù được điểm mù | không đạt ba điều kiện của R3 |
| G5 | GNN, kể cả khi ghép, không tìm nhiều vụ hơn XGBoost (`gnn − minute`, `blend − minute`) | không cặp nào đạt ba điều kiện "tốt hơn" |
| G6 | Cập nhật bằng đủ nhãn không tìm nhiều vụ hơn mô hình để nguyên (`full − frozen`) | không đạt ba điều kiện "tốt hơn" |
| G7 | Kết quả không dựa vào hình thức thanh toán (`minute_noformat − minute`) | số vụ giảm không quá 5% |

G3 không phải cách mà R2 chọn trên ngày 6–8. Cách đó (`cap_memory`, mức 1) không đạt trên ngày 9–10. G3 là cách tìm được nhiều vụ nhất trên cả năm ngày của HI-Small, nên trên HI-Small nó chỉ là quan sát và LI-Small mới là phép thử. Nếu lượt chạy gặp lỗi kỹ thuật thì chỉ sửa lỗi, không đổi cấu hình, và ghi lại trong báo cáo.

**Kết quả R6** (chạy tối 31/12/2026, sau khi khóa; bảng trên giữ nguyên như lúc khóa):

| | Số vụ trên LI-Small | Hiệu [KTC 95%] | Đứng vững |
|---|---:|---|---|
| G1 | 57,6 so với 26,4 | +31,2 [+23,2 đến +39,6] | có |
| G2 | 57,6 so với 62,0 | −4,4 [−11,0 đến +1,6], tức −7,1% | không |
| G3 | 58,6 so với 57,6 | +1,0 [−0,2 đến +2,2], tức +1,7% | không |
| G4 | `NONE`: 7,4 so với 7,6 | −0,2 [−0,6 đến 0,0] | có |
| G5 | `gnn` 51,0 và `blend` 56,0 so với 57,6 | −6,6 [−14,4 đến +1,2] và −1,6 [−7,4 đến +3,4] | có |
| G6 | 56,0 so với 50,2 | +5,8 [+1,2 đến +10,4], tức +11,6% | chỉ theo chữ |
| G7 | 41,4 so với 57,6 | −16,2 [−22,8 đến −10,6], tức −28,1% | không |

G6 đạt điều kiện chỉ vì số `NONE` tìm được giảm từ 10,0 xuống 7,6. Về số vụ, kết quả đảo chiều so với HI-Small, nên không được coi là đã xác nhận.

Lần bấm chạy đầu dừng ở "Unknown stage: final" vì máy Colab còn giữ code cũ. Nó dừng trước khi tải LI-Small. Chỉ sửa lệnh checkout trong notebook, cấu hình không đổi.

Bộ HI-Medium (32 triệu giao dịch) không dùng nữa: không đủ RAM cho cách xử lý hiện tại, và mười ngày của HI-Small đủ cho các câu hỏi trên.

**File điểm.** Mỗi lượt chạy là `data/predictions/research/<tên>.parquet`: `tx_id`, `time_step`, rồi mỗi seed một cột `seed_<số>`, chỉ gồm các ngày chấm, cùng thứ tự với `transactions.parquet`. Mọi phần sau đọc và ghi theo dạng này.

## Các phần và nhánh

Mỗi phần một nhánh, một pull request. Phần sau bắt đầu khi phần nó cần đã merge.

| Đợt | Phần | Nhánh | Người làm | Đề bài | Cần trước |
|---|---|---|---|---|---|
| 1 | Giao thức, mã vụ, thí nghiệm R1 | `research-views` | Claude | (file này) | |
| 1 | Bộ phát lại từng phút | `research-replay` | Codex | [codex-replay.md](codex-replay.md) | |
| 1 | Đo hàng đợi, áp dụng cho Elliptic | `research-queue` | Gemini | [gemini-queue.md](gemini-queue.md) | |
| 2 | Xếp theo tài khoản và cụm (R2) | `research-cases` | Codex | [codex-policies.md](codex-policies.md) | đợt 1 |
| 2 | Trang hàng đợi trên dashboard | `research-dashboard` | Gemini | [gemini-dashboard.md](gemini-dashboard.md) | đo hàng đợi |
| 2 | API nhận giao dịch mới và khôi phục trạng thái | `research-api` | Claude | (file này) | bộ phát lại |
| 3 | Điểm mù và mô hình phụ (R3) | `research-blindspot` | Gemini | [gemini-blindspot.md](gemini-blindspot.md) | R1 |
| 3 | GNN cho đa đồ thị (R4) | `research-gnn` | Codex | [codex-gnn.md](codex-gnn.md) | bộ phát lại |
| 4 | Nhãn trễ và cập nhật mô hình (R5) | `research-delay` | Claude | (file này) | R1 |
| 4 | Màn hình điều tra và phản hồi | `research-casework` | Gemini | [gemini-casework.md](gemini-casework.md) | API, R2 |
| 5 | Mở LI-Small một lần (R6) | `research-final` | Claude | (file này) | R1–R5 |
| 5 | Báo cáo và nghiên cứu đã có | `research-report` | Codex | [codex-report.md](codex-report.md) | phần kết quả chờ R6 |
| 5 | Hình | `research-figures` | Gemini | [gemini-figures.md](gemini-figures.md) | các bảng kết quả |

**Để sau, chỉ làm khi kết quả cho thấy cần:** bộ sinh dữ liệu khác (Tide), đồ thị từng ngân hàng, Elliptic++ và Elliptic2, thử với người dùng thật, tóm tắt bằng AI, Kafka, cơ sở dữ liệu đồ thị, Kubernetes, phân quyền để đưa ra ngoài máy cá nhân.

Kế hoạch này rút từ bản đề xuất 40 đầu việc ngày 30/12/2026. Mười bài trên arXiv mà bản đó dẫn, kể cả ba bài năm 2026, đã được xác nhận là có thật ngày 31/12/2026.

## Quy ước chung

- Code nghiên cứu nằm trong file mới. Chỉ sửa code v1 khi đề bài ghi rõ, và kết quả v1 không được đổi.
- File cấu hình `configs/research.yaml` đã khóa. Muốn đổi thì hỏi Claude, và phải đổi trước khi chạy.
- Không chạy dữ liệu thật hay huấn luyện trên máy người dùng. Chạy trên GitHub Actions hoặc Colab.
- Trên máy người dùng, Windows chặn `xgboost.dll`. Không tìm cách vượt qua.
- Không commit, không push. Claude duyệt, commit và mở pull request.
