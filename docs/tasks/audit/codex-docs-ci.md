# Codex: sửa README, báo cáo và bài kiểm tra bằng dữ liệu thật

**Mục tiêu:** mỗi kết luận trong README và báo cáo có đúng bằng chứng, và bài kiểm tra bằng dữ liệu thật tự chạy khi có thay đổi làm lệch kết quả của E05.

**Thư mục làm việc:** `D:\Financial Fraud Detection using Graph Neural Networks\.worktrees\audit-docs`, nhánh `audit-docs`. Gemini làm song song phần dashboard ở nhánh `audit-dashboard`.

**Chỉ sửa:** `README.md`, `docs/report.md`, `.github/workflows/full-data.yml`.

**Dùng skill:** `engineering-documentation` (viết tài liệu kỹ thuật), `data-validate-data` (đối chiếu số liệu), `ponytail` (thay đổi nhỏ nhất mà đủ), `verification-loop` (kiểm tra trước khi báo xong). Skill nào không có thì chọn skill gần nhất. Bỏ qua bước nào đòi commit, cài công cụ hoặc chạy cả bộ test.

## Đọc trước

`docs/tasks/audit/README.md` (quy ước chung và bảng số), `README.md`, mục 1, 7, 10, 11 của `docs/report.md`, `src/finguard/evaluation/drift.py`, `.github/workflows/full-data.yml`.

## Việc 1. Bằng chứng về PSI (điểm 1)

Hiện README và báo cáo dẫn PSI 1,26 của nhóm đặc trưng tổng hợp (`agg_*`) để nói về E05, trong khi E05 không dùng nhóm này.

1. **`README.md`**, mục "Mô hình có thể hỏng đột ngột mà không có báo trước". Thay câu có số 1,26. Câu mới nói được hai ý: số này tính trên các đặc trưng mà mô hình dùng, và PSI ở bước 43 (0,15) còn thấp hơn bước 41 (0,24), lúc mô hình vẫn tốt. README dành cho nhà tuyển dụng đọc lướt, nên giữ ngắn, từ ngữ đơn giản, vẫn giải thích PSI là gì trong cùng câu. Không làm đoạn đó dài thêm quá một câu. Không đổi phần khác của README.
2. **`docs/report.md` mục 7**, đoạn bắt đầu bằng "PSI so phân phối từng đặc trưng với train". Dẫn số của nhóm cục bộ trước vì E05 dùng nhóm này. Sau đó nói ngắn về nhóm tổng hợp: 1,26 ở cả hai bước, nhưng nhóm này đã ở mức 0,64 đến 1,08 ngay trong các bước train, nên mức cao của nó không phân biệt được lúc nào mô hình hỏng. Giữ các câu còn lại của đoạn.
3. **`docs/report.md` mục 11**, bảng "Đối chiếu số liệu", dòng "PSI 1,26 ở bước 42 và 43". Cập nhật để truy ngược được mọi số PSI mới về `reports/final_drift.csv`.
4. Câu "PSI không báo trước cú sụp này" ở mục 1 vẫn đúng, giữ nguyên.

## Việc 2. Điểm validation hơi lạc quan (điểm 10)

Thêm **một** gạch đầu dòng vào mục 10 của `docs/report.md`, hai đến ba câu, cùng kiểu trình bày với các gạch khác:

- Validation được dùng để chọn ngưỡng và chọn mô hình. XGBoost và các mạng nơ-ron còn dùng nó để dừng huấn luyện, Random Forest và Logistic Regression thì không. Kiểm tra lại điều này trong `configs/baseline.yaml`, `src/finguard/models/baselines.py` và `src/finguard/models/neural.py` trước khi viết.
- Vì vậy điểm validation có phần lạc quan, và mức giảm của E05 từ 0,988 xuống 0,769 không nên đọc hoàn toàn là do dữ liệu thay đổi.
- Không ước lượng phần lạc quan là bao nhiêu, vì chưa đo.

## Việc 3. Bài kiểm tra bằng dữ liệu thật (điểm 3)

`full-data.yml` huấn luyện lại E05, so với số đã công bố, rồi chạy API và dashboard. Danh sách `paths` hiện thiếu code mô hình, code dữ liệu, cấu hình và `pyproject.toml`, nên nâng phiên bản XGBoost hay sửa cách tính đặc trưng thì bài này không chạy.

1. Lần theo từng bước của workflow: script nào được gọi, script đó import gì và đọc file cấu hình nào.
2. Sửa `paths` để mọi file ảnh hưởng tới kết quả của workflow đều khiến nó chạy. Dùng mẫu ngắn (`**`) khi được, đừng liệt kê từng file.
3. Thay đổi chỉ thuộc phần IBM AML (`src/finguard/ibm/**`, `configs/ibm*.yaml`) thì không cần chạy. Nhớ rằng trong `paths` của GitHub Actions, mẫu loại trừ `!` phải đứng sau mẫu bao gồm.
4. Không đổi các bước chạy, không đổi `tests.yml`.

## Kiểm tra trước khi báo xong

Dùng `D:\Financial Fraud Detection using Graph Neural Networks\.venv\Scripts\python.exe`, thêm `PYTHONIOENCODING=utf-8` khi in tiếng Việt.

- Tính lại từng con số mới từ CSV trong `reports/`, chú ý chữ số làm tròn cuối. Số trong đề bài khác số bạn tính thì dừng lại và hỏi.
- `git grep -n "1,26" README.md docs/report.md` chỉ còn chỗ nói rõ là nhóm tổng hợp.
- Đọc `full-data.yml` bằng `yaml.safe_load` không lỗi. Lập bảng: từng file mà workflow dùng và mẫu nào trong `paths` khớp với nó. Kiểm tra thêm hai file IBM AML không khớp.
- Mọi link trong hai file Markdown vẫn trỏ tới file có thật.
- `git diff --stat` chỉ có ba file được phép sửa.

## Khi báo xong

Không commit, không push. Báo bằng tiếng Việt có dấu: skill đã dùng, câu cũ và câu mới của từng chỗ sửa, bảng đối chiếu số liệu, bảng file và mẫu của `paths`, điểm chưa chắc.
