# Tuần 7 — Dashboard phát lại giao dịch

Gemini làm qua hai vòng: [vòng 1](gemini-dashboard.md) dựng ba trang theo hợp đồng API, [vòng 2](gemini-dashboard-v2.md) sửa sau khi xem với kết quả thật.

## Kết quả nghiệm thu (30/12/2026)

Claude mở dashboard với dữ liệu thật của tập test trên máy Windows, API chạy bằng `uvicorn`.

- Trang Phát lại chạy tự động từ bước 35 đến 49. Cảnh báo "mô hình không còn đáng tin" không xuất hiện đến bước 42 và có mặt từ sau bước 43, kèm số giao dịch bắt được của từng bước.
- Trang Đánh giá hiện tên mô hình thay cho mã thí nghiệm, 13 phép so sánh theo từng giai đoạn.
- Trang Drift tính số từ API. AP trung bình giảm từ 0,902 xuống 0,091, PSI gần như không đổi (1,296 và 1,295). Số này của seed 42 đang phục vụ, nên lệch nhẹ so với trung bình 5 seed trong notebook 05.
- 13 test của dashboard pass. GitHub Actions chạy API và dashboard cùng nhau bằng Docker Compose với dữ liệu mẫu.

Chưa kiểm tra: Docker Compose với dữ liệu thật.
