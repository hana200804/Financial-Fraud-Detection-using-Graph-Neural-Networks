# Tuần 8 — Báo cáo, README và hình

[Đề bài](codex-report.md) giao cho Codex. Sản phẩm: [báo cáo kỹ thuật](../../report.md), [README](../../../README.md), bốn hình dựng từ CSV bằng `scripts/make_figures.py`.

## Kết quả nghiệm thu (30/12/2026)

- Claude đối chiếu 264 con số trong bảng kết quả của báo cáo và README với `reports/final_test_summary.csv`: không số nào sai.
- Các hiệu số và khoảng tin cậy của mô hình kết hợp, AP ở bước 42 và 43, số giao dịch bắt được trước và sau bước 43 được tính lại từ CSV và khớp.
- Đã xem từng hình. Claude đổi mã thí nghiệm thành tên mô hình trên hình, bổ sung số vào hai phát hiện đầu của README và thêm phần đối chiếu với Weber et al.

Phần chạy lại toàn bộ từ đầu trên một máy mới được làm sau đó: [kết quả](../reproduce/README.md).
