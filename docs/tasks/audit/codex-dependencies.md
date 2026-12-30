# Codex: ghim phiên bản thư viện và thêm giấy phép (điểm 4 và 12)

**Mục tiêu:** vài tháng nữa cài lại vẫn ra đúng bộ thư viện đã chạy tốt, trên GitHub Actions, trong Docker và trên máy Windows.

**Thư mục làm việc:** `D:\Financial Fraud Detection using Graph Neural Networks\.worktrees\audit-deps`, nhánh `audit-deps`. Gemini làm song song phần dọn code ở nhánh `audit-cleanup`.

**Chỉ sửa hoặc tạo:** `constraints.txt` (mới), `LICENSE` (mới), `Dockerfile`, `dashboard/Dockerfile`, `compose.yaml`, `.dockerignore`, `.github/workflows/tests.yml`, `.github/workflows/full-data.yml`, `README.md`, `dashboard/README.md`.

**Không sửa:** `pyproject.toml` (các khoảng phiên bản ở đó giữ nguyên), `colab/`, `src/`, `scripts/`, `tests/`.

**Dùng skill:** `ponytail` (thay đổi nhỏ nhất mà đủ), `engineering-deploy-checklist` (Docker và CI), `verification-loop` (kiểm tra trước khi báo xong). Skill nào không có thì chọn skill gần nhất. Bỏ qua bước nào đòi commit, cài công cụ hoặc chạy cả bộ test.

## Việc 1. `constraints.txt` (điểm 4)

File này ghi phiên bản chính xác của mọi thư viện, kể cả thư viện phụ thuộc. `pip install ... -c constraints.txt` chỉ dùng nó để chọn phiên bản, không cài thêm gì.

1. **Nguồn:** lượt CI của PR #21, vì lượt đó đã qua cả bộ test, bài huấn luyện lại E05 bằng dữ liệu thật và hai container. Lấy từ các dòng `Successfully installed` trong log:

   ```powershell
   gh pr checks 21
   gh run view <run id> --log
   ```

   Chỉ đọc log, không chạy lại hay sửa gì trên GitHub.
2. Gộp các job và các bước build Docker. Nếu cùng một thư viện có hai phiên bản khác nhau giữa các job thì dừng lại và hỏi.
3. Bỏ chính gói `finguard-aml`, `pip`, `setuptools`, `wheel`. Bỏ phần đuôi như `+cpu` của Torch. Sắp theo tên.
4. Hai dòng comment tiếng Anh ở đầu file: nguồn của danh sách, và cách cập nhật.
5. So với bộ đang cài trong `.venv` (`pip list --format=freeze`) và báo những chỗ khác nhau. Đừng cài lại `.venv`.

## Việc 2. Dùng `constraints.txt` ở mọi nơi cài thư viện

- **Hai workflow:** mọi lệnh `pip install` của dự án thêm `-c constraints.txt`. `cache-dependency-path` tính cả file này. Danh sách `paths` của `full-data.yml` thêm file này.
- **`Dockerfile`:** chép file vào image trước bước cài, dùng `-c`.
- **`dashboard/Dockerfile`:** cũng phải dùng cùng một file, không tạo bản thứ hai. Thư mục build hiện là `./dashboard` nên không thấy file ở gốc. Đổi `compose.yaml` để build từ thư mục gốc với `dockerfile: dashboard/Dockerfile`, sửa đường dẫn `COPY`, và mở đúng các file cần thiết trong `.dockerignore`. Image dashboard vẫn chỉ chứa `app.py`, `client.py`, `charts.py` và thư viện, không chứa mã `finguard`.
- **`README.md`, `dashboard/README.md`:** sửa lệnh cài và lệnh `docker build` cho khớp.

**Cái bẫy với Torch.** Torch bản CPU được cài từ kho riêng của PyTorch, kho này không có đủ phiên bản của các thư viện khác, nên dòng đó **không** dùng `-c`. Thay vào đó ghi đúng phiên bản Torch có trong `constraints.txt`. Nếu hai số này lệch nhau, bước sau sẽ tải bản CUDA nặng vài GB từ PyPI. Áp dụng cho hai workflow, `Dockerfile` và dòng cài CUDA đang để comment trong README.

**Không đổi Colab.** Colab có sẵn Torch GPU và Python khác phiên bản, ghim cứng sẽ gây xung đột. `colab/reproduce.sh` đã lưu `pip freeze` của từng lần chạy.

## Việc 3. Giấy phép (điểm 12)

- `LICENSE`: nguyên văn giấy phép MIT, dòng bản quyền `Copyright (c) 2026 Nguyen Han`.
- `README.md`: một mục ngắn ở cuối, nói mã nguồn theo giấy phép MIT, còn hai bộ dữ liệu theo điều khoản của bên phát hành và không nằm trong repo. Không ghi tên giấy phép của dữ liệu nếu chưa đọc được nguồn chính thức.

## Kiểm tra trước khi báo xong

- Mọi thư viện khai báo trong `pyproject.toml` có mặt trong `constraints.txt`, và phiên bản nằm trong khoảng cho phép ở `pyproject.toml`.
- Đọc được ba file YAML bằng `yaml.safe_load`. Mọi `COPY` trong hai Dockerfile đều được `.dockerignore` cho qua.
- `git grep -n "pip install"` ngoài `docs/tasks/` và `colab/`: dòng nào cũng có `-c constraints.txt` hoặc là dòng Torch.
- `git diff --stat` chỉ có các file được phép sửa.
- Không chạy Docker, pytest, `pip install` trên máy này. Phần đó chạy trên GitHub Actions sau khi Claude mở PR.

## Khi báo xong

Không commit, không push. Báo bằng tiếng Việt có dấu: skill đã dùng, id của lượt CI đã lấy phiên bản, bảng thay đổi theo file, chỗ khác nhau với `.venv`, điểm chưa chắc.
