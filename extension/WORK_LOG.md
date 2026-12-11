# Nhật ký công việc — Dashboard Chinchilla

## Bước 0 — Kiểm tra hiện trạng và dữ liệu

- **File đã sửa:** `extension/check_demo_data.py`, `extension/WORK_LOG.md`; bổ sung quy tắc ignore cục bộ trong `.git/info/exclude`.
- **Lệnh và kết quả:** `python -m pip install -r extension/requirements-ext.txt` (dependencies đã có); `CUDA_VISIBLE_DEVICES="" python -m pytest tests/test_dashboard_logic.py -q` (**16 passed**, 1 cảnh báo deprecation); import và đọc `iso_profile(1e15)`, `find_completed_runs(1e15)`, `pick_roles(1e15, 0)` thành công.
- **Dữ liệu kiểm kê:** có 6 log 1e15 hoàn tất (S2, S3, S4 seed 0/17, S5, S6); `N_opt=2,126,548.702486`, lệch 0,16% so với mốc 2,13M; chọn vai theo checkpoint là S3/S5/S2; có ba checkpoint bắt buộc, `train.bin`, `val.bin`, `eval_200.json`; 28 checkpoint `.pt` trong `models/`; CUDA khả dụng trên NVIDIA GeForce RTX 3050 Laptop GPU. D2 cache đã tồn tại. S2/S3/S4/S5 đúng N và eval loss đối chiếu; D so với C/(6N) không có trường hợp lệch quá 1%. S4 (seed 0 và 17) có loss thấp hơn S3; S3 vẫn được chọn vì N gần N_opt hơn.
- **Cổng kiểm tra:** baseline test PASS; import logic PASS; `python extension/check_demo_data.py` PASS sau một lần sửa encoding (lần đầu stdout Windows cp1252 không in được ký tự tiếng Việt; script hiện đặt stdout UTF-8); protected status và data diff rỗng; tokenizer SHA-256 giữ nguyên `48C7D7145DFC0AE53AF005A310EC6FBAA903ECB99CE622761C97E4720E99F401`; cả ba mẫu ignore PASS.
- **Ignore:** `.gitignore` đã ignore `models/`, nhưng chưa ignore `extension/cache/` và `results_demo/`; thêm hai mẫu này vào `.git/info/exclude` theo quy định, không sửa `.gitignore`.
- **Sai lệch tài liệu/dữ liệu:** không có SAI LỆCH với các mốc S2/S3/S4/S5; N_opt nằm trong ngưỡng ±5%. Ghi nhận dữ liệu thật bổ sung S4 seed 17 (eval loss 1,9577) và S6; S4 seed 0 có eval loss 1,9616 thấp hơn S3 1,9687.
- **Git status rút gọn trước commit:** nhánh `demo-1e15`; các thay đổi của bước là hai file mới; các file không track `COPILOT_TASKS.md`, `Ke_hoach_phan_cong_Chinchilla.docx`, `github_link.txt` và cache có từ trước, không stage.
- **Quyết định:** bỏ qua huấn luyện ở Bước 1 vì đủ ba checkpoint và `pick_roles(1e15, 0)` trả về đủ ba role. Không có việc cần train trên máy GPU.
