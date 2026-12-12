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

## Bước 1 — Có checkpoint 1e15

- **File đã sửa:** chỉ mục này trong `extension/WORK_LOG.md`; không thay đổi checkpoint, dữ liệu hay README (không train lại).
- **Lệnh và kết quả:** `CUDA_VISIBLE_DEVICES=""` cùng kiểm tra `pick_roles(1e15, 0)` và nạp từng checkpoint bắt buộc qua `load_model(..., device="cpu")`; cả S2/S3/S5 đều sinh đúng 20 token với `generate_trace`.
- **Cổng kiểm tra:** ba vai có checkpoint PASS; role `paper=S3`, `large=S5`, `small=S2` PASS; CPU load PASS; sinh 20 token PASS.
- **Bất biến:** protected paths không đổi; tokenizer không đổi; mẫu ignore cho `models/`, `extension/cache/`, `results_demo/` đều PASS.
- **Git status rút gọn:** nhánh `demo-1e15`; chỉ có cập nhật WORK_LOG của bước này cùng các file không track có từ trước.
- **Sai lệch tài liệu/dữ liệu:** không có sai lệch mới; dữ liệu Bước 0 đã ghi S4 có eval loss thấp hơn S3, nhưng việc chọn vai vẫn tuân theo N/N_opt và đủ checkpoint.
- **Quyết định:** bỏ qua toàn bộ train/copy; dùng checkpoint hiện có. Không cần thêm việc GPU cho con người.

## Bước 2 — D2 trên holdout

- **File đã sửa:** `extension/run_d2.py`, mục này trong `extension/WORK_LOG.md`; `extension/cache/d2_metrics.json` được cập nhật bởi API hiện có và bị ignore cục bộ.
- **Lệnh và kết quả:** `CUDA_VISIBLE_DEVICES="" python extension/run_d2.py` chạy trên CPU; không chạy `--build-cache` vì `eval_200.json` đã có đủ 200 ví dụ. Cache trước đó không có khóa khớp hash checkpoint hiện tại cho ba vai nên lần đầu tính lại và lưu; lần chạy kế tiếp cho kết quả giống hệt, và assertion cấm gọi `load_model` xác nhận dùng cache.
- **Cổng kiểm tra:** 200 loss cho từng vai PASS; `load_cached_eval_metrics` đọc đủ các vector PASS; summary/Wilson PASS; thứ tự D2 trung bình và validation loss khớp (S3, S2, S5) PASS; lần cache-only giống kết quả đầu PASS.
- **D2 đo được:** S3 so S2: S3 thắng 166/200 (83%), Wilson 95% [0,771841; 0,875721], mean loss S3 1,9649949822 so với S2 2,0730681291, paired delta (S2−S3) 0,1080731469. S3 so S5: thắng 191/200 (95,5%), Wilson [0,916703; 0,976147], mean loss S3 1,9649949822 so với S5 2,2038059431, paired delta (S5−S3) 0,2388109609. Thắng nghĩa là loss của S3 thấp hơn trên từng truyện.
- **Bất biến:** `results/`, `analysis/outputs/`, tokenizer và `data/tinystories/` không đổi; cache D2 nằm ngoài protected paths và được ignore; các kiểm tra khác PASS.
- **Git status rút gọn:** nhánh `demo-1e15`; `extension/run_d2.py` mới và cập nhật WORK_LOG; file cache D2 không xuất hiện trong status.
- **Sai lệch tài liệu/dữ liệu:** D2 trung bình giữ cùng thứ tự validation: S3 tốt hơn S2, S2 tốt hơn S5. Không có SAI LỆCH so với các mốc S2/S3/S5; phép đo không bao gồm S4 vì cặp D2 yêu cầu chỉ S3–S2 và S3–S5.
- **Quyết định:** giữ nguyên dữ liệu D2 đo được, không chỉnh sửa log huấn luyện; dùng cache hiện tại cho các bước UI.

## Bước 3 — Tab "Câu chuyện chính"

- **File đã sửa:** `extension/dashboard.py`, `extension/demo_logic.py`, `tests/test_demo_logic.py`, `tests/test_dashboard_ui.py`, mục này trong WORK_LOG.
- **Thay đổi:** tab chính được ghim ở C=1e15, ba thẻ và biểu đồ lấy từ `pick_roles`/`find_completed_runs`; biểu đồ chứa mọi run hoàn tất, điểm seed riêng và dấu trung bình khi có nhiều seed, cùng vạch N_opt. Các tab dashboard cũ được gom dưới tab "Chi tiết". Thêm `fmt_vi` và dùng định dạng Việt cho số liệu trên tab chính.
- **Lệnh và kết quả:** `CUDA_VISIBLE_DEVICES="" python -m pytest tests/test_demo_logic.py tests/test_dashboard_ui.py tests/test_dashboard_logic.py -q` (**19 passed**, 1 cảnh báo deprecation). Lần đầu test UI fail vì đường dẫn tương đối được phân giải từ `tests/`; đổi sang đường dẫn tuyệt đối từ `__file__`, lần chạy kế tiếp pass.
- **Cổng kiểm tra:** AppTest không có exception; tab chính có trước, Chi tiết giữ các tab cũ; N và loss trong cả ba thẻ khớp dữ liệu lấy trực tiếp từ `pick_roles(1e15, 0)`; giá trị hiển thị đã format kiểu Việt; test helper/regression PASS.
- **Bất biến:** `results/`, `analysis/outputs/`, `data/tinystories/` và tokenizer không đổi; ba mẫu ignore PASS.
- **Git status rút gọn:** nhánh `demo-1e15`; dashboard, hai test mới/cập nhật, demo_logic và WORK_LOG thuộc bước này; file ngoài scope có từ trước không stage.
- **Sai lệch tài liệu/dữ liệu:** số thẻ xác nhận S2 N=835.584/loss=2,0786; S3 N=1.703.936/loss=1,9687; S5 N=7.340.032/loss=2,2141. S4 vẫn hiện trong biểu đồ và có loss thấp hơn S3; không tuyên bố S3 là loss thấp nhất tuyệt đối.
- **Quyết định:** giữ dashboard cũ nguyên chức năng trong "Chi tiết"; thêm tab chính trước, không thay đổi công thức hay dữ liệu.

## Bước 4 — Truyện, D2 và kết luận

- **File đã sửa:** `extension/dashboard.py`, `extension/demo_logic.py`, `tests/test_demo_logic.py`, `tests/test_dashboard_logic.py`, `tests/test_dashboard_ui.py`, `extension/README.md`, mục này trong WORK_LOG.
- **Thay đổi:** tab chính nạp checkpoint bằng CPU khi mở; prompt, nút sinh ba truyện cùng seed/tham số, đo runtime và tự thử max_new 120→80→60→40→20 nếu cần; bảng D2 dùng cache/hoặc nút tính CPU; `build_conclusion` thuần có bốn nhánh A–D và luôn liệt kê run loss thấp hơn paper.
- **Lệnh và kết quả:** `CUDA_VISIBLE_DEVICES="" python -m pytest tests/test_demo_logic.py tests/test_dashboard_ui.py tests/test_dashboard_logic.py -q` (**24 passed**, 1 cảnh báo deprecation). Đã bấm nút sinh thật trong AppTest với 3 checkpoint; không exception, đủ 3 truyện, CPU và thời gian đo lần sinh cuối 2,12 giây ở 120 token.
- **Cổng kiểm tra:** A/B/C/D và fmt_vi PASS; AppTest xác nhận câu hỏi, ba role, biểu đồ, ô nhập, nút sinh, D2 và kết luận; 3 truyện cùng seed 0/temp 0,8/top-k 40 PASS; runtime <20 giây PASS; D2 lấy từ cache 200 truyện PASS.
- **Bất biến:** protected paths, tokenizer, data và ignore rules không đổi.
- **Git status rút gọn:** nhánh `demo-1e15`; code/test/docs/log của Bước 4 là các thay đổi duy nhất thuộc bước này; file untracked có từ trước không stage.
- **Sai lệch tài liệu/dữ liệu:** kết luận sinh từ JSON và D2 thật: S3 có loss validation thấp hơn S2/S5, nhưng S4 (seed 0 và 17) vẫn thấp hơn S3; câu cuối của giao diện nêu rõ cả hai run S4. Không có SAI LỆCH số liệu mới.
- **Quyết định:** giữ 120 token làm giới hạn hiện tại vì đo CPU 2,12 giây sau khi nạp model; ngưỡng tự giảm 20 giây và các mức dự phòng được ghi trong README.

## Bước 5 — Giới hạn trên màn hình

- **File đã sửa:** `extension/dashboard.py`, `tests/test_dashboard_ui.py`, mục này trong WORK_LOG.
- **Thay đổi:** thêm vùng N quanh đáy dựa trên vai paper và run loss thấp nhất; bảng seed theo model; dòng cố định "Phần lớn run chỉ có một seed."; ghi rõ quan hệ giữa N_opt/D2, giới hạn TinyStories và truyện minh họa. Với S4 nhiều seed, gọi `seed_comparison_assessment` và hiển thị độ lệch đã định dạng Việt.
- **Lệnh và kết quả:** `CUDA_VISIBLE_DEVICES="" python -m pytest tests/test_demo_logic.py tests/test_dashboard_ui.py tests/test_dashboard_logic.py -q` (**24 passed**, 1 cảnh báo deprecation). Xác nhận S4 có seed 0/17; gap trung bình S3/S4 là 0,00905, spread S4 là 0,0027577164, assessment ghi khoảng cách lớn hơn 3,28 lần spread (không phát cảnh báo bất định).
- **Cổng kiểm tra:** AppTest tìm thấy đủ năm giới hạn; hai N hiển thị khớp JSON (1.703.936 và 3.440.640); test UI và regression PASS.
- **Bất biến:** `results/`, `analysis/outputs/`, tokenizer và `data/tinystories/` không đổi; ignore rules PASS.
- **Git status rút gọn:** nhánh `demo-1e15`; cập nhật dashboard/test/WORK_LOG của bước này; file ngoài scope vẫn không stage.
- **Sai lệch tài liệu/dữ liệu:** run loss thấp nhất là `C1e15_S4_seed17`, N=3.440.640, loss=1,9577; thấp hơn S3 (1,9687) 0,0110. S4 seed 0 cũng thấp hơn S3 0,0071. Đáy vì vậy mô tả thành vùng, không phải S3 tốt nhất tuyệt đối.
- **Quyết định:** giữ cảnh báo một-seed cố định và dùng assessment hiện có khi có nhiều seed; không suy rộng sang LLM lớn.

## Bước 6 — Bằng chứng mở rộng, ẩn trong expander

- **File đã sửa:** `extension/dashboard.py`, `extension/demo_logic.py`, `tests/test_demo_logic.py`, `tests/test_dashboard_ui.py`, mục này trong WORK_LOG.
- **6A — IsoFLOP nhiều ngân sách:** chỉ dùng profile `status=ok`; có đủ 5 ngân sách C=1e14, 3e14, 1e15, 3e15, 1e16. N_opt lần lượt là 656.038, 1.020.584, 2.126.549, 4.297.724, 8.432.290; xu hướng tăng được xác nhận từ JSON. Bảng N_opt/D_opt/D:N và biểu đồ run thực tế cùng các điểm fit đều nằm trong expander đóng mặc định.
- **6B — D2 ghép cặp:** vectors 200 truyện của cả ba vai có sẵn; biểu đồ histogram, bootstrap cố định seed 0 (10.000 mẫu), khoảng 95% và kiểm định dấu bổ sung Wilson, không thay thế. S2−S3: mean=0,1080731469; CI [0,0917586254; 0,1242334188]; dấu dương/âm/hòa=166/34/0; p=4,6262154774e-22. S5−S3: mean=0,2388109609; CI [0,2175309337; 0,2605248957]; 191/9/0; p=1,5344874793e-45.
- **6C — sổ cái FLOPs:** ghi đủ 6 run 1e15 với C mục tiêu, C_flops_6ND, Appendix F và D token. C_flops_6ND lệch tối đa 0,116% so với mục tiêu; D giảm khi N tăng trong lưới này. **SAI LỆCH:** Appendix F không bằng 1e15; các run nằm từ 1.199.775.626.035.200 đến 1.711.375.789.326.336 FLOPs (+19,978% đến +71,138%). Giao diện nêu rõ định nghĩa compute và cảnh báo thay vì khẳng định hai cách tính tương đương.
- **6D — độ vững fit:** bảng có IsoFLOP eval/train total/nonembed, Approach 3 eval/train total và hệ số nonembed, cùng giá trị bài báo Eq. 10. Các N_opt total có giá trị nằm từ 1.905.985 đến 3.559.584 (hệ số khoảng 1,87); phần kết luận ghi "ước lượng nhạy với cách đo". Hai fit Approach 3 nonembed chỉ có a/b nên giữ trong bảng, không vẽ thành N_opt.
- **6E — train curve:** có đủ chuỗi loss của S2 (61 điểm), S3 (61), S5 (63); biểu đồ vẽ loss theo token trên cùng trục.
- **6F — quiz và dự phòng:** câu trả lời A/B/C được xáo trộn xác định theo prompt; tên/N ẩn khỏi lựa chọn, có đáp án theo eval loss và nút lộ tên. Sau sinh thành công, lưu prompt/tham số/ba truyện/thời điểm vào cache bị ignore `extension/cache/last_generation.json`; nút nạp lại hiển thị timestamp. AppTest đã đi qua chọn đáp án, sinh truyện, lộ tên và nạp bản lưu.
- **Lệnh và kết quả:** `CUDA_VISIBLE_DEVICES="" python -m pytest tests/test_demo_logic.py tests/test_dashboard_ui.py tests/test_dashboard_logic.py -q` (**28 passed**, 1 cảnh báo deprecation). AppTest không có exception; xác nhận các expander 6A–6F đóng mặc định, bảng FLOPs/bootstrap/fit và dữ liệu train curve hiện diện. `build_conclusion` và regression không đổi hành vi.
- **Mục bị ẩn:** không có; đầu vào cho cả 6A–6F đều hiện diện. Các dòng chỉ có a/b ở Approach 3 nonembed được giữ trong bảng nhưng không vẽ N_opt vì file không cung cấp N_opt.
- **Bất biến:** `git status` không có thay đổi trong `results/` hoặc `analysis/outputs/`; tokenizer giữ SHA-256 `48C7D7145DFC0AE53AF005A310EC6FBAA903ECB99CE622761C97E4720E99F401`. Cache generation nằm ngoài vùng bảo vệ và bị ignore.
- **Quyết định:** giữ biểu đồ/bảng mở rộng trong expander đóng mặc định để không kéo dài luồng demo chính; không sửa số liệu nguồn. Chưa push/merge.

## Bước 7 — Chốt

- **File đã sửa:** `tests/test_dashboard_logic.py`, `extension/README.md`, `extension/predictions.md`, `extension/demo_script.md`, mục này trong WORK_LOG.
- **Test `pick_roles` không phụ thuộc checkpoint thật:** dùng JSON/profile và `.pt` rỗng trong `tmp_path`; monkeypatch `RESULTS_DIR`, `MODELS_DIR`, `ISO_PROFILE_PATH`; bao phủ đủ năm ca S2/S3/S5, S4 vẫn không thay paper ở N_opt hiện tại, paper chuyển sang S4 khi N_opt=2,5M, thiếu S5 không mượn run 1e16, seed vắng trả vai rỗng kèm lý do. Test gọi `pytest.importorskip("torch")`.
- **Tài liệu:** README ghi cách chạy, chế độ chỉ số liệu khi thiếu checkpoint, CPU/CUDA, không train lại, `max_new=120` (đo 2,12 giây sau khi nạp model) và trạng thái 6A–6F. `predictions.md` được làm mới từ JSON hiện hành. **SAI LỆCH tài liệu cũ:** file này từng nói không dùng được 1e15 và ghi N_opt 1e16 là 8.453.853; dữ liệu hiện tại có role S2/S3/S5 ở 1e15 và N_opt 1e16=8.432.290. Đã thay bằng snapshot đúng; không sửa kết quả nguồn. Kịch bản demo 3 phút và năm câu hỏi khó nằm trong `extension/demo_script.md`, không gõ cứng số đo.
- **Lệnh và kết quả:** `CUDA_VISIBLE_DEVICES="" python -m pytest tests -q` (**29 passed**, 1 cảnh báo deprecation); `python -m unittest analysis.test_analysis analysis.test_parametric analysis.test_integration` (**24 passed**); `python extension/check_demo_data.py` PASS (6 log 1e15, chọn S3/S5/S2, 28 checkpoint `.pt`, train/val/eval cache hiện diện). Streamlit chạy tạm ở headless mode; `/_stcore/health` trả HTTP 200 `ok`; process được dừng sau kiểm tra.
- **Ảnh chụp:** không có Playwright/Selenium hoặc trình duyệt Chrome/Edge/Chromium cài sẵn; không cài công cụ mới. Vì vậy chưa tạo ảnh trong `extension/demo_backup/`.
- **Bất biến:** kiểm tra git không thấy sửa `results/`, `analysis/outputs/` hoặc tokenizer; SHA-256 tokenizer vẫn `48C7D7145DFC0AE53AF005A310EC6FBAA903ECB99CE622761C97E4720E99F401`. Không push, không merge vào main.
- **Việc còn lại cho con người:** nếu cần ảnh dự phòng, mở tab chính trên máy có trình duyệt và lưu ảnh vào `extension/demo_backup/`. Không còn tác vụ huấn luyện/copy checkpoint; máy hiện tại có ba checkpoint bắt buộc và CUDA, nhưng demo được cấu hình chạy CPU.

## Tinh giản giao diện demo

- **Yêu cầu:** biến dashboard thành trang demo sinh văn bản; bỏ phần lý thuyết, biểu đồ và các màn hình phân tích khỏi giao diện.
- **Thay đổi:** thay trang nhiều tab/biểu đồ bằng một màn hình: ba thẻ mô hình với loss validation, N và D; một ô câu mở đầu; nút sinh ba phần tiếp nối; và nút khôi phục kết quả đã lưu. Không còn D1/D2/D3, expander hay biểu đồ trên trang. README và kịch bản demo đã được rút gọn theo giao diện mới.
- **Kiểm tra:** bộ test tập trung và `python -m pytest tests -q` đều (**24 passed**, một cảnh báo deprecation); unittest (**24 passed**); `check_demo_data.py` PASS; Streamlit health trả HTTP 200 `ok`. UI test xác nhận không có tab/expander/biểu đồ; generation test chạy CPU, sinh đủ ba kết quả và khôi phục snapshot.
- **Bất biến:** chưa chỉnh `results/`, `analysis/outputs/` hoặc tokenizer.
