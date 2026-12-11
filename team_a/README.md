# Mảng A: dữ liệu, mô hình và huấn luyện

Mã nguồn và test của Mảng A nằm trong `team_a/`; dữ liệu dùng chung nằm trong `data/`. Chạy lệnh từ thư mục gốc repository. Kết quả huấn luyện đặt ở `results/`, checkpoint ở `ckpt/`, model ở `models/`.

## Có gì trong thư mục
| File | Việc | Ghi chú |
|---|---|---|
| `data/prepare.py` | A1: tải TinyStories, học tokenizer BPE 4096, tokenize ra `data/tinystories/train.bin`/`val.bin` | cần internet |
| `data/eda.py` | Thống kê độ dài truyện, tần suất token, nén và kiểm tra trùng train/val; lưu hình vào `team_a/figures/` | cần dữ liệu đã tokenize |
| `team_a/src/config.py` | lưới mô hình S1–S8, ngân sách, hàm `run_spec` (tính steps, D, C) | không cần torch, dùng chung được |
| `team_a/src/model.py` | A2: GPT (RMSNorm, RoPE, attention nhân quả, MLP 4d, tied embedding), có `generate()` | |
| `team_a/src/schedule.py` | cosine khớp số bước, làm mượt Gaussian | không cần torch |
| `team_a/src/results.py` | dựng JSON schema v1.0 và kiểm tra kết quả | không cần torch |
| `team_a/src/train.py` | A3: huấn luyện một run, checkpoint/resume; ghi vào thư mục đầu ra dùng chung | |
| `team_a/src/run_grid.py` | A5: chạy tuần tự toàn lưới 24 run hoặc danh sách `--runs`; log đã có sẽ được bỏ qua, trừ khi dùng `--force` | |
| `team_a/src/flops.py` | A4: FLOPs chi tiết theo Appendix F, đối chiếu với `6ND` cho S1–S8 | không cần torch |
| `team_a/src/bench_throughput.py` | A4: đo tokens/giây cho S1–S8 với cùng batch và update huấn luyện | cần CUDA để đo GPU |
| `team_a/src/throughput_report.py` | A4: tạo bảng throughput và ước tính thời gian cho lưới PLAN | không cần torch |
| `team_a/src/ablation.py` | A7: chạy cosine cố định 150M token, so với các lịch khớp D, vẽ loss validation | cần GPU; có resume |
| `team_a/src/a8_review.py` | A8: tính mean và số task tăng/giảm/bằng từ CSV Table A6 | không cần torch |
| `team_a/tests/test_pure.py` | kiểm tra cấu hình, learning-rate schedule và schema kết quả | không cần torch |
| `team_a/tests/smoke_test.py` | kiểm tra GPT, causal attention, sinh văn bản, train ngắn và resume | cần torch |

## Cài đặt và kiểm tra
`requirements.txt` ở thư mục gốc là danh sách phụ thuộc đầy đủ. `team_a/requirements.txt` là danh sách rút gọn cho Mảng A.

```powershell
python -m venv .venv
.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
$env:PYTHONUTF8 = "1"
python team_a/tests/test_pure.py
python team_a/tests/smoke_test.py
```

## Luồng chạy
1. Tải và chuẩn bị dữ liệu (cần Internet lần đầu):
   ```powershell
   python data/prepare.py
   ```
   Lệnh này học tokenizer BPE 4096, tạo `data/tinystories/train.bin`, `val.bin`, `meta.json` và in số token cùng bảng kiểm tra số epoch.
2. Thử pipeline huấn luyện bằng dữ liệu giả, không cần tải dữ liệu:
   ```powershell
   python team_a/src/train.py --model S1 --budget 1e14 --fake_data --max_steps 30
   ```
   Đây chỉ là debug, không phải kết quả thí nghiệm. Smoke test cũng thực hiện một lượt debug và kiểm tra resume.
3. Chạy một lượt thật sau khi chuẩn bị dữ liệu:
   ```powershell
   python team_a/src/train.py --model S1 --budget 1e14 --micro_bs 8 --precision bf16
   ```
   Script tự đọc `data/tinystories/train.bin` và `val.bin`, chạy trên CUDA nếu có (nếu không thì CPU), lưu JSON vào `results/`, checkpoint tạm vào `ckpt/` và trọng số vào `models/`. Tiếp tục chạy lại đúng lệnh sẽ resume checkpoint.
   Chạy toàn lưới 24 run bằng `python team_a/src/run_grid.py --micro-bs 8 --precision auto`. Có thể giới hạn bằng `--runs C1e14_S1 C1e16_S8`; thêm `--dry-run` để chỉ in lệnh. `--force` chạy lại các ID đã có JSON và thay JSON cũ bằng kết quả mới.
4. Thử learning rate bằng `--max_steps 300` trên S3/S6 trước khi chọn learning rate chung. Đây vẫn là debug, không tính là run thật.
5. Phân tích dữ liệu đã chuẩn bị:
   ```powershell
   python data/eda.py --data_dir data/tinystories --out_dir team_a/figures
   ```
   Mã EDA ở `data/`; các hình/JSON đầu ra nằm trong `team_a/figures/`.

## Cách chạy trên Kaggle
- Settings: bật GPU (T4 x2 hoặc P100) và bật **Internet** (để tải dataset).
- Clone repo, chạy `data/prepare.py` một lần rồi lưu `data/tinystories` thành Kaggle Dataset để các phiên sau khỏi tokenize lại.
- T4 và P100 dùng fp16 (script tự chọn: GPU từ Ampere trở lên dùng bf16).
- Hết VRAM: thêm `--micro_bs 64` (hoặc 32). Tổng token mỗi bước vẫn là 32768.
- RTX 3050 Laptop 4 GB: bắt đầu với `--micro_bs 8 --precision bf16`; nếu hết VRAM, thử `--micro_bs 4`.
- Script hiện dùng một GPU cho mỗi tiến trình; chạy hai tiến trình trên T4 x2 không tự chia một lượt huấn luyện thành multi-GPU.
- Phiên bị ngắt: chạy lại đúng lệnh cũ, script tự resume từ `ckpt/`. Nhớ lưu `ckpt/`, `results/`, `models/` ra chỗ bền trước khi hết phiên.

## A4: FLOPs và throughput

Appendix F tính FLOPs forward cho embedding, attention, dense block và logits, sau đó nhân forward FLOPs lên 3 để xấp xỉ forward + backward. Báo cáo dùng đúng các kích thước của GPT trong repo; `6ND` vẫn lấy `N_total` theo quy ước hiện tại của `config.py` để đối chiếu. Đây là phép đếm lý thuyết theo bài báo, không phải đếm instruction thực thi: chi phí norm/activation/RoPE bị bỏ qua và hạng embedding được giữ nguyên theo Appendix F dù code tra embedding bằng lookup.

```powershell
python team_a/src/flops.py
python team_a/src/bench_throughput.py --micro_bs 8 --precision bf16
python team_a/src/throughput_report.py
```

Kết quả FLOPs nằm ở `team_a/reports/a4_flops_table.csv`; benchmark nguồn ở `team_a/results/a4_throughput_benchmarks.json`; các bảng đọc được ở `team_a/reports/a4_throughput_table.csv` và `team_a/reports/a4_runtime_estimates.csv`. Ước tính cho PLAN là `D_tokens / measured_tokens_per_second` và chưa cộng chi phí đánh giá/ghi checkpoint. Benchmark chạy warm-up rồi đo forward/backward/update trên dữ liệu thật; thay `--micro_bs 4` nếu GPU hết VRAM. So sánh tốc độ giữa các máy chỉ có ý nghĩa khi batch, precision và thiết bị được ghi kèm.

## A7: cosine horizon cố định kiểu Kaplan

Lệnh sau chạy baseline 20M token còn thiếu cho S5, rồi chạy S2–S5 với cosine horizon cố định 150M token. S2–S4 dùng baseline khớp lịch từ `results/C1e14_*.json`. Cùng seed, dữ liệu và thứ tự mẫu được dùng để cô lập ảnh hưởng của horizon; số token thực tế được làm tròn theo batch 32,768 token/bước.

Trên RTX 3050, ước tính hiện tại khoảng 2.5 giờ cho năm lượt; thời gian thực tế thay đổi theo nhiệt độ và trạng thái GPU.

```powershell
python team_a/src/ablation.py --run --micro_bs 8 --precision bf16
```

Chạy lại lệnh sau khi bị ngắt để tiếp tục từ checkpoint; các run đã hoàn thành sẽ được bỏ qua. Để chỉ tạo lại hình và bảng sau khi các run có sẵn:

```powershell
python team_a/src/ablation.py --plot-only
```

JSON/checkpoint/model của A7 nằm trong `team_a/results/ablation/`; bảng chênh lệch loss tại đúng mốc token khớp nằm ở `team_a/results/ablation/comparison.csv`, hình ở `team_a/figures/a7_kaplan_fixed_150m.png`. Chênh lệch được ghi là `loss_fixed_horizon - loss_matched_horizon`; dấu dương nghĩa là lịch dài có loss cao hơn tại cùng D.

Kết quả hiện tại và giới hạn diễn giải được ghi trong `team_a/reports/a7_kaplan_fixed_horizon.md`. Cả bốn delta đều âm (−0.1740 đến −1.1784 nat/token), nên kết quả không ủng hộ dự đoán loss ở ngân sách nhỏ bị ước lượng quá cao. Lưu ý fixed horizon dùng warm-up 137 bước, khác baseline 4–18 bước.

## A8: đọc phê phán Table A6

Tóm tắt và các điểm cần chú ý được lưu trong `team_a/reports/a8_table_a6_review.md`. Script `a8_review.py` dùng cho kiểm tra lại với CSV có các cột `task,chinchilla,gopher`:

```powershell
python team_a/src/a8_review.py --input-csv path\to\table_a6.csv
```

## Những điều bạn cần biết (chưa kiểm chứng được)
- Các test cần chạy trên môi trường làm việc để xác nhận phiên bản thư viện và thiết bị thực tế. Chuẩn bị TinyStories cần Internet và có thể mất thời gian.
- Số token sau khi tokenize quyết định liệu từng run có nằm dưới 1 epoch hay không; dùng bảng do `prepare.py` in ra để kiểm tra trước khi huấn luyện.
- `lr_max = 3e-3` là giá trị khởi đầu để thử, chưa được chọn bằng thí nghiệm.
- Đếm tham số thật lớn hơn công thức một chút (tham số RMSNorm, khoảng 0,1–0,4%); JSON ghi cả hai (`N_total` theo công thức, `N_actual_counted` đếm thật).
- Dữ liệu đánh giá là split `validation` của TinyStories, lấy 1024 chuỗi đầu (cố định cho mọi run). Mục 2.1 trong file kế hoạch ghi "cắt 1% dữ liệu", hãy sửa lại cho khớp.
