# Tái lập thực nghiệm: Training Compute-Optimal Large Language Models (Chinchilla)

## 1. Thông tin chung
* **Học phần:** Hệ thống thông minh
* **Lớp học phần:** 22Nh10
* **Giảng viên hướng dẫn:** TS. Ninh Khánh Duy
* **Nhóm thực hiện:** Nhóm 17
* **Đề tài thực hiện:** Tái hiện và kiểm chứng định luật tỉ lệ tối ưu tính toán (*Chinchilla Scaling Laws*) trên mô hình ngôn ngữ Transformer cỡ nhỏ.
* **Bài báo gốc tham chiếu:** Hoffmann, J., Borgeaud, S., Mensch, A., et al. (2022). *Training Compute-Optimal Large Language Models*. arXiv preprint [arXiv:2203.15556](https://arxiv.org/abs/2203.15556).

---

## 2. Danh sách thành viên & Phân công đóng góp

| STT | Họ và tên | MSSV | GitHub ID | Nhánh làm việc | Vai trò & Mảng phụ trách chính |
| :-: | :--- | :---: | :--- | :---: | :--- |
| 1 | **Nguyễn Văn An** | `102220135` | [`nguyenvanank4`](https://github.com/nguyenvanank4) | `parametric` | **Mảng C (Approach 3):** 11/24 run thực nghiệm; khớp hàm tổn thất, kiểm định ngoại suy, đối chiếu bài báo và báo cáo/slide C. |
| 2 | **Nguyễn Chung** | `102220179` | [`chung7032004`](https://github.com/chung7032004) | `train` | **Mảng A (Hạ tầng & Huấn luyện):** 7/24 run chính + 5 run A7 bổ sung; pipeline, benchmark, ablation, review A8 và slide 3/4/9. |
| 3 | **Nguyễn Thành Tài** | `102220207` | [`tai83pbc`](https://github.com/tai83pbc) | `isoflop` | **Mảng B (Approach 2 - IsoFLOP):** 6/24 run; loader/validation, fit IsoFLOP, hồi quy log-log, bootstrap, báo cáo và slide B. |

---

## 3. Cấu trúc thư mục dự án

```text
chinchilla-scaling-reproduction/
├── README.md                    # Tài liệu hướng dẫn cài đặt, tái lập thực nghiệm và phân công
├── requirements.txt             # Danh sách các thư viện Python cần thiết
├── .gitignore                   # Loại trừ file dữ liệu thô (.bin), trọng số nặng (.pt) và cache
│
├── data/                        # Công cụ chuẩn bị, khám phá dữ liệu & tokenizer BPE-4096
│   ├── prepare.py               # Tải TinyStories, train tokenizer BPE-4096, xuất train.bin/val.bin
│   ├── eda.py                   # Phân tích chiều dài câu và định luật Zipf
│   └── tinystories/             # meta.json & tokenizer.json
│
├── team_a/                      # Mảng A: mô hình, huấn luyện, benchmark & ablation
│   ├── README.md                # Hướng dẫn riêng cho Mảng A
│   ├── requirements.txt         # Phụ thuộc rút gọn cho Mảng A
│   ├── src/                     # Cấu hình, GPT, FLOPs, schedule, train.py, run_grid.py, ablation.py
│   ├── tests/                   # smoke_test.py & test_pure.py
│   ├── results/                 # Kết quả benchmark A4 & ablation A7
│   ├── reports/                 # Báo cáo bảng FLOPs, throughput A4, A7, A8
│   └── figures/                 # Biểu đồ ablation A7
│
├── analysis/                    # Mã nguồn phân tích toán học và khớp luật tỉ lệ (Mảng B & C)
│   ├── README.md                # Hướng dẫn chạy chi tiết cho Mảng B (IsoFLOP)
│   ├── common.py                # Tiện ích đọc & kiểm tra tính hợp lệ của log JSON Schema 1.0
│   ├── synthetic.py             # Sinh dữ liệu tổng hợp từ Eq. 10 để kiểm thử pipeline IsoFLOP
│   ├── load_results.py          # Gom log JSON và xuất báo cáo độ phủ run_coverage.json
│   ├── isoflop_fit.py           # Khớp parabol IsoFLOP (Approach 2)
│   ├── fit_budget_halves.py     # Đối chiếu fit ở nửa compute thấp/cao
│   ├── bootstrap.py             # Ước lượng khoảng tin cậy 10–90% bằng Bootstrap
│   ├── envelope.py              # Tính đường bao dưới (loss lower envelope)
│   ├── demo.py                  # Demo CLI tính (N_opt, D_opt) từ kết quả IsoFLOP
│   ├── test_analysis.py         # Unit test cho pipeline Mảng B
│   ├── outputs/                 # Đầu ra CSV, JSON, PNG của Mảng B
│   ├── paper_replication.py     # Tái lập Table 3 và tính toán đối chiếu từ bài báo gốc (Mức L0)
│   ├── fit_parametric.py        # Khớp L(N,D) = E + A/N^α + B/D^β (L-BFGS-B + Huber, Approach 3)
│   ├── predict.py               # Contour C5, kiểm định ngoại suy C6, đối chiếu 3 nguồn & Calculator C7
│   └── test_parametric.py       # Unit test cho toàn bộ pipeline Mảng C
│
├── docs/                        # Tài liệu kỹ thuật & bài báo gốc (arXiv:2203.15556)
├── results/                     # Log kết quả các lần chạy (C*.json), L0_*.json, approach3_fit_params.json, comparison_3_sources.json
├── figures/                     # Biểu đồ 300 DPI (EDA & fig_approach3_contour.png)
├── notebooks/                   # Notebook thực nghiệm GPU & Demo bảo vệ
│   ├── demo.ipynb               # Demo tổng hợp Mảng C: Calculator (N_opt, D_opt), contour & đối chiếu 3 nguồn
│   ├── demo_isoflop.ipynb       # Demo tương tác cho Mảng B (IsoFLOP)
│   ├── demo_backup.html         # Bản HTML dự phòng cho demo tổng hợp
│   └── run_member_c_gpu.ipynb   # Notebook chạy huấn luyện các cấu hình trên GPU
├── report/                      # Báo cáo khoa học theo chuẩn IMRaD
│   ├── draft_imrad.md           # Báo cáo IMRaD tích hợp kết quả 24/24 run
│   ├── member_b_isoflop.md      # Phần báo cáo chi tiết Mảng B (IsoFLOP)
│   └── member_c_parametric.md   # Phần báo cáo chi tiết Mảng C (Approach 3)
└── slides/                      # Slide trình bày bảo vệ cuối kỳ
    ├── build_member_a_deck.py   # Xuất slides 3, 4, 9 của Mảng A
    ├── member_a_experimental_setup.pptx
    ├── member_a_demo1.md        # Kịch bản dự phòng Demo 1
    ├── demo1_member_a.py         # In tóm tắt từ log C1e14_S1.json
    ├── build_member_b_deck.py   # Script xuất slide Mảng B
    ├── member_b_content.md      # Nội dung slide B đồng bộ với kết quả 24 run
    ├── member_b_isoflop.pptx
    ├── build_member_c_deck.py   # Script xuất slide Mảng C
    ├── member_c_parametric.pptx
    ├── build_final_deck.py      # Ghép bộ 10 slide A + B + C
    └── final_deck_10_slides.pptx
```

---

## 4. Hướng dẫn cài đặt & Tái lập thực nghiệm

### 4.1. Cài đặt môi trường

Khuyến nghị sử dụng Python 3.10+ và tạo môi trường ảo trước khi cài đặt các thư viện trong `requirements.txt`:

```bash
python -m venv .venv
# Windows (PowerShell)
.venv\Scripts\Activate.ps1
# Linux / macOS
source .venv/bin/activate

pip install -r requirements.txt
```

### 4.2. Quy trình chạy & Tái lập thực nghiệm

1. **Chuẩn bị dữ liệu (Mảng A):** Chạy `python data/prepare.py` để tải bộ dữ liệu TinyStories, huấn luyện tokenizer BPE (`vocab=4096`) và xuất `train.bin` / `val.bin` (và `python data/eda.py` để tạo thống kê EDA).
2. **Huấn luyện & Kiểm thử hạ tầng (Mảng A):**
   ```bash
   python team_a/src/run_grid.py --micro-bs 8 --precision auto
   python team_a/src/run_grid.py --runs C1e14_S1 C1e16_S8 --dry-run
   python team_a/src/train.py --model S1 --budget 1e14 --micro_bs 8 --precision bf16
   python -X utf8 team_a/tests/test_pure.py
   ```
   `run_grid.py` chạy tuần tự toàn lưới và `train.py` tự bỏ qua run đã có log. Kết quả theo Schema 1.0 được lưu vào `results/C*.json`.
3. **Phân tích IsoFLOP (Mảng B):**
   ```bash
   python analysis/load_results.py --input results
   python analysis/isoflop_fit.py --input results --loss train --tag real
   python analysis/bootstrap.py --profiles analysis/outputs/isoflop_total_train_real.json --tag real_train
   python analysis/fit_budget_halves.py --loss train
   python -m unittest analysis.test_analysis -v
   python slides/build_member_b_deck.py
   ```
4. **Khớp hàm tham số, Ngoại suy & Đối chiếu 3 nguồn (Mảng C):**
   ```bash
   # Mức L0: tái lập bài báo gốc & kiểm thử dữ liệu tổng hợp
   python analysis/paper_replication.py
   python analysis/fit_parametric.py --test-synthetic

   # Khớp dữ liệu thực nghiệm (hỗ trợ --loss-type eval|train, --param-type total|nonembed)
   python analysis/fit_parametric.py
   python analysis/fit_parametric.py --loss-type eval --param-type nonembed --output results/approach3_fit_params_nonembed_eval.json
   python analysis/fit_parametric.py --loss-type train --param-type nonembed --output results/approach3_fit_params_nonembed_train.json

   # Sinh biểu đồ contour (C5), kiểm định ngoại suy C < 1e16 -> 1e16 (C6) và so sánh 3 nguồn (C7)
   python analysis/predict.py

   # Chạy unit test Mảng C & xuất slide
   python -m unittest analysis.test_parametric -v
   python slides/build_member_a_deck.py
   python slides/build_member_c_deck.py
   python slides/build_final_deck.py
   ```

---

## 5. Đóng góp thực tế và kết quả tóm tắt

Số run dưới đây phản ánh phân công chạy ban đầu của từng thành viên (`7/24` của A trên RTX 3050; `6/24` của B và `11/24` của C trên Tesla T4, lưu trong lịch sử git). Ở bản chốt cuối cùng trong `results/C*.json`, toàn bộ lưới 24 run được tái chạy đồng nhất trên RTX 3050 (`bf16`, `runner="A"`) để thống nhất phần cứng và trường `C_flops_appendix_f`; năm run A7 là thí nghiệm bổ sung, không thuộc lưới 24 run.

| Thành viên | Run chính | Phần đã hoàn thành | Báo cáo / slide |
|---|---:|---|---|
| Nguyễn Chung — Mảng A | 7/24 + 5 run A7 | Chuẩn bị TinyStories/BPE-4096; GPT và huấn luyện; FLOPs/throughput A4; ablation A7; review Table A6 và các đối chiếu văn bản A8; runner lưới | `team_a/reports/a4_*`, `a7_*`, `a8_*`; `draft_imrad.md` mục 2.1, 2.2, 2.5, 3.1, 3.5, 4.2, Appendix A; slide 3/4/9; Demo 1 |
| Nguyễn Thành Tài — Mảng B | 6/24 | IsoFLOP, kiểm tra log, bootstrap, độ nhạy theo nửa compute | `report/member_b_isoflop.md`; slide 5/6/8 |
| Nguyễn Văn An — Mảng C | 11/24 | Parametric Approach 3, tái lập lý thuyết, contour, ngoại suy và so sánh 3 nguồn | `report/member_c_parametric.md`; slide 1/2/7/10 |

| Thành viên | File/mô-đun chính | Phần báo cáo và trình bày |
|---|---|---|
| Nguyễn Chung (A) | `data/prepare.py`, `data/eda.py`, `team_a/src/{config,model,train,run_grid,flops,bench_throughput,throughput_report,ablation,a8_review}.py`, `team_a/tests/` | `team_a/reports/a4_*`, `a7_*`, `a8_*`; `report/draft_imrad.md` mục 2.1, 2.2, 2.5, 3.1, 3.5, 4.2, Appendix A; `slides/build_member_a_deck.py`, Demo 1 |
| Nguyễn Thành Tài (B) | `analysis/{common,load_results,isoflop_fit,bootstrap,fit_budget_halves,envelope}.py`, `analysis/outputs/` | `report/member_b_isoflop.md`; `slides/build_member_b_deck.py` |
| Nguyễn Văn An (C) | `analysis/{paper_replication,fit_parametric,predict}.py`, `results/approach3_fit_params.json`, `results/comparison_3_sources.json` | `report/member_c_parametric.md`; `slides/build_member_c_deck.py` |

Tất cả 24 log đều qua kiểm tra schema và compute; không còn ô nào thiếu. Kết quả chính:

| Phân tích | Kết quả |
|---|---|
| IsoFLOP, smoothed training loss | `a=0.5682`, `b=0.4318`; 10–90% subset-bootstrap: `a=[0.5527, 0.6102]`, `b=[0.3898, 0.4473]` |
| IsoFLOP, validation-loss sensitivity | `a=0.5687`, `b=0.4313` |
| IsoFLOP low/high compute fits | Train `a: 0.3854 -> 0.6076`; validation `a: 0.4022 -> 0.5977`. Mô tả độ nhạy, chưa phải kiểm định curvature |
| Parametric Approach 3 | `a=0.6118`, `b=0.3882` trên validation loss; ngoại suy `N_opt`/`D_opt` sai khác `-1.95%`/`+1.99%` so với full fit |
| A7 fixed horizon | Cả bốn so sánh S2–S5 đều có loss thấp hơn tại cùng số token; warm-up khác nhau nên không cô lập riêng ảnh hưởng horizon |

## 6. Tái tạo bảng và hình

Chạy từ thư mục gốc. Các lệnh A4 cần GPU để đo throughput; các lệnh còn lại dùng dữ liệu/log đã có.

| Đầu ra | Lệnh |
|---|---|
| EDA TinyStories (`team_a/figures/`) | `python data/eda.py --data_dir data/tinystories --out_dir team_a/figures` |
| Bảng FLOPs A4 | `python team_a/src/flops.py` |
| Đo throughput và tạo bảng A4 | `python team_a/src/bench_throughput.py --micro_bs 8 --precision bf16` rồi `python team_a/src/throughput_report.py` |
| Đường loss A7 (`team_a/figures/a7_kaplan_fixed_150m.png`) | `python team_a/src/ablation.py --plot-only` |
| IsoFLOP plots (train/eval) | `python analysis/isoflop_fit.py --input results --loss train --tag real` và `python analysis/isoflop_fit.py --input results --loss eval --tag real` |
| Power-law plot và bootstrap (train/eval) | `python analysis/bootstrap.py --profiles analysis/outputs/isoflop_total_train_real.json --tag real_train` và `python analysis/bootstrap.py --profiles analysis/outputs/isoflop_total_eval_real.json --tag real` |
| Lower-envelope plot | `python analysis/envelope.py --input results --ablation-dir team_a/results/ablation` |
| Approach 3 contour (`figures/fig_approach3_contour.png`) và 3-source JSON | `python analysis/predict.py` |
| IsoFLOP sensitivity theo non-embedding parameters | `python analysis/isoflop_fit.py --input results --loss eval --parameter-count nonembed --tag real` và lặp lại với `--loss train` |
| Approach 3 sensitivity theo non-embedding parameters | `python analysis/fit_parametric.py --loss-type eval --param-type nonembed --output results/approach3_fit_params_nonembed_eval.json` và lặp lại với `--loss-type train` |
| Slide A (3/4/9) | `python slides/build_member_a_deck.py` |
| Bộ slide cuối 10 trang | `python slides/build_final_deck.py` |
| Demo 1 fallback từ log thật | `python slides/demo1_member_a.py` |

GitHub repository: [nguyenvanank4/chinchilla-scaling-reproduction](https://github.com/nguyenvanank4/chinchilla-scaling-reproduction).

## 7. Mở rộng thí nghiệm và kiểm thử

Các lệnh sau hỗ trợ phần cải tiến nhằm tăng độ bền của kết quả:

```powershell
# Chạy 2-3 seed cho các run trọng tâm
python team_a/src/run_grid.py --runs C1e14_S2 C1e15_S4 C1e16_S6 --seeds 0 17 42 --dry-run

# Sweeps learning rate, warm-up và weight decay
python team_a/src/sensitivity.py --runs C1e14_S2 C1e15_S4 C1e16_S6 --seeds 0 17 42 --dry-run

# A7 theo từng yếu tố riêng biệt
python team_a/src/ablation.py --run --experiment horizon
python team_a/src/ablation.py --run --experiment warmup
python team_a/src/ablation.py --run --experiment seed

# Lưới mở rộng không thay thế lưới 24 run gốc
python team_a/src/run_grid.py --expanded --runs C6e14_S4b --dry-run

# Chạy dashboard so sánh model và sinh tiếp truyện
python -m streamlit run app.py --server.headless true --server.port 8501
```

`EXPANDED_PLAN` bổ sung các ngân sách `6e14`, `6e15` và các mô hình trung gian `S4b`, `S5b`. Nó không được mặc định dùng trong `PLAN`, vì mục đích là giữ lưới 24 run ban đầu có thể đối chiếu.

`team_a/src/sensitivity.py` ghi kế hoạch sweep và run ID theo LR, warm-up, weight decay và seed. `team_a/src/run_grid.py --seeds` thêm hậu tố `_seedX` khi chạy nhiều seed để tránh ghi đè JSON.

Các pipeline phân tích B/C mặc định chỉ dùng 24 run trong lưới chính; JSON có `_seed` được để riêng nhằm tránh làm một số cấu hình có trọng số cao hơn trong fit. Bốn run seed 17 hiện có được so sánh riêng với seed 0 trong `report/member_b_isoflop.md`.

Dashboard lọc checkpoint theo cùng compute budget và seed, cho nhập prompt mở đầu rồi hiển thị phần truyện mỗi GPT sinh ra. Bảng loss validation và N/D cùng IsoFLOP `N_opt` cung cấp căn cứ định lượng; chất lượng một mẫu sinh ngẫu nhiên không chứng minh tính compute-optimal. Các mô hình chỉ train TinyStories, không phải chatbot hỏi-đáp.

Để có seed bổ sung cho các cấu hình tiêu biểu ở `1e14` FLOPs:

```powershell
python team_a/src/run_grid.py --runs C1e14_S2 C1e14_S4 --seeds 17 42 --tag dashboard --micro-bs 16 --precision auto
```

`--tag dashboard` cô lập checkpoint của thí nghiệm khỏi các checkpoint cùng seed đã có. Không dùng checkpoint cũ không rõ nguồn nếu muốn so sánh seed. S1–S4 seed 0 hiện có sẵn; để xem seed mới, chọn cùng seed trong dashboard sau khi run hoàn tất.

`data/prepare.py` ghi vào `meta.json` số truyện validation trùng toàn bộ hoặc trùng 32 prefix token đầu với train. Validation chính thức của TinyStories được coi là holdout; khi dùng `--text_file`, phần đuôi 1% được giữ làm holdout.

Mỗi run JSON bây giờ có hai trường FLOPs:

- `C_flops_6ND`: quy ước `6*N_total*D`.
- `C_flops_appendix_f`: phép đếm chi tiết Appendix F nhân training forward/backward.

`analysis/isoflop_fit.py --compute-accounting appendix-f` cho phép fit bằng accounting chi tiết thay cho `6ND`.

Test tích hợp `analysis/test_integration.py` chạy synthetic JSON -> loader -> IsoFLOP -> PNG -> Markdown report. GitHub Actions trong `.github/workflows/ci.yml` chạy compile, test, test không-Torch và kiểm tra Streamlit khởi động.