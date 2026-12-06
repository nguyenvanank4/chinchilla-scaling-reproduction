# Mảng C — Khớp hàm tham số, Kiểm định ngoại suy & Đối chiếu 3 nguồn (Approach 3)

> **Lưu ý dữ liệu:** `[SỐ LIỆU TẠM TÍNH 13/24 RUN — SẼ CẬP NHẬT KHI ĐỦ 24 RUN]`. Toàn bộ kết quả thực nghiệm trong tài liệu này được khớp trên 13/24 cấu hình đã hoàn thành trong `results/C*.json` (`C=1e14` có 4 điểm, `C=3e14` có 3 điểm, `C=1e15` chưa có run, `C=3e15` có 2 điểm, `C=1e16` có 4 điểm). Các kết quả tái lập lý thuyết (`L0_paper_replication.json`) và kiểm thử tổng hợp (`L0_fit_synthetic_check.json`) là độc lập với tiến độ huấn luyện thực nghiệm.

---

## Abstract

Nghiên cứu này tái lập và kiểm chứng **Approach 3 (Parametric Loss Function Fitting)** từ Hoffmann et al. (2022) trên mô hình ngôn ngữ Transformer cỡ nhỏ huấn luyện với bộ dữ liệu TinyStories (BPE-4096). Bằng cách tham số hóa trong không gian logarit với `logsumexp`, hàm tổn thất Huber ($\delta = 10^{-3}$) và tối ưu đa điểm khởi tạo L-BFGS-B, pipeline tái lập chính xác bộ tham số Eq. 10 trên lưới tổng hợp 24 điểm (sai số tương đối $< 0.15\%$). `[SỐ LIỆU TẠM TÍNH 13/24 RUN — SẼ CẬP NHẬT KHI ĐỦ 24 RUN]` Khi áp dụng trên 13 run thực nghiệm hiện có (loss validation), mô hình khớp được $\hat{L}(N, D) = 1.2770 + 774.82 / N^{0.5158} + 2.4567\times 10^6 / D^{0.8872}$ với $R^2 = 0.9976$ và $\text{RMSE} = 0.0387$, suy ra hệ số tỉ lệ tối ưu $a = 0.6324$, $b = 0.3676$ (tương ứng $a = 0.6570, b = 0.3430$ khi dùng smoothed training loss). Kiểm định ngoại suy từ các ngân sách $C < 10^{16}$ lên $C = 10^{16}$ FLOPs đạt sai số dự đoán loss chỉ $-1.77\%$ ($\text{MAPE} = 2.22\%$ trên 4 điểm holdout), cho thấy khả năng dự báo ổn định mức tổn thất dù phân bổ $(N_{\text{opt}}, D_{\text{opt}})$ còn nhạy với độ phủ dữ liệu ở dải trung gian.

---

## 1. Introduction

Trong bài báo *Training Compute-Optimal Large Language Models* (Hoffmann et al., 2022), câu hỏi trung tâm là: *Với một ngân sách tính toán cố định $C \approx 6ND$, nên phân bổ số tham số mô hình $N$ và số token huấn luyện $D$ theo tỉ lệ $N_{\text{opt}} \propto C^a$, $D_{\text{opt}} \propto C^b$ như thế nào để cực tiểu hóa hàm tổn thất?* Khác với Kaplan et al. (2020) cho rằng nên ưu tiên mở rộng kích thước mô hình mạnh hơn dữ liệu ($a = 0.73, b = 0.27$), nhóm Chinchilla chứng minh qua ba phương pháp độc lập rằng $N$ và $D$ cần tăng gần như đồng đều ($a \approx b \approx 0.50$, cụ thể Approach 3 cho $a = 0.46, b = 0.54$).

Trong phân công của Nhóm 17, **Mảng C** đảm nhiệm:
1. Tái lập chuẩn đối chiếu lý thuyết từ bài báo gốc (**Mức L0**: Eq. 4, Eq. 10, Table 3, Table A3, đối chiếu Gopher vs. Chinchilla).
2. Hiện thực hóa **Approach 3** qua khớp hàm tham số $\hat{L}(N, D)$ trên không gian logarit với Huber loss và kiểm chứng khả năng khôi phục tham số trên dữ liệu tổng hợp.
3. Trực quan hóa bề mặt tổn thất $\hat{L}(N, D)$ bằng biểu đồ đường đồng mức (**C5**), kiểm định khả năng ngoại suy sang ngân sách lớn hơn (**C6**), tổng hợp đối chiếu 3 nguồn (Bài báo gốc vs. Approach 2 IsoFLOP vs. Approach 3 Parametric) và xây dựng công cụ tính phân bổ tối ưu `predict_optimal_allocation(C_flops)` (**C7**).

---

## 2. Methods

### 2.4. Approach 3: Khớp hàm tổn thất tham số, Ngoại suy & Đối chiếu 3 nguồn

#### 2.4.1. Mô hình tham số và Công thức nghiệm đóng (Eq. 2, Eq. 4, Eq. 10)
Approach 3 mô hình hóa tổn thất cuối cùng như tổng của ba thành phần: entropy bất khả giản của dữ liệu ($E$), sai số xấp xỉ hữu hạn tham số ($A/N^\alpha$) và sai số hữu hạn dữ liệu ($B/D^\beta$):

$$\hat{L}(N, D) = E + \frac{A}{N^\alpha} + \frac{B}{D^\beta}$$

Dưới ràng buộc ngân sách tính toán $C = 6ND$, bài toán cực tiểu hóa $\hat{L}(N, D)$ có nghiệm giải tích dạng lũy thừa (Eq. 4):

$$N_{\text{opt}}(C) = G \left(\frac{C}{6}\right)^a, \qquad D_{\text{opt}}(C) = G^{-1} \left(\frac{C}{6}\right)^b$$

trong đó:

$$a = \frac{\beta}{\alpha + \beta}, \qquad b = \frac{\alpha}{\alpha + \beta}, \qquad G = \left(\frac{\alpha A}{\beta B}\right)^{\frac{1}{\alpha + \beta}}, \qquad a + b = 1$$

#### 2.4.2. Tham số hóa ổn định số & Tối ưu L-BFGS-B (`analysis/fit_parametric.py`)
Để đảm bảo tính dương của $(E, A, B)$ và tránh tràn số khi tối ưu trên nhiều bậc độ lớn, ta tham số hóa $\theta = (e, a_{\log}, b_{\log}, \alpha, \beta)$ với $E = e^e$, $A = e^{a_{\log}}$, $B = e^{b_{\log}}$, $\alpha, \beta \in [10^{-4}, 5.0]$. Giá trị log-loss dự đoán được tính qua `logsumexp`:

$$\log \hat{L}(N_i, D_i) = \text{logsumexp}\big(e,\; a_{\log} - \alpha \ln N_i,\; b_{\log} - \beta \ln D_i\big)$$

Hàm mục tiêu sử dụng **Huber loss** ($\delta = 10^{-3}$) trên phần dư logarit $r_i = \log \hat{L}(N_i, D_i) - \log L_i$:

$$\min_{\theta} \sum_{i=1}^{M} \text{Huber}_\delta\big(\log \hat{L}(N_i, D_i) - \log L_i\big)$$

Gradient giải tích theo từng thành phần của $\theta$ được tính chính xác qua trọng số softmax $w_k = \exp(u_k - \log \hat{L})$ và truyền trực tiếp vào thuật toán **L-BFGS-B** (`jac=True`) trên lưới đa điểm khởi tạo $3^5 = 243$ điểm (`DEFAULT_INIT_GRID`) để tránh cực tiểu địa phương. Module đọc trực tiếp log Schema 1.0 (`results/C*.json`), hỗ trợ chọn `--loss-type` (`eval` mặc định hoặc `train`) và `--param-type` (`total` mặc định hoặc `nonembed`).

#### 2.4.3. Đường đồng mức, Kiểm định ngoại suy & Đối chiếu 3 nguồn (`analysis/predict.py`)
- **C5 (Contour Plot):** Vẽ đường đồng mức $\hat{L}(N, D)$ trên mặt phẳng $(\log_{10} N, \log_{10} D)$ kèm các đường IsoFLOP $C = 6ND$, điểm thực nghiệm và đường biên hiệu quả $(N_{\text{opt}}(C), D_{\text{opt}}(C))$.
- **C6 (Kiểm định ngoại suy):** Tách tập dữ liệu làm 2 phần: chỉ fit trên các run có $C < 10^{16}$ để dự đoán phân bổ tối ưu $(N_{\text{opt}}, D_{\text{opt}}, \hat{L})$ tại $C = 10^{16}$, sau đó tính sai số phần trăm so với mô hình fit trên toàn bộ dữ liệu và đo `RMSE`, `MAE`, `MAPE` trên các điểm holdout $C = 10^{16}$.
- **C7 (So sánh 3 nguồn & Calculator):** Tổng hợp từ `results/L0_paper_replication.json`, các file đầu ra của Mảng B trong `analysis/outputs/`, và kết quả Approach 3; cung cấp hàm `predict_optimal_allocation(C_flops)` cho notebook demo.

---

## 3. Results

### 3.3. Kết quả Mảng C (L0, Approach 3 Fit, Ngoại suy & Đối chiếu 3 nguồn)

#### 3.3.1. Kiểm chứng L0: Tái lập bài báo gốc & Khôi phục tham số tổng hợp
Từ `results/L0_paper_replication.json`, bộ tham số Eq. 10 của Hoffmann et al. (2022) ($E=1.69, A=406.4, B=410.7, \alpha=0.34, \beta=0.28$) cho nghiệm đóng $a = 0.451613$, $b = 0.548387$, $G = 1.344711$. Tại ngân sách của Gopher/Chinchilla ($C = 5.76\times 10^{23}$ FLOPs), Chinchilla ($70\text{B}$ tham số, $1.4\text{T}$ token, $D/N = 20$) đạt loss dự đoán `1.9366` thấp hơn rõ rệt so với Gopher ($280\text{B}$ tham số, $300\text{B}$ token, $D/N = 1.07$, loss `1.9933`).

Khi kiểm thử `fit_parametric.py --test-synthetic` trên lưới 24 điểm tổng hợp ($S1$–$S8 \times C \in \{10^{14}, 10^{15}, 10^{16}\}$, nhiễu Gaussian $\sigma = 0.002$, `seed=42`), bộ tối ưu khôi phục chính xác toàn bộ 8 tham số với sai số tối đa chỉ `0.148%` (`RMSE vs noiseless = 0.000588`):

| Tham số | Giá trị gốc (Eq. 10) | Giá trị khôi phục | Sai số tuyệt đối | Sai số (%) |
| :--- | :---: | :---: | :---: | :---: |
| $E$ | 1.690000 | 1.689089 | 0.000911 | 0.054% |
| $A$ | 406.400000 | 406.067990 | 0.332010 | 0.082% |
| $B$ | 410.700000 | 410.092223 | 0.607777 | 0.148% |
| $\alpha$ | 0.340000 | 0.339937 | 0.000063 | 0.018% |
| $\beta$ | 0.280000 | 0.279897 | 0.000103 | 0.037% |
| $a$ | 0.451613 | 0.451567 | 0.000046 | 0.010% |
| $b$ | 0.548387 | 0.548433 | 0.000046 | 0.008% |
| $G$ | 1.344711 | 1.346657 | 0.001947 | 0.145% |

#### 3.3.2. Khớp hàm tham số trên dữ liệu thực nghiệm TinyStories (C5)
`[SỐ LIỆU TẠM TÍNH 13/24 RUN — SẼ CẬP NHẬT KHI ĐỦ 24 RUN]`

Trên 13 run thật (`loss_type=eval`, `param_type=total`), mô hình khớp đạt `Huber loss = 8.042e-05`, `RMSE = 0.038668`, `MAE = 0.017017`, `R² = 0.997613` với các tham số:
- $E = 1.277008$, $A = 774.8190$, $B = 2456691.8880$, $\alpha = 0.515841$, $\beta = 0.887242$
- Suy ra theo Eq. 4: $a = 0.632352$, $b = 0.367648$, $G = 0.002172$ (với `loss_type=train`: $a = 0.656998$, $b = 0.343002$).
- Biểu đồ đường đồng mức và đường biên hiệu quả được xuất tại [fig_approach3_contour.png](file:///d:/Last%20year/hk1/HTTM/DuanCK/chinchilla-scaling-reproduction/figures/fig_approach3_contour.png).

#### 3.3.3. Kiểm định ngoại suy $C < 10^{16} \rightarrow C = 10^{16}$ (C6)
`[SỐ LIỆU TẠM TÍNH 13/24 RUN — SẼ CẬP NHẬT KHI ĐỦ 24 RUN]`

Khi chỉ huấn luyện bộ khớp trên **9 run** có $C < 10^{16}$ và giữ lại **4 run** tại $C = 10^{16}$ làm tập holdout:

| Đại lượng tại $C = 10^{16}$ | Ngoại suy ($C < 10^{16}$) | Fit toàn bộ (13 run) | Sai số (%) |
| :--- | :---: | :---: | :---: |
| $N_{\text{opt}}$ | 12,342,049 | 9,170,036 | +34.59% |
| $D_{\text{opt}}$ | 135,039,702 | 181,751,379 | -25.70% |
| $D_{\text{opt}} / N_{\text{opt}}$ | 10.94 | 19.82 | -44.80% |
| Loss dự đoán ($\hat{L}$) | 1.5628 | 1.5909 | -1.77% |

Độ chính xác dự đoán loss trên 4 điểm thực nghiệm holdout tại $C = 10^{16}$: `RMSE = 0.0448`, `MAE = 0.0368`, `MAPE = 2.22%`.

#### 3.3.4. Bảng đối chiếu 3 nguồn (C7)
`[SỐ LIỆU TẠM TÍNH 13/24 RUN — SẼ CẬP NHẬT KHI ĐỦ 24 RUN]`

| Nguồn | $a$ | $b$ | Hệ số nhân $10\times C$ ($N$ / $D$) | $N_{\text{opt}}$ @ $10^{16}$ | $D/N$ @ $10^{16}$ |
| :--- | :---: | :---: | :---: | :---: | :---: |
| Paper Eq. 10 (Hoffmann et al., 2022) | 0.4516 | 0.5484 | 2.829× / 3.535× | 10,069,598 | 16.44 |
| Paper Approach 3 (Table A3) | 0.4600 | 0.5400 | 2.884× / 3.467× | — | — |
| Kaplan et al. (2020) | 0.7300 | 0.2700 | 5.370× / 1.862× | — | — |
| Approach 2 — IsoFLOP (`eval`) | 0.5720 | 0.4280 | 3.732× / 2.679× | 8,419,127 | 23.51 |
| Approach 2 — IsoFLOP (`train`) | 0.5759 | 0.4241 | 3.766× / 2.655× | 8,570,734 | 22.69 |
| Approach 3 — Parametric (`eval`, `total`) | 0.6324 | 0.3676 | 4.289× / 2.332× | 9,170,036 | 19.82 |
| Approach 3 — Parametric (`train`, `total`) | 0.6570 | 0.3430 | 4.539× / 2.203× | 10,210,108 | 15.99 |

---

## 4. Discussion

### 4.3. Phân tích kết quả Approach 3 & Lý giải độ lệch so với bài báo gốc

1. **Độ khớp nội suy cao nhưng tỉ lệ $a/b$ nghiêng về $N$ hơn bài báo gốc:** `[SỐ LIỆU TẠM TÍNH 13/24 RUN — SẼ CẬP NHẬT KHI ĐỦ 24 RUN]` Cả Approach 2 ($a \approx 0.572$–$0.576$) và Approach 3 ($a \approx 0.632$–$0.657$) trên dữ liệu TinyStories đều cho $a > 0.50$, tức nằm giữa Chinchilla ($0.46$) và Kaplan ($0.73$). Nguyên nhân chính có 3 yếu tố:
   - **Thang mô hình nhỏ & tỉ lệ embedding lớn:** Ở dải $S1$–$S4$ ($0.46\text{M}$–$3.44\text{M}$ tham số), embedding chiếm tỉ trọng lớn trong `N_total`, và việc học trên bộ từ vựng nhỏ `vocab=4096` với truyện ngắn TinyStories có entropy giới hạn ($E \approx 1.28$ thấp hơn mức $1.69$ của MassiveText) làm thành phần dữ liệu $B/D^\beta$ bão hòa nhanh hơn ($\beta \approx 0.89$).
   - **Độ phủ lưới chưa đầy đủ (13/24 run):** Toàn bộ ngân sách trung tâm $C = 10^{15}$ (5 run) chưa có dữ liệu và $C = 3\times 10^{15}$ mới có 2 điểm, khiến việc ước lượng riêng $\alpha, \beta$ ở vùng chuyển tiếp kém ràng buộc hơn.
2. **Ý nghĩa kiểm định ngoại suy (C6):** `[SỐ LIỆU TẠM TÍNH 13/24 RUN — SẼ CẬP NHẬT KHI ĐỦ 24 RUN]` Khi bỏ hoàn toàn cụm $C = 10^{16}$ khỏi tập fit, mô hình vẫn dự đoán loss ở $C = 10^{16}$ với sai số chỉ `2.22%` MAPE (`-1.77%` tại điểm tối ưu), chứng minh dạng hàm cộng $E + A/N^\alpha + B/D^\beta$ nắm bắt tốt xu hướng giảm loss theo compute. Tuy nhiên, độ lệch $+34.59\%$ ở $N_{\text{opt}}$ cho thấy để ước lượng ổn định điểm tối ưu khi ngoại suy 10× compute, cần lấp đầy dữ liệu ở dải $10^{15}$–$3\times 10^{15}$ FLOPs.
3. **Tính nhất quán giữa hai phương pháp trên cùng dữ liệu:** Tại $C = 10^{16}$, Approach 3 (`eval`) đề xuất $N_{\text{opt}} \approx 9.17\text{M}$ ($D/N \approx 19.82$), rất sát với Approach 2 IsoFLOP ($N_{\text{opt}} \approx 8.42\text{M}$–$8.57\text{M}$, $D/N \approx 22.69$–$23.51$) và gần quy tắc kinh nghiệm ~20 tokens/parameter của Chinchilla.

---

## 5. Conclusion

Mảng C đã hoàn thiện trọn vẹn pipeline phân tích lý thuyết và thực nghiệm cho **Approach 3**:
- Tái lập chính xác L0 từ Hoffmann et al. (2022) và vượt qua kiểm định khôi phục tham số synthetic với sai số $< 0.15\%$.
- Khớp thành công bề mặt tổn thất $\hat{L}(N, D)$ trên dữ liệu Schema 1.0 (`R² = 0.9976`, `RMSE = 0.0387`, `[SỐ LIỆU TẠM TÍNH 13/24 RUN — SẼ CẬP NHẬT KHI ĐỦ 24 RUN]`), xuất biểu đồ đường đồng mức 300 DPI, kiểm định ngoại suy C6 (`MAPE = 2.22%`), bảng đối chiếu 3 nguồn C7 và hàm calculator `predict_optimal_allocation(C_flops)`.
- Toàn bộ 12 unit test trong `analysis/test_parametric.py` đều pass. Khi bổ sung đủ 11 run còn lại (đặc biệt dải `1e15`), chỉ cần chạy lại `python analysis/fit_parametric.py` và `python analysis/predict.py` để tự động cập nhật toàn bộ tham số, biểu đồ và bảng đối chiếu.

---

## References

1. Hoffmann, J., Borgeaud, S., Mensch, A., Buchatskaya, E., Cai, T., Rutherford, E., ... & Sifre, L. (2022). *Training Compute-Optimal Large Language Models*. arXiv preprint arXiv:2203.15556.
2. Kaplan, J., McCandlish, S., Henighan, T., Brown, T. B., Chess, B., Child, R., ... & Amodei, D. (2020). *Scaling Laws for Neural Language Models*. arXiv preprint arXiv:2001.08361.
3. Eldan, R., & Li, Y. (2023). *TinyStories: How Small Can Language Models Be and Still Speak Coherent English?* arXiv preprint arXiv:2305.07759.

