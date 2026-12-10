# Mảng C — Khớp hàm tham số, Kiểm định ngoại suy & Đối chiếu 3 nguồn (Approach 3)

> **Trạng thái dữ liệu:** Đã hoàn tất **24/24 run thực nghiệm** trong `results/C*.json` phủ đủ 5 mức ngân sách compute (`C=1e14`: 4 run, `C=3e14`: 5 run, `C=1e15`: 5 run, `C=3e15`: 5 run, `C=1e16`: 5 run), bên cạnh bộ kiểm chứng lý thuyết `results/L0_paper_replication.json` và kiểm thử tổng hợp `results/L0_fit_synthetic_check.json`.

---

## Abstract

Nghiên cứu này tái lập và kiểm chứng **Approach 3 (Parametric Loss Function Fitting)** từ Hoffmann et al. (2022) trên mô hình ngôn ngữ Transformer cỡ nhỏ huấn luyện với bộ dữ liệu TinyStories (BPE-4096). Bằng cách tham số hóa trong không gian logarit với `logsumexp`, hàm tổn thất Huber ($\delta = 10^{-3}$) và tối ưu đa điểm khởi tạo L-BFGS-B, pipeline tái lập chính xác bộ tham số Eq. 10 trên lưới tổng hợp 24 điểm (sai số tương đối $< 0.15\%$). Khi áp dụng trên toàn bộ **24/24 run thực nghiệm** (loss validation), mô hình khớp được $\hat{L}(N, D) = 1.2815 + 926.96 / N^{0.5303} + 2241983.42 / D^{0.8810}$ với $R^2 = 0.9153$, $\text{RMSE} = 0.2147$ và $\text{MAE} = 0.0991$, suy ra hệ số tỉ lệ tối ưu $a = 0.6242$, $b = 0.3758$ (tương ứng $a = 0.6002, b = 0.3998$ khi dùng smoothed training loss). Kiểm định ngoại suy từ 19 run có $C < 10^{16}$ lên ngân sách $C = 10^{16}$ FLOPs đạt sai số dự báo phân bổ tối ưu chỉ **$-3.13\%$** đối với $N_{\text{opt}}$, **$+3.23\%$** đối với $D_{\text{opt}}$ và **$+2.01\%$** đối với loss dự đoán, khẳng định độ ổn định của Approach 3 khi dữ liệu phủ đủ lưới trung gian.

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
- **C6 (Kiểm định ngoại suy):** Tách tập dữ liệu làm 2 phần: chỉ fit trên 19 run có $C < 10^{16}$ để dự đoán phân bổ tối ưu $(N_{\text{opt}}, D_{\text{opt}}, \hat{L})$ tại $C = 10^{16}$, sau đó tính sai số phần trăm so với mô hình fit trên toàn bộ 24 run và đo `RMSE`, `MAE`, `MAPE` trên 5 điểm holdout tại $C = 10^{16}$ (`S4`–`S8`).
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

#### 3.3.2. Khớp hàm tham số trên dữ liệu thực nghiệm TinyStories — Đủ 24/24 run (C5)

Trên toàn bộ **24/24 run thật** (`loss_type=eval`, `param_type=total`), mô hình khớp đạt `Huber loss = 8.856e-04`, `RMSE = 0.2147`, `MAE = 0.0991`, `R² = 0.9153` với các tham số:
- $E = 1.2815$, $A = 926.96$, $B = 2241983.42$, $\alpha = 0.5303$, $\beta = 0.8810$
- Suy ra theo Eq. 4: $a = 0.6242$, $b = 0.3758$, $G = 0.002795$ (với `loss_type=train`: $E = 1.2730, A = 1510.76, B = 1553651.34, \alpha = 0.5702, \beta = 0.8562 \Rightarrow a = 0.6002, b = 0.3998$).
- Biểu đồ đường đồng mức và đường biên hiệu quả được xuất tại [fig_approach3_contour.png](file:///d:/Last%20year/hk1/HTTM/DuanCK/chinchilla-scaling-reproduction/figures/fig_approach3_contour.png).

#### 3.3.3. Kiểm định ngoại suy $C < 10^{16} \rightarrow C = 10^{16}$ (C6)

Khi chỉ huấn luyện bộ khớp trên **19 run** có $C < 10^{16}$ (phủ đủ 4 ngân sách $10^{14}, 3\times 10^{14}, 10^{15}, 3\times 10^{15}$) và giữ lại **5 run** tại $C = 10^{16}$ (`S4`–`S8`) làm tập holdout:

| Đại lượng tại $C = 10^{16}$ | Ngoại suy ($C < 10^{16}$, 19 run) | Fit toàn bộ (24 run) | Sai số (%) |
| :--- | :---: | :---: | :---: |
| $N_{\text{opt}}$ | 8,602,340 | 8,880,085 | **-3.13%** |
| $D_{\text{opt}}$ | 193,745,739 | 187,685,892 | **+3.23%** |
| $D_{\text{opt}} / N_{\text{opt}}$ | 22.52 | 21.14 | +6.56% |
| Loss dự đoán ($\hat{L}$) | 1.6201 | 1.5883 | +2.01% |

Đánh giá trên 5 điểm thực nghiệm holdout tại $C = 10^{16}$: `RMSE = 0.2407`, `MAE = 0.1332`, `MAPE = 5.95%`. Cụ thể, bốn điểm quanh vùng tối ưu (`C1e16_S4`–`S7`) có sai số dự đoán rất thấp chỉ `1.64%`–`2.22%`, trong khi điểm cực đoan thiếu dữ liệu `C1e16_S8` (Mini-Gopher, 51.8M tham số nhưng chỉ 32.2M token, $D/N = 0.62$) có loss quan sát `2.4670` cao hơn mức dự báo `1.9329` (`-21.65%`).

#### 3.3.4. Bảng đối chiếu 3 nguồn (C7)

| Nguồn | $a$ | $b$ | Hệ số nhân $10\times C$ ($N$ / $D$) | $N_{\text{opt}}$ @ $10^{16}$ | $D/N$ @ $10^{16}$ |
| :--- | :---: | :---: | :---: | :---: | :---: |
| Paper Eq. 10 (Hoffmann et al., 2022) | 0.4516 | 0.5484 | 2.829× / 3.535× | 10,069,598 | 16.44 |
| Paper Approach 3 (Table A3) | 0.4600 | 0.5400 | 2.884× / 3.467× | — | — |
| Kaplan et al. (2020) | 0.7300 | 0.2700 | 5.370× / 1.862× | — | — |
| Approach 2 — IsoFLOP (`eval`, 24 run) | 0.5707 | 0.4293 | 3.722× / 2.687× | 8,453,853 | 23.32 |
| Approach 2 — IsoFLOP (`train`, 24 run) | 0.5700 | 0.4300 | 3.715× / 2.692× | 8,497,108 | 23.08 |
| Approach 3 — Parametric (`eval`, `total`) | 0.6242 | 0.3758 | 4.210× / 2.376× | 8,880,085 | 21.14 |
| Approach 3 — Parametric (`train`, `total`) | 0.6002 | 0.3998 | 3.983× / 2.511× | 7,965,335 | 26.27 |

#### 3.3.5. Phân tích biến thể Non-Embedding — Mức L3 (`--param-type nonembed`)

Để tách ảnh hưởng của ma trận embedding dùng chung ($V \times d$, với $V = 4096$) khỏi lõi khối Transformer ($N_{\text{nonembed}} = 12 L d^2$), ta khớp lại Approach 3 theo $N_{\text{nonembed}}$ cho cả `eval` và `train` (lưu tại `results/approach3_fit_params_nonembed_eval.json` và `results/approach3_fit_params_nonembed_train.json`) và đối chiếu với IsoFLOP `nonembed`:

| Biến thể Approach 3 | $E$ | $A$ | $B$ | $\alpha$ | $\beta$ | $a$ | $b$ | $R^2$ | RMSE | MAE |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `total` (`eval`) | 1.2815 | 926.96 | 2,241,983.42 | 0.5303 | 0.8810 | **0.6242** | 0.3758 | 0.9153 | 0.2147 | 0.0991 |
| `nonembed` (`eval`) | 1.2166 | 84.60 | 2,161,074.42 | **0.3653** | 0.8786 | **0.7063** | 0.2937 | 0.9151 | 0.2149 | 0.1006 |
| `total` (`train`) | 1.2730 | 1,510.76 | 1,553,651.34 | 0.5702 | 0.8562 | **0.6002** | 0.3998 | — | — | — |
| `nonembed` (`train`) | 1.2174 | 118.51 | 1,561,162.43 | **0.3961** | 0.8565 | **0.6838** | 0.3162 | 0.9278 | 0.2001 | 0.0993 |

*Đối chiếu với IsoFLOP `nonembed` (Mảng B, 24/24 run):* IsoFLOP cho $a = 0.6837$ (`eval`) và $a = 0.6829$ (`train`) — gần như trùng khớp với mức `a = 0.6838` của Approach 3 (`train`, `nonembed`).

---

## 4. Discussion

### 4.3. Phân tích kết quả 24/24 run, biến thể `nonembed` & Lý giải độ lệch so với bài báo gốc

1. **Bước nhảy vọt về độ ổn định ngoại suy khi đủ 24/24 run (C6):** Khi bổ sung đầy đủ cụm $C = 10^{15}$ (5 run) và hoàn thiện $C = 3\times 10^{15}$ (5 run), sai số ngoại suy phân bổ tối ưu tại $C = 10^{16}$ giảm mạnh từ `+34.59%` xuống còn **$-3.13\%$** cho $N_{\text{opt}}$ và **$+3.23\%$** cho $D_{\text{opt}}$, đồng thời loss tối ưu chỉ lệch `+2.01%`. Điều này cho thấy các ngân sách trung gian đóng vai trò then chốt giúp tách bạch độ cong của hai thành phần $A/N^\alpha$ và $B/D^\beta$.
2. **Ảnh hưởng của vùng thiếu dữ liệu cực đoan (`S8` / Mini-Gopher) lên $R^2$:** Với 24/24 run, giá trị $R^2 = 0.9153$ ($\text{RMSE} = 0.2147$) thấp hơn mức $0.9976$ ở tập 13 run trước đó chủ yếu do xuất hiện các cấu hình bị *under-trained* rất nặng ở rìa phải (như `C1e16_S8` với $0.62$ token/tham số, loss `2.4670`; `C3e15_S7` và `C1e15_S6` có ít bước tối ưu). Hàm Huber ($\delta = 10^{-3}$) đã chủ động giảm trọng số của các ngoại lệ này để giữ bề mặt khớp cực kỳ chính xác quanh thung lũng tối ưu (sai số ở `C1e16_S4`–`S7` chỉ từ `0.05%` đến `0.26%` trên full fit).
3. **Vị trí của nghiệm thực nghiệm giữa Chinchilla và Kaplan:** Trên TinyStories (`vocab=4096`), Approach 3 cho $a = 0.6242$ (`eval`) và $a = 0.6002$ (`train`), nhất quán chặt chẽ với Approach 2 IsoFLOP trên đủ 24/24 run ($a = 0.5700$–$0.5707$, khoảng bootstrap 10–90% `[0.5539, 0.6150]`) và nằm giữa Chinchilla ($0.46$–$0.49$) với Kaplan ($0.73$). Đáng chú ý, tại $C = 10^{16}$ FLOPs, cả hai phương pháp thực nghiệm đều hội tụ rất gần quy tắc kinh nghiệm của Chinchilla: Approach 3 (`eval`) đề xuất $N_{\text{opt}} \approx 8.88\text{M}$ với tỉ lệ **$D/N \approx 21.14$** tokens/parameter (so với `23.08`–`23.32` của IsoFLOP).
4. **Lý giải sự dịch chuyển khi loại bỏ Embedding (`total` vs. `nonembed` — Mức L3):** Ở lưới mô hình cỡ nhỏ $S1$–$S8$, ma trận embedding dùng chung ($4096 \times d$) chiếm tỷ trọng rất lớn ở các mô hình nhỏ (`57.1%` tổng tham số ở `S1` $458\text{K}$ và `47.1%` ở `S2` $836\text{K}$), nhưng giảm nhanh chỉ còn `5.1%` ở `S8` ($51.77\text{M}$). Do đó, khi chuyển sang `nonembed`, biến $N_{\text{nonembed}}$ trải rộng hơn gấp đôi về tỉ số (`250×` từ `S1` đến `S8` thay vì `112.9×` ở `N_total`), khiến hệ số suy giảm theo kích thước $\alpha$ giảm mạnh từ `0.5303` xuống **`0.3653`** (`eval`, rất gần giá trị `0.34` của Chinchilla!), trong khi $\beta \approx 0.8786$ giữ nguyên vì số token $D$ không đổi. Hệ quả toán học theo Eq. 4 là $a = \beta / (\alpha + \beta)$ tăng từ `0.6242` lên `0.7063` (`eval`) và từ `0.6002` lên `0.6838` (`train`), khớp gần như tuyệt đối với IsoFLOP `nonembed` (`0.6829`–`0.6837`). Điều này cho thấy phần chênh lệch $a > 0.50$ trên TinyStories đến từ **hai cơ chế tách biệt**: (i) số mũ dữ liệu $\beta \approx 0.86$–$0.88$ cao hơn đáng kể so với MassiveText (`0.28`) do độ phức tạp từ vựng hạn chế của TinyStories (`vocab=4096`), và (ii) chi phí cố định của embedding ở quy mô sub-million parameter làm nén dải biến thiên của $N_{\text{total}}$.

---

## 5. Conclusion

Mảng C đã hoàn thiện toàn bộ quy trình lý thuyết và thực nghiệm trên đủ **24/24 run** cho **Approach 3**:
- Tái lập chính xác L0 từ Hoffmann et al. (2022) và khôi phục tham số trên dữ liệu tổng hợp với sai số $< 0.15\%$.
- Khớp bề mặt tổn thất $\hat{L}(N, D)$ trên toàn bộ 24/24 run thực nghiệm (`E=1.2815, A=926.96, B=2241983.42, alpha=0.5303, beta=0.8810`, suy ra `a=0.6242, b=0.3758`, `R²=0.9153`), xuất biểu đồ contour 300 DPI [fig_approach3_contour.png](file:///d:/Last%20year/hk1/HTTM/DuanCK/chinchilla-scaling-reproduction/figures/fig_approach3_contour.png).
- Kiểm định ngoại suy C6 ($C < 10^{16} \rightarrow C = 10^{16}$) đạt sai số phân bổ tối ưu chỉ **$-3.13\%$** ($N_{\text{opt}}$) và **$+3.23\%$** ($D_{\text{opt}}$); hoàn thiện bảng đối chiếu 3 nguồn C7, hàm calculator `predict_optimal_allocation(C_flops)` và vượt qua 12/12 unit test trong `analysis/test_parametric.py`.

---

## References

1. Hoffmann, J., Borgeaud, S., Mensch, A., Buchatskaya, E., Cai, T., Rutherford, E., ... & Sifre, L. (2022). *Training Compute-Optimal Large Language Models*. arXiv preprint arXiv:2203.15556.
2. Kaplan, J., McCandlish, S., Henighan, T., Brown, T. B., Chess, B., Child, R., ... & Amodei, D. (2020). *Scaling Laws for Neural Language Models*. arXiv preprint arXiv:2001.08361.
3. Eldan, R., & Li, Y. (2023). *TinyStories: How Small Can Language Models Be and Still Speak Coherent English?* arXiv preprint arXiv:2305.07759.
