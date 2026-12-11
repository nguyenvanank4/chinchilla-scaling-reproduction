# Mảng B — IsoFLOP (Approach 2)

## Phương pháp và hiện thực

Với mỗi ngân sách, `analysis/isoflop_fit.py` fit loss cuối theo đa thức bậc hai của `ln(N)`. Để so sánh đúng Approach 2 của bài báo, dùng loss train cuối đã làm mượt Gaussian cửa sổ 10 (`--loss train`); loss validation được chạy riêng như một phân tích nhạy cảm (`--loss eval`). Đáy được đổi về `N_opt`; `D_opt` được tính từ FLOPs thực tế theo `C = 6ND`. Nếu có dưới ba kích thước mô hình, hoặc parabol không lồi, chương trình ghi trạng thái/cảnh báo thay vì xuất một đáy không đáng tin cậy. Đáy ngoài khoảng N đã chạy được đánh dấu là ngoại suy.

`analysis/load_results.py` kiểm tra trạng thái run, loss, thông tin N/D/C và sai số giữa FLOPs ghi trong JSON với `6*N_total*D_tokens`; synthetic được loại khỏi kết quả thực nghiệm mặc định. `analysis/bootstrap.py` fit hồi quy log-log `N_opt(C)` và `D_opt(C)`; bootstrap lấy không hoàn lại 80% số ngân sách fit được trong 100 lần, rồi báo phân vị 10–90%. Với năm ngân sách thực nghiệm, mỗi mẫu gồm bốn minima và chỉ có năm tập con khác nhau; vì vậy khoảng này vẫn là mô tả thô theo ngân sách, không phải ước lượng biến thiên giữa các lần huấn luyện độc lập.

## Kiểm chứng pipeline bằng Eq. 10

Sinh 24 điểm theo lưới của repo, dùng `E=1.69`, `A=406.4`, `B=410.7`, `alpha=0.34`, `beta=0.28`, seed 17 và nhiễu Gaussian tương đối 0.2%. Các tham số này cho dự đoán giải tích `a=beta/(alpha+beta)=0.4516`, `b=0.5484`.

| Đại lượng từ dữ liệu synthetic | Kết quả |
|---|---:|
| Hệ số hồi quy `a` | 0.4480 |
| Hệ số hồi quy `b` | 0.5520 |
| Khoảng bootstrap 10–90% của `a` | [0.4437, 0.4547] |
| Khoảng bootstrap 10–90% của `b` | [0.5453, 0.5563] |
| Token/tham số trung bình tại các đáy | 12.9 |

Pipeline thu hồi gần hệ số giải tích, nhưng kết quả trên là synthetic có chủ đích; không được diễn giải như phép đo TinyStories. Các đầu ra tái lập nằm trong `analysis/outputs/`, hình power law là `analysis/outputs/scaling_power_law_synthetic.png`.

## Trạng thái dữ liệu huấn luyện hiện có (Đủ 24/24 run)

Lưới hiện có đủ 24/24 run hợp lệ, không có lỗi schema/FLOPs hay ngân sách bị thiếu. Fit parabol thành công ở cả năm ngân sách:

| C (FLOPs) | Số điểm | N_opt | D_opt (token) | Ghi chú |
|---:|---:|---:|---:|---|
| `1e14` | 4 | `6.61e5` | `2.52e7` | Loss fit 2.623 |
| `3e14` | 5 | `1.01e6` | `4.96e7` | Loss fit 2.165 |
| `1e15` | 5 | `2.09e6` | `7.98e7` | Loss fit 1.808 |
| `3e15` | 5 | `4.23e6` | `1.18e8` | Loss fit 1.610 |
| `1e16` | 5 | `8.47e6` | `1.97e8` | Loss fit 1.406 |

Hồi quy log-log trên cả năm ngân sách từ loss train đã làm mượt cho `a=0.5682`, `b=0.4318` (`R²_N=0.994`, `R²_D=0.990`, trung bình `D/N=35.3`). Bootstrap phân vị 10–90% cho `a` là `[0.5527, 0.6102]`, `b` là `[0.3898, 0.4473]`. Phân tích nhạy cảm trên loss validation cho `a=0.5687`, `b=0.4313` (`R²_N=0.995`, `R²_D=0.992`, `D/N=34.8`), với khoảng tương ứng `[0.5565, 0.6056]` và `[0.3944, 0.4435]`. Cả hai khoảng của nhóm đều cao hơn khoảng `a` công bố `[0.462, 0.534]`; do số ngân sách, quy mô mô hình và miền compute khác nhau, đây là so sánh mô tả chứ không phải kiểm định trực tiếp.

Trong PDF gốc, Approach 2 báo `a=0.49` (10–90%: `0.462–0.534`) và `b=0.51` (`0.483–0.529`), Table 2. Bài báo dùng 9 ngân sách `6e18`–`3e21` FLOPs; nhóm dùng 5 ngân sách thấp hơn nhiều (`1e14`–`1e16`) và TinyStories. Ước lượng điểm của nhóm nghiêng về tăng tham số nhanh hơn (`a` cao hơn 0.08) và hai khoảng bootstrap không chồng lấp; tuy nhiên, do khác biệt lớn về số ngân sách, quy mô mô hình và miền compute, đây chỉ là so sánh mô tả chứ không phải bằng chứng bác bỏ kết quả bài báo. Mức độ chính xác của hai khoảng cũng không thể so trực tiếp do số ngân sách và quy mô mẫu khác nhau. Tham chiếu: Hoffmann et al. (2022), arXiv:2203.15556v1, Sec. 3.2 (PDF p. 6), Table 2 (PDF p. 8).

Phân tích nhạy cảm dùng loss train và `N_nonembed` cho trục kích thước cho các đáy lần lượt khoảng `3.40e5`, `5.56e5`, `1.34e6`, `3.27e6`, `7.05e6` tại năm ngân sách tăng dần. `D` tương ứng vẫn được suy từ compute thực tế với `N_total`, không coi embedding bị loại khỏi FLOPs. Vì `N_opt` được hồi quy theo `N_nonembed` trong khi `D_opt` suy từ `C / (6 * N_total_at_opt)`, tổng hai số mũ trong kiểm tra nhạy cảm `nonembed` (`a≈0.681`, `b≈0.445`) lớn hơn 1 (`a + b ≠ 1`) là hoàn toàn nhất quán theo định nghĩa. Đây là phân tích nhạy cảm về cách đếm tham số, không phải một phép đo compute mới.

Envelope exploratory kết hợp 24 log run và 5 file A7 có 397 quan sát loss, gom theo các bin log-compute rộng 0.25 thập kỷ để chọn loss thấp nhất trong mỗi bin. Hình và bảng tương ứng là `analysis/outputs/loss_envelope.png` và `analysis/outputs/loss_envelope.csv`. A7 thay đổi lịch học nên envelope này chỉ để minh họa, không thay thế IsoFLOP khớp lịch.

## Kiểm tra độ cong bằng hai nửa ngân sách

`analysis/fit_budget_halves.py` fit riêng các minima dưới `1e15` FLOPs (hai ngân sách `1e14`, `3e14`) và từ `1e15` trở lên (ba ngân sách `1e15`, `3e15`, `1e16`):

| Loss dùng để fit | Nhóm ngân sách thấp `(a, b)` | Nhóm ngân sách cao `(a, b)` | Chênh lệch `a` (cao − thấp) |
|---|---:|---:|---:|
| Train smoothed | `(0.3854, 0.6146)` | `(0.6076, 0.3924)` | `+0.2222` |
| Validation | `(0.4022, 0.5978)` | `(0.5977, 0.4023)` | `+0.1954` |

Độ dốc ở vùng compute cao lớn hơn rõ rệt trong phép chia này, phù hợp với khả năng frontier có độ cong. Tuy nhiên, phía thấp chỉ có hai điểm nên đường thẳng đi qua chúng chính xác theo định nghĩa; kết quả chỉ là kiểm tra độ nhạy mô tả, không phải kiểm định thống kê hay bằng chứng đủ để khẳng định curvature. JSON tái lập: `analysis/outputs/budget_half_sensitivity_train_real.json` và `analysis/outputs/budget_half_sensitivity_eval_real.json`.

## Sáu run B

Sáu log `C3e14_S1`, `C3e14_S2`, `C3e14_S3`, `C3e15_S4`, `C1e16_S6`, `C1e16_S7` ban đầu do Mảng B chạy trên Tesla T4 (`runner=B`, `fp16`) và sau đó được chạy lại đồng nhất trên RTX 3050 (`bf16`, ghi `runner=A` ở bản JSON chốt cuối cùng để đồng bộ phần cứng và trường Appendix-F) cùng toàn bộ 24/24 run vượt kiểm tra schema/FLOPs.

### Bốn seed bổ sung — kiểm tra riêng, không đưa vào fit 24 run

Các log seed 17 được so sánh với run seed 0 cùng cấu hình. Chênh lệch dưới đây là `seed 17 − seed 0`:

| Cấu hình | Δ eval loss | Δ smoothed train loss |
|---|---:|---:|
| `C1e14_S2` | `-0.0001` | `-0.0006` |
| `C1e15_S4` | `-0.0039` | `+0.0126` |
| `C3e14_S3` | `-0.0034` | `+0.0125` |
| `C3e15_S5` | `-0.0089` | `-0.0266` |

Đây là bốn cặp bổ sung có chọn lọc, không phải đủ seed lặp cho toàn lưới; vì vậy chúng được báo riêng và không làm tăng trọng số các cấu hình này trong fit IsoFLOP chính.

## Tái lập

Chạy các lệnh trong [analysis/README.md](../analysis/README.md). Test tập trung:

```powershell
python -m unittest analysis.test_analysis -v
```
