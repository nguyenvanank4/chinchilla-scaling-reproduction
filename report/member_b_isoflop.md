# Mảng B — IsoFLOP (Approach 2)

## Phương pháp và hiện thực

Với mỗi ngân sách, `analysis/isoflop_fit.py` fit loss cuối theo đa thức bậc hai của `ln(N)`. Để so sánh đúng Approach 2 của bài báo, dùng loss train cuối đã làm mượt Gaussian cửa sổ 10 (`--loss train`); loss validation được chạy riêng như một phân tích nhạy cảm (`--loss eval`). Đáy được đổi về `N_opt`; `D_opt` được tính từ FLOPs thực tế theo `C = 6ND`. Nếu có dưới ba kích thước mô hình, hoặc parabol không lồi, chương trình ghi trạng thái/cảnh báo thay vì xuất một đáy không đáng tin cậy. Đáy ngoài khoảng N đã chạy được đánh dấu là ngoại suy.

`analysis/load_results.py` kiểm tra trạng thái run, loss, thông tin N/D/C và sai số giữa FLOPs ghi trong JSON với `6*N_total*D_tokens`; báo danh sách ô trong lưới 24 run còn thiếu. Synthetic được loại khỏi kết quả thực nghiệm mặc định. `analysis/bootstrap.py` fit hồi quy log-log `N_opt(C)` và `D_opt(C)`; bootstrap lấy không hoàn lại 80% số ngân sách fit được trong 100 lần, rồi báo phân vị 10–90%. Với năm ngân sách synthetic, sample size là bốn; với ba ngân sách thực nghiệm hiện fit được, sample size là hai nên chỉ có ba tập con khác nhau. Khoảng thực nghiệm vì vậy rất thô và không đại diện cho bootstrap trên nhiều run độc lập.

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

## Trạng thái dữ liệu huấn luyện hiện có

Sau khi thêm sáu log B8 vào `results/`, hiện có 13/24 run hợp lệ, không có lỗi kiểm tra schema/FLOPs; còn thiếu 11 run của C. Fit parabol thành công ở ba ngân sách:

| C (FLOPs) | Số điểm | N_opt | D_opt (token) | Ghi chú |
|---:|---:|---:|---:|---|
| `1e14` | 4 | `6.61e5` | `2.52e7` | Fit trong khoảng N đã chạy |
| `3e14` | 3 | `9.21e5` | `5.43e7` | Fit trong khoảng N đã chạy |
| `1e15` | 0 | — | — | Chưa có run |
| `3e15` | 2 | — | — | Cần tối thiểu một điểm nữa |
| `1e16` | 4 | `8.57e6` | `1.94e8` | Fit trong khoảng N đã chạy |

Hồi quy log-log trên ba ngân sách fit được từ loss train đã làm mượt cho `a=0.5759`, `b=0.4241` (`R²_N=0.988`, `R²_D=0.978`). Bootstrap phân vị 10–90% cho `a` là `[0.3028, 0.6361]`, `b` là `[0.3639, 0.6972]`. Phân tích nhạy cảm trên loss validation cho `a=0.5720`, `b=0.4280`, nên lựa chọn train/eval không đổi định tính kết quả hiện tại.

Trong PDF gốc, Approach 2 báo `a=0.49` (10–90%: `0.462–0.534`) và `b=0.51` (`0.483–0.529`), Table 2. Bài báo fit loss cuối đã làm mượt từ 9 ngân sách `6e18`–`3e21` FLOPs, trong khi hiện tại chỉ có 3 ngân sách fit được (`1e14`, `3e14`, `1e16`), không có run `1e15`, và chỉ 2 điểm tại `3e15`. Hệ số điểm của nhóm nghiêng về tăng tham số nhanh hơn (`a` cao hơn 0.086), nhưng khoảng bootstrap rất rộng và chứa các hệ số của bài báo; chưa có bằng chứng đủ mạnh về khác biệt. Bootstrap hiện tại chỉ có ba tập con ngân sách khác nhau, nên cũng không thể so sánh độ rộng khoảng với bài báo như thể cùng mức dữ liệu. Tham chiếu: Hoffmann et al. (2022), arXiv:2203.15556v1, Sec. 3.2 (PDF p. 6), Table 2 (PDF p. 8).

Phân tích nhạy cảm dùng loss train và `N_nonembed` cho trục kích thước cho các đáy lần lượt khoảng `3.40e5`, `5.09e5`, `7.19e6` tại `1e14`, `3e14`, `1e16`. `D` tương ứng được suy từ compute thực tế với `N_total`, không coi embedding bị loại khỏi FLOPs. Đây là phân tích nhạy cảm về cách đếm tham số, không phải một phép đo compute mới.

Envelope exploratory kết hợp log run và 5 file A7 có 254 quan sát loss, gom theo các bin log-compute rộng 0.25 thập kỷ để chọn loss thấp nhất trong mỗi bin. Hình và bảng tương ứng là `analysis/outputs/loss_envelope.png` và `analysis/outputs/loss_envelope.csv`. A7 thay đổi lịch học nên envelope này chỉ để minh họa, không thay thế IsoFLOP khớp lịch.

## Sáu run B8

Sáu log `C3e14_S1`, `C3e14_S2`, `C3e14_S3`, `C3e15_S4`, `C1e16_S6`, `C1e16_S7` đã được đưa vào `results/`, đều có `status=completed`, `runner=B` và vượt kiểm tra schema/FLOPs. Còn 11 run trong lưới thuộc phần C; sau khi có thêm các log đó, cần chạy lại loader, fit và bootstrap để cập nhật kết luận.

## Tái lập

Chạy các lệnh trong [analysis/README.md](../analysis/README.md). Test tập trung:

```powershell
py -3 -m unittest analysis.test_analysis -v
```
