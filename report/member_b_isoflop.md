# Mảng B — IsoFLOP (Approach 2)

## Phương pháp và hiện thực

Với mỗi ngân sách, `analysis/isoflop_fit.py` fit loss cuối theo đa thức bậc hai của `ln(N)`. Để so sánh đúng Approach 2 của bài báo, dùng loss train cuối đã làm mượt Gaussian cửa sổ 10 (`--loss train`); loss validation được chạy riêng như một phân tích nhạy cảm (`--loss eval`). Đáy được đổi về `N_opt`; `D_opt` được tính từ FLOPs thực tế theo `C = 6ND`. Nếu có dưới ba kích thước mô hình, hoặc parabol không lồi, chương trình ghi trạng thái/cảnh báo thay vì xuất một đáy không đáng tin cậy. Đáy ngoài khoảng N đã chạy được đánh dấu là ngoại suy.

`analysis/load_results.py` kiểm tra trạng thái run, loss, thông tin N/D/C và sai số giữa FLOPs ghi trong JSON với `6*N_total*D_tokens`; báo danh sách ô trong lưới 24 run còn thiếu. Synthetic được loại khỏi kết quả thực nghiệm mặc định. `analysis/bootstrap.py` fit hồi quy log-log `N_opt(C)` và `D_opt(C)`; bootstrap lấy không hoàn lại 80% số ngân sách fit được trong 100 lần, rồi báo phân vị 10–90%. Với cả năm ngân sách synthetic và năm ngân sách thực nghiệm hiện fit được, `sample_size` là 4 (5 tập con khác nhau ở cấp độ ngân sách). Khoảng tin cậy phản ánh độ nhạy khi bỏ bớt một ngân sách trong lưới năm mức compute, vẫn thô hơn bootstrap theo từng run độc lập ở bài báo gốc (9 ngân sách).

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

Sau khi hoàn thiện toàn bộ lưới thực nghiệm trong `results/`, hiện có **24/24 run hợp lệ**, 0 lỗi kiểm tra schema/FLOPs, không còn ô nào bị thiếu (`analysis/outputs/run_coverage.json`). Fit parabol lồi thành công trên cả **5/5 ngân sách** (`1e14`–`1e16` FLOPs), toàn bộ các đáy đều nằm bên trong khoảng `N` đã quan sát:

| C (FLOPs) | Số điểm | N_opt (`train`) | D_opt (`train`, token) | Loss fit (`train`) | Ghi chú |
|---:|---:|---:|---:|---:|---|
| `1e14` | 4 | `6.61e5` (`660,544`) | `2.52e7` (`25,231,729`) | 2.6231 | Fit trong khoảng N đã chạy |
| `3e14` | 5 | `9.92e5` (`991,723`) | `5.04e7` (`50,417,290`) | 2.1640 | Fit trong khoảng N đã chạy |
| `1e15` | 5 | `2.09e6` (`2,093,193`) | `7.96e7` (`79,623,184`) | 1.8043 | Fit trong khoảng N đã chạy |
| `3e15` | 5 | `4.22e6` (`4,224,519`) | `1.18e8` (`118,356,661`) | 1.6126 | Fit trong khoảng N đã chạy |
| `1e16` | 5 | `8.50e6` (`8,497,108`) | `1.96e8` (`196,145,169`) | 1.4309 | Fit trong khoảng N đã chạy |

Hồi quy log-log trên đủ năm ngân sách từ loss train đã làm mượt cho `a=0.5700`, `b=0.4300` (`R²_N=0.9934`, `R²_D=0.9884`, `mean D/N = 35.6`, riêng tại `1e16` là `23.08`). Bootstrap phân vị 10–90% (`sample_size=4`) thu hẹp rõ rệt so với bản 13 run trước đó: `a` nằm trong `[0.5539, 0.6150]` và `b` nằm trong `[0.3850, 0.4461]`. Phân tích nhạy cảm trên loss validation (`--loss eval`) cho kết quả gần như trùng khớp: `a=0.5707`, `b=0.4293` (`R²_N=0.9945`, `R²_D=0.9904`, `10–90%`: `a` `[0.5570, 0.6105]`, `b` `[0.3895, 0.4430]`, các đáy lần lượt là `6.56e5`, `1.00e6`, `2.13e6`, `4.30e6`, `8.45e6`).

Trong PDF gốc, Approach 2 báo `a=0.49` (10–90%: `0.462–0.534`) và `b=0.51` (`0.483–0.529`), Table 2. Bài báo fit loss cuối đã làm mượt từ 9 ngân sách `6e18`–`3e21` FLOPs, trong khi thực nghiệm của nhóm phủ 5 ngân sách `1e14`–`1e16` FLOPs trên các mô hình 0.46M–51.77M tham số và dữ liệu TinyStories. Khi đã đủ cả 5 ngân sách, khoảng bootstrap 10–90% của nhóm (`0.5539–0.6150`) nằm hoàn toàn cao hơn khoảng của Chinchilla (`0.462–0.534`) và thấp hơn Kaplan (`a=0.73`), nhất quán với kết quả Approach 3 (`a=0.6002–0.6242`). Tham chiếu: Hoffmann et al. (2022), arXiv:2203.15556v1, Sec. 3.2 (PDF p. 6), Table 2 (PDF p. 8).

Phân tích nhạy cảm dùng loss train và `N_nonembed` cho trục kích thước cho các đáy lần lượt là `3.40e5`, `5.46e5`, `1.34e6`, `3.26e6`, `7.07e6` tại `1e14`–`1e16` FLOPs (`a=0.6829`, `b=0.4439`, `R²_N=0.9923`, `R²_D=0.9798`; trên `eval` là `a=0.6837`, `b=0.4432`). Vì `D` vẫn suy ra từ compute thực tế `6 * N_total * D`, trong khi phần embedding chiếm tỷ trọng rất lớn ở các mô hình nhỏ (`57.1%` ở S1 giảm dần còn `5.1%` ở S8), tốc độ tăng của `N_nonembed` theo `C` lớn hơn `N_total` và tổng `a + b > 1`. Đây là phân tích nhạy cảm về cách đếm tham số, không phải phép đo compute mới.

Envelope exploratory kết hợp đủ 24 log run thực nghiệm và 5 file A7 có **397** quan sát loss, gom theo các bin log-compute rộng 0.25 thập kỷ tạo thành **14** bin (`analysis/outputs/loss_envelope.png` và `analysis/outputs/loss_envelope.csv`). A7 thay đổi lịch học nên envelope này chỉ để minh họa, không thay thế IsoFLOP khớp lịch.

## Tái lập

Chạy các lệnh trong [analysis/README.md](../analysis/README.md). Test tập trung:

```powershell
python -m unittest analysis.test_analysis -v
```
