**Mỗi thành viên ghi dự đoán vào nhánh của mình. Đặt tên nhánh là MSSV của mình. Khi tất cả đều đưa ra dự đoán, TV1 sẽ merge lại vào nhánh main**

## Dự đoán TV3 — BF16 (dải rộng)
 
**Người phụ trách:** TV3 — Lâm Hà Quỳnh Như — MSSV 24110043 — nhánh `24110043`.

### 1. Điều kiện khảo sát và cách triển khai BF16

- Mô hình: checkpoint MLP FP32 chung (`models/mlp_fp32.pt`), không huấn luyện lại.
- Dữ liệu: 10.000 ảnh test CIFAR-10, cùng thứ tự và chuẩn hóa trong `config.yaml`.
- BF16: `copy.deepcopy(model).bfloat16()`; đầu vào ép sang BF16 trước khi bấm giờ; loss và sai số
  tính trên logits đổi về FP32/FP64 bằng hàm chung (`common.evaluate`, `common.error_metrics`).
- Thời gian: CPU, 4 thread, batch 250, 5 lần lặp, 2 batch khởi động (theo `config.yaml → eval`).
  Máy đo được ghi trong tệp điều kiện đo do chương trình sinh ra.
- Bước 4: nhân `W' = alpha × W` cho tensor `net.5.weight` (bias giữ nguyên), giống TV1. Alpha theo lưới chung khai báo trong `config.yaml → can_thiep`. Logits khảo sát trên 250 ảnh test đầu của CIFAR-10. Mỗi mức alpha bắt đầu lại từ checkpoint FP32 gốc; đối chứng là mô hình FP32 chịu cùng can thiệp.
 
### 2. Tham số định dạng dùng để lập luận
 
| Định dạng | Bit mũ | Bit định trị (lưu) | p | eps = 2^(1-p) | u = 2^-p | Số chuẩn nhỏ nhất | Hữu hạn lớn nhất | Ngưỡng làm tròn thành Inf |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| FP32 | 8 | 23 | 24 | 1,19e-7 | 5,96e-8 | 1,18e-38 | 3,4028e38 | ≈3,4028e38 |
| FP16 | 5 | 10 | 11 | 9,77e-4 | 4,88e-4 | 6,10e-5 | 65504 | 65520 |
| BF16 | 8 | 7 | 8 | 7,81e-3 | 3,91e-3 | 1,18e-38 | 3,3895e38 | ≈3,3962e38 |
 
BF16 có cùng 8 bit mũ với FP32 nên dải gần như bằng FP32, nhưng chỉ có p = 8 bit có nghĩa.
FP16 có p = 11 nên làm tròn mịn hơn BF16 8 lần, đổi lại dải hẹp (tràn ở 65520).

### 3. Dự đoán, cơ sở và đại lượng kiểm chứng

**D1 — Làm tròn trọng số ở điều kiện thường (alpha = 1).**
Mọi trọng số nằm trong dải chuẩn của BF16, nên **không có tràn và không có phần tử nào bị đẩy về 0**.
Sai số tương đối từng phần tử ≤ u = 2^-8 ≈ 3,9e-3 (cận cứng). Sai số tương đối theo chuẩn Frobenius
của mỗi tensor cỡ **1,5e-3 đến 2,3e-3** (mô hình sai số làm tròn phân bố đều, xấp xỉ u/√3 nhân hệ số
≈0,7 do phân bố phần định trị). FP16 cùng đại lượng cỡ **2e-4 đến 3e-4**, nhỏ hơn khoảng 8 lần.

*Kiểm chứng D1:* sai số tương đối Frobenius, cực đại từng phần tử, số phần tử tràn/về 0 của mỗi tensor
(`results/tv3_bf16_trong_so_24110043.csv`).

**D2 — Chất lượng và sai số logits (Bước 3).**
- Không có logits Inf/NaN ở BF16.
- Sai số tương đối logits `L2 / ||Y_FP32||_F` của BF16 nằm trong khoảng **5e-3 đến 3e-2**
  (lỗi làm tròn ở đầu vào, trọng số và đầu ra mỗi lớp cộng dồn qua 3 lớp; tích vô hướng có triệt
  tiêu làm khuếch đại sai số tương đối).
- `L2_BF16 / L2_FP16` nằm trong khoảng **4 đến 16** (gần 8 = 2^(11-8)). Đây là dự đoán cho điều kiện
  thường; không khẳng định đúng trong mọi điều kiện.
- Accuracy BF16 lệch FP32 không quá **0,3 điểm phần trăm** (theo trị tuyệt đối), top-1 agreement
  ≥ **99%**, cosine trung bình ≥ 0,9999. Độ lệch Accuracy của BF16 không nhỏ hơn của FP16 một cách
  có hệ thống.

*Kiểm chứng D2:* Accuracy, Cross-Entropy Loss, L2, L2 tương đối, MSE, cosine, top-1 agreement, số logits
Inf/NaN (`results/ket_qua_bf16.csv`, 10.000 ảnh); tỉ số với FP16 lấy tại alpha = 1 trong `results/tv3_can_thiep_24110043.csv` (250 ảnh) và từ L2 FP16 của TV1 trên 10.000 ảnh.
 
**D3 — Dung lượng.**
Checkpoint BF16 (state_dict giữ dtype BF16) ≈ 3.676.682 × 2 byte + phần pickle/zip
≈ **7,36 MB**, tức khoảng **50,0%** của tệp FP32 (14.709.202 byte). Dung lượng tệp không phải RAM đỉnh.

*Kiểm chứng D3:* số byte của `models/mlp_bf16.pt` đo bằng `os.path.getsize`, không tính từ số tham số.

**D4 — Thời gian.**
Phụ thuộc phần cứng. Trên CPU **có** lệnh BF16 gốc (AVX512-BF16/AMX) PyTorch có thể dùng kernel BF16
nên BF16 **không chậm hơn** FP32 (median). Trên CPU **không có** (ví dụ i3-1125G4 của máy baseline)
dự đoán BF16 **chậm hơn** FP32 do phải chuyển kiểu/giả lập. Không so sánh thời gian giữa hai máy khác nhau.

*Kiểm chứng D4:* 5 thời gian từng lượt, median, độ lệch chuẩn (ddof = 0) và cấu hình máy
(`results/ket_qua_bf16.csv`, `results/tv3_dieu_kien_do_24110043.json`).
 
**D5 — Khả năng chịu độ lớn khi nhân W' = alpha × W (`net.5.weight`)**
- *Ngưỡng tràn khi ép kiểu trọng số* (xác định bởi `alpha × max|W| ≥` ngưỡng làm tròn thành Inf):

  | Tensor | FP16: alpha ≈ 65520/max\|W\| | BF16: alpha ≈ 3,3962e38/max\|W\| | FP32 tự tràn khi nhân |
  |---|---:|---:|---:|
  | `net.5.weight` | 5,07e5 | 2,63e39 | ≈2,63e39 |

  Tỉ số hai ngưỡng BF16/FP16 ≈ 5,2e33 (khoảng 34 bậc thập phân).
- *Ngưỡng tràn trong suy luận* đến **sớm hơn** ngưỡng ép kiểu: với FP16, logits
  tăng xấp xỉ tỉ lệ alpha, nên logits chạm 65504 khi alpha cỡ **10^3 đến 10^4**, trong khi
  trọng số FP16 vẫn hữu hạn đến alpha ≈ 5e5. Với BF16, logits tràn khi alpha cỡ **10^36 đến 10^37**.
- BF16 **còn hữu hạn ở mọi mức alpha mà FP16 đã tràn** trong lưới khảo sát, cho đến gần giới hạn
  của chính FP32. Mô hình FP32 chịu cùng can thiệp cũng tràn logits gần cùng mức alpha với BF16
  (chênh lệch ngưỡng không quá vài phần trăm), nên BF16 không "chịu" hơn FP32.
- *Sai số theo alpha:* vì dấu phẩy động có sai số **tương đối** không phụ thuộc độ lớn trong dải chuẩn,
  sai số tương đối logits của BF16 so với FP32-cùng-can-thiệp gần như **không đổi** theo alpha (trong
  phạm vi 2 lần so với mức ở alpha = 1) cho đến gần ngưỡng tràn, rồi chuyển **đột ngột** sang không
  hữu hạn. Tương tự cho FP16 trước ngưỡng 10^3–10^4. Ở các mức alpha mà cả hai cùng hữu hạn, dự đoán BF16 có sai số
  tương đối lớn hơn FP16 (cỡ 8 lần); ít bit có nghĩa hơn không bảo đảm L2 luôn lớn hơn, cần kiểm chứng bằng số liệu.
- Không có lỗi cắt biên (clipping) nào trong trọng số BF16 ở alpha < 1e39; toàn bộ sai số trọng số
  BF16 trong khoảng đó là sai số làm tròn. FP16 bắt đầu có lỗi cắt biên trọng số từ alpha ≈ 5e5.

*Kiểm chứng D5:* theo từng alpha: max|W'| trước/sau ép kiểu, số Inf/NaN riêng trong trọng số và logits (250 ảnh),
sai số cắt biên và làm tròn đo riêng, L2 tương đối so với FP32 chịu cùng can thiệp, khoảng chuyển tiếp kèm độ phân giải
(`results/tv3_can_thiep_24110043.csv`, `results/tv3_nguong_24110043.csv`). Ngưỡng tràn logits tìm trên 250 ảnh chỉ áp dụng cho tập con này, không coi là ngưỡng của toàn bộ 10.000 ảnh.

**D6 — BF16 là lựa chọn "an toàn" nhưng thua ở điều kiện thường.**
Trọng số MLP ở alpha = 1 có dải giá trị hẹp, nằm gọn trong dải chuẩn của FP16, nên FP16 giữ nhiều hơn 3 bit có nghĩa và sai số làm tròn của BF16 lớn hơn khoảng 8 lần (tỉ số sai số tương đối trong khoảng 4–16). BF16 chỉ thắng khi dải động hoặc độ lớn vượt khả năng của FP16.

**Kiểm chứng D6:** sai số tương đối FP16 và BF16 của trọng số và logits tại alpha = 1, có tách cắt biên/dưới chuẩn/làm tròn (`results/tv3_bf16_trong_so_24110043.csv`, `results/tv3_can_thiep_24110043.csv` tại alpha = 1).