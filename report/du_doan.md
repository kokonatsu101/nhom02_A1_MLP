
**Mỗi thành viên ghi dự đoán vào nhánh của mình. Đặt tên nhánh là MSSV của mình. Khi tất cả đều đưa ra dự đoán, TV1 sẽ merge lại vào nhánh main**

# DỰ ĐOÁN LÝ THUYẾT - ĐỒ ÁN A1 MLP/CIFAR-10
=======
**Mỗi thành viên ghi dự đoán vào nhánh của mình. Đặt tên nhánh là MSSV của mình. Khi tất cả đều đưa ra dự đoán, TV1 sẽ gộp lại vào nhánh main**

# DỰ ĐOÁN LÝ THUYẾT - ĐỒ ÁN A1 MLP/CIFAR-10
## TV1 - FP16 
**Người phụ trách: 24110106**
### 1. Phạm vi và thông tin đã có

- Mô hình: MLP 3072 → 1024 → 512 → 10, ReLU giữa các lớp ẩn.
- Checkpoint FP32 chung được huấn luyện 10 epoch trên 50.000 ảnh train.
- Đánh giá trên cùng 10.000 ảnh test CIFAR-10.
- Baseline FP32 đã có: Accuracy 57,71%, Cross-Entropy Loss khoảng 1,241518.

Phần dưới ghi dự đoán trước phép đo FP16 chính thức trên checkpoint MLP đã huấn luyện và trước thí nghiệm can thiệp tensor tương ứng.
Thời điểm thực tế được ghi nhận bằng lịch sử commit.

### 2. Cách triển khai FP16

- Nạp checkpoint FP32 chung.
- Chuyển bản sao mô hình sang FP16 bằng `model.half()`.
- Chuyển đầu vào sang FP16 khi suy luận.
- Không huấn luyện lại.
- Lưu checkpoint FP16 và đo dung lượng thực tế trên tệp.

`model.half()` chuyển các tham số và buffer dấu phẩy động sang FP16.
Kiểu tích lũy bên trong kernel còn phụ thuộc backend; không mặc định mọi phép toán nội bộ đều tích lũy bằng FP16.

### 3. Dự đoán ở điều kiện thường

**Dự đoán:** Accuracy FP16 gần FP32, nhưng logits có sai lệch số học.
Không bảo đảm Accuracy hoặc Loss luôn giảm hay tăng theo một chiều.

**Cơ sở:**
- FP16 có 1 bit dấu, 5 bit exponent và 10 bit fraction.
- Với số chuẩn, độ chính xác significand là 11 bit.
- Khoảng cách từ 1 đến số FP16 kế tiếp là `2^-10`.
- Chuyển trọng số sang FP16 và tính toán có thể gây sai số làm tròn.
- Dự đoán lớp dễ thay đổi ở những ảnh có hai logits lớn nhất gần nhau.

**Kiểm chứng:**
- Accuracy và Cross-Entropy Loss.
- L2 và MSE giữa logits FP16 với FP32.
- Cosine similarity và tỷ lệ cùng dự đoán top-1.
- Số phần tử Inf/NaN.

### 4. Dự đoán dung lượng

**Dự đoán:** checkpoint FP16 có dung lượng gần một nửa checkpoint FP32,
ước tính khoảng 7,4 MB với kiến trúc hiện tại.

**Cơ sở:** phần tử trọng số FP16 dùng 2 byte thay vì 4 byte.
Metadata của tệp khiến tỷ lệ thực tế có thể khác đúng 2 lần.

**Kiểm chứng:** đo số byte của `models/mlp_fp16.pt`, không chỉ tính từ số tham số.

### 5. Thời gian suy luận

Không mặc định FP16 nhanh hơn FP32 trên CPU.

Phép đo chính thức sẽ so sánh tốc độ FP16 và FP32 trên checkpoint đã huấn luyện, cùng máy, cùng batch size, warmup và số lần lặp.

Không dùng thời gian từ GPU hoặc máy khác để so trực tiếp với CPU hiện tại.

### 6. Dự đoán khi tăng độ lớn trọng số

**Dự đoán:** khi nhân một tensor trọng số với hệ số `alpha > 1` tăng dần, FP16 có thể xuất hiện Inf ở trọng số hoặc Inf/NaN trong logits.

**Cơ sở:**
- Giá trị hữu hạn lớn nhất của FP16 là 65504.
- Ngưỡng chuyển thành Inf còn phụ thuộc quy tắc làm tròn.
- Không khẳng định mọi giá trị chỉ vừa vượt 65504 đều lập tức thành Inf.
- Phép tính trung gian có thể tràn khi trọng số riêng lẻ vẫn hữu hạn.

**Kiểm chứng:**
- Ghi rõ tensor và hệ số nhân.
- Đếm Inf/NaN trong trọng số và logits riêng biệt.
- Tìm khoảng giữa mức cuối còn hữu hạn và mức đầu không hữu hạn,
  kèm độ phân giải khảo sát.
- So sánh với FP32 chịu cùng phép nhân để tách ảnh hưởng của việc
  sửa trọng số khỏi sai số tăng thêm do FP16.
Không ghi đè checkpoint và logits baseline gốc.

---
>>>>>>> 57f0338ab8140ec10c6bb6764bf591215419b817
## TV2 - INT8 đối xứng per-tensor
**Người phụ trách: 24110014**

### 1. Phạm vi và thông tin đã có

- Mô hình: MLP 3072 → 1024 → 512 → 10, ReLU giữa các lớp ẩn.
- Checkpoint FP32 chung được huấn luyện 10 epoch trên 50.000 ảnh train.
- Đánh giá trên cùng 10.000 ảnh test CIFAR-10 (cả Bước 3 và Bước 4).
- Bước 4: chèn ngoại lai vào cả 3 tensor `net.1.weight`, `net.3.weight`, `net.5.weight`; chỉ so sánh với FP32
  (FP32 gốc và FP32 chịu cùng can thiệp), không so sánh với FP16/BF16.
- Baseline FP32 đã có: Accuracy 57,71%, Cross-Entropy Loss khoảng 1,241518.
- Trước khi viết phần này đã: kiểm SHA256 checkpoint FP32; đọc thống kê trọng số FP32 (max, P99, trung vị, RMS);
  chạy suy luận FP32 trên tập test để tìm nơ-ron luôn bằng 0 (phục vụ chọn vị trí ngoại lai ở Bước 4).
  **Chưa** chạy lượng tử hóa INT8, chưa đo Accuracy, L2, thời gian hay dung lượng INT8.

Thống kê trọng số FP32 đã đọc:

| Tensor | max\|w\| | P99(\|w\|) | RMS(w) | max/P99 |
|---|---:|---:|---:|---:|
| `net.1.weight` | 0,2822 | 0,1012 | 0,03574 | 2,79 |
| `net.3.weight` | 0,2261 | 0,08696 | 0,02924 | 2,60 |
| `net.5.weight` | 0,1293 | 0,0763 | 0,02899 | 1,70 |

Phần dưới ghi dự đoán trước phép đo INT8 chính thức và trước thí nghiệm chèn ngoại lai. Thời điểm thực tế được ghi nhận bằng lịch sử commit.

### 2. Cách triển khai INT8

- Nạp checkpoint FP32 chung, không huấn luyện lại.
- Chỉ lượng tử hóa trọng số 3 lớp Linear (`net.1.weight`, `net.3.weight`, `net.5.weight`); bias, activation và đầu vào giữ FP32.
- Đối xứng, per-tensor, điểm không z = 0:

  ```text
  s = max|W| / 127
  q = clip(round(W / s), -127, 127)     (lưu int8)
  W_hat = s × q
  ```

- `round`: làm tròn gần nhất, hòa thì về số chẵn. Không dùng −128 để giữ đối xứng.
- Tensor toàn 0: đặt `s = 1` theo quy ước để tránh chia cho 0, khi đó `q = 0`.
- Lưu `q` (int8), `s` và bias FP32 vào `models/mlp_int8.pt`; không lưu `W_hat` FP32 rồi gọi là checkpoint INT8.
- Cách thực thi chính: giải lượng tử `W_hat = s·q` thành FP32 rồi tính bằng FP32. Đây là **mô phỏng**,
  không phải kernel INT8 thực; thời gian đo được không gọi là tốc độ INT8.

### 3. Dự đoán ở điều kiện thông thường

**Dự đoán:**
- Không có phần tử nào bị cắt biên; toàn bộ sai số là làm tròn, mỗi phần tử lệch không quá `s/2`.
- Sai số tương đối của mỗi tensor trọng số khoảng 1e-2 đến 2e-2, lớn hơn BF16 khoảng 10 lần.
- Khoảng 1–4% phần tử mỗi tensor bị làm tròn về 0.
- Sai số logits tương đối `L2 / ‖Y_FP32‖` khoảng 1e-2 (khoảng 5e-3 đến 2e-2), tức L2 khoảng 6 đến 25.
- Accuracy gần FP32, lệch không quá 0,5 điểm phần trăm; top-1 agreement 98–99,5%; không có Inf/NaN.
- Không bảo đảm Accuracy hoặc Loss luôn giảm hay tăng theo một chiều.

**Cơ sở:**
- Vì `s = max|W|/127` nên `|W/s| ≤ 127`: không phần tử nào vượt dải, sai số cắt biên bằng 0.
- INT8 đối xứng có 255 mức cách đều một bước `s`. Sai số tuyệt đối không phụ thuộc độ lớn phần tử,
  nên phần tử nhỏ có sai số tương đối lớn; phần tử `|w| < s/2` về 0.
- Coi sai số làm tròn phân bố đều trên `[−s/2, s/2]` thì RMS sai số là `s/√12`, suy ra sai số tương đối
  ≈ `s / (√12 · RMS(w))`:

  | Tensor | s | s/√12 | Sai số tương đối dự kiến |
  |---|---:|---:|---:|
  | `net.1.weight` | 2,222e-3 | 6,41e-4 | 1,8e-2 |
  | `net.3.weight` | 1,780e-3 | 5,14e-4 | 1,8e-2 |
  | `net.5.weight` | 1,018e-3 | 2,94e-4 | 1,0e-2 |

- So sánh: BF16 có sai số tương đối từng phần tử ≤ `2^-8`, FP16 ≤ `2^-11`, vì bước của dấu phẩy động tỉ lệ với độ lớn.

**Kiểm chứng:**
- Scale `s`, số phần tử bị cắt, sai số cắt biên và làm tròn tách riêng, sai số lớn nhất so với `s/2`, số phần tử về 0.
- Accuracy và Cross-Entropy Loss.
- L2 và MSE giữa logits INT8 với FP32.
- Cosine similarity và tỷ lệ cùng dự đoán top-1.
- Số phần tử Inf/NaN.

### 4. Dự đoán dung lượng

**Dự đoán:** checkpoint INT8 khoảng 3,68–3,70 MB, tức 25,0–25,2% checkpoint FP32 (14.709.202 byte).

**Cơ sở:** mỗi trọng số dùng 1 byte thay vì 4 byte, phần trọng số thô là 3.675.136 byte.
Thêm bias FP32 (6.184 byte), 3 giá trị scale và metadata của tệp nên tỷ lệ thực tế hơi lớn hơn 1/4.

**Kiểm chứng:** đo số byte của `models/mlp_int8.pt`, không chỉ tính từ số tham số.
Dung lượng tệp không phải RAM đỉnh khi suy luận.

### 5. Thời gian suy luận

- Với cách thực thi chính (giải lượng tử thành FP32 rồi tính FP32), thời gian xấp xỉ FP32, chênh trong khoảng ±10%.
  Không có lợi ích tốc độ.
- Nếu đo thêm kernel INT8 thực của PyTorch (lượng tử hóa động, activation cũng bị lượng tử hóa theo batch)
  trên CPU có lệnh VNNI: dự kiến nhanh hơn FP32 khoảng 1,2–3 lần, nhưng sai số logits lớn hơn bản chỉ lượng tử hóa trọng số.

Phép đo chính thức thực hiện trên checkpoint đã huấn luyện, cùng máy, cùng batch size, warmup và số lần lặp với FP32.
Không dùng thời gian từ máy khác để so trực tiếp.

### 6. Dự đoán khi chèn ngoại lai

**Dự đoán:** khi thay một phần tử của tensor trọng số bằng ngoại lai `w_out = ±k · max|W_gốc|` với `k > 1` tăng dần:
- Scale tăng đúng k lần: `s' = k · s₀`; ngoại lai được biểu diễn gần đúng (q = ±127).
- P99 gần như không đổi, nên `max|W| / P99(|W|)` ≈ k × (2,79 / 2,60 / 1,70).
- Sai số tương đối của phần còn lại tăng xấp xỉ tỉ lệ k, đến khi bão hòa gần 1.
- Tỉ lệ phần tử về 0 với `net.1`: khoảng 25% ở k = 10, khoảng 50% ở k = 20, khoảng 90% ở k = 50,
  gần 100% ở k ≥ 100; khi k > 254 mọi phần tử gốc đều về 0.
- Accuracy INT8 so với FP32 cùng can thiệp: giảm không đáng kể (< 1 điểm %) khi k ≤ 3–5; giảm vài điểm % quanh k ≈ 10;
  sụp đổ (giảm > 20 điểm %) quanh k ≈ 30–100; về gần mức ngẫu nhiên ~10% khi k ≥ 100–300.
- `net.5` cần k lớn hơn khoảng 1,7 lần để có cùng mức sai số trọng số (max/RMS nhỏ hơn).
- Ảnh hưởng do INT8 phụ thuộc chủ yếu vào k, ít phụ thuộc vị trí. Ngược lại, ảnh hưởng của việc sửa trọng số
  lên chính FP32 phụ thuộc mạnh vào vị trí.
- Ngoại lai đặt ở vị trí nối với nơ-ron luôn bằng 0 (cột của `net.5.weight`, hoặc ngoại lai âm ở hàng của `net.3.weight`)
  không làm đổi logits FP32, nhưng INT8 vẫn suy giảm như ở vị trí khác cùng k.

**Cơ sở:**
- Scale per-tensor đặt theo `max|W|`, dùng chung cho cả tensor, nên một phần tử lớn làm bước lượng tử giãn ra
  cho mọi phần tử còn lại, khiến phần trọng số nhỏ mất độ phân giải.
- Tỉ lệ về 0 ước lượng bằng `P(|w| < k·s₀/2)` với phân bố gần chuẩn có RMS như bảng ở mục 1.
- P99 chỉ dùng để mô tả ngoại lai; không thay `max|W|` bằng P99 trong công thức scale, vì như vậy là đổi phương án.
  Nếu P99 bằng 0 thì ghi tỉ số là vô cùng và đánh dấu riêng.

**Kiểm chứng:**
- Ghi rõ tensor, vị trí (hàng, cột), quy tắc chèn và seed chọn vị trí ngẫu nhiên.
- Theo từng k và vị trí: `max|W|/P99(|W|)`, scale `s`, `s/s₀`, số phần tử về 0, sai số phần còn lại.
- Accuracy, Loss, L2 logits của INT8 so với FP32 chịu cùng can thiệp, để tách ảnh hưởng của việc sửa trọng số
  khỏi sai số tăng thêm do INT8.
- Báo cáo kết quả thực tế, kể cả khi Accuracy không giảm như dự đoán.


Không ghi đè checkpoint và logits baseline gốc.
=======
Không ghi đè checkpoint và logits baseline gốc.

---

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
>>>>>>> 57f0338ab8140ec10c6bb6764bf591215419b817
