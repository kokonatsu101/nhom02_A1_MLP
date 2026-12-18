**Mỗi thành viên ghi dự đoán vào nhánh của mình. Đặt tên nhánh là MSSV của mình. Khi tất cả đều đưa ra dự đoán, TV1 sẽ merge lại vào nhánh main**

# DỰ ĐOÁN LÝ THUYẾT - ĐỒ ÁN A1 MLP/CIFAR-10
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