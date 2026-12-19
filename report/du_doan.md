**Mỗi thành viên ghi dự đoán vào nhánh của mình. Đặt tên nhánh là MSSV của mình. Khi tất cả đều đưa ra dự đoán, TV1 sẽ merge lại vào nhánh main**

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