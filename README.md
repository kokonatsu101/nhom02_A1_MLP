# Đồ án A1 — Lượng tử hóa MLP trên CIFAR-10

So sánh các phương án biểu diễn số:
**FP32 / FP16 / BF16 / INT8 đối xứng per-tensor**.

README hiện hướng dẫn chuẩn bị môi trường, nhận baseline và thực hiện
**đến hết Bước 4**. Các giai đoạn tiếp theo sẽ được cập nhật sau.

**Deadline Bước 4: 23:59 ngày 12/12/2026.**

## 1. Phân công

| Thành viên | MSSV | Phần phụ trách |
|---|---|---|
| TV1 | 24110106 | Baseline FP32 chung và phương án FP16 |
| TV2 | [24110014] | INT8 đối xứng per-tensor |
| TV3 | [24110043] | BF16 |

Mỗi thành viên phụ trách dự đoán, module, kiểm thử, đo chỉ số và thí nghiệm can thiệp của phương án mình.

Bảng phân công chi tiết nằm trong `report/phan_cong.md`.

## 2. Trạng thái — Bước 1 đã hoàn thành

### 2.1 Mô hình chung

Kiến trúc:

```text
Ảnh CIFAR-10: 3 × 32 × 32
         ↓ Flatten
        3072
         ↓ Linear + ReLU
        1024
         ↓ Linear + ReLU
         512
         ↓ Linear
          10 logits
```

- Số tham số: **3.676.682**.
- Không dùng BatchNorm hoặc Dropout.
- Checkpoint do nhóm tự huấn luyện bằng FP32.
- Huấn luyện: **10 epoch trên đủ 50.000 ảnh train**.
- Tập đánh giá: **10.000 ảnh test CIFAR-10**.
- Cả nhóm dùng cùng checkpoint, không huấn luyện lại giữa các định dạng.

### 2.2 Kết quả baseline

| Chỉ số | Kết quả |
|---|---:|
| Accuracy FP32 | 57,71% |
| Cross-Entropy Loss | 1,2415175438 |
| Kích thước logits | `(10000, 10)` |
| Dung lượng checkpoint | Khoảng 14,7 MB |
| Thời gian trung vị một lượt suy luận đã ghi nhận | Khoảng 1,23 giây |
| Kiểm thử bản baseline | 6 passed |

Thời gian trên là số đo của máy làm baseline, không phải cam kết cho mọi máy
và không phải tổng thời gian toàn pipeline.

SHA256 checkpoint FP32 đã chốt:

```text
a32ecd1d21bf15e3daaa97aac035f2e06730a05fa027c80d0ff8c4ce89526ee1
```

### 2.3 Bộ tệp chung

```text
models/
├── mlp_fp32.pt
└── mlp_fp32.sha256

results/
├── y_fp32.npy
├── baseline_fp32.json
└── ket_qua_baseline.csv
```

Dùng cùng phiên bản mã nguồn và `config.yaml` với bộ tệp này.

Nếu repository chưa chứa đủ bộ tệp, nhận từ TV1 trước khi chạy phương án. Không tự train để thay thế checkpoint chung.

## 3. Chuẩn bị trên máy mỗi thành viên

Mở terminal tại thư mục gốc dự án, nơi có `config.yaml`.

### 3.1 Tạo môi trường và cài thư viện

Ví dụ trên Windows PowerShell:

```powershell
py -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
```

Nếu đã có `.venv` hợp lệ trong dự án thì bỏ qua bước tạo môi trường.

Các lệnh dưới đây gọi trực tiếp Python của `.venv`, không cần kích hoạt
môi trường và không dùng đường dẫn Python riêng của máy thành viên khác.

Môi trường đã dùng để thử trên máy phụ trách:
- Python 3.12.
- PyTorch 2.5.1+cpu.
- CPU Intel Core i3-1125G4.
- Số thread đo hiện tại: 4.

Cần giữ thông tin phiên bản thư viện thực tế trong `requirements.txt`.

### 3.2 Chuẩn bị CIFAR-10 test

```powershell
.\.venv\Scripts\python.exe scripts/prepare_data.py
```

- Lần tải đầu có thể cần mạng.
- Nếu dữ liệu đã có và hợp lệ thì dùng lại.
- Thành viên chỉ làm phương án không cần `--train`.
- Có thể nhận bản sao dữ liệu đã giải nén từ nhóm.
- Không dùng tắt xác minh SSL làm cách xử lý mặc định khi lỗi tải.

Cấu trúc dữ liệu:

```text
data/
└── cifar-10-batches-py/
    ├── batches.meta
    ├── data_batch_1
    ├── data_batch_2
    ├── data_batch_3
    ├── data_batch_4
    ├── data_batch_5
    └── test_batch
```

Giữ nguyên thư mục CIFAR-10 đầy đủ vì torchvision có thể kiểm tra các tệp khi nạp dữ liệu.

**Tải dữ liệu thuộc bước chuẩn bị. Các lệnh đánh giá và `run_all.py` không được truy cập mạng.**

### 3.3 Kiểm tra checkpoint

Đặt bộ baseline vào đúng vị trí ở mục 2.3 rồi chạy:

```powershell
$hash = (Get-FileHash .\models\mlp_fp32.pt -Algorithm SHA256).Hash
$hash -eq "a32ecd1d21bf15e3daaa97aac035f2e06730a05fa027c80d0ff8c4ce89526ee1"
```

Kết quả phải là:

```text
True
```

### 3.4 Kiểm tra nạp baseline

```powershell
.\.venv\Scripts\python.exe -c "from src import common as C, baseline as B; x,y,r=B.load_reference(C.load_config()); print(x.shape, r.shape)"
```

Kích thước mong đợi:

```text
torch.Size([10000, 3, 32, 32]) (10000, 10)
```

Nếu checkpoint hoặc baseline không khớp, nhận lại đúng bộ tệp.
Không chỉnh hash để bỏ qua kiểm tra.

### 3.5 Chạy kiểm thử

```powershell
.\.venv\Scripts\python.exe -m pytest -q
```

Bản baseline hiện tại có 6 test. Số lượng sẽ tăng khi nhóm bổ sung kiểm thử.

**Đến đây thành viên có thể tiếp tục làm phương án. Không chạy
`train_fp32.py` và không bắt buộc tạo baseline riêng.**

Nếu cần chủ động tái tạo baseline trên máy đo chung:

```powershell
.\.venv\Scripts\python.exe -m src.baseline
```

Lệnh này suy luận lại bằng checkpoint đã có và ghi lại các tệp baseline
trong `results/`; không huấn luyện.

## 4. Bước 2.1 — Soạn dự đoán theo lý thuyết

Mỗi thành viên viết phần dự đoán riêng trong:

```text
report/du_doan.md
```

Nội dung gồm:
- Người phụ trách.
- Điều kiện khảo sát.
- Dự đoán.
- Cơ sở số học.
- Đại lượng dùng kiểm chứng.

Ghi và commit dự đoán trước thí nghiệm tương ứng. Không sửa bản đã chốt để khớp kết quả.

Nếu đã chạy benchmark hoặc thí nghiệm trước khi viết, ghi trung thực việc đó; không đổi thời điểm hoặc trình bày kết quả đã biết như dự đoán ban đầu.

### TV1 — FP16

- Dự đoán Accuracy gần FP32 ở điều kiện thông thường.
- Phân tích sai số làm tròn khi chuyển trọng số và thực hiện phép tính.
- FP16 có 5 bit exponent, 10 bit fraction; độ chính xác significand
  của số chuẩn là 11 bit.
- Giá trị hữu hạn lớn nhất là **65504**.
- Khi tăng độ lớn trọng số, dự đoán xuất hiện tràn trong chuyển kiểu
  hoặc trong suy luận.
- Không khẳng định mọi giá trị vừa vượt 65504 đều lập tức thành Inf;
  kết quả phụ thuộc làm tròn.
- Phép tính trung gian có thể tràn ngay cả khi trọng số còn hữu hạn.

### TV2 — INT8 đối xứng

- Phần trọng số INT8 dự kiến giảm khoảng 4 lần dung lượng thô so với FP32.
- Với kiến trúc hiện tại, phần trọng số INT8 có dung lượng cỡ 3,7 MB.
- Dung lượng checkpoint thực tế còn có scale, metadata và phần giữ FP32;
  phải đo trên tệp.
- Ngoại lai làm tăng `s = max(|W|)/127`, khiến trọng số nhỏ mất độ phân giải
  và có thể làm giảm Accuracy.
- Mức ảnh hưởng phụ thuộc độ lớn, vị trí ngoại lai và tensor được chọn.

### TV3 — BF16

- BF16 có 8 bit exponent, dải biểu diễn gần FP32 và rộng hơn FP16.
- BF16 vẫn có giới hạn hữu hạn, không chống tràn tuyệt đối.
- Độ chính xác significand của số chuẩn là `p = 8`;
  epsilon tại 1 là `2^-7`.
- Dự đoán L2 thường lớn hơn FP16 trong điều kiện thông thường
  do ít bit có nghĩa hơn; cần kiểm chứng bằng số liệu.

## 5. Bước 2.2 — Lập trình module phương án

### 5.1 Giao diện chung

Mỗi module có:

```python
def run(cfg) -> list[dict]:
    ...
```

- `cfg`: cấu hình đọc từ `config.yaml`.
- Kết quả trả về: danh sách các dòng số liệu để ghi CSV.
- Không trả số liệu giả hoặc mặc định bằng 0 khi chưa đo.

Không được huấn luyện lại hoặc ghi đè `models/mlp_fp32.pt`.

### 5.2 TV1 — FP16

Tạo `src/tv1_fp16.py`:

1. Nạp checkpoint FP32 bằng `common.load_fp32_model(cfg)`.
2. Tạo bản sao nếu cần giữ mô hình FP32 trong bộ nhớ.
3. Chuyển bằng `model.half()`.
4. Lưu `models/mlp_fp16.pt`, giữ nguyên dtype khi lưu.
5. Kiểm tra các tensor dấu phẩy động là FP16 và hữu hạn ở điều kiện thường.
6. Dùng đầu vào FP16 khi đánh giá mô hình FP16.

`model.half()` thay đổi trực tiếp mô hình được gọi.
Nếu cần giữ bản FP32, sao chép trước khi chuyển.

### 5.3 TV2 — INT8 đối xứng per-tensor

Tạo `src/tv2_int8.py`:

1. Nạp checkpoint FP32 chung.
2. Lượng tử hóa trọng số các lớp Linear theo:

   ```text
   s = max(|W|) / 127
   q = clip(round(W / s), -127, 127)
   W_hat = s × q
   ```

3. Xử lý tensor toàn 0 để tránh chia cho 0.
4. Ghi rõ quy tắc làm tròn, clipping và phần được lượng tử hóa.
5. Lưu trọng số INT8, scale và thông tin cần thiết vào
   `models/mlp_int8.pt`.
6. Ghi rõ bias và activation được giữ FP32 hay lượng tử hóa.

Phải phân biệt:
- Suy luận bằng kernel INT8 thực.
- Mô phỏng lượng tử hóa trọng số rồi giải lượng tử để tính bằng FP32.

Nếu tính bằng FP32 sau giải lượng tử, ghi rõ điều đó;
không gọi thời gian này là tốc độ kernel INT8 thực.

Không lưu toàn bộ trọng số đã giải lượng tử FP32 rồi gọi là checkpoint INT8.

### 5.4 TV3 — BF16

Tạo `src/tv3_bf16.py`:

1. Nạp checkpoint FP32 chung.
2. Tạo bản sao nếu cần giữ mô hình FP32.
3. Chuyển bằng `model.bfloat16()`.
4. Lưu `models/mlp_bf16.pt`, giữ nguyên dtype khi lưu.
5. Kiểm tra dtype và tính hữu hạn ở điều kiện thường.
6. Dùng đầu vào BF16 khi đánh giá.

### 5.5 Kiểm thử

Mỗi người bổ sung kiểm thử cho:
- Chuyển kiểu hoặc lượng tử hóa trường hợp nhỏ.
- Lưu và nạp checkpoint phương án.
- Tensor toàn 0 và giới hạn giá trị đối với INT8.
- Tính hữu hạn trong trường hợp thông thường.

Không âm thầm đổi phương án về FP32 khi gặp lỗi rồi vẫn ghi nhãn FP16/BF16/INT8.

## 6. Bước 3 — Đo bốn nhóm chỉ số cơ bản

Đo trên cùng **10.000 ảnh test**, cùng thứ tự và chuẩn hóa.

| Nhóm chỉ số | Nội dung |
|---|---|
| Chất lượng phân loại | Accuracy (%) và Cross-Entropy Loss theo nhãn gốc |
| Sai số số học | `L2 = ||Y_phuong_an - Y_FP32||_F` trên toàn ma trận logits |
| Thời gian | 5 lần lặp suy luận toàn tập, ghi nhận biến động |
| Dung lượng | Số byte của checkpoint phương án đã lưu |

Lưu thêm MSE, cosine similarity, top-1 agreement và số logits Inf/NaN
để phục vụ phân tích.

Độ giảm Accuracy tính bằng **điểm phần trăm**:

```text
accuracy_drop_pp = accuracy_FP32 - accuracy_phuong_an
```

### 6.1 Hàm dùng chung

| Công việc | Hàm |
|---|---|
| Nạp dữ liệu và logits FP32 | `baseline.load_reference(cfg)` |
| Nạp mô hình FP32 | `common.load_fp32_model(cfg)` |
| Accuracy, Loss, thời gian | `common.evaluate(...)` |
| Sai số logits | `common.error_metrics(...)` |
| Dung lượng checkpoint | `common.file_size(...)` |
| Dòng CSV | `common.make_row(...)` |
| Ghi chú và người phụ trách | `common.note(...)` |

### 6.2 Điều kiện đo

Lấy từ `config.yaml → eval`:

```yaml
eval:
  batch_size: 250
  repeats: 5
  warmup_batches: 2
  num_threads: 4
  device: cpu
```

- Dùng `model.eval()` và chế độ không tính gradient.
- Hàm chung chuyển dtype đầu vào trước khi bấm giờ.
- Loss được tính trên logits chuyển về FP32.
- Sai số logits được hàm chung tính bằng FP64.
- Lưu đủ 5 thời gian trong `res["times"]`, median và độ lệch chuẩn.
- `time_std` hiện tại trong `common.py` dùng `numpy.std` mặc định,
  tức `ddof=0`; ghi nhất quán cách tính.
- Đây là **5 lần lặp**, không phải 5 lượt huấn luyện hoặc 5 checkpoint.
- Không cần đổi seed chỉ để lặp đo thời gian.
- Không coi biến động thời gian là khoảng tin cậy của Accuracy.

### 6.3 Tránh làm sai số đo

- Không chạy đồng thời hai phép đo nặng.
- Cắm nguồn, giữ chế độ nguồn nhất quán.
- Không để máy Sleep trong lượt đo.
- Ghi cấu hình máy và phiên bản thư viện.
- Đo các phương án trên cùng máy để so sánh thời gian.
- Thời gian mỗi máy có thể khác nhau.
- Không lấy thời gian tập nhỏ nhân tỷ lệ rồi báo như số đo toàn tập.
- Không diễn giải Accuracy từ argmax trên logits NaN/Inf như kết quả hợp lệ.

Dung lượng checkpoint trên đĩa không phải RAM đỉnh.
Giữ cố định mô hình thì thay batch size không làm thay đổi dung lượng checkpoint.

### 6.4 Lưu và chạy module

Mỗi thành viên lưu số liệu riêng bằng chương trình,
có thể dùng các tên đã thống nhất:

```text
results/ket_qua_fp16.csv
results/ket_qua_int8.csv
results/ket_qua_bf16.csv
```

Đây là tên đầu ra cần triển khai, không có nghĩa các tệp đã tồn tại.

Các module mới phải có cách chạy riêng được ghi rõ khi bàn giao.
Không giả định các tùy chọn `--mode` của bản ResNet tự tồn tại trong bản MLP.

`run_all.py` gọi `run(cfg)` của các module trong danh sách `STEPS`.
Nếu module đo lại toàn bộ thì `run_all.py` cũng sẽ thực hiện phép đo đó;
nó không tự bỏ qua chỉ vì trước đó đã có CSV.

## 7. Bước 4 — Thực nghiệm can thiệp tensor

**Deadline: 23:59 ngày 12/12/2026.**

### 7.1 Nguyên tắc đối chứng chung

Mỗi mức can thiệp:
1. Nạp hoặc sao chép từ checkpoint FP32 gốc.
2. Áp dụng can thiệp đã cấu hình.
3. Đánh giá bản FP32 chịu cùng can thiệp.
4. Chuyển bản đã can thiệp sang định dạng đang xét.
5. So sánh với FP32 chịu cùng can thiệp.

Không nhân cộng dồn giữa các mức ngoài ý muốn.

Phân biệt:
- Ảnh hưởng do sửa trọng số.
- Sai số tăng thêm do biểu diễn số.

Không ghi đè:

```text
models/mlp_fp32.pt
results/y_fp32.npy
results/baseline_fp32.json
```

Dùng `alpha` cho hệ số nhân trọng số, tránh nhầm với scale INT8 `s`.

Với kiến trúc hiện tại, các tensor trọng số Linear là:

```text
net.1.weight
net.3.weight
net.5.weight
```

TV1 và TV3 thống nhất tensor và các mức hệ số trước khi so sánh.

### 7.2 TV1 — Tăng độ lớn trọng số để khảo sát tràn FP16

- Chọn tensor và ghi rõ tên.
- Tạo `W' = alpha × W`, với `alpha > 1` tăng dần.
- Đo cực đại độ lớn trước và sau chuyển kiểu.
- Đếm Inf/NaN riêng trong trọng số và logits.
- Xác định khoảng giữa mức cuối còn hữu hạn và mức đầu không hữu hạn,
  kèm độ phân giải tìm kiếm.
- Phân biệt ngưỡng tràn khi ép kiểu trọng số và ngưỡng tràn trong suy luận.
- Không coi `max(|W|) > 65504` là điều kiện duy nhất quyết định logits tràn.

### 7.3 TV2 — Chèn ngoại lai

- Chọn tensor, vị trí phần tử và quy tắc chèn ngoại lai.
- Nếu chọn ngẫu nhiên, lưu seed.
- Khảo sát nhiều mức độ lớn và vị trí ngoại lai.
- Đo:

  ```text
  max(|W|) / P99(|W|)
  ```

  P99 là phân vị 99% của độ lớn trọng số.

- Xử lý riêng trường hợp P99 bằng 0.
- Theo dõi scale INT8, sai số logits, Accuracy và Loss.
- Giải thích việc ngoại lai làm bước lượng tử tăng và giảm độ phân giải
  của phần trọng số nhỏ.
- Báo cáo kết quả thực tế, kể cả khi Accuracy không giảm như dự đoán.

P99 dùng mô tả ngoại lai; không tự thay `max(|W|)` bằng P99 trong công thức
scale, vì như vậy là đổi phương án lượng tử hóa.

### 7.4 TV3 — So sánh khả năng chịu độ lớn của BF16

- Dùng cùng tensor và cùng hệ số nhân với TV1.
- So sánh số Inf/NaN trong trọng số và logits.
- Đo sai số so với FP32 chịu cùng can thiệp.
- Kiểm tra BF16 còn hữu hạn ở các mức FP16 đã tràn hay không.
- Phân tích đánh đổi giữa dải biểu diễn rộng và ít bit có nghĩa.

Ít bit có nghĩa hơn không có nghĩa L2 đầu ra luôn lớn hơn trong mọi
trường hợp; kết luận phải dựa trên số liệu.

### 7.5 Phạm vi ảnh và cách diễn giải

- Có thể khảo sát nhanh bằng tập con cố định trước.
- Ghi rõ số ảnh và cách chọn; dùng cùng tập con cho các đối chứng.
- Không gọi kết quả trên 250/5.000 ảnh là kết quả trên toàn bộ 10.000 ảnh.
- Ngưỡng tràn logits tìm trên tập con chưa được coi là ngưỡng cho toàn tập.

Nhân đồng đều tensor với một hệ số khác 0 làm tăng độ lớn tuyệt đối,
nhưng không đổi tỷ số `max(|W|)/min_nonzero(|W|)` trong số học chính xác.
Không nhầm thí nghiệm tăng độ lớn với thay đổi tỷ số dải động.

## 8. Bàn giao đến hết Bước 4

Mỗi thành viên bàn giao:
- Phần dự đoán và thông tin commit.
- Module phương án và kiểm thử.
- Checkpoint phương án.
- Cấu hình thí nghiệm.
- Số liệu cơ bản và các thời gian từng lượt.
- Mã và kết quả thí nghiệm can thiệp.
- Lệnh chạy đúng phiên bản module của mình.
- Nhận xét dự đoán đúng/sai, nguyên nhân số học và hạn chế.

Ghi MSSV người phụ trách trong `ghi_chu` của kết quả.

Không đưa `.venv`, cache Python hoặc dữ liệu CIFAR-10 tải về lên Git.
Giữ thông tin nguồn gốc và giấy phép trong `data/README.md`.

## 9. Giới hạn và trạng thái thực tế

- Mục tiêu chạy lại pipeline chính: dưới 15 phút trên CPU máy phòng thực hành.
- Hiện mới có baseline MLP và benchmark tốc độ trên mô hình khởi tạo.
- Benchmark không thay thế kết quả đo trên checkpoint đã huấn luyện.
- Chưa xác nhận toàn bộ FP32/FP16/BF16/INT8 và các thí nghiệm tích hợp đạt thời gian chạy <= 15 phút.
- Không gộp tùy tiện mọi phép quét vào pipeline rồi mặc định sẽ chạy kịp.
- Phần chạy lâu cần được tổ chức và tài liệu hóa theo điều khoản của đề;
  không chỉ đọc CSV cũ rồi tuyên bố đã tái đo.
- Không truy cập mạng trong quá trình chạy thí nghiệm.

**README hiện dừng ở Bước 4. Hướng dẫn các giai đoạn tiếp theo sẽ
được bổ sung sau.**

## 10. Chạy lại toàn bộ (dùng cho người chấm)

### 10.1 Hai lệnh chính

```powershell
pip install -r requirements.txt
python scripts/run_all.py --config config.yaml
```

`run_all.py` sinh lại `results/ket_qua.csv` (đủ 7 cột) và chạy, theo thứ tự:
baseline FP32 → FP16 (Bước 3, khoảng tin cậy, độ phức tạp, Bước 4 trên 250 ảnh)
→ INT8 (Bước 3) → BF16 (Bước 3).

### 10.2 Phần chạy lâu, tách riêng theo mục 5.2 của đề

```powershell
python scripts/run_buoc4_dai.py --config config.yaml
```

Gồm Bước 4 của TV2 (chèn ngoại lai, 10.000 ảnh) và TV3 (nhân alpha*W, 396 mức).
Thời gian chạy ghi tự động vào `results/buoc4_dai_thoi_gian.json`.
Kết quả đã lưu được nộp kèm trong `results/`.

| Phần | Thời gian đo trên máy chốt (điền sau khi chạy) |
|---|---|
| `run_all.py` | ... phút |
| `run_buoc4_dai.py --chi tv2` | ... phút |
| `run_buoc4_dai.py --chi tv3` | ... phút |
| `pytest -q` | ... giây |

Máy chốt: CPU ..., PyTorch 2.5.1+cpu, 4 luồng (xem `results/baseline_fp32.json → moi_truong`).

### 10.3 Tính xác định

Mọi nguồn ngẫu nhiên đi qua `seed` trong `config.yaml`. Hai lần chạy cùng cấu hình cho
`results/ket_qua.csv` giống nhau ở mọi cột trừ `thoi_gian_s`, `bo_nho_byte` và các khóa
thời gian bên trong `ghi_chu` (`times`, `time_std`, `time_std_ddof0`, `gflop_moi_giay`,
`do_doc`, `do_doc_ci`). Các khóa này là số đo thời gian nên dao động theo tải máy;
mọi khóa còn lại trong `ghi_chu` giống nhau.

Logits FP32/FP16/BF16 có thể lệch ở chữ số cuối giữa các máy hoặc phiên bản PyTorch khác
nhau (thứ tự cộng trong BLAS, kernel khác nhau), nên mọi số liệu trong báo cáo lấy từ một
lần chạy trên một máy, với đúng phiên bản trong `requirements.txt`.

### 10.4 Hàm thư viện dùng cho phần thuật toán

| Phương án | Hàm | Thư viện |
|---|---|---|
| FP16 | `torch.nn.Module.half()`, `torch.Tensor.half()` | PyTorch 2.5.1 |
| BF16 | `torch.nn.Module.bfloat16()`, `torch.Tensor.to(torch.bfloat16)` | PyTorch 2.5.1 |
| INT8 | `torch.round`, `torch.clamp` (tự cài công thức s = max\|W\|/127); `torch.ao.nn.quantized.dynamic.Linear` cho dòng kernel bổ sung | PyTorch 2.5.1 |
| Khoảng tin cậy độ dốc | `numpy.linalg.lstsq`, `scipy.stats.t.ppf` | NumPy, SciPy |

### 10.5 Checkpoint FP32

`models/mlp_fp32.pt` huấn luyện một lần bằng `scripts/train_fp32.py`: 10 epoch trên đủ
50.000 ảnh train, AdamW, batch 128, lr 0.001, weight_decay 0.0001, seed 0 (khối `train` trong
`config.yaml`). Kiểm tra toàn vẹn bằng `models/mlp_fp32.sha256`.
