# Đồ án A1: Bốn định dạng số trên cùng một mô hình

Nhóm 2 - 24TTH_TN - Phương pháp số cho Khoa học Dữ liệu.

Đồ án giữ cố định một mô hình MLP phân loại ảnh CIFAR-10 và chỉ thay cách lưu số: FP32 (đối chứng), FP16, BF16 và INT8 đối xứng per-tensor. Với mỗi định dạng, nhóm đo độ chính xác, sai số logits, thời gian suy luận và dung lượng tệp.

## 1. Thành viên

| Họ và tên | MSSV | Phương án phụ trách | Mã nguồn |
|---|---|---|---|
| Hồ Cao Thanh Tiến | 24110106 | FP16 | `src/tv1_fp16.py` |
| Nguyễn Thị Huệ Giang | 24110014 | INT8 đối xứng per-tensor | `src/tv2_int8.py` |
| Lâm Hà Quỳnh Như | 24110043 | BF16 | `src/tv3_bf16.py` |
| Cả nhóm | | FP32 (đối chứng) | `src/baseline.py`, `src/common.py` |

Phân công chi tiết: `report/phan_cong.md`.

## 2. Kết quả chính

Đo trên 10.000 ảnh test CIFAR-10, cùng một checkpoint, cùng một máy.

| Định dạng | Accuracy (%) | Hiệu so với FP32, CI 95% (điểm %) | L2 logits so với FP32 | Dung lượng tệp (byte) | Thời gian (s) |
|---|---:|---|---:|---:|---:|
| FP32 | 57,71 | đối chứng | 0 | 14.709.202 | 0,480 |
| FP16 | 57,70 | −0,01 [−0,03; 0,00] | 0,372 | 7.355.888 | 44,26 |
| BF16 | 57,69 | −0,02 [−0,11; 0,08] | 3,031 | 7.356.050 | 0,870 |
| INT8 | 57,81 | +0,10 [−0,02; 0,24] | 7,454 | 3.685.385 | 0,414 |

Nguồn: `results/ket_qua.csv`. Thời gian là trung vị của 5 lượt.

- FP16 làm tròn mịn hơn BF16 khoảng 8 lần, nhưng logits tràn số khi nhân trọng số lớp cuối với α ≈ 3.682. BF16 chưa tràn ở mức đó.
- INT8 cho tệp nhỏ nhất. Một trọng số ngoại lai lớn gấp khoảng 32 đến 40 lần `max|W|` ở `net.1` làm accuracy giảm từ 1 điểm phần trăm trở lên.
- INT8 ở bảng trên là mô phỏng: trọng số được giải lượng tử về FP32 rồi mới tính, nên thời gian gần bằng FP32. Kernel INT8 thật của PyTorch được đo riêng trong `results/ket_qua_int8.csv`.
- Khi cả ba định dạng chỉ làm tròn trọng số và cùng tính bằng FP32, L2 logits là 0,170 (FP16), 1,259 (BF16) và 7,454 (INT8), thứ tự không đổi. Nguồn: `results/so_sanh_trong_so.csv`.

## 3. Cài đặt

Cần **Python 3.12**. Các phiên bản thư viện được ghim trong `requirements.txt`, một số không cài được trên Python 3.13.

```powershell
py -3.12 -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
python scripts/prepare_data.py
```

`prepare_data.py` dùng CIFAR-10 có sẵn trong `data/`, chỉ tải khi chưa có. Đây là bước duy nhất cần có Wifi để tải dữ liệu.

Checkpoint `models/mlp_fp32.pt` có sẵn trong kho. Chương trình tự kiểm tra mã SHA256 mỗi lần nạp:

```text
a32ecd1d21bf15e3daaa97aac035f2e06730a05fa027c80d0ff8c4ce89526ee1
```

## 4. Chạy

```powershell
pytest -q
python scripts/run_all.py --config config.yaml
python scripts/run_buoc4_dai.py --config config.yaml
python scripts/so_sanh_trong_so.py --config config.yaml
```

| Lệnh | Thời gian đã đo | Sinh ra |
|---|---|---|
| `pytest -q` | 12 giây | 61 kiểm thử |
| `run_all.py` | 566,0 giây (9,4 phút) | `results/ket_qua.csv` và các tệp chi tiết của từng phương án |
| `run_buoc4_dai.py`, phần INT8 | 819,4 giây (13,7 phút) | thí nghiệm chèn ngoại lai, 10.000 ảnh |
| `run_buoc4_dai.py`, phần BF16 | 462,7 giây (7,7 phút) | thí nghiệm nhân trọng số với α |
| `so_sanh_trong_so.py` | dưới 1 phút | `results/so_sanh_trong_so.csv`: sai số logits khi cả ba định dạng chỉ làm tròn trọng số |
| Sổ tay `Nhom02_DoAn.ipynb` | 5,0 phút | `results/so_tay/` |

`run_buoc4_dai.py` tách riêng vì chạy lâu. `so_sanh_trong_so.py` so ba định dạng khi chỉ làm tròn trọng số, chạy riêng, không nằm trong `run_all.py`. Kết quả của cả hai đã lưu sẵn trong `results/`.

Máy đo: Intel Core i3-1125G4, RAM 8 GB, Windows 11, Python 3.12.3, PyTorch 2.5.1+cpu, 4 luồng. CPU này không có lệnh tính FP16 và BF16 gốc. Đảm bảo máy nghỉ vài phút trước khi chạy.

### Sổ tay Jupyter

Mở `Nhom02_DoAn.ipynb` từ thư mục gốc, chọn môi trường `.venv`, bấm Run All. Sổ tay gọi các hàm trong `src/`, giảm số lượt đo để chạy nhanh và ghi vào thư mục riêng, không đổi số liệu của báo cáo.

## 5. Cấu trúc kho

```text
config.yaml          mọi tham số và hạt giống
data/                dữ liệu CIFAR-10 (không đưa lên git), nguồn gốc ở data/README.md
models/              checkpoint FP32 và mã SHA256; ba định dạng còn lại do run_all.py sinh ra
src/                 mã tính toán
scripts/             các lệnh chạy
tests/               kiểm thử
results/             số liệu và hình do chương trình sinh ra, không sửa tay
report/              báo cáo, dự đoán, đối chiếu dự đoán, phân công
Nhom02_DoAn.ipynb    sổ tay trình bày
```

## 6. Tính xác định

Mọi nguồn ngẫu nhiên dùng `seed` trong `config.yaml`. Nhóm đã chạy `run_all.py` hai lần trên máy đo: `ket_qua.csv` giống nhau ở mọi cột trừ thời gian. Trong cột `ghi_chu`, các mục tính từ thời gian cũng thay đổi: `times`, `time_std`, `time_std_ddof0`, `gflop_moi_giay`, `do_doc`, `do_doc_ci`, `sai_so_chuan`.

Để kiểm tra lại, chép `results/ket_qua.csv` ra chỗ khác, chạy lại `run_all.py`, rồi:

```powershell
python scripts/so_sanh_ket_qua.py <ban_cu.csv> results/ket_qua.csv
```

Trên máy khác, sai số logits có thể lệch nhẹ vì CPU dùng kernel tính toán khác.

## 7. Thư viện dùng cho phần thuật toán

| Phần | Hàm | Thư viện |
|---|---|---|
| FP16 | `Module.half()` | PyTorch 2.5.1 |
| BF16 | `Module.bfloat16()` | PyTorch 2.5.1 |
| INT8 | tự cài `s = max\|W\|/127` bằng `torch.round`, `torch.clamp`; kernel thật: `torch.ao.nn.quantized.dynamic.Linear` | PyTorch 2.5.1 |
| Độ dốc log-log và khoảng tin cậy | `numpy.linalg.lstsq`, `scipy.stats.t.ppf` | NumPy 1.26.4, SciPy 1.13.1 |
| Khoảng tin cậy của hiệu accuracy | bootstrap ghép cặp tự viết, 2.000 lần lấy mẫu | NumPy 1.26.4 |

Mô hình được huấn luyện một lần bằng `scripts/train_fp32.py`: MLP 3072-1024-512-10, 50.000 ảnh train, 10 epoch, AdamW, batch 128, learning rate 0,001 giảm theo cosine, lật ngang ảnh ngẫu nhiên, seed 0. Không cần chạy lại bước này.

## 8. Hạn chế đã biết

- Thời gian chỉ đo trên một CPU không hỗ trợ FP16 và BF16 ở phần cứng, nên không suy ra được cho GPU hoặc CPU khác.
- Thí nghiệm nhân α của FP16 và BF16 dùng 250 ảnh đầu của tập test và một tensor (`net.5.weight`). Ngưỡng tràn tìm được chỉ áp dụng cho tập ảnh này.
- INT8 chỉ dùng một bước lượng tử s cho cả ma trận, chưa thử mỗi hàng một bước s riêng.