# BẢNG PHÂN CÔNG NHIỆM VỤ

## Đề tài A1

Đánh giá ảnh hưởng và sai số của các phương án biểu diễn số
FP32, FP16, BF16, INT8 đối xứng trên mô hình MLP phân loại ảnh CIFAR-10.

## 1. Thành viên

| Thành viên | Họ và tên | MSSV | Phương án phụ trách | Phần viết trong báo cáo |
|---|---|---|---|---|
| TV1 | Hồ Cao Thanh Tiến | 24110106 | FP16 | Mục 1, mục 7 và phần FP16 ở các mục 2, 3, 4, 5, 6, 8 |
| TV2 | Nguyễn Thị Huệ Giang | 24110014 | INT8 đối xứng per-tensor | Phần INT8 ở các mục 2, 3, 4, 5, 6, 8 |
| TV3 | Lâm Hà Quỳnh Như | 24110043 | BF16 | Phần BF16 ở các mục 2, 3, 4, 5, 6, 8 |
| Cả nhóm | | | FP32 (đối chứng) | |

FP32 là đối chứng chung của cả nhóm. TV1 là người chuẩn bị và chạy baseline, nên các dòng
FP32 trong `results/ket_qua.csv` do lượt chạy của TV1 sinh ra.

Mỗi thành viên chịu trách nhiệm về mã nguồn, kiểm thử, số liệu và giải thích số học của phương án mình phụ trách.

## 2. Bước 1 — Chuẩn bị baseline FP32

**Phụ trách chính:** TV1.  
**Phối hợp:** TV2 và TV3 nhận, kiểm tra và sử dụng bộ baseline chung.

### Nhiệm vụ
- Chuẩn bị dữ liệu CIFAR-10.
- Huấn luyện MLP FP32 một lần và chốt checkpoint chung.
- Chạy suy luận trên 10.000 ảnh test.
- Lưu Accuracy, Cross-Entropy Loss và logits FP32 làm đối chứng.
- Kiểm tra checkpoint, kết quả và chạy kiểm thử.
- Bàn giao mã nguồn, cấu hình và bộ baseline cho cả nhóm.

### Sản phẩm
- `src/baseline.py` và các hàm chung trong `src/common.py`.
- `models/mlp_fp32.pt`.
- `models/mlp_fp32.sha256`.
- `results/y_fp32.npy`.
- `results/baseline_fp32.json`.
- `results/ket_qua_baseline.csv`.

### Trạng thái
**Đã hoàn thành baseline:**
- Kiến trúc MLP: 3072 → 1024 → 512 → 10.
- Huấn luyện: 10 epoch trên 50.000 ảnh train.
- Đánh giá: 10.000 ảnh test.
- Accuracy FP32: 57,71%.
- Cross-Entropy Loss: 1,241518.
- Kiểm thử: 6 passed.

## 3. Bước 2.1 — Soạn dự đoán theo lý thuyết

| Thành viên | Nhiệm vụ |
|---|---|
| TV1 | Dự đoán sai số và Accuracy của FP16 trong điều kiện thông thường; phân tích nguy cơ tràn khi tăng độ lớn trọng số. |
| TV2 | Dự đoán mức giảm dung lượng INT8 và ảnh hưởng của ngoại lai đến bước lượng tử, sai số và Accuracy. |
| TV3 | Dự đoán khả năng chịu độ lớn của BF16 so với FP16 và sai số do ít bit có nghĩa hơn. |

**Sản phẩm:** phần riêng của từng thành viên với branch tương ứng là MSSV trong `report/du_doan.md`.
Sau đó tổng hợp lại thành 1 file du_doan.md trên main

## 4. Bước 2.2 — Lập trình module phương án

| Thành viên | Nhiệm vụ | Sản phẩm |
|---|---|---|
| TV1 | Chuyển bản sao MLP FP32 sang FP16 bằng `model.half()`; kiểm tra dtype, lưu và nạp checkpoint. | `src/tv1_fp16.py`; `models/mlp_fp16.pt`; kiểm thử FP16 |
| TV2 | Lượng tử hóa trọng số INT8 đối xứng per-tensor với `s = max(abs(W))/127`; xử lý tensor toàn 0; lưu trọng số và scale. | `src/tv2_int8.py`; `models/mlp_int8.pt`; kiểm thử INT8 |
| TV3 | Chuyển bản sao MLP FP32 sang BF16 bằng `model.bfloat16()`; kiểm tra dtype, lưu và nạp checkpoint. | `src/tv3_bf16.py`; `models/mlp_bf16.pt`; kiểm thử BF16 |

**Yêu cầu chung:**
- Dùng checkpoint MLP FP32 đã chốt.
- Không huấn luyện lại hoặc ghi đè checkpoint gốc.
- Tuân thủ giao diện `run(cfg) -> list[dict]` và các hàm đo chung.
- TV2 ghi rõ phạm vi lượng tử hóa và cách thực thi:
  kernel INT8 thực hay giải lượng tử để tính bằng FP32.
- Hướng dẫn kỹ thuật chi tiết xem README.

## 5. Bước 3 — Đo bốn nhóm chỉ số cơ bản

Mỗi thành viên đo phương án của mình trên cùng 10.000 ảnh test CIFAR-10.

| Nhóm chỉ số | Nội dung |
|---|---|
| Chất lượng phân loại | Accuracy (%) và Cross-Entropy Loss theo nhãn gốc |
| Sai số số học | L2 của chênh lệch ma trận logits so với FP32 |
| Thời gian suy luận | 5 lần lặp trên toàn tập, lưu từng thời gian, median và độ phân tán |
| Dung lượng | Kích thước checkpoint đã lưu, tính bằng byte |

| Thành viên | Phương án |
|---|---|
| TV1 | FP16 |
| TV2 | INT8 đối xứng |
| TV3 | BF16 |

**Sản phẩm:**
- Tệp số liệu được chương trình sinh ra, có MSSV người phụ trách.
- Cấu hình và điều kiện đo.
- Các chỉ số bổ sung khi phù hợp: MSE, cosine similarity,
  top-1 agreement và số logits không hữu hạn.

**Yêu cầu:**
- Dùng cùng thứ tự ảnh và cách chuẩn hóa.
- Không huấn luyện lại giữa các lần đo.
- Thời gian so sánh chính thức được đo trên cùng máy, cùng điều kiện.
- Không chạy đồng thời các tác vụ đo nặng hoặc để máy Sleep trong lượt đo.
- Phép thử trên tập con phải ghi rõ, không thay thế âm thầm kết quả 10.000 ảnh.
- Dung lượng checkpoint không được gọi là RAM đỉnh khi suy luận.

## 6. Bước 4 — Thực nghiệm can thiệp tensor

| Thành viên | Nhiệm vụ | Sản phẩm |
|---|---|---|
| TV1 | Nhân tensor trọng số với hệ số `alpha > 1`; khảo sát tràn FP16 ở trọng số và logits; xác định khoảng chuyển tiếp từ hữu hạn sang không hữu hạn, kèm độ phân giải khảo sát. | Mã thí nghiệm, cấu hình, bảng số liệu và nhận xét về tràn số |
| TV2 | Chèn ngoại lai vào tensor; đo `max(abs(W))/P99(abs(W))`, bước lượng tử và mức thay đổi sai số, Accuracy theo độ lớn và vị trí ngoại lai. | Mã thí nghiệm, cấu hình, bảng số liệu và nhận xét về độ nhạy với ngoại lai |
| TV3 | Nhân tỷ lệ cùng tensor và cùng hệ số với TV1; so sánh BF16 và FP16 về tính hữu hạn và sai số khi độ lớn trọng số tăng. | Mã thí nghiệm, cấu hình, bảng số liệu và nhận xét về đánh đổi dải biểu diễn/độ chính xác |

### Phối hợp và đối chứng
- TV1 và TV3 thống nhất tensor, hệ số nhân và tập ảnh khảo sát.
- Mỗi mức can thiệp bắt đầu từ checkpoint FP32 gốc.
- So sánh với mô hình FP32 chịu cùng can thiệp để tách ảnh hưởng
  của việc sửa trọng số khỏi sai số biểu diễn.
- Không ghi đè checkpoint hoặc logits baseline gốc.
- Ghi rõ số ảnh nếu dùng tập con để khảo sát nhanh.
- Báo cáo kết quả thực tế, không sửa số liệu để khớp dự đoán.

Mỗi thành viên cung cấp:
1. Phần dự đoán và thông tin commit.
2. Module phương án và kiểm thử.
3. Checkpoint phương án.
4. Cấu hình, số liệu đo cơ bản và thời gian từng lượt.
5. Mã và kết quả thí nghiệm can thiệp.
6. Lệnh chạy và hướng dẫn tái lập.
7. Nhận xét về dự đoán đúng/sai, nguyên nhân số học và hạn chế.

Người phụ trách baseline hỗ trợ kiểm tra tính nhất quán của dữ liệu,
checkpoint và giao diện dùng chung; không thay thế trách nhiệm cá nhân
của các thành viên đối với phương án riêng.

## 7. Bước 5 — Giải thích số học và thí nghiệm nghịch

| Thành viên | Nhiệm vụ | Số liệu dùng |
|---|---|---|
| TV1 | Giải thích sai số và tốc độ của FP16; ngưỡng tràn của trọng số và logits; dòng FP16 trong bảng ưu nhược điểm. | `results/fp16_summary.json`, `results/fp16_overflow/` |
| TV2 | Giải thích sai số của INT8 theo bước lượng tử `s`; thí nghiệm nghịch: một phần tử ngoại lai làm hỏng INT8; dòng INT8 trong bảng ưu nhược điểm. | `results/ket_qua_int8.csv`, `results/ket_qua_int8_ngoai_lai.csv` |
| TV3 | Giải thích vì sao BF16 làm tròn thô hơn FP16; thí nghiệm nghịch: FP16 tràn số còn BF16 thì không; dòng BF16 trong bảng ưu nhược điểm. | `results/ket_qua_bf16.csv`, `results/ket_qua_bf16_can_thiep.csv` |

Bảng quyết định dùng số liệu của cả ba phương án. Mỗi thành viên đối chiếu dự đoán của mình
với kết quả trong `report/doi_chieu_du_doan.md`; `report/du_doan.md` giữ nguyên.

## 8. Bước 6 — Định lượng bất định

- Mỗi thành viên tính khoảng tin cậy 95% của hiệu Accuracy giữa phương án mình phụ trách và FP32,
  bằng bootstrap ghép cặp với cùng số lần lấy mẫu và cùng hạt giống trong `config.yaml`.
- Mỗi thành viên ước lượng độ dốc log-log của thời gian theo số ảnh, kèm khoảng tin cậy 95%.
- TV1 viết mục 7 của báo cáo: phương pháp, giả định và khi nào khoảng tin cậy không còn đáng tin.

## 9. Ghép bài, báo cáo và trình bày

| Thành viên | Nhiệm vụ |
|---|---|
| TV1 | Chạy `scripts/run_all.py`, `scripts/run_buoc4_dai.py` và sổ tay trên một máy để lấy số liệu chung; ghép báo cáo `report/Nhom02_BaoCao.pdf`; đưa kho mã nguồn lên và nộp liên kết. |
| TV2 | Viết phần INT8 của báo cáo; kiểm tra lại số liệu INT8 trong bản ghép. |
| TV3 | Viết phần BF16 của báo cáo; kiểm tra lại số liệu BF16 trong bản ghép. |

| Thành viên | Phần trình bày ngày 31/12/2026 |
|---|---|
| TV1 | Mở đầu, kết quả chính, FP16, bảng quyết định, độ bất định và hạn chế |
| TV2 | INT8 và thí nghiệm ngoại lai (3 slide) |
| TV3 | BF16 và so sánh dải biểu diễn với FP16 (3 slide) |

Mỗi thành viên trả lời câu hỏi về phương án mình phụ trách và chuẩn bị ít nhất một câu về phần của bạn khác.

## 10. Nguyên tắc chung

- Mô hình MLP và bộ dữ liệu đối chứng được giữ cố định giữa các phương án.
- Mọi tham số thí nghiệm được khai báo trong cấu hình.
- Không sửa tay số liệu đầu ra.
- Nguồn gốc dữ liệu và mô hình được ghi rõ.
- Hướng dẫn cài đặt, chạy và các lưu ý kỹ thuật nằm trong README.
- Giới hạn 15 phút của pipeline tích hợp cần được kiểm chứng thực tế;
  hoàn thành phép đo cá nhân không tự đồng nghĩa đã đạt giới hạn này.
