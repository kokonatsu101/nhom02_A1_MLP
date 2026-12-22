Đây là `report\doi_chieu_du_doan.md`, bấm nút copy rồi dán nguyên vào:

````markdown
---
title: "Đối chiếu dự đoán với kết quả (FP16, INT8, BF16)"
---

Dự đoán đã được ghi trước thí nghiệm tại `report/du_doan.md`. Mỗi dòng dưới đây lấy nguyên một dự đoán trong tệp ấy và đặt cạnh số liệu đo được. Số liệu lấy từ `results/` (nguồn ghi ở cột Kết quả). Thời gian chạy phụ thuộc máy nên lấy theo `results/ket_qua.csv` của máy chốt (máy TV1).

# TV1 — FP16 (24110106)

| # | Dự đoán (du_doan.md) | Kết quả | Đúng/Sai |
|----|--------------------|--------------------|------|
| 1 | Accuracy FP16 gần FP32 | 57,70% so với 57,71% (−0,01 pp, CI 95% [−0,03; 0,00] pp) | Đúng |
| 2 | Logits có sai lệch số học | L2 = 0,37152 (tương đối 3,2 × 10⁻⁴), cosine 0,99999995, không có Inf/NaN | Đúng |
| 3 | Không bảo đảm Accuracy hoặc Loss luôn giảm hay tăng theo một chiều | Accuracy giảm 0,01 pp nhưng loss lại giảm nhẹ (1,241507 so với 1,241518) | Đúng |
| 4 | Dự đoán lớp dễ đổi ở những ảnh có hai logits lớn nhất gần nhau | 2/10.000 ảnh đổi top-1 (trùng 99,98%). Khoảng cách hai logits lớn nhất (FP32) của 2 ảnh này là 1,8 × 10⁻³ và 8,0 × 10⁻⁵, thuộc nhóm 0,11% và 0,01% ảnh có khoảng cách nhỏ nhất (trung vị của cả tập là 1,16) | Đúng |
| 5 | Checkpoint FP16 gần một nửa FP32, khoảng 7,4 MB | 7.355.888 byte, bằng 50,01% FP32 (14.709.202 byte) | Đúng |
| 6 | Không mặc định FP16 nhanh hơn FP32 trên CPU | Máy chốt: FP16 44,26 s, FP32 0,480 s (median 5 lượt), FP16 chậm hơn 92 lần | Đúng |
| 7 | Nhân α > 1 tăng dần thì FP16 có thể có Inf ở trọng số hoặc Inf/NaN ở logits | Logits FP16 tràn từ α ≈ 3.681,6; trọng số FP16 tràn từ α ≈ 506.611,4 | Đúng |
| 8 | Ngưỡng thành Inf phụ thuộc quy tắc làm tròn, không phải mọi giá trị vừa vượt 65504 đều thành Inf | max\|W\| = 65.519,996 vẫn hữu hạn; thành Inf khi vượt 65.520 | Đúng |
| 9 | Phép tính trung gian có thể tràn khi trọng số riêng lẻ vẫn hữu hạn | Logits tràn ở α nhỏ hơn ngưỡng tràn trọng số 137,6 lần | Đúng |
| 10 | So với FP32 chịu cùng phép nhân để tách ảnh hưởng của việc sửa trọng số | FP32 cùng can thiệp hữu hạn ở mọi mức α đã khảo sát (0/2.500 logits không hữu hạn) | Đúng |

Nguồn: `results/ket_qua.csv`, `results/fp16_summary.json`, `results/fp16_overflow/`. Dòng 4 tính từ `results/y_fp32.npy` và `results/y_fp16.npy`.

Nhận xét: cả 10 dự đoán của TV1 đều đúng, nhưng phần lớn là dự đoán định tính (gần, có thể, không mặc định). Dự đoán chưa nêu con số cụ thể cho L2 hay mức chậm của FP16 trên CPU, nên đây là điểm nên nói khi trả lời mục 8 (dự đoán chưa đủ định lượng để có thể sai).

# TV2 — INT8 đối xứng per-tensor (24110014)

| # | Dự đoán (du_doan.md) | Kết quả | Đúng/Sai |
|----|--------------------|--------------------|------|
| 1 | Không cắt biên; mỗi phần tử lệch không quá s/2 | 0 phần tử bị cắt; sai số lớn nhất / s = 0,49999995 | Đúng |
| 2 | Sai số tương đối mỗi tensor khoảng 1e-2 đến 2e-2 | 1,79e-2 / 1,76e-2 / 1,01e-2 (net.1 / net.3 / net.5) | Đúng |
| 3 | Sai số tương đối lớn hơn BF16 khoảng 10 lần | BF16 cùng tensor: 1,66e-3 / 1,66e-3 / 1,68e-3, tức INT8 lớn hơn 10,8 / 10,6 / 6,0 lần | Đúng ở net.1, net.3; net.5 chỉ 6 lần |
| 4 | Khoảng 1–4% phần tử về 0 | 2,70% / 2,42% / 1,33% | Đúng |
| 5 | L2 tương đối khoảng 1e-2 (5e-3 đến 2e-2), L2 khoảng 6 đến 25 | 6,34e-3; L2 = 7,454 | Đúng, ở cận dưới |
| 6 | Accuracy lệch không quá 0,5 pp; top-1 trùng 98–99,5%; không có Inf/NaN | +0,10 pp (CI 95% [−0,02; +0,24]); 99,40%; 0 | Đúng |
| 7 | Dung lượng 3,68–3,70 MB (25,0–25,2%) | 3.685.385 byte (25,05%) | Đúng |
| 8 | INT8 mô phỏng chạy xấp xỉ FP32 (±10%) | Máy chốt: INT8 0,414 s, FP32 0,433 s, chênh −4,5% | Đúng |
| 9 | Kernel INT8 thật nhanh hơn FP32 1,2–3 lần, sai số lớn hơn | Máy chốt: nhanh hơn 3,3 lần (0,132 s so với 0,433 s); L2 17,62 so với 7,45 | Sai nhẹ: đúng chiều, nhưng 3,3 lần vượt cận trên 3 lần |
| 10 | s tăng đúng k lần; max/P99 ≈ k × 2,79 / 2,60 / 1,70 | s/s₀ = k; max/P99 = 27,9 / 26,0 / 16,8 ở k = 10 | Đúng |
| 11 | Sai số tương đối phần còn lại tăng xấp xỉ tỉ lệ k, đến khi bão hòa gần 1 | net.1 (vị trí max): 1,79e-2 (k = 1), 0,179 (k = 10), 0,98 (k = 100), 1 (k ≥ 316) | Đúng |
| 12 | net.1 về 0: ~25% (k = 10), ~50% (k = 20), ~90% (k = 50), ~100% (k ≥ 100) | 26,3% / 49,5% / 88,8% / 99,4%; 100% từ k = 158 | Đúng |
| 13 | Giảm accuracy < 1 pp khi k ≤ 3–5 | Giảm tối đa 0,19 pp | Đúng |
| 14 | Giảm vài pp quanh k ≈ 10 | Giảm tối đa 0,12 pp ở k = 10; giảm ≥ 1 pp chỉ từ k ≈ 32–40 | Sai |
| 15 | Sụp đổ (giảm > 20 pp) quanh k ≈ 30–100 | Giảm > 20 pp ở k = 100 (net.1, net.3); chưa tới 20 pp ở k = 50 | Đúng, ở đầu trên của khoảng |
| 16 | Về gần 10% khi k ≥ 100–300 | 10,04% (net.1, k = 158); 10,00% (net.5, k = 316) | Đúng |
| 17 | net.5 cần k lớn hơn khoảng 1,7 lần để có cùng mức sai số | net.5 giảm ≥ 1 pp sớm nhất (k ≈ 25–32); ngưỡng 10 pp bằng net.3 | Sai |
| 18 | Ảnh hưởng do INT8 ít phụ thuộc vị trí; ảnh hưởng lên FP32 phụ thuộc mạnh vị trí | Ngưỡng INT8 gần như như nhau ở mọi vị trí; ở k = 3162, FP32 tại net.1 còn 37,39%, tại net.5 vẫn 57,53% | Đúng |
| 19 | Ngoại lai ở nơ-ron chết: FP32 không đổi, INT8 vẫn suy giảm | Chênh logits FP32 = 0; INT8 về 10,00% ở k = 316 | Đúng |

Nguồn: `results/ket_qua.csv`, `results/tv2_int8_trong_so_24110014.csv`, `results/tv2_ngoai_lai_24110014.csv`, `results/tv2_nguong_ngoai_lai_24110014.csv`. Dòng 3 lấy cột `e_lam_tron_tuong_doi` của BF16 trong `results/tv3_bf16_trong_so_24110043.csv`.

Dự đoán 9 sai nhẹ về độ lớn: kernel INT8 trên máy chốt (có AVX512-VNNI) nhanh hơn dự kiến. Hai dự đoán sai còn lại (14, 17) cùng đến từ một giả định: accuracy giảm tỉ lệ với sai số tương đối của trọng số. Thực tế mạng chịu được việc mất nhiều trọng số nhỏ (ở k = 20 gần 50% phần tử net.1 về 0 mà accuracy gần như không đổi), và net.5 nằm ngay trước logits nên mất trọng số ở đây ảnh hưởng trực tiếp tới kết quả.

# TV3 — BF16 (24110043)

| # | Dự đoán (du_doan.md) | Kết quả | Đúng/Sai |
|----|--------------------|--------------------|------|
| D1a | Không có tràn, không có phần tử nào về 0 | 0 cắt biên, 0 tràn dưới, 0 về 0 ở cả 3 tensor | Đúng |
| D1b | Sai số tương đối từng phần tử ≤ u = 2⁻⁸ ≈ 3,9e-3 | Lớn nhất 3,891e-3 | Đúng |
| D1c | Sai số tương đối Frobenius mỗi tensor 1,5e-3 đến 2,3e-3; FP16 2e-4 đến 3e-4 (nhỏ hơn khoảng 8 lần) | BF16 1,66e-3 / 1,66e-3 / 1,68e-3; FP16 2,07e-4 / 2,08e-4 / 2,10e-4; tỉ số ≈ 8,0 | Đúng |
| D2a | Không có logits Inf/NaN | 0 | Đúng |
| D2b | L2 tương đối logits BF16 trong 5e-3 đến 3e-2 | 2,58e-3 | Sai (thấp hơn cận dưới khoảng 2 lần) |
| D2c | L2_BF16 / L2_FP16 trong 4 đến 16 (gần 8) | 3,0308 / 0,37152 = 8,2 | Đúng |
| D2d | Accuracy lệch ≤ 0,3 pp; top-1 trùng ≥ 99%; cosine ≥ 0,9999 | −0,02 pp (CI 95% [−0,11; +0,08]); 99,7%; 0,9999969 | Đúng |
| D2e | Độ lệch accuracy BF16 không nhỏ hơn FP16 một cách có hệ thống | BF16 −0,02 pp, FP16 −0,01 pp; hai CI chồng nhau | Đúng |
| D3 | Checkpoint ≈ 7,36 MB, khoảng 50,0% FP32 | 7.356.050 byte (50,01%) | Đúng |
| D4a | CPU không có lệnh BF16 gốc thì BF16 chậm hơn FP32 | Máy chốt: BF16 0,870 s, FP32 0,414 s, chậm hơn 2,1 lần | Đúng |
| D4b | CPU có lệnh BF16 gốc (AVX512-BF16/AMX) thì BF16 không chậm hơn FP32 | Máy chốt không có lệnh BF16 gốc nên không đo được | Chưa kiểm chứng |
| D5a | Trọng số FP16 tràn ở α ≈ 5,07e5; BF16 ở α ≈