"""So sánh hai lần chạy run_all: mọi cột của ket_qua.csv phải giống nhau,
 trừ các đại lượng suy ra từ thời gian.

    python scripts/so_sanh_ket_qua.py kq_lan1.csv results/ket_qua.csv
"""
import csv
import re
import sys

# Các khóa trong ghi_chu phụ thuộc thời gian đo (có giải thích trong README)
KHOA_THOI_GIAN = r"(time[\w]*|times[\w]*|thoi_gian[\w]*|gflop[\w]*|do_doc[\w]*|sai_so_chuan|median[\w]*|t_[\w]*)"


def bo_thoi_gian(ghi_chu: str) -> str:
    ghi_chu = re.sub(r"do_doc_ci=\[[^\]]*\]", "", ghi_chu)  # khoảng tin cậy của độ dốc
    return re.sub(KHOA_THOI_GIAN + r"=[^;]*", "", ghi_chu)


def doc(path):
    with open(path, encoding="utf-8") as f:
        return list(csv.DictReader(f))


a, b = doc(sys.argv[1]), doc(sys.argv[2])
if len(a) != len(b):
    sys.exit(f"KHAC: so dong {len(a)} va {len(b)}")
so_khac = 0
for i, (x, y) in enumerate(zip(a, b), start=2):
    for cot in x:
        if cot in ("thoi_gian_s",):
            continue
        u, v = x[cot], y[cot]
        if cot == "ghi_chu":
            u, v = bo_thoi_gian(u), bo_thoi_gian(v)
        if u != v:
            so_khac += 1
            print(f"Dong {i}, cot {cot}:\n  lan 1: {x[cot][:200]}\n  lan 2: {y[cot][:200]}")
print(f"{len(a)} dong; {so_khac} o khac nhau (khong tinh thoi gian).")
print("OK: hai lan chay giong nhau." if so_khac == 0 else "Can xem lai cac o o tren.")
