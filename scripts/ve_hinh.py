"""Vẽ hai hình cho báo cáo từ số liệu đã lưu trong results/ (không chạy lại thí nghiệm).

    python scripts/ve_hinh.py

Sinh ra:
    results/hinh_do_phuc_tap.png   thời gian suy luận theo số ảnh N, thang log-log (mục 4)
    results/hinh_sai_so_theo_alpha.png   sai số tương đối logits FP16/BF16 theo hệ số alpha (mục 3, 6)
"""
import csv
import json
import math
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parents[1]
RES = ROOT / "results"


def doc_csv(ten):
    with open(RES / ten, encoding="utf-8") as f:
        return list(csv.DictReader(f))


def hinh_do_phuc_tap():
    duong = {}
    tv1 = json.loads((RES / "fp16_do_phuc_tap.json").read_text(encoding="utf-8"))["ket_qua"]
    for ten in ("FP32", "FP16"):
        duong[ten] = [(d["n"], d["time_median"]) for d in tv1[ten]["diem"]]
    for tep, giu in (("tv2_do_phuc_tap_24110014.csv", ("INT8", "INT8_kernel_dong")),
                     ("tv3_do_phuc_tap_24110043.csv", ("BF16",))):
        for r in doc_csv(tep):
            if r["phuong_an"] in giu:
                duong.setdefault(r["phuong_an"], []).append((int(r["n_anh"]), float(r["time_median_s"])))

    fig, ax = plt.subplots(figsize=(6.4, 4.0))
    nhan = {"FP32": "FP32", "FP16": "FP16", "BF16": "BF16", "INT8": "INT8 mô phỏng", "INT8_kernel_dong": "INT8 kernel"}
    dau = {"FP32": "o", "FP16": "s", "BF16": "^", "INT8": "D", "INT8_kernel_dong": "v"}
    for ten, diem in duong.items():
        diem.sort()
        ax.loglog([n for n, _ in diem], [t for _, t in diem], marker=dau[ten], label=nhan[ten])
    # đường tham chiếu độ dốc 1 qua điểm FP16 ở N nhỏ nhất
    n0, t0 = duong["FP16"][0]
    ns = [625, 10000]
    ax.loglog(ns, [t0 * n / n0 for n in ns], "k--", linewidth=0.8, label="độ dốc 1 (O(N))")
    ax.set_xlabel("Số ảnh N")
    ax.set_ylabel("Thời gian median (s)")
    ax.set_title("Thời gian suy luận theo N (máy chốt, 3 lượt mỗi cỡ)")
    ax.grid(True, which="both", linewidth=0.3)
    ax.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(RES / "hinh_do_phuc_tap.png", dpi=150)
    plt.close(fig)


def hinh_sai_so_theo_alpha():
    rows = doc_csv("tv3_can_thiep_24110043.csv")
    fig, ax = plt.subplots(figsize=(6.4, 3.6))
    for ten, dau in (("FP16", "s"), ("BF16", "^")):
        diem = []
        for r in rows:
            if r["dinh_dang"] != ten or not r["l2_tuong_doi"]:
                continue
            try:
                v = float(r["l2_tuong_doi"])
            except ValueError:
                continue
            if math.isfinite(v) and int(r["n_logits_khong_huu_han"]) == 0:
                diem.append((float(r["alpha"]), v))
        diem.sort()
        ax.loglog([a for a, _ in diem], [v for _, v in diem], marker=dau, markersize=2, linewidth=0.8, label=ten)
    ax.axvline(3681.6, color="k", linestyle=":", linewidth=0.8)
    ax.text(3681.6 * 1.5, 1e-3, "FP16 tràn logits\nα ≈ 3.681,6", fontsize=7)
    ax.set_xlabel("Hệ số α nhân vào net.5.weight")
    ax.set_ylabel("L2 tương đối so với FP32 cùng can thiệp")
    ax.set_title("Sai số logits khi còn hữu hạn (250 ảnh)")
    ax.grid(True, which="both", linewidth=0.3)
    ax.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(RES / "hinh_sai_so_theo_alpha.png", dpi=150)
    plt.close(fig)


if __name__ == "__main__":
    hinh_do_phuc_tap()
    hinh_sai_so_theo_alpha()
    print("Da ghi results/hinh_do_phuc_tap.png va results/hinh_sai_so_theo_alpha.png")
