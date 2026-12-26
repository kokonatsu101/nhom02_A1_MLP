"""Vẽ ba hình cho báo cáo từ số liệu đã lưu trong results/ (không chạy lại thí nghiệm).

    python scripts/ve_hinh.py

Sinh ra:
    results/hinh_do_phuc_tap.png   thời gian suy luận theo số ảnh N, thang log-log (mục 4)
    results/hinh_sai_so_theo_alpha.png   sai số tương đối logits FP16/BF16 theo hệ số alpha (mục 3, 6)
    results/hinh_ngoai_lai_int8.png   accuracy INT8 và FP32 khi chèn một phần tử ngoại lai k*max|W| (mục 6)
    results/hinh_dung_luong_thoi_gian.png   dung lượng và thời gian của các định dạng (dùng cho slide)
"""
import csv
import json
import math
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import FixedLocator, FuncFormatter, MultipleLocator, NullLocator

ROOT = Path(__file__).resolve().parents[1]
RES = ROOT / "results"
MAU = {"FP32": "tab:blue", "FP16": "tab:orange", "INT8": "tab:green", 
       "INT8_kernel_dong": "tab:red", "BF16": "tab:purple"}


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

    fig, ax = plt.subplots(figsize=(7.2, 4.0))
    nhan = {"FP32": "FP32", "FP16": "FP16", "BF16": "BF16", "INT8": "INT8 mô phỏng",
             "INT8_kernel_dong": "INT8 kernel"}
    dau = {"FP32": "o", "FP16": "s", "BF16": "^", "INT8": "D", "INT8_kernel_dong": "v"}
    # chú thích xếp cùng thứ tự với các đường từ trên xuống
    for ten in ("FP16", "BF16", "FP32", "INT8", "INT8_kernel_dong"):
        diem = sorted(duong[ten])
        ax.loglog([n for n, _ in diem], [t for _, t in diem], marker=dau[ten], color=MAU[ten],
                  label=nhan[ten])
    # đường tham chiếu độ dốc 1 qua điểm FP16 ở N nhỏ nhất
    cac_n = sorted(n for n, _ in duong["FP16"])
    n0, t0 = min(duong["FP16"])
    ns = [cac_n[0], cac_n[-1]]
    ax.loglog(ns, [t0 * n / n0 for n in ns], "k--", linewidth=0.8, label="độ dốc 1 (O(N))")
    ax.set_xlabel("Số ảnh N")
    ax.set_ylabel("Thời gian median (s)")
    ax.set_title("Thời gian suy luận theo số ảnh N (3 runs per size)")

    ax.xaxis.set_major_locator(FixedLocator(cac_n))
    ax.xaxis.set_major_formatter(FuncFormatter(lambda n, _: f"{n:.0f}"))
    ax.xaxis.set_minor_locator(NullLocator())
    ax.yaxis.set_minor_locator(NullLocator())
    ax.set_xlim(cac_n[0] / 2 ** 0.25, cac_n[-1] * 2 ** 0.25)
    ax.set_ylim(1e-3, 1e2)
    ax.grid(True, linewidth=0.5, color="0.85")
    ax.set_axisbelow(True)
    ax.legend(fontsize=8, loc="center left", bbox_to_anchor=(1.02, 0.5), frameon=False)
    fig.tight_layout()
    fig.savefig(RES / "hinh_do_phuc_tap.png", dpi=150)
    plt.close(fig)


def hinh_sai_so_theo_alpha():
    rows = doc_csv("tv3_can_thiep_24110043.csv")
    fig, ax = plt.subplots(figsize=(7.2, 3.8))
    for ten in ("BF16", "FP16"):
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
        # chấm mờ là mọi mức alpha đã đo; đường nối chỉ đi qua lưới thô (cách nhau nửa bậc của 10)
        # vì quanh các ngưỡng tràn lưới quét rất dày, nối hết sẽ thành một mảng rối
        ax.plot([a for a, _ in diem], [v * 1e3 for _, v in diem], ".", markersize=3, alpha=0.3,
                markeredgewidth=0, color=MAU[ten])
        tho = [(a, v) for a, v in diem if abs(2 * math.log10(a) - round(2 * math.log10(a))) < 1e-6]
        ax.plot([a for a, _ in tho], [v * 1e3 for _, v in tho], linewidth=1.5, color=MAU[ten], label=ten)
    ax.set_xscale("log")
    ax.axvline(3681.6, color="k", linestyle=":", linewidth=0.8)
    ax.text(10 ** 5.3, 1.25, "FP16 tràn logits\nα ≈ 3.681,6", fontsize=8, va="center")
    ax.set_xlabel("Hệ số α nhân vào net.5.weight")
    ax.set_ylabel("L2 tương đối so với FP32 (×10⁻³)")
    ax.set_title("Sai số logits khi còn hữu hạn (250 ảnh)")
    ax.xaxis.set_major_locator(FixedLocator([10.0 ** k for k in range(0, 41, 5)]))
    ax.xaxis.set_minor_locator(NullLocator())
    ax.yaxis.set_major_locator(MultipleLocator(0.5))
    ax.set_xlim(1e-1, 1e40)
    ax.set_ylim(0, 3)
    ax.grid(True, linewidth=0.5, color="0.85")
    ax.set_axisbelow(True)
    ax.legend(fontsize=8, loc="center left", bbox_to_anchor=(1.02, 0.5), frameon=False)
    fig.tight_layout()
    fig.savefig(RES / "hinh_sai_so_theo_alpha.png", dpi=150)
    plt.close(fig)


def hinh_ngoai_lai_int8():
    rows = doc_csv("tv2_ngoai_lai_24110014.csv")
    mau_tensor = {"net.1.weight": "tab:blue", "net.3.weight": "tab:green", "net.5.weight": "tab:red"}
    fig, ax = plt.subplots(figsize=(7.2, 3.8))
    for tensor, mau in mau_tensor.items():
        for dinh_dang, kieu, nhan in (("INT8_toan_bo", "-", "INT8"), ("FP32", "--", "FP32")):
            diem = sorted((float(r["k"]), float(r["acc_pct"])) for r in rows
                          if r["tensor"] == tensor and r["vi_tri"] == "max" and r["dinh_dang"]
                            == dinh_dang)
            ax.plot([k for k, _ in diem], [a for _, a in diem], kieu, color=mau, linewidth=1.4,
                    marker="o" if dinh_dang != "FP32" else None, markersize=2.5,
                    label=f"{tensor[:5]}: {nhan}")
    ax.set_xscale("log")
    ax.set_xlabel("Hệ số ngoại lai k (một phần tử được thay bằng k·max|W|)")
    ax.set_ylabel("Accuracy (%)")
    ax.set_title("Ngoại lai làm hỏng INT8")
    ax.xaxis.set_major_locator(FixedLocator([10.0 ** k for k in range(0, 4)]))
    ax.xaxis.set_major_formatter(FuncFormatter(lambda k, _: f"{k:.0f}"))
    ax.xaxis.set_minor_locator(NullLocator())
    ax.yaxis.set_major_locator(MultipleLocator(10))
    ax.set_xlim(1, 10 ** 3.5)
    ax.set_ylim(0, 60)
    ax.grid(True, linewidth=0.5, color="0.85")
    ax.set_axisbelow(True)
    ax.legend(fontsize=8, loc="center left", bbox_to_anchor=(1.02, 0.5), frameon=False)
    fig.tight_layout()
    fig.savefig(RES / "hinh_ngoai_lai_int8.png", dpi=150)
    plt.close(fig)


def hinh_dung_luong_thoi_gian():
    dong = {}
    for r in doc_csv("ket_qua.csv"):
        # dòng kết quả chính là dòng có đủ sai số, thời gian và dung lượng
        if r["phuong_an"] in ("FP32", "FP16", "BF16", "INT8") and r["sai_so"] and r["bo_nho_byte"]:
            dong[r["phuong_an"]] = (float(r["bo_nho_byte"]) / 1e6, float(r["thoi_gian_s"]))
    kernel = json.loads((RES / "tv2_dieu_kien_do_24110014.json").read_text(encoding="utf-8"))
    t_kernel = kernel["ket_qua"]["INT8_kernel_dong"]["time_median"]

    def so(v, le):
        return f"{v:.{le}f}".replace(".", ",")

    fig, (a, b) = plt.subplots(1, 2, figsize=(10, 3.6))
    ten = ["FP32", "FP16", "BF16", "INT8"]
    cot = a.bar(ten, [dong[t][0] for t in ten], width=0.55, color=[MAU[t] for t in ten])
    a.bar_label(cot, [so(dong[t][0], 2) for t in ten], padding=3)
    a.set_ylim(0, 17)
    a.set_ylabel("Dung lượng (MB)")
    a.set_title("Dung lượng trọng số")
    a.grid(True, axis="y", linewidth=0.5, color="0.85")

    # thời gian chênh nhau trăm lần nên dùng thang log; vẽ điểm vì cột trên thang log không có gốc 0
    diem = [(t, dong[t][1], MAU[t]) for t in ten] + [("INT8 kernel", t_kernel, MAU["INT8_kernel_dong"])]
    for i, (t, v, mau) in enumerate(diem):
        b.plot(i, v, "o", markersize=11, color=mau)
        b.annotate(so(v, 2 if v > 10 else 3) + " s", (i, v), xytext=(0, 10),
                    textcoords="offset points", ha="center")
    b.set_yscale("log")
    b.yaxis.set_minor_locator(NullLocator())
    b.set_xticks(range(len(diem)), [t for t, _, _ in diem])
    b.set_xlim(-0.5, len(diem) - 0.5)
    b.set_ylim(0.05, 200)
    b.set_ylabel("Thời gian (s), thang log")
    b.set_title("Thời gian chạy 10.000 ảnh")
    b.grid(True, axis="y", linewidth=0.5, color="0.85")
    for ax in (a, b):
        ax.set_axisbelow(True)
    fig.tight_layout()
    fig.savefig(RES / "hinh_dung_luong_thoi_gian.png", dpi=150)
    plt.close(fig)


if __name__ == "__main__":
    hinh_do_phuc_tap()
    hinh_sai_so_theo_alpha()
    hinh_ngoai_lai_int8()
    hinh_dung_luong_thoi_gian()
    print("Da ghi 4 hinh hinh_*.png vao results/")
