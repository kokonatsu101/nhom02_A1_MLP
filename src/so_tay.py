"""Các hàm cho sổ tay Jupyter Nhom02_DoAn.ipynb: cấu hình riêng, bảng và hình.

Sổ tay chỉ gọi hàm và trình bày; phép tính nằm ở baseline.py, tv1_fp16.py, tv2_int8.py,
tv3_bf16.py. Kết quả của sổ tay ghi vào thư mục so_tay.thu_muc (config.yaml), tách khỏi
results/ chính thức do scripts/run_all.py sinh ra, nên chạy sổ tay không làm đổi số
trong báo cáo.
"""
from __future__ import annotations

import copy
import csv
import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch

from . import baseline as B
from . import common as C
from . import tv1_fp16, tv2_int8, tv3_bf16

MAU = {"FP32": "#257de0", "FP16": "#f47230", "BF16": "#00b894",
       "INT8": "#f2a600", "INT8_kernel_dong": "#ee7fac"}
TEN_HIEN = {"INT8_kernel_dong": "INT8 kernel", "INT8": "INT8 mô phỏng"}
CHU, LUOI = "#666666", "#e6e6e6"


# ----------------------------------------------------------------- cấu hình
def cau_hinh(path: str = "config.yaml") -> dict:
    """Đọc config.yaml rồi thay số lượt đo, lưới khảo sát và nơi ghi bằng khối so_tay.

    Mô hình, dữ liệu, hạt giống, batch, số luồng giữ nguyên như run_all.py.
    """
    cfg = copy.deepcopy(C.load_config(path))
    if "so_tay" not in cfg:
        raise KeyError("config.yaml chưa có khối so_tay: chép nội dung config_khoi_so_tay.yaml "
                       "vào cuối config.yaml rồi chạy lại.")
    st = cfg["so_tay"]
    goc = cfg["paths"]["results_dir"]
    cfg["paths"]["results_goc"] = goc
    cfg["paths"]["results_dir"] = st["thu_muc"]
    for tv in ("tv2", "tv3"):
        cfg[tv]["ket_qua_csv"] = f"{st['thu_muc']}/{Path(cfg[tv]['ket_qua_csv']).name}"
    cfg["eval"]["repeats"] = int(st["repeats"])
    cfg["do_phuc_tap"]["repeats"] = int(st["repeats_do_phuc_tap"])
    cfg["can_thiep"]["luoi_alpha"] = st["luoi_alpha"]
    cfg["tv2"]["ngoai_lai"].update(st["ngoai_lai"])
    C.resolve(st["thu_muc"]).mkdir(parents=True, exist_ok=True)
    return cfg


def thu_muc(cfg: dict) -> Path:
    return C.resolve(cfg["paths"]["results_dir"])


# ----------------------------------------------------------------- chạy từng bước
def do_fp16(cfg: dict) -> list[dict]:
    """Bước 3 của FP16: bỏ khối do_phuc_tap và phần tràn số vì sổ tay chạy chúng ở mục riêng."""
    c = copy.deepcopy(cfg)
    c.pop("do_phuc_tap")
    c["tv1"]["overflow"]["include_in_run_all"] = False
    return tv1_fp16.run(c)


def do_phuc_tap_ca_nhom(cfg: dict) -> None:
    """Đo thời gian theo số ảnh N cho cả ba phương án (kèm FP32), mỗi module ghi tệp của mình."""
    C.setup(cfg)
    x, _, _ = B.load_reference(cfg)
    m32 = C.load_fp32_model(cfg)
    tv1_fp16.run_complexity(cfg, m32, tv1_fp16.convert_to_fp16(m32), x)
    tv2_int8.run_do_phuc_tap(cfg)
    tv3_bf16.run_do_phuc_tap(cfg)


# ----------------------------------------------------------------- bảng
def _ghi_chu(s: str) -> dict:
    return dict(p.split("=", 1) for p in str(s).split("; ") if "=" in p)


def _dong_chinh(path: Path) -> dict:
    """Lấy dòng đo chính (không thuộc thí nghiệm phụ) của từng định dạng trong một ket_qua.csv."""
    out = {}
    with open(path, encoding="utf-8", newline="") as f:
        for r in csv.DictReader(f):
            g = _ghi_chu(r["ghi_chu"])
            if r["phuong_an"] in ("FP32", "FP16", "BF16", "INT8") and "acc_pct" in g \
                    and "thi_nghiem" not in g and "vai_tro" not in g:
                out.setdefault(r["phuong_an"], {**r, **g})
    return out


def bang_dinh_dang() -> pd.DataFrame:
    """Tham số của từng định dạng, lấy trực tiếp từ torch.finfo."""
    rows = []
    for ten, dt, mu, tri in (("FP32", torch.float32, 8, 23), ("FP16", torch.float16, 5, 10),
                             ("BF16", torch.bfloat16, 8, 7)):
        i = torch.finfo(dt)
        rows.append({"định dạng": ten, "bit mũ": mu, "bit định trị": tri, "epsilon": i.eps,
                     "sai số làm tròn tối đa u": i.eps / 2, "số chuẩn nhỏ nhất": i.tiny,
                     "số lớn nhất": i.max})
    return pd.DataFrame(rows).set_index("định dạng")


def bang_sai_so_trong_so(cfg: dict) -> pd.DataFrame:
    """Sai số tương đối do làm tròn và số phần tử bị cắt biên, của ba ma trận trọng số."""
    root = thu_muc(cfg)
    f = pd.read_csv(root / f"tv3_bf16_trong_so_{cfg['tv3']['mssv']}.csv")
    i = pd.read_csv(root / f"tv2_int8_trong_so_{cfg['tv2']['mssv']}.csv")
    f = f[f.tensor.str.endswith("weight")]
    rows = []
    for t in i.tensor:
        w = i[i.tensor == t].iloc[0]
        r = {"tensor": t, "bước s của INT8": w.scale_s}
        for d in ("FP16", "BF16"):
            v = f[(f.tensor == t) & (f.dinh_dang == d)].iloc[0]
            r[f"{d}: cắt biên"] = int(v.n_tran_inf)
            r[f"{d}: làm tròn"] = v.e_lam_tron_tuong_doi
        r["INT8: cắt biên"] = int(w.n_cat_bien)
        r["INT8: làm tròn"] = w.e_lam_tron_tuong_doi
        rows.append(r)
    return pd.DataFrame(rows).set_index("tensor")


def ghi_ket_qua(cfg: dict, rows: list[dict]) -> Path:
    p = thu_muc(cfg) / "ket_qua.csv"
    C.write_csv(p, rows)
    return p


def bang_ket_qua_chinh(cfg: dict, goc: bool = False) -> pd.DataFrame | None:
    """Bảng kết quả chính. goc=True: đọc results/ket_qua.csv do run_all.py sinh ra."""
    root = C.resolve(cfg["paths"]["results_goc"]) if goc else thu_muc(cfg)
    if not (root / "ket_qua.csv").exists():
        return None
    d = _dong_chinh(root / "ket_qua.csv")
    chuan = float(np.linalg.norm(np.load(root / "y_fp32.npy").astype(np.float64)))
    byte32 = int(d["FP32"]["bo_nho_byte"])
    rows = []
    for ten in ("FP32", "FP16", "BF16", "INT8"):
        if ten not in d:
            continue
        r = d[ten]
        l2 = float(r["sai_so"])
        rows.append({"định dạng": ten, "accuracy (%)": round(float(r["acc_pct"]), 2),
                     "hiệu so FP32 (điểm %)": round(float(r.get("acc_hieu_pp", 0)), 2),
                     "CI 95%": r.get("acc_hieu_ci95", ""), "L2 logits": l2,
                     "L2 tương đối": l2 / chuan,
                     "top-1 trùng FP32 (%)": float(r.get("top1_agree_pct", r.get("top1_agree", 100))),
                     "dung lượng (byte)": int(r["bo_nho_byte"]),
                     "so với FP32 (%)": round(100 * int(r["bo_nho_byte"]) / byte32, 2),
                     "thời gian (s)": float(r["thoi_gian_s"]), "số lượt đo": int(r["repeats"])})
    return pd.DataFrame(rows).set_index("định dạng")


def bang_doi_chieu(cfg: dict) -> pd.DataFrame | None:
    """Đặt số vừa chạy cạnh số đã lưu trong results/ket_qua.csv."""
    moi, cu = bang_ket_qua_chinh(cfg), bang_ket_qua_chinh(cfg, goc=True)
    if cu is None:
        print("Chưa có results/ket_qua.csv: chạy scripts/run_all.py để có số chính thức.")
        return None
    cot = ["accuracy (%)", "L2 logits", "dung lượng (byte)", "thời gian (s)"]
    return pd.concat({c: pd.DataFrame({"sổ tay": moi[c], "đã lưu": cu[c]}) for c in cot}, axis=1)


def bang_do_phuc_tap(cfg: dict, goc: bool = False) -> pd.DataFrame | None:
    """Độ dốc log-log. goc=True: đọc số đã lưu trong results/ (nhiều lượt đo hơn sổ tay)."""
    root = C.resolve(cfg["paths"]["results_goc"]) if goc else thu_muc(cfg)
    rows, t32 = [], None
    for ten, pts in _diem_do_phuc_tap(cfg, root).items():
        hq = C.loglog_slope(pts, float(cfg["do_phuc_tap"]["do_tin_cay"]))
        t = pts[-1]["time_median"]
        t32 = t if ten == "FP32" else t32
        rows.append({"định dạng": TEN_HIEN.get(ten, ten), "độ dốc p": hq["do_doc"],
                     "CI 95% thấp": hq["ci_thap"], "CI 95% cao": hq["ci_cao"],
                     "số điểm": hq["so_diem"], f"thời gian ở N={pts[-1]['n']} (s)": t,
                     "gấp FP32 (lần)": t / t32})
    return pd.DataFrame(rows).set_index("định dạng") if rows else None


def _diem_do_phuc_tap(cfg: dict, root: Path) -> dict:
    """Các lần đo thời gian theo N của từng định dạng; FP32 lấy từ tệp của TV1."""
    out = {}
    p = root / "fp16_do_phuc_tap.json"
    if p.exists():
        for ten, v in json.loads(p.read_text(encoding="utf-8"))["ket_qua"].items():
            out[ten] = v["diem"]
    for tv, giu in (("tv3", ["BF16"]), ("tv2", ["INT8", "INT8_kernel_dong"])):
        p = root / f"{tv}_do_phuc_tap_{cfg[tv]['mssv']}.csv"
        if not p.exists():
            continue
        d = pd.read_csv(p, dtype={"times": str})
        for ten in giu:
            out[ten] = [{"n": int(r.n_anh), "time_median": r.time_median_s,
                         "times": [float(v) for v in r.times.split("|")]}
                        for r in d[d.phuong_an == ten].itertuples()]
    return {k: v for k, v in out.items() if v}


def bang_nguong_tran(cfg: dict) -> pd.DataFrame:
    """Ngưỡng alpha mà logits FP16 bắt đầu tràn: tìm bằng chia đôi và tính từ công thức."""
    s = json.loads((thu_muc(cfg) / "fp16_overflow" / "summary.json").read_text(encoding="utf-8"))
    rows = []
    for ten, k in (("trọng số", "weight_boundary"), ("logits", "logits_boundary")):
        b = s[k]
        if b:
            rows.append({"đại lượng tràn": ten, "alpha cuối còn hữu hạn": b["alpha_last_finite"],
                         "alpha đầu tiên tràn": b["alpha_first_nonfinite"],
                         "alpha tính từ 65520": b["alpha_du_bao"]})
    return pd.DataFrame(rows).set_index("đại lượng tràn")


def bang_bat_dinh(cfg: dict) -> pd.DataFrame:
    """Khoảng tin cậy bootstrap ghép cặp của hiệu accuracy so với FP32."""
    root = thu_muc(cfg)
    doc = lambda p: json.loads((root / p).read_text(encoding="utf-8"))
    ci = {"FP16": doc("fp16_summary.json")["khoang_tin_cay_hieu_accuracy_fp16_tru_fp32"],
          "BF16": doc(f"tv3_dieu_kien_do_{cfg['tv3']['mssv']}.json")
                     ["khoang_tin_cay_hieu_accuracy_bf16_tru_fp32"],
          "INT8": doc(f"tv2_dieu_kien_do_{cfg['tv2']['mssv']}.json")
                     ["khoang_tin_cay_hieu_accuracy_int8_tru_fp32"]}
    return pd.DataFrame([{
        "định dạng": TEN_HIEN.get(k, k), "hiệu (điểm %)": v["hieu_pp"], "CI 95% thấp": v["ci_thap_pp"],
        "CI 95% cao": v["ci_cao_pp"], "ảnh từ sai thành đúng": v["so_anh_a_dung_b_sai"],
        "ảnh từ đúng thành sai": v["so_anh_a_sai_b_dung"],
        "CI chứa 0": "có" if v["ci_thap_pp"] <= 0 <= v["ci_cao_pp"] else "không",
    } for k, v in ci.items()]).set_index("định dạng")


# ----------------------------------------------------------------- hình
def _khung(ax, tieu_de, x, y):
    ax.set_title(tieu_de, loc="left", fontsize=11, color="#191919")
    ax.set_xlabel(x, color=CHU)
    ax.set_ylabel(y, color=CHU)
    ax.tick_params(colors=CHU, labelsize=9)
    ax.grid(True, which="major", color=LUOI, lw=0.8)
    ax.set_axisbelow(True)
    for c in ("top", "right"):
        ax.spines[c].set_visible(False)
    for c in ("left", "bottom"):
        ax.spines[c].set_color("#bdbdbd")


def _luu(cfg, fig, ten):
    fig.tight_layout()
    fig.savefig(thu_muc(cfg) / ten, dpi=150, facecolor="white")
    plt.close(fig)          # sổ tay tự hiện hình bằng display(), đóng lại để không hiện hai lần
    return fig


def hinh_do_phuc_tap(cfg: dict):
    """Thời gian theo số ảnh N trên thang log hai chiều."""
    fig, ax = plt.subplots(figsize=(7.2, 4.2))
    for (ten, pts), dau in zip(_diem_do_phuc_tap(cfg, thu_muc(cfg)).items(), "osD^v"):
        ax.plot([p["n"] for p in pts], [p["time_median"] for p in pts], marker=dau, ms=7, lw=2,
                color=MAU[ten], label=TEN_HIEN.get(ten, ten))
    ax.set_xscale("log")
    ax.set_yscale("log")
    ns = [int(n) for n in cfg["do_phuc_tap"]["kich_co_n"]]
    ax.set_xticks(ns, [str(n) for n in ns])
    ax.minorticks_off()
    _khung(ax, "Thời gian suy luận theo số ảnh", "số ảnh N", "thời gian (s)")
    ax.legend(frameon=False, fontsize=9, labelcolor=CHU, loc="center left", bbox_to_anchor=(1, 0.5))
    return _luu(cfg, fig, "hinh_do_phuc_tap.png")


def hinh_tran_so(cfg: dict):
    """Thí nghiệm nghịch 1: nhân trọng số với alpha, FP16 so với BF16."""
    d = pd.read_csv(thu_muc(cfg) / f"tv3_can_thiep_{cfg['tv3']['mssv']}.csv")
    nguong = bang_nguong_tran(cfg).loc["logits", "alpha đầu tiên tràn"]
    tong = int(cfg["can_thiep"]["n_anh"]) * int(cfg["model"]["num_classes"])
    fig, (a, b) = plt.subplots(1, 2, figsize=(10.5, 4))
    for ten, dau in (("FP16", "s"), ("BF16", "D")):
        r = d[d.dinh_dang == ten].sort_values("alpha")
        kw = dict(marker=dau, ms=7, lw=2, color=MAU[ten], label=ten)
        a.plot(r.alpha, 100 * r.n_logits_khong_huu_han / tong, **kw)
        b.plot(r.alpha, r.l2_tuong_doi, **kw)
    for ax in (a, b):
        ax.set_xscale("log")
        ax.axvline(nguong, color=CHU, lw=1.5, ls="--")
    b.set_yscale("log")
    a.annotate(f"FP16 tràn từ\nα ≈ {nguong:.0f}", (nguong, 60), xytext=(-8, 0),
               textcoords="offset points", ha="right", fontsize=9, color=CHU)
    _khung(a, "Logits bị Inf/NaN", "hệ số nhân α", "% số logits")
    _khung(b, "Sai số khi còn hữu hạn", "hệ số nhân α", "L2 tương đối so với FP32")
    a.legend(frameon=False, fontsize=9, labelcolor=CHU, loc="upper left")
    return _luu(cfg, fig, "hinh_tran_so.png")


def hinh_ngoai_lai(cfg: dict):
    """Thí nghiệm nghịch 2: một trọng số lớn gấp k lần làm hỏng INT8 cả tensor."""
    d = pd.read_csv(thu_muc(cfg) / f"tv2_ngoai_lai_{cfg['tv2']['mssv']}.csv")
    ten_t = d.tensor.iloc[0]
    d = d[(d.tensor == ten_t) & (d.vi_tri == "max")].sort_values("k")
    q = d[d.dinh_dang == "INT8_toan_bo"]
    r = d[d.dinh_dang == "FP32"]
    fig, (a, b) = plt.subplots(1, 2, figsize=(10.5, 4))
    a.plot(r.k, r.acc_pct, marker="o", ms=7, lw=2, color=MAU["FP32"], label="FP32 cùng can thiệp")
    a.plot(q.k, q.acc_pct, marker="^", ms=7, lw=2, color=MAU["INT8"], label="INT8")
    b.plot(q.k, 100 * q.w_ti_le_ve_0_phan_con_lai, marker="^", ms=7, lw=2, color=MAU["INT8"])
    for ax in (a, b):
        ax.set_xscale("log")
        ax.set_ylim(bottom=0)
    _khung(a, f"Accuracy khi chèn ngoại lai vào {ten_t}", "ngoại lai lớn gấp k lần max|W|", "accuracy (%)")
    _khung(b, "Trọng số còn lại bị làm tròn về 0 (INT8)", "ngoại lai lớn gấp k lần max|W|", "% số trọng số")
    a.legend(frameon=False, fontsize=9, labelcolor=CHU, loc="lower left")
    return _luu(cfg, fig, "hinh_ngoai_lai.png")


def bang_ngoai_lai(cfg: dict) -> pd.DataFrame:
    d = pd.read_csv(thu_muc(cfg) / f"tv2_ngoai_lai_{cfg['tv2']['mssv']}.csv")
    q = d[d.dinh_dang == "INT8_toan_bo"].sort_values("k")
    return pd.DataFrame({"k": q.k.round(1), "max/P99": q.ti_so_max_p99, "bước s gấp (lần)": q.s_chia_s0,
                         "trọng số về 0 (%)": 100 * q.w_ti_le_ve_0_phan_con_lai,
                         "accuracy INT8 (%)": q.acc_pct,
                         "giảm so FP32 cùng can thiệp (điểm %)": q.acc_giam_pp_so_voi_fp32_cung}
                        ).set_index("k")
