"""Phuong an BF16 cho MLP 3072-1024-512-10 (TV3, MSSV: 24110043).

Buoc 2.2 + Buoc 3 (10.000 anh test)   : python -m src.tv3_bf16 --mode basic
Buoc 4 (alpha*W, luoi chung can_thiep): python -m src.tv3_bf16 --mode can_thiep
Do phuc tap T4 (thoi gian theo N)     : python -m src.tv3_bf16 --mode do_phuc_tap
"""

from __future__ import annotations

import argparse
import copy
import csv
import datetime as dt
import json
import os
import platform
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn

from . import baseline as B
from . import common as C

DTYPE = torch.bfloat16
TEN = "BF16"
N_OFFICIAL = 10_000

P_BITS = {torch.float32: 24, torch.float16: 11, torch.bfloat16: 8}

def thong_tin_dinh_dang(dtype: torch.dtype) -> dict:
    """Max huu han , so chuan nho nhat, so duoi chuan nho nhat, eps, u, nguong lam tron thanh Inf."""
    fi = torch.finfo(dtype)
    p = P_BITS[dtype]
    emax = int(np.floor(np.log2(fi.max)))
    return {
        "p": p,
        "eps": float(fi.eps),           # 2^(1-p)
        "u": 2.0 ** (-p),               # don vi lam tron
        "max": float(fi.max),
        "tiny": float(fi.tiny),         # so chuan duong nho nhat
        "min_subnormal": float(fi.tiny) * float(fi.eps),
        "nguong_inf": (2.0 - 2.0 ** (-p)) * 2.0 ** emax, # |x| >= gia tri nay -> Inf khi lam tron gan nhat
    }


def chuyen_bf16(model_fp32: nn.Module) -> nn.Module:
    """Tra ve ban sao BF16; khong doi model_fp32 (model.bfloat16() sua tai cho)."""
    return copy.deepcopy(model_fp32).bfloat16().eval()


def kiem_tra_dtype(model: nn.Module, dtype: torch.dtype = DTYPE, huu_han: bool = True) -> None:
    """Moi tensor dau phay dong (tham so + buffer) phai dung dtype; tuy chon kiem tra huu han."""
    for name, t in list(model.named_parameters()) + list(model.named_buffers()):
        if t.is_floating_point():
            if t.dtype != dtype:
                raise TypeError(f"{name}: dtype {t.dtype} != {dtype}")
            if huu_han and not torch.isfinite(t).all():
                raise ValueError(f"{name}: co gia tri khong huu han sau chuyen kieu")


def luu_checkpoint(model: nn.Module, path: Path, fp32_path: Path | None = None) -> int:
    path = Path(path)
    if fp32_path is not None and path.resolve() == Path(fp32_path).resolve():
        raise ValueError("Tu choi ghi de checkpoint FP32 goc")
    kiem_tra_dtype(model, DTYPE, huu_han=False)
    path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(model.state_dict(), path)
    return C.file_size(path)


def nap_checkpoint(path: Path, num_classes: int = 10, hidden=(1024, 512)) -> nn.Module:
    """Dung khung MLP, chuyen sang BF16 roi nap state_dict BF16 (khong qua FP32)."""
    state = torch.load(path, map_location="cpu", weights_only=True)
    for k, v in state.items():
        if v.is_floating_point() and v.dtype != DTYPE:
            raise TypeError(f"Checkpoint {path} co {k} dtype {v.dtype}, khong phai BF16")
    model = C.build_model(num_classes, hidden).bfloat16()
    model.load_state_dict(state)
    kiem_tra_dtype(model, DTYPE, huu_han=False)
    return model.eval()


def tach_sai_so_tensor(w: torch.Tensor, dtype: torch.dtype) -> dict:
    """Ep tensor FP32 `w` sang dtype va TACH sai so thanh 3 nguon (tinh bang float64):

    - cat bien tren: phan tu |w| >= nguong_inf (phep ep IEEE that su cho Inf, dem n_tran)
      -> sai so cua phien ban bao hoa sat(w) = clamp(w, +-max).
      Phan tu max < |w| < nguong_inf van lam tron ve +-max (huu han) -> tinh la lam tron,
      khop cast_error_split cua TV1.
    - duoi tran   : phan tu 0 < |w| < tiny (so chuan nho nhat) -> mat bit co nghia hoac ve 0.
    - lam tron    : moi phan tu con lai (nam trong dai chuan).
    Tong binh phuong ba phan = binh phuong sai so cua fl(sat(w)) (cac tap roi nhau).
    """
    info = thong_tin_dinh_dang(dtype)
    w64 = w.detach().double().flatten()
    q = w.detach().to(dtype)                                   # phep ep that su
    n_tran = int(torch.isinf(q).sum()) - int(torch.isinf(w).sum())
    n_nan = int(torch.isnan(q).sum())
    sat = w.detach().float().clamp(-info["max"], info["max"])
    q_sat = sat.to(dtype).double().flatten()
    sat64 = sat.double().flatten()
    a = w64.abs()
    tren = a >= info["nguong_inf"]
    duoi = (a > 0) & (a < info["tiny"])
    chuan = ~tren & ~duoi
    e_cat = float(torch.linalg.vector_norm((sat64 - w64)[tren])) if tren.any() else 0.0
    e_duoi = float(torch.linalg.vector_norm((q_sat - w64)[duoi])) if duoi.any() else 0.0
    d_tron = (q_sat - w64)[chuan]
    e_tron = float(torch.linalg.vector_norm(d_tron)) if chuan.any() else 0.0
    with np.errstate(divide="ignore", invalid="ignore"):
        rel = (d_tron.abs() / a[chuan]).nan_to_num(0.0)
    nw = float(torch.linalg.vector_norm(w64)) if torch.isfinite(w64).all() else float("inf")
    return {
        "n_phan_tu": int(w64.numel()),
        "max_abs_truoc": float(a.max()),
        "max_abs_sau": float(q.double().abs().max()),
        "n_tran_inf": n_tran,
        "n_nan": n_nan,
        "n_duoi_chuan": int(duoi.sum()),
        "n_ve_0": int(((q.double().flatten() == 0) & (w64 != 0)).sum()),
        "e_cat_bien": e_cat,
        "e_duoi_tran": e_duoi,
        "e_lam_tron": e_tron,
        "e_lam_tron_tuong_doi": e_tron / nw if nw not in (0.0, float("inf")) else float("nan"),
        "max_sai_so_tuong_doi_phan_tu": float(rel.max()) if rel.numel() else 0.0,
        "u_dinh_dang": info["u"],
    }


def _ten_cpu_windows() -> str:
    """Ten CPU that tren Windows (vi du 'Intel(R) Core(TM) i5-7200U CPU @ 2.50GHz'), doc tu registry."""
    try:
        import winreg
        with winreg.OpenKey(winreg.HKEY_LOCAL_MACHINE,
                            r"HARDWARE\DESCRIPTION\System\CentralProcessor\0") as k:
            return str(winreg.QueryValueEx(k, "ProcessorNameString")[0]).strip()
    except (ImportError, OSError):
        return ""


def dieu_kien_may() -> dict:
    """Ghi cau hinh may."""
    model_name, flags = "", None
    try:
        with open("/proc/cpuinfo", encoding="utf-8") as f:
            txt = f.read()
        model_name = next((l.split(":", 1)[1].strip() for l in txt.splitlines()
                           if l.startswith("model name")), "")
        flags = set(next((l.split(":", 1)[1] for l in txt.splitlines()
                          if l.startswith("flags")), "").split())
    except OSError:
        model_name = _ten_cpu_windows()

    def co(ten: str):
        return (ten in flags) if flags is not None else None

    return {
        "cpu": model_name or platform.processor(),
        "cpu_ma_dinh_danh": platform.processor(),
        "so_cpu_logic": os.cpu_count(),
        "he_dieu_hanh": platform.platform(),
        "python": platform.python_version(),
        "torch": torch.__version__,
        "numpy": np.__version__,
        "cpu_co_avx512_bf16": co("avx512_bf16"),
        "cpu_co_amx_bf16": co("amx_bf16"),
        "cpu_co_avx512_fp16": co("avx512_fp16"),
        "mkldnn_bf16_ho_tro": bool(torch.ops.mkldnn._is_mkldnn_bf16_supported()),
        "torch_cpu_capability": torch.backends.cpu.get_cpu_capability(),   # vd AVX2 / AVX512 / DEFAULT
        "torch_num_threads": torch.get_num_threads(),
        "ghi_chu_may": "Co lenh CPU doc tu /proc/cpuinfo; None = khong xac dinh duoc (vi du Windows), "
                       "khi do dua vao mkldnn_bf16_ho_tro. Neu chay trong may ao thi CPU la vCPU.",
    }


def run(cfg: dict) -> list[dict]:
    C.setup(cfg)
    ev, t3 = cfg["eval"], cfg["tv3"]
    mssv = t3["mssv"]
    nc = cfg["model"]["num_classes"]
    hidden = tuple(cfg["model"].get("hidden", (1024, 512)))
    if ev.get("device", "cpu") != "cpu":
        raise ValueError("Module TV3 chi do tren CPU theo config.")

    x, y, ref = B.load_reference(cfg)             # kiem tra baseline/hash/thu tu anh
    if len(y) != N_OFFICIAL:
        raise ValueError(f"Do chinh thuc can du {N_OFFICIAL} anh test (dang co {len(y)}).")
    m32 = C.load_fp32_model(cfg)                  # kiem tra sha256 checkpoint
    fp32_path = C.resolve(cfg["model"]["fp32_checkpoint"])
    sha_truoc = C.sha256_file(fp32_path)

    # Buoc 2.2: chuyen, kiem tra dtype + huu han, luu, nap lai, so khop bit
    m16 = chuyen_bf16(m32)
    kiem_tra_dtype(m16, DTYPE, huu_han=True)
    kiem_tra_dtype(m32, torch.float32)            # ban goc van FP32
    ck = C.resolve(t3["bf16_checkpoint"])
    size = luu_checkpoint(m16, ck, fp32_path)
    m16 = nap_checkpoint(ck, nc, hidden)
    for (k, a), (_, b) in zip(m32.state_dict().items(), m16.state_dict().items()):
        if not torch.equal(a.to(DTYPE), b):
            raise RuntimeError(f"{k}: checkpoint BF16 nap lai khong khop phep ep kieu")

    # Sai so ep kieu tung tensor (tach cat bien / duoi tran / lam tron)
    rows_w = []
    for k, w in m32.state_dict().items():
        for name, dt_ in (("BF16", torch.bfloat16), ("FP16", torch.float16)):
            rows_w.append({"tensor": k, "dinh_dang": name, **tach_sai_so_tensor(w, dt_)})

    # Buoc 3: do tren 10.000 anh - dau vao BF16, dung ham chung
    ket_qua = {}
    thu_tu = (["FP32"] if t3.get("do_thoi_gian_fp32_cung_may", True) else []) + [TEN]
    for ten in thu_tu:
        mdl, dty = (m32, torch.float32) if ten == "FP32" else (m16, DTYPE)
        res = C.evaluate(mdl, x, y, input_dtype=dty, batch_size=ev["batch_size"],
                         repeats=ev["repeats"], warmup_batches=ev["warmup_batches"])
        if res["logits"].shape != (len(y), nc):
            raise ValueError(f"logits {ten} sai shape {res['logits'].shape}")
        err = C.error_metrics(res["logits"], ref)
        err["l2_tuong_doi"] = err["l2"] / float(np.linalg.norm(ref.astype(np.float64)))
        ket_qua[ten] = (res, err)

    res, err = ket_qua[TEN]

    # T3: khoang tin cay bootstrap ghep cap cho hieu accuracy BF16 - FP32 (giong TV1, TV2).
    # FP32 = logits baseline chinh thuc (results/y_fp32.npy); tham so lay tu tv1.bat_dinh va seed chung.
    bd = cfg["tv1"]["bat_dinh"]
    bat_dinh = C.paired_bootstrap_acc_diff(res["logits"].argmax(1), ref.argmax(1), y.numpy(),
                                           n_boot=int(bd["n_boot"]), seed=int(cfg["seed"]),
                                           conf=float(bd["do_tin_cay"]))
    ci_txt = f"[{bat_dinh['ci_thap_pp']:.4f};{bat_dinh['ci_cao_pp']:.4f}]"

    acc32 = json.loads((C.resolve(cfg["paths"]["results_dir"]) / "baseline_fp32.json")
                       .read_text(encoding="utf-8"))["accuracy_pct"]
    rows = [C.make_row(
        TEN, ev["batch_size"], err["l2"], res["time_median"], size,
        C.note(nguoi_phu_trach=mssv, acc_pct=res["acc"], loss=res["loss"],
               accuracy_drop_pp=acc32 - res["acc"], l2_tuong_doi=err["l2_tuong_doi"],
               mse=err["mse"], cosine=err["cosine"], top1_agree_pct=err["top1_agree"],
               n_logits_khong_huu_han=res["n_nonfinite"],
               acc_hieu_pp=bat_dinh["hieu_pp"], acc_hieu_ci95=ci_txt,
               bootstrap_n_boot=bat_dinh["n_boot"], bootstrap_do_tin_cay=bat_dinh["do_tin_cay"],
               times="|".join(format(t, ".6f") for t in res["times"]),
               time_std_ddof0=res["time_std"], repeats=ev["repeats"], n_anh=len(y),
               num_threads=ev["num_threads"], dau_vao="bf16", seed=cfg["seed"],
               checkpoint=t3["bf16_checkpoint"]))]
    if "FP32" in ket_qua:
        r32, e32 = ket_qua["FP32"]
        rows.append(C.make_row(
            "FP32", ev["batch_size"], e32["l2"], r32["time_median"], C.file_size(fp32_path),
            C.note(nguoi_phu_trach=mssv, vai_tro="doi_chung_thoi_gian_cung_may_voi_BF16",
                   acc_pct=r32["acc"], loss=r32["loss"],
                   ghi_chu_sai_so="L2 so voi y_fp32.npy (khac may/thu vien BLAS)",
                   times="|".join(format(t, ".6f") for t in r32["times"]),
                   time_std_ddof0=r32["time_std"], repeats=ev["repeats"], n_anh=len(y))))

    out_dir = C.resolve(cfg["paths"]["results_dir"])
    C.write_csv(C.resolve(t3["ket_qua_csv"]), rows)
    p_w = out_dir / f"tv3_bf16_trong_so_{mssv}.csv"
    with open(p_w, "w", newline="", encoding="utf-8") as f:
        wr = csv.DictWriter(f, fieldnames=list(rows_w[0]))
        wr.writeheader()
        for r in rows_w:
            wr.writerow({k: C._fmt(v) for k, v in r.items()})

    meta = {
        "nguoi_phu_trach": mssv,
        "thoi_diem_utc": dt.datetime.now(dt.timezone.utc).isoformat(timespec="seconds"),
        "may": dieu_kien_may(),
        "dieu_kien_do": {**ev, "n_anh": len(y), "thu_tu_do": thu_tu,
                         "ghi_chu": "Do tuan tu trong cung tien trinh; dau vao ep kieu truoc khi bam gio; "
                                    "time_std dung numpy.std ddof=0."},
        "checkpoint_fp32_sha256": sha_truoc,
        "checkpoint_bf16": {"duong_dan": t3["bf16_checkpoint"], "byte": size,
                            "sha256": C.sha256_file(ck),
                            "ti_le_so_voi_fp32": size / C.file_size(fp32_path)},
        "dinh_dang": {n: thong_tin_dinh_dang(d) for n, d in
                      (("FP32", torch.float32), ("FP16", torch.float16), ("BF16", torch.bfloat16))},
        "ket_qua": {ten: {"acc_pct": r["acc"], "loss": r["loss"], "n_nonfinite": r["n_nonfinite"],
                          "times": r["times"], "time_median": r["time_median"],
                          "time_std_ddof0": r["time_std"], **e}
                    for ten, (r, e) in ket_qua.items()},
        "khoang_tin_cay_hieu_accuracy_bf16_tru_fp32": {
            **bat_dinh, "fp32_tham_chieu": "results/y_fp32.npy (baseline chinh thuc)",
            "ham": "C.paired_bootstrap_acc_diff"},
    }
    (out_dir / f"tv3_dieu_kien_do_{mssv}.json").write_text(
        json.dumps(meta, indent=2, ensure_ascii=False), encoding="utf-8")
    if C.sha256_file(fp32_path) != sha_truoc:       # kiem tra lai sau khi do va ghi xong
        raise RuntimeError("Checkpoint FP32 bi thay doi trong luc chay!")
    print(f"[tv3_bf16] BF16: acc={res['acc']:.2f}%  loss={res['loss']:.6f}  L2={err['l2']:.6g}  "
          f"time={res['time_median']:.3f}s  size={size} byte  nonfinite={res['n_nonfinite']}")
    print(f"[tv3_bf16] Hieu accuracy BF16 - FP32 = {bat_dinh['hieu_pp']:+.4f} pp, "
          f"CI95 [{bat_dinh['ci_thap_pp']:+.4f}; {bat_dinh['ci_cao_pp']:+.4f}] "
          f"({bat_dinh['so_anh_a_dung_b_sai']} anh BF16 dung/FP32 sai, "
          f"{bat_dinh['so_anh_a_sai_b_dung']} anh nguoc lai)")
    return rows[:1]          # run_all chi nhan dong BF16; dong FP32 doi chung chi nam trong ket_qua_bf16.csv


# Do phuc tap (T4): thoi gian theo so anh N, do doc log-log co khoang tin cay
def run_do_phuc_tap(cfg: dict) -> list[dict]:
    """Do thoi gian suy luan theo so anh N cho BF16 (kem FP32 cung may de doi chieu) bang C.time_scaling,
    roi hoi quy log-log bang C.loglog_slope (giong TV1, TV2): log10 t = a + p*log10 N tren MOI lan do,
    khoang tin cay cua p theo phan phoi t. N, repeats, do tin cay lay tu khoi chung config.yaml -> do_phuc_tap."""
    C.setup(cfg)
    ev, mssv = cfg["eval"], cfg["tv3"]["mssv"]
    dc = cfg["do_phuc_tap"]
    ns = [int(v) for v in dc["kich_co_n"]]
    if len(ns) < 4:
        raise ValueError("Can it nhat 4 co N.")
    repeats, muc = int(dc["repeats"]), float(dc["do_tin_cay"])
    bs = ev["batch_size"]
    x, y, _ = B.load_reference(cfg)
    m32 = C.load_fp32_model(cfg)
    fp32_path = C.resolve(cfg["model"]["fp32_checkpoint"])
    sha = C.sha256_file(fp32_path)
    m16 = chuyen_bf16(m32)
    kiem_tra_dtype(m16, DTYPE, huu_han=True)
    flops_anh = C.matmul_flops_per_image(m32)                  # 2*sum(in*out), nhu nhau moi phuong an

    chi_tiet, tom_tat = [], []
    for ten, mdl, dty in (("FP32", m32, torch.float32), (TEN, m16, DTYPE)):
        pts = C.time_scaling(mdl, x, input_dtype=dty, sizes=ns, repeats=repeats,
                             batch_size=bs, warmup_batches=ev["warmup_batches"])
        for pt in pts:
            chi_tiet.append({"phuong_an": ten, "n_anh": pt["n"], "time_median_s": pt["time_median"],
                             "time_std_ddof0": float(np.std(pt["times"])),
                             "ms_moi_anh": 1000 * pt["time_median"] / pt["n"],
                             "times": "|".join(f"{v:.6f}" for v in pt["times"]),
                             "gflop_moi_giay": flops_anh * pt["n"] / pt["time_median"] / 1e9})
            print(f"[tv3 do phuc tap] {ten:4s} N={pt['n']:5d}  median={pt['time_median']:.4f}s", flush=True)
        hq = C.loglog_slope(pts, conf=muc)
        t_max = next(pt["time_median"] for pt in pts if pt["n"] == max(ns))
        tom_tat.append(C.make_row(
            ten, bs, "", t_max, "",
            C.note(nguoi_phu_trach=mssv, thi_nghiem="do_phuc_tap_loglog", kich_co_n="|".join(map(str, ns)),
                   do_doc=hq["do_doc"], do_doc_ci=f"[{hq['ci_thap']:.4f}, {hq['ci_cao']:.4f}]",
                   do_tin_cay=muc, sai_so_chuan=hq["sai_so_chuan"], so_diem=hq["so_diem"],
                   so_kich_co=hq["so_kich_co"], repeats=repeats,
                   gflop_moi_giay=flops_anh * max(ns) / t_max / 1e9,
                   dau_vao="bf16" if ten == TEN else "fp32",
                   ham="C.time_scaling+C.loglog_slope",
                   ghi_chu_cot_thoi_gian=f"thoi_gian_s = trung vi tai N = {max(ns)}")))
        print(f"[tv3 do phuc tap] {ten}: do doc = {hq['do_doc']:.4f}  CI{int(muc * 100)}% = "
              f"[{hq['ci_thap']:.4f}, {hq['ci_cao']:.4f}]", flush=True)

    if C.sha256_file(fp32_path) != sha:
        raise RuntimeError("Checkpoint FP32 bi thay doi trong luc chay!")
    out = C.resolve(cfg["paths"]["results_dir"])
    with open(out / f"tv3_do_phuc_tap_{mssv}.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(chi_tiet[0]))
        w.writeheader()
        for r in chi_tiet:
            w.writerow({k: C._fmt(v) for k, v in r.items()})
    C.write_csv(out / "ket_qua_bf16_do_phuc_tap.csv", tom_tat)
    (out / f"tv3_do_phuc_tap_dieu_kien_{mssv}.json").write_text(json.dumps({
        "nguoi_phu_trach": mssv,
        "thoi_diem_utc": dt.datetime.now(dt.timezone.utc).isoformat(timespec="seconds"),
        "may": dieu_kien_may(), "kich_co_n": ns, "batch_size": bs, "repeats": repeats,
        "warmup_batches": ev["warmup_batches"], "do_tin_cay": muc, "flops_moi_anh": flops_anh,
        "cach_chon_anh": "N anh dau tien cua tap test, cung thu tu va chuan hoa voi baseline",
        "ham": "C.time_scaling + C.loglog_slope (hoi quy tren moi lan do, giong TV1/TV2)",
    }, indent=2, ensure_ascii=False), encoding="utf-8")
    return tom_tat


#Nhan alpha*W
DT = {"FP32": torch.float32, "FP16": torch.float16, "BF16": torch.bfloat16}

def luoi_alpha(specs: list[dict]) -> list[float]:
    """alpha = 10^k, k chay tu k_min den k_max voi buoc 'buoc' (gop nhieu luoi, bo trung).

    Chi dung luoi chung config.yaml -> can_thiep -> luoi_alpha (dung chung voi TV1).
    Cac muc chia doi quanh nguong tran trong so FP16 la phan rieng cua TV1, BF16 khong dung."""
    ks = set()
    for s in specs:
        n = int(round((s["k_max"] - s["k_min"]) / s["buoc"]))
        ks.update(round(s["k_min"] + i * s["buoc"], 6) for i in range(n + 1))
    return [10.0 ** k for k in sorted(ks)]


def nhan_fp32(t: torch.Tensor, alpha: float) -> torch.Tensor:
    """W' = fl32(alpha*W): nhan trong FP64 roi lam tron mot lan ve FP32 (giong TV1).
    Khong ep alpha sang FP32 truoc (alpha > 3.4e38 se thanh Inf va 0*Inf = NaN)."""
    return (t.detach().double() * float(alpha)).float()


def mo_hinh_nhan_alpha(m32: nn.Module, tensor: str, alpha: float) -> nn.Module:
    """Luon tao tu mo hinh FP32 goc, khong nhan cong don."""
    m = copy.deepcopy(m32).eval()
    sd = m.state_dict()
    sd[tensor] = nhan_fp32(sd[tensor], alpha)
    m.load_state_dict(sd)
    return m


@torch.inference_mode()
def suy_luan(model: nn.Module, x: torch.Tensor, dtype: torch.dtype, bs: int) -> np.ndarray:
    xc = x.to(dtype)
    return torch.cat([model(xc[i:i + bs]) for i in range(0, len(xc), bs)]).double().numpy()


def _khoang_chuyen_tiep(rows, khoa):
    """Tu luoi: muc cuoi con huu han va muc dau khong huu han (do phan giai = ti so hai muc)."""
    rows = sorted(rows, key=lambda r: r["alpha"])
    xau = [r["alpha"] for r in rows if r[khoa] > 0]
    if not xau:
        return None, None
    hi = xau[0]
    lo = max((r["alpha"] for r in rows if r["alpha"] < hi), default=None)
    return lo, hi


def run_can_thiep(cfg: dict) -> list[dict]:
    """Buoc 4: W' = alpha*W cho tung tensor trong can_thiep.tensors, alpha lay tu luoi chung
    can_thiep.luoi_alpha (khong chia doi); so sanh BF16 voi FP16, doi chung FP32 cung can thiep.

    Khong duoc run_all.py goi. Sai so trong so tach rieng cat bien / lam tron (tach_sai_so_tensor).
    """
    C.setup(cfg)
    t0 = time.perf_counter()
    mssv, ct, bs = cfg["tv3"]["mssv"], cfg["can_thiep"], cfg["eval"]["batch_size"]
    out = C.resolve(cfg["paths"]["results_dir"])
    x, y, _ = B.load_reference(cfg)
    n = int(ct["n_anh"])
    x, yn = x[:n], y[:n].numpy()
    m32 = C.load_fp32_model(cfg)
    fp32_path = C.resolve(cfg["model"]["fp32_checkpoint"])
    sha = C.sha256_file(fp32_path)
    rows = []
    for tname in ct["tensors"]:
        for a in luoi_alpha(ct["luoi_alpha"]):
            m_ref = mo_hinh_nhan_alpha(m32, tname, a)
            y32 = suy_luan(m_ref, x, torch.float32, bs)
            ok32 = bool(np.isfinite(y32).all())
            n32 = float(np.linalg.norm(y32)) if ok32 else float("nan")
            W = m_ref.state_dict()[tname]
            rows.append({"tensor": tname, "alpha": a, "log10_alpha": np.log10(a), "dinh_dang": "FP32",
                         "n_trong_so_khong_huu_han": int((~torch.isfinite(W)).sum()),
                         "n_logits_khong_huu_han": int((~np.isfinite(y32)).sum()),
                         "acc_pct": float((y32.argmax(1) == yn).mean() * 100) if ok32 else float("nan")})
            for ten in ct["dinh_dang"]:
                yf = suy_luan(copy.deepcopy(m_ref).to(DT[ten]), x, DT[ten], bs)
                okf = bool(np.isfinite(yf).all())
                ts = tach_sai_so_tensor(W, DT[ten])
                l2 = float(np.linalg.norm(yf - y32)) if okf and ok32 else float("nan")
                rows.append({
                    "tensor": tname, "alpha": a, "log10_alpha": np.log10(a), "dinh_dang": ten,
                    "max_abs_W_fp32": ts["max_abs_truoc"], "max_abs_W_sau_ep": ts["max_abs_sau"],
                    # tong so phan tu Inf/NaN sau khi ep kieu (ke ca phan tu da Inf tu FP32)
                    "n_trong_so_khong_huu_han": int((~torch.isfinite(W.to(DT[ten]))).sum()),
                    "n_tran_them_khi_ep": ts["n_tran_inf"],
                    "e_cat_bien_trong_so": ts["e_cat_bien"],          # phan |w| > max (bao hoa)
                    "e_lam_tron_trong_so": ts["e_lam_tron"],          # phan nam trong dai chuan
                    "e_lam_tron_trong_so_tuong_doi": ts["e_lam_tron_tuong_doi"],
                    "n_logits_khong_huu_han": int((~np.isfinite(yf)).sum()),
                    "acc_pct": float((yf.argmax(1) == yn).mean() * 100) if okf else float("nan"),
                    "top1_agree_pct": float((yf.argmax(1) == y32.argmax(1)).mean() * 100)
                                      if okf and ok32 else float("nan"),
                    "l2_so_voi_fp32_cung_can_thiep": l2,
                    "l2_tuong_doi": l2 / n32 if okf and ok32 else float("nan"),
                })
        print(f"[tv3 can_thiep] xong {tname}", flush=True)

    # Khoang chuyen tiep huu han -> khong huu han, lay tren luoi da khai bao
    tom_tat, nguong = [], []
    for tname in ct["tensors"]:
        for ten in ["FP32", *ct["dinh_dang"]]:
            rr = [r for r in rows if r["tensor"] == tname and r["dinh_dang"] == ten]
            for su_kien, khoa in (("trong_so", "n_trong_so_khong_huu_han"),
                                  ("logits", "n_logits_khong_huu_han")):
                lo, hi = _khoang_chuyen_tiep(rr, khoa)
                d = {"tensor": tname, "dinh_dang": ten, "su_kien": su_kien,
                     "alpha_cuoi_huu_han": lo, "alpha_dau_khong_huu_han": hi,
                     "do_phan_giai_ti_so": hi / lo if lo and hi else None}
                nguong.append(d)
                if ten != "FP32" and su_kien == "logits" and hi is not None:
                    tom_tat.append(C.make_row(
                        ten, bs, "", "", "",
                        C.note(nguoi_phu_trach=mssv, thi_nghiem="nhan_alpha_W", tensor=tname,
                               alpha_cuoi_huu_han=lo, alpha_dau_khong_huu_han=hi,
                               do_phan_giai_ti_so=d["do_phan_giai_ti_so"], n_anh=n,
                               doi_chung="FP32_cung_can_thiep")))

    if C.sha256_file(fp32_path) != sha:
        raise RuntimeError("Checkpoint FP32 bi thay doi!")
    for path, data in ((out / f"tv3_can_thiep_{mssv}.csv", rows), (out / f"tv3_nguong_{mssv}.csv", nguong)):
        cols = list(dict.fromkeys(k for r in data for k in r))
        with open(path, "w", newline="", encoding="utf-8") as f:
            w = csv.DictWriter(f, fieldnames=cols)
            w.writeheader()
            for r in data:
                w.writerow({k: C._fmt(r.get(k, "")) for k in cols})
    if tom_tat:
        C.write_csv(out / "ket_qua_bf16_can_thiep.csv", tom_tat)
    tg = time.perf_counter() - t0
    (out / f"tv3_can_thiep_dieu_kien_{mssv}.json").write_text(json.dumps({
        "nguoi_phu_trach": mssv, "n_anh": n,
        "cach_chon_anh": f"{n} anh dau tien cua tap test, cung thu tu va chuan hoa voi baseline",
        "quy_tac_nhan": "float64 nhan alpha, lam tron ve float32, roi moi ep FP16/BF16",
        "doi_chung": "FP32 chiu cung can thiep", "cau_hinh_can_thiep": ct,
        "checkpoint_fp32_sha256": sha, "thoi_gian_chay_s": tg, "may": dieu_kien_may(),
        "ket_thuc_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())},
        indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"[tv3 can_thiep] xong trong {tg:.1f} s", flush=True)
    return tom_tat


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="config.yaml")
    ap.add_argument("--mode", choices=["basic", "can_thiep", "do_phuc_tap"], default="basic")
    a = ap.parse_args()
    cfg = C.load_config(a.config)
    if a.mode == "basic":
        run(cfg)
    elif a.mode == "do_phuc_tap":
        run_do_phuc_tap(cfg)
    else:
        run_can_thiep(cfg)