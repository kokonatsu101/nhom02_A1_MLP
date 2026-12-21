"""TV2 (MSSV 24110014) - MLP INT8 doi xung per-tensor: luong tu hoa/luu, do co ban va chen ngoai lai.

Buoc 3 (chinh thuc, 10.000 anh test):
    python -m src.tv2_int8 --mode basic
Buoc 4 (chen ngoai lai, 10.000 anh test, 3 tensor net.1/net.3/net.5.weight):
    python -m src.tv2_int8 --mode outlier
Do do phuc tap (T4: thoi gian theo N = 625..10.000 anh, hoi quy log-log, khoang tin cay 95%):
    python -m src.tv2_int8 --mode complexity
Ca Buoc 3 va Buoc 4 co dinh tren DU 10.000 anh test (khong dung tap con); thieu anh thi bao loi.
(--mode la tuy chon rieng cua module MLP nay, khong ke thua tu ban ResNet.)

Ca hai buoc nam chung trong file nay (moi thanh vien 1 file theo cay thu muc nhom).
run(cfg) (Buoc 3) duoc scripts/run_all.py goi; run_ngoai_lai(cfg) la Buoc 4.
Khong huan luyen lai.

QUY TAC LUONG TU HOA (ghi ro theo README muc 5.3)
    Pham vi    : CHI trong so (weight) cua 3 lop Linear: net.1.weight, net.3.weight, net.5.weight.
                 Bias giu FP32. Activation va dau vao giu FP32 (KHONG luong tu hoa).
    Cong thuc  : s = max|W| / 127   (doi xung, diem khong z = 0, per-tensor: 1 scale cho ca tensor)
                 q = clip(round(W / s), -127, 127)   luu dang int8 (khong dung -128 de doi xung)
                 W_hat = s * q
    Lam tron   : round = lam tron gan nhat, hoa thi ve so chan (torch.round, "round half to even").
                 W / s tinh trong float64 voi s la gia tri float32 da luu, nen q tai lap duoc tu tep.
    Cat bien   : clip ve [-127, 127]. Voi s = max|W|/127 thi |W/s| <= 127 nen ve nguyen tac KHONG co
                 phan tu nao bi cat; ma van kiem tra va do rieng sai so cat bien (luon = 0).
    Tensor 0   : neu max|W| = 0 thi dat s = 1.0 (quy uoc, tranh chia cho 0); q = 0, W_hat = 0 chinh xac.
    Khong huu han: trong so FP32 co Inf/NaN -> bao loi (khong luong tu hoa).

CACH THUC THI (phan biet theo README)
    Phuong an chinh "INT8": checkpoint luu q (int8) + s (float32) + bias (float32). Khi nap, giai luong tu
    W_hat = s*q thanh FP32 MOT LAN roi suy luan bang FP32. Day la MO PHONG luong tu hoa trong so;
    thoi gian do duoc KHONG phai toc do kernel INT8.
    Dong bo sung "INT8_kernel_dong": cung q, s nap vao torch.ao.nn.quantized.dynamic.Linear (kernel INT8
    that cua PyTorch, engine x86/fbgemm). Kernel nay LUONG TU HOA DONG CA ACTIVATION (uint8, affine, theo
    tung batch) nen la phuong an khac phuong an chinh; chi dung de doi chieu toc do kernel INT8 that.

Sinh ra:
    models/mlp_int8.pt                          q int8 + s + bias FP32 + metadata (khong luu W_hat FP32)
    results/ket_qua_int8.csv                    7 cot chung; dong INT8 (+ FP32 doi chung thoi gian, + kernel INT8)
    results/tv2_int8_trong_so_24110014.csv      scale, buoc luong tu, sai so cat bien / lam tron tung tensor
    results/tv2_dieu_kien_do_24110014.json      may, thu vien, thoi gian tung luot, chi so day du

BUOC 4 - CHEN NGOAI LAI (run_ngoai_lai)
    Moi tham so nam trong config.yaml -> tv2.ngoai_lai.

    Quy tac chen ngoai lai
        Chon MOT phan tu (chi so phang idx) cua tensor W (net.1/net.3/net.5.weight, theo config) va THAY gia tri cua no bang
            w_out = dau * k * max|W_goc|          (k >= 1; nhan trong float64 roi lam tron 1 lan ve FP32)
        dau = dau cua phan tu cu (phan tu = 0 -> +1), tru vi tri "noron_chet" cua net.3 (dau am, xem duoi).
        k = 1 tai vi tri "max" la mo hinh goc (moc doi chung). Moi muc bat dau lai tu checkpoint FP32 goc,
        khong cong don giua cac muc. Bias va cac tensor khac giu nguyen.

    Tap khao sat: toan bo 10.000 anh test CIFAR-10 (giong Buoc 3, cung thu tu va chuan hoa).
    Chi so sanh voi FP32 (FP32 goc va FP32 cung can thiep); khong so sanh voi FP16/BF16.

    Vi tri khao sat (moi tensor)
        max        : phan tu dang co |w| lon nhat, phong dai thanh k*max (giu dau).
        ngau_nhien : n vi tri chon deu bang torch.Generator(seed + 1000*chi_so_tensor), khac vi tri max.
        noron_chet : vi tri KHONG lam doi ham FP32 tren tap anh khao sat. Tang an thu hai (sau net.4) co cac
                     noron luon bang 0 tren moi anh khao sat ("noron chet", tim lai luc chay).
                     - net.5.weight[0, j] voi j la noron chet: dau vao h2_j = 0 nen w_out*0 = 0, logits FP32 khong doi.
                     - net.3.weight[i, 0] voi i la noron chet, ngoai lai AM: tien-kich-hoat z_i <= 0 tren moi anh,
                       cong them (w_out - w)*h1_0 <= 0 (vi h1_0 >= 0 sau ReLU) nen z_i van <= 0, ReLU van ra 0.
                     net.1.weight: tang an thu nhat khong co noron chet nen khong co vi tri loai nay.
                     Ma KIEM TRA logits FP32-cung-can-thiep trung khop logits FP32 goc va ghi chenh lech.

    Doi chung va cac dai luong (moi tensor x vi tri x k)
        FP32 cung can thiep (doi chung): Accuracy, Loss, L2 so voi FP32 goc (anh huong cua viec sua trong so).
        INT8_toan_bo  : luong tu hoa ca 3 tensor trong so cua mo hinh da can thiep (phuong an INT8 day du).
        INT8_chi_tensor: chi luong tu hoa tensor bi chen (cac tensor khac FP32) -> tach rieng anh huong.
        Tensor bi chen: max|W|, P99(|W|), max/P99 (P99 = 0 -> inf, co co p99_bang_0), scale s, s/s0, so phan tu
                        ve 0, sai so cat bien / lam tron, sai so tuong doi cua PHAN CON LAI (bo phan tu ngoai lai).
        P99 la phan vi 99% cua |W| (numpy.percentile, noi suy tuyen tinh), CHI dung de mo ta ngoai lai;
        scale INT8 van la max|W|/127 (khong thay bang P99).

    Sinh ra:
        results/tv2_ngoai_lai_24110014.csv            moi (tensor, vi_tri, k, dinh_dang) mot dong
        results/tv2_nguong_ngoai_lai_24110014.csv     k dau tien lam Accuracy INT8 giam >= nguong (theo luoi)
        results/ket_qua_int8_ngoai_lai.csv            tom tat 7 cot chung
        results/tv2_ngoai_lai_dieu_kien_24110014.json cau hinh, vi tri da chon, so anh, thoi gian chay, may

Khong huan luyen lai, khong ghi de models/mlp_fp32.pt hay results/y_fp32.npy / baseline_fp32.json.
Khong co duong "lui ve FP32": neu luong tu hoa / kiem tra loi thi bao loi, khong ghi nhan INT8.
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
import torch.nn.functional as F

from . import baseline as B
from . import common as C

TEN = "INT8"
QMAX = 127
N_OFFICIAL = 10_000
DINH_DANG_TEP = "INT8_doi_xung_per_tensor_chi_trong_so"
PHIEN_BAN_TEP = 1
TENSOR_MAC_DINH = ("net.1.weight", "net.3.weight", "net.5.weight")
QUY_TAC = {
    "cong_thuc": "s = max|W|/127; q = clip(round(W/s), -127, 127); W_hat = s*q; diem_khong z = 0",
    "lam_tron": "gan nhat, hoa ve so chan (torch.round); W/s tinh float64 voi s float32 da luu",
    "cat_bien": "clip [-127, 127]; voi s = max|W|/127 khong phan tu nao bi cat",
    "tensor_toan_0": "s = 1.0 (quy uoc), q = 0",
    "pham_vi": "chi trong so Linear (net.1/net.3/net.5.weight); bias FP32; activation FP32",
    "thuc_thi": "giai luong tu thanh FP32 khi nap roi tinh FP32 (mo phong, khong phai kernel INT8)",
}


# ----------------------------------------------------------------- luong tu hoa
def tinh_scale(w: torch.Tensor, qmax: int = QMAX) -> torch.Tensor:
    """s = max|W|/qmax (float32, 0-d). Tensor toan 0 -> s = 1.0. Trong so khong huu han -> loi."""
    if not torch.isfinite(w).all():
        raise ValueError("Trong so co Inf/NaN - khong luong tu hoa INT8")
    m = float(w.detach().abs().max()) if w.numel() else 0.0
    if m == 0.0:
        return torch.tensor(1.0, dtype=torch.float32)
    return torch.tensor(m / qmax, dtype=torch.float64).float()


def luong_tu_hoa(w: torch.Tensor, qmax: int = QMAX) -> tuple[torch.Tensor, torch.Tensor]:
    """Tra ve (q int8, s float32 0-d) theo quy tac o dau tep."""
    s = tinh_scale(w, qmax)
    r = torch.round(w.detach().double() / s.double())
    q = r.clamp(-qmax, qmax).to(torch.int8)
    return q, s


def giai_luong_tu(q: torch.Tensor, s: torch.Tensor) -> torch.Tensor:
    """W_hat = s*q trong FP32."""
    if q.dtype != torch.int8:
        raise TypeError(f"q phai la int8, nhan {q.dtype}")
    return q.float() * s.float()


def tach_sai_so_int8(w: torch.Tensor, q: torch.Tensor, s: torch.Tensor, qmax: int = QMAX,
                     bo_qua: torch.Tensor | None = None) -> dict:
    """Tach sai so luong tu hoa (tinh float64) thanh 2 nguon roi nhau:

    - cat bien : phan tu co |W/s| > qmax + 0.5 (round se vuot qmax va bi clip) -> ||s*clip - W||.
    - lam tron : moi phan tu con lai -> ||s*round(W/s) - W||, moi phan tu <= s/2.
    bo_qua: mat na bool (vd vi tri ngoai lai) - cac chi so '_phan_con_lai' tinh tren phan tu khong bi bo qua.
    """
    w64 = w.detach().double().flatten()
    s64 = float(s)
    wh = (q.double() * s64).flatten()                      # W_hat chinh xac (float64)
    d = wh - w64
    t = w64 / s64
    cat = t.abs() > qmax + 0.5
    e_cat = float(torch.linalg.vector_norm(d[cat])) if cat.any() else 0.0
    e_tron = float(torch.linalg.vector_norm(d[~cat]))
    nw = float(torch.linalg.vector_norm(w64))
    ve0 = (q.flatten() == 0) & (w64 != 0)
    out = {
        "n_phan_tu": int(w64.numel()),
        "max_abs": float(w64.abs().max()),
        "scale_s": s64,
        "buoc_luong_tu": s64,                              # khoang cach 2 muc lien tiep = s
        "sai_so_toi_da_ly_thuyet_s_chia_2": s64 / 2,
        "q_min": int(q.min()), "q_max": int(q.max()),
        "n_muc_dung": int(torch.unique(q).numel()),
        "n_cat_bien": int(cat.sum()),
        "e_cat_bien": e_cat,
        "e_lam_tron": e_tron,
        "e_tong": float(torch.linalg.vector_norm(d)),
        "e_lam_tron_tuong_doi": e_tron / nw if nw > 0 else 0.0,
        "max_sai_so_tuyet_doi_phan_tu": float(d.abs().max()),
        "max_sai_so_chia_s": float(d.abs().max()) / s64,
        "n_ve_0": int(ve0.sum()),
        "ti_le_ve_0": float(ve0.sum()) / max(1, int((w64 != 0).sum())),
    }
    if bo_qua is not None:
        keep = ~bo_qua.flatten()
        nk = float(torch.linalg.vector_norm(w64[keep]))
        ek = float(torch.linalg.vector_norm(d[keep]))
        out["e_phan_con_lai"] = ek
        out["e_tuong_doi_phan_con_lai"] = ek / nk if nk > 0 else 0.0
        out["ti_le_ve_0_phan_con_lai"] = float(ve0[keep].sum()) / max(1, int((w64[keep] != 0).sum()))
    return out


# ----------------------------------------------------------------- mo hinh / checkpoint
def luong_tu_hoa_mo_hinh(model_fp32: nn.Module, tensors=TENSOR_MAC_DINH) -> dict:
    """Tra ve dict {ten_tensor: (q, s)} cho cac tensor trong so; khong doi model_fp32."""
    sd = model_fp32.state_dict()
    return {k: luong_tu_hoa(sd[k]) for k in tensors}


def mo_hinh_giai_luong_tu(model_fp32: nn.Module, qs: dict) -> nn.Module:
    """BAN SAO FP32 voi trong so thay bang W_hat = s*q (bias va tensor khac giu nguyen)."""
    m = copy.deepcopy(model_fp32)
    sd = m.state_dict()
    for k, (q, s) in qs.items():
        sd[k] = giai_luong_tu(q, s)
    m.load_state_dict(sd)
    return m.eval()


def tao_checkpoint(model_fp32: nn.Module, hidden, num_classes: int, mssv: str = "",
                   nguon_sha256: str = "", tensors=TENSOR_MAC_DINH) -> dict:
    sd = model_fp32.state_dict()
    qs = luong_tu_hoa_mo_hinh(model_fp32, tensors)
    lop = {}
    for k, (q, s) in qs.items():
        ten_lop = k.rsplit(".", 1)[0]
        b = sd.get(ten_lop + ".bias")
        lop[ten_lop] = {"q": q.contiguous(), "s": s,
                        "bias": None if b is None else b.detach().float().clone()}
    return {
        "dinh_dang": DINH_DANG_TEP, "phien_ban": PHIEN_BAN_TEP, "mssv": mssv,
        "kien_truc": {"arch": "mlp", "hidden": [int(h) for h in hidden],
                      "num_classes": int(num_classes), "in_dim": 3 * 32 * 32},
        "quy_tac": dict(QUY_TAC), "qmax": QMAX, "diem_khong": 0,
        "nguon_fp32_sha256": nguon_sha256,
        "lop": lop,
    }


def kiem_tra_checkpoint(ck: dict) -> None:
    if ck.get("dinh_dang") != DINH_DANG_TEP:
        raise ValueError(f"Khong phai checkpoint {DINH_DANG_TEP}: {ck.get('dinh_dang')}")
    for ten, l in ck["lop"].items():
        q, s, b = l["q"], l["s"], l["bias"]
        if q.dtype != torch.int8:
            raise TypeError(f"{ten}.q dtype {q.dtype} != int8 (khong luu W_hat FP32 roi goi la INT8)")
        if int(q.min()) < -QMAX or int(q.max()) > QMAX:
            raise ValueError(f"{ten}.q ngoai [-127, 127]")
        if s.dtype != torch.float32 or s.numel() != 1 or not (torch.isfinite(s).all() and float(s) > 0):
            raise ValueError(f"{ten}.s phai la float32 duong huu han, nhan {s}")
        if b is not None and (b.dtype != torch.float32 or not torch.isfinite(b).all()):
            raise ValueError(f"{ten}.bias phai FP32 huu han")


def luu_checkpoint(ck: dict, path: Path, fp32_path: Path | None = None) -> int:
    path = Path(path)
    if fp32_path is not None and path.resolve() == Path(fp32_path).resolve():
        raise ValueError("Tu choi ghi de checkpoint FP32 goc")
    kiem_tra_checkpoint(ck)
    path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(ck, path)
    return C.file_size(path)


def nap_checkpoint(path: Path) -> dict:
    ck = torch.load(path, map_location="cpu", weights_only=True)
    kiem_tra_checkpoint(ck)
    return ck


def mo_hinh_tu_checkpoint(ck: dict) -> nn.Module:
    """Dung MLP FP32 va nap W_hat = s*q (giai luong tu MOT LAN khi nap); bias FP32."""
    kt = ck["kien_truc"]
    m = C.build_model(kt["num_classes"], tuple(kt["hidden"]))
    sd = m.state_dict()
    for ten, l in ck["lop"].items():
        sd[ten + ".weight"] = giai_luong_tu(l["q"], l["s"])
        if l["bias"] is not None:
            sd[ten + ".bias"] = l["bias"]
    m.load_state_dict(sd)
    return m.eval()


def chon_engine(engine: str | None = "auto") -> str:
    """Chon engine kernel INT8 co tren may: dung engine yeu cau neu ho tro, neu khong (hoac 'auto')
    lay engine dau tien co trong thu tu uu tien. Ban PyTorch Windows thuong chi co fbgemm/qnnpack."""
    ho_tro = list(torch.backends.quantized.supported_engines)
    if engine and engine != "auto":
        if engine in ho_tro:
            return engine
        print(f"[tv2_int8] engine '{engine}' khong ho tro tren may nay ({ho_tro}); tu chon engine khac")
    for e in ("x86", "fbgemm", "onednn", "qnnpack"):
        if e in ho_tro:
            return e
    raise RuntimeError(f"May khong co engine INT8 nao: {ho_tro}")


def mo_hinh_kernel_int8(ck: dict, engine: str | None = None) -> nn.Module:
    """Mo hinh dung kernel INT8 that (torch.ao.nn.quantized.dynamic.Linear) voi DUNG q, s cua checkpoint.
    Activation duoc kernel luong tu hoa dong (uint8 affine theo batch) - khac phuong an chinh."""
    import torch.ao.nn.quantized.dynamic as nnqd
    torch.backends.quantized.engine = chon_engine(engine)
    kt = ck["kien_truc"]
    m = C.build_model(kt["num_classes"], tuple(kt["hidden"]))
    for ten, l in ck["lop"].items():
        idx = int(ten.split(".")[1])
        lin = m.net[idx]
        ql = nnqd.Linear(lin.in_features, lin.out_features, dtype=torch.qint8)
        qw = torch._make_per_tensor_quantized_tensor(l["q"], float(l["s"]), 0)
        ql.set_weight_bias(qw, l["bias"])
        m.net[idx] = ql
    return m.eval()


# ----------------------------------------------------------------- dieu kien do
def _cpu_tu_registry_windows() -> str:
    """Ten CPU tren Windows (khong co /proc/cpuinfo). Khong doc duoc -> chuoi rong."""
    try:
        import winreg
        with winreg.OpenKey(winreg.HKEY_LOCAL_MACHINE,
                            r"HARDWARE\DESCRIPTION\System\CentralProcessor\0") as k:
            return str(winreg.QueryValueEx(k, "ProcessorNameString")[0]).strip()
    except Exception:
        return ""


def dieu_kien_may() -> dict:
    """Thong tin may do. Co CPU (VNNI/AMX) chi doc duoc tu /proc/cpuinfo (Linux); tren Windows/macOS
    khong doc duoc thi ghi None (KHONG ghi False), kem muc tap lenh PyTorch thuc su dung
    (torch.backends.cpu.get_cpu_capability(), vd "AVX2", "AVX512")."""
    flags, model_name, nguon_co = None, "", "khong_doc_duoc"
    try:
        with open("/proc/cpuinfo", encoding="utf-8") as f:
            txt = f.read()
        model_name = next((l.split(":", 1)[1].strip() for l in txt.splitlines()
                           if l.startswith("model name")), "")
        dong = next((l.split(":", 1)[1] for l in txt.splitlines() if l.startswith("flags")), None)
        if dong is not None:
            flags, nguon_co = set(dong.split()), "/proc/cpuinfo"
    except OSError:
        pass
    if not model_name and platform.system() == "Windows":
        model_name = _cpu_tu_registry_windows()
    try:
        cap = torch.backends.cpu.get_cpu_capability()
    except Exception:
        cap = None

    def co(ten):
        return None if flags is None else (ten in flags)

    return {
        "cpu": model_name or platform.processor(),
        "so_cpu_logic": os.cpu_count(),
        "he_dieu_hanh": platform.platform(),
        "python": platform.python_version(),
        "torch": torch.__version__,
        "numpy": np.__version__,
        "cpu_co_avx512_vnni": co("avx512_vnni"),
        "cpu_co_avx_vnni": co("avx_vnni"),
        "cpu_co_amx_int8": co("amx_int8"),
        "nguon_co_cpu": nguon_co,
        "torch_cpu_capability": cap,
        "quantized_engine": torch.backends.quantized.engine,
        "quantized_engines_ho_tro": list(torch.backends.quantized.supported_engines),
        "torch_num_threads": torch.get_num_threads(),
        "ghi_chu_may": "Co VNNI/AMX = None nghia la khong doc duoc (vd Windows), khong phai CPU khong co. "
                       "torch_cpu_capability la muc tap lenh PyTorch dung. Chay trong may ao thi CPU la vCPU.",
    }


def _ghi_bang(path: Path, rows: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    cols = []
    for r in rows:
        for k in r:
            if k not in cols:
                cols.append(k)
    with open(path, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=cols)
        w.writeheader()
        for r in rows:
            w.writerow({k: C._fmt(r.get(k, "")) for k in cols})


# ----------------------------------------------------------------- run(cfg)
def run(cfg: dict) -> list[dict]:
    C.setup(cfg)
    ev, t2 = cfg["eval"], cfg["tv2"]
    mssv = t2["mssv"]
    nc = cfg["model"]["num_classes"]
    hidden = tuple(cfg["model"].get("hidden", (1024, 512)))
    tensors = tuple(t2.get("tensors", TENSOR_MAC_DINH))
    if ev.get("device", "cpu") != "cpu":
        raise ValueError("Module TV2 chi do tren CPU theo config.")
    if int(t2.get("qmax", QMAX)) != QMAX:
        raise ValueError("Phuong an da chot dung qmax = 127")

    x, y, ref = B.load_reference(cfg)             # kiem tra baseline/hash/thu tu anh
    if len(y) != N_OFFICIAL:
        raise ValueError(f"Do chinh thuc can du {N_OFFICIAL} anh test (dang co {len(y)}).")
    m32 = C.load_fp32_model(cfg)                  # kiem tra sha256 checkpoint
    fp32_path = C.resolve(cfg["model"]["fp32_checkpoint"])
    sha_truoc = C.sha256_file(fp32_path)
    sd32 = {k: v.clone() for k, v in m32.state_dict().items()}

    # Buoc 2.2: luong tu hoa, luu, nap lai, kiem tra khop bit
    ck = tao_checkpoint(m32, hidden, nc, mssv, sha_truoc, tensors)
    ck_path = C.resolve(t2["int8_checkpoint"])
    size = luu_checkpoint(ck, ck_path, fp32_path)
    ck2 = nap_checkpoint(ck_path)
    for ten, l in ck["lop"].items():
        l2 = ck2["lop"][ten]
        if not (torch.equal(l["q"], l2["q"]) and torch.equal(l["s"], l2["s"])
                and torch.equal(l["bias"], l2["bias"])):
            raise RuntimeError(f"{ten}: checkpoint INT8 nap lai khong khop")
    for k, v in m32.state_dict().items():                       # ban goc khong bi doi
        if not torch.equal(v, sd32[k]):
            raise RuntimeError(f"Mo hinh FP32 bi doi o {k}")
    m8 = mo_hinh_tu_checkpoint(ck2)
    so_byte_trong_so_int8 = sum(l["q"].numel() for l in ck2["lop"].values())
    so_byte_bias = sum(4 * l["bias"].numel() for l in ck2["lop"].values() if l["bias"] is not None)

    # Sai so luong tu hoa tung tensor (cat bien / lam tron)
    rows_w = []
    for ten, l in ck2["lop"].items():
        k = ten + ".weight"
        w = sd32[k]
        r = {"tensor": k, "dinh_dang": "INT8", **tach_sai_so_int8(w, l["q"], l["s"])}
        a = w.double().abs().flatten().numpy()
        p99 = float(np.percentile(a, 99))
        r["p99_abs"] = p99
        r["ti_so_max_p99"] = float(a.max() / p99) if p99 > 0 else float("inf")
        r["rms"] = float(np.sqrt(np.mean(a ** 2)))
        rows_w.append(r)

    # Buoc 3: do tren 10.000 anh bang ham chung
    ket_qua = {}
    thu_tu = (["FP32"] if t2.get("do_thoi_gian_fp32_cung_may", True) else []) + [TEN]
    kernel_loi = None
    mo_hinh = {"FP32": m32, TEN: m8}
    if t2.get("do_kernel_int8_that", True):
        try:
            mo_hinh["INT8_kernel_dong"] = mo_hinh_kernel_int8(ck2, t2.get("quantized_engine"))
            thu_tu.append("INT8_kernel_dong")
        except Exception as e:                   # ghi lai, KHONG thay bang so lieu khac
            kernel_loi = repr(e)
    for ten in thu_tu:
        mdl = mo_hinh[ten]
        res = C.evaluate(mdl, x, y, input_dtype=torch.float32, batch_size=ev["batch_size"],
                         repeats=ev["repeats"], warmup_batches=ev["warmup_batches"])
        if res["logits"].shape != (len(y), nc):
            raise ValueError(f"logits {ten} sai shape {res['logits'].shape}")
        err = C.error_metrics(res["logits"], ref)
        err["l2_tuong_doi"] = err["l2"] / float(np.linalg.norm(ref.astype(np.float64)))
        ket_qua[ten] = (res, err)

    if C.sha256_file(fp32_path) != sha_truoc:
        raise RuntimeError("Checkpoint FP32 bi thay doi trong luc chay!")

    res, err = ket_qua[TEN]
    # T3: khoang tin cay bootstrap ghep cap cho hieu accuracy INT8 - FP32 (giong TV1).
    # FP32 = logits baseline chinh thuc (results/y_fp32.npy); tham so lay tu tv1.bat_dinh va seed chung.
    bd = cfg["tv1"]["bat_dinh"]
    y_np = y.numpy()
    bat_dinh = C.paired_bootstrap_acc_diff(res["logits"].argmax(1), ref.argmax(1), y_np,
                                           n_boot=int(bd["n_boot"]), seed=int(cfg["seed"]),
                                           conf=float(bd["do_tin_cay"]))
    ci_txt = f"[{bat_dinh['ci_thap_pp']:.4f};{bat_dinh['ci_cao_pp']:.4f}]"
    acc32 = json.loads((C.resolve(cfg["paths"]["results_dir"]) / "baseline_fp32.json")
                       .read_text(encoding="utf-8"))["accuracy_pct"]
    times = lambda r: "|".join(format(t, ".6f") for t in r["times"])
    rows = [C.make_row(
        TEN, ev["batch_size"], err["l2"], res["time_median"], size,
        C.note(nguoi_phu_trach=mssv, acc_pct=res["acc"], loss=res["loss"],
               accuracy_drop_pp=acc32 - res["acc"], l2_tuong_doi=err["l2_tuong_doi"],
               mse=err["mse"], cosine=err["cosine"], top1_agree_pct=err["top1_agree"],
               n_logits_khong_huu_han=res["n_nonfinite"],
               acc_hieu_pp=bat_dinh["hieu_pp"], acc_hieu_ci95=ci_txt,
               bootstrap_n_boot=bat_dinh["n_boot"], bootstrap_do_tin_cay=bat_dinh["do_tin_cay"],
               times=times(res),
               time_std_ddof0=res["time_std"], repeats=ev["repeats"], n_anh=len(y),
               num_threads=ev["num_threads"], dau_vao="fp32", seed=cfg["seed"],
               luong_tu="chi_trong_so_Linear_per_tensor_doi_xung_s=max|W|/127",
               bias="fp32", activation="fp32",
               thuc_thi="giai_luong_tu_FP32_khi_nap_tinh_FP32_khong_phai_kernel_INT8",
               checkpoint=t2["int8_checkpoint"]))]
    if "FP32" in ket_qua:
        r32, e32 = ket_qua["FP32"]
        rows.append(C.make_row(
            "FP32", ev["batch_size"], e32["l2"], r32["time_median"], C.file_size(fp32_path),
            C.note(nguoi_phu_trach=mssv, vai_tro="doi_chung_thoi_gian_cung_may_voi_INT8",
                   acc_pct=r32["acc"], loss=r32["loss"],
                   ghi_chu_sai_so="L2 so voi y_fp32.npy (khac may/thu vien BLAS)",
                   times=times(r32), time_std_ddof0=r32["time_std"], repeats=ev["repeats"],
                   n_anh=len(y))))
    if "INT8_kernel_dong" in ket_qua:
        rk, ek = ket_qua["INT8_kernel_dong"]
        rows.append(C.make_row(
            "INT8_kernel_dong", ev["batch_size"], ek["l2"], rk["time_median"], size,
            C.note(nguoi_phu_trach=mssv, vai_tro="bo_sung_toc_do_kernel_INT8_that",
                   acc_pct=rk["acc"], loss=rk["loss"], accuracy_drop_pp=acc32 - rk["acc"],
                   l2_tuong_doi=ek["l2_tuong_doi"], mse=ek["mse"], cosine=ek["cosine"],
                   top1_agree_pct=ek["top1_agree"], n_logits_khong_huu_han=rk["n_nonfinite"],
                   times=times(rk), time_std_ddof0=rk["time_std"], repeats=ev["repeats"],
                   n_anh=len(y), engine=torch.backends.quantized.engine,
                   thuc_thi="torch.ao.nn.quantized.dynamic.Linear_cung_q_s;"
                            "activation_luong_tu_dong_uint8_theo_batch")))

    out_dir = C.resolve(cfg["paths"]["results_dir"])
    C.write_csv(C.resolve(t2["ket_qua_csv"]), rows)
    _ghi_bang(out_dir / f"tv2_int8_trong_so_{mssv}.csv", rows_w)

    meta = {
        "nguoi_phu_trach": mssv,
        "thoi_diem_utc": dt.datetime.now(dt.timezone.utc).isoformat(timespec="seconds"),
        "may": dieu_kien_may(),
        "dieu_kien_do": {**ev, "n_anh": len(y), "thu_tu_do": thu_tu,
                         "ghi_chu": "Do tuan tu trong cung tien trinh; dau vao FP32; "
                                    "time_std dung numpy.std ddof=0."},
        "quy_tac_luong_tu": QUY_TAC,
        "checkpoint_fp32_sha256": sha_truoc,
        "checkpoint_int8": {"duong_dan": t2["int8_checkpoint"], "byte": size,
                            "sha256": C.sha256_file(ck_path),
                            "byte_trong_so_int8_tho": so_byte_trong_so_int8,
                            "byte_bias_fp32_tho": so_byte_bias,
                            "byte_scale_tho": 4 * len(ck2["lop"]),
                            "byte_metadata_va_dong_goi": size - so_byte_trong_so_int8 - so_byte_bias
                                                         - 4 * len(ck2["lop"]),
                            "ti_le_so_voi_fp32": size / C.file_size(fp32_path)},
        "scale": {ten: float(l["s"]) for ten, l in ck2["lop"].items()},
        "kernel_int8_loi": kernel_loi,
        "khoang_tin_cay_hieu_accuracy_int8_tru_fp32": {**bat_dinh, "fp32_tham_chieu": "results/y_fp32.npy (baseline chinh thuc)",
                                       "ham": "C.paired_bootstrap_acc_diff"},
        "ket_qua": {ten: {"acc_pct": r["acc"], "loss": r["loss"], "n_nonfinite": r["n_nonfinite"],
                          "times": r["times"], "time_median": r["time_median"],
                          "time_std_ddof0": r["time_std"], **e}
                    for ten, (r, e) in ket_qua.items()},
    }
    (out_dir / f"tv2_dieu_kien_do_{mssv}.json").write_text(
        json.dumps(meta, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"[tv2_int8] INT8: acc={res['acc']:.2f}%  loss={res['loss']:.6f}  L2={err['l2']:.6g}  "
          f"time={res['time_median']:.3f}s  size={size} byte  nonfinite={res['n_nonfinite']}")
    print(f"[tv2_int8] Hieu accuracy INT8 - FP32 = {bat_dinh['hieu_pp']:+.4f} pp, "
          f"CI95 [{bat_dinh['ci_thap_pp']:+.4f}; {bat_dinh['ci_cao_pp']:+.4f}] "
          f"({bat_dinh['so_anh_a_dung_b_sai']} anh INT8 dung/FP32 sai, "
          f"{bat_dinh['so_anh_a_sai_b_dung']} anh nguoc lai)")
    return rows[:1]          # run_all chi nhan dong INT8 chinh; cac dong doi chung nam trong ket_qua_int8.csv


# =================================================================== BUOC 4: CHEN NGOAI LAI
# ----------------------------------------------------------------- tien ich
def luoi_k(spec: dict) -> list[float]:
    n = int(round((spec["k_max"] - spec["k_min"]) / spec["buoc"]))
    return [10.0 ** round(spec["k_min"] + i * spec["buoc"], 6) for i in range(n + 1)]


def chen_ngoai_lai(w: torch.Tensor, idx: int, k: float, max_goc: float, dau: int | None = None) -> torch.Tensor:
    """Ban sao cua w voi phan tu idx (chi so phang) THAY bang dau*k*max_goc (tinh float64, lam tron 1 lan)."""
    w2 = w.detach().clone()
    flat = w2.view(-1)
    if dau is None:
        dau = 1 if float(flat[idx]) >= 0 else -1
    flat[idx] = torch.tensor(dau * k * max_goc, dtype=torch.float64).float()
    return w2


def p99_abs(w: torch.Tensor) -> float:
    return float(np.percentile(w.detach().double().abs().flatten().numpy(), 99))


def thong_ke_dai(w: torch.Tensor) -> dict:
    a = w.detach().double().abs().flatten().numpy()
    p99 = float(np.percentile(a, 99))
    mx = float(a.max())
    return {"max_abs": mx, "p99_abs": p99, "trung_vi_abs": float(np.median(a)),
            "rms": float(np.sqrt(np.mean(a ** 2))),
            "p99_bang_0": p99 == 0.0,
            "ti_so_max_p99": (mx / p99) if p99 > 0 else (float("inf") if mx > 0 else float("nan"))}


@torch.inference_mode()
def suy_luan(model: nn.Module, x: torch.Tensor, dtype: torch.dtype, bs: int) -> np.ndarray:
    model = model.eval()
    xc = x.to(dtype)
    return torch.cat([model(xc[i:i + bs]) for i in range(0, len(xc), bs)]).float().numpy()


@torch.inference_mode()
def noron_chet(m32: nn.Module, x: torch.Tensor, bs: int) -> dict:
    """Chi so cac noron luon bang 0 (tren tap x) sau ReLU tang 1 (net.2) va tang 2 (net.4)."""
    mx = {}

    def hook(name):
        def f(_m, _i, out):
            v = out.amax(0)
            mx[name] = v if name not in mx else torch.maximum(mx[name], v)
        return f

    hs = [m32.net[2].register_forward_hook(hook("net.2")), m32.net[4].register_forward_hook(hook("net.4"))]
    try:
        for i in range(0, len(x), bs):
            m32(x[i:i + bs])
    finally:
        for h in hs:
            h.remove()
    return {k: torch.nonzero(v <= 0).flatten().tolist() for k, v in mx.items()}


def chi_so(logits: np.ndarray, y: np.ndarray, ref: np.ndarray | None) -> dict:
    fin = bool(np.isfinite(logits).all())
    t = torch.from_numpy(logits)
    d = {"n_logits_khong_huu_han": int((~np.isfinite(logits)).sum()),
         "acc_pct": float((logits.argmax(1) == y).mean() * 100) if fin else float("nan"),
         "loss": float(F.cross_entropy(t, torch.from_numpy(y))) if fin else float("nan")}
    if ref is not None:
        e = C.error_metrics(logits, ref)
        nr = float(np.linalg.norm(ref.astype(np.float64)))
        d.update({"l2_so_voi_fp32_cung": e["l2"], "l2_tuong_doi": e["l2"] / nr,
                  "cosine": e["cosine"], "top1_agree_pct": e["top1_agree"]})
    return d


def chon_vi_tri(W: dict, tensors, vt_cfg: dict, chet: dict) -> list[dict]:
    """Danh sach vi tri: {tensor, vi_tri, idx, hang, cot, dau}."""
    out = []
    for ti, tname in enumerate(tensors):
        w = W[tname]
        ncol = w.shape[1]
        imax = int(w.abs().argmax())
        if vt_cfg.get("max", True):
            out.append({"tensor": tname, "vi_tri": "max", "idx": imax, "dau": None})
        n = int(vt_cfg.get("n_ngau_nhien", 0))
        if n:
            g = torch.Generator().manual_seed(int(vt_cfg["seed"]) + 1000 * ti)
            chon = []
            while len(chon) < n:
                c = int(torch.randint(w.numel(), (1,), generator=g))
                if c != imax and c not in chon:
                    chon.append(c)
            for i, c in enumerate(chon):
                out.append({"tensor": tname, "vi_tri": f"ngau_nhien_{i + 1}", "idx": c, "dau": None})
        if vt_cfg.get("noron_chet", True):
            if tname == "net.5.weight" and chet["net.4"]:
                j = chet["net.4"][0]
                out.append({"tensor": tname, "vi_tri": "noron_chet", "idx": 0 * ncol + j, "dau": 1})
            elif tname == "net.3.weight" and chet["net.4"]:
                i = chet["net.4"][0]
                out.append({"tensor": tname, "vi_tri": "noron_chet", "idx": i * ncol + 0, "dau": -1})
    for v in out:
        v["hang"], v["cot"] = divmod(v["idx"], W[v["tensor"]].shape[1])
    return out


def mo_hinh_tu_sd(m32: nn.Module, sd: dict) -> nn.Module:
    m = copy.deepcopy(m32)
    m.load_state_dict(sd)
    return m.eval()


# ----------------------------------------------------------------- mot muc can thiep
def danh_gia_muc(m32, sd32, tname, v, k, x, yn, y_goc, bs, max_goc, s0):
    W2 = chen_ngoai_lai(sd32[tname], v["idx"], k, max_goc, v["dau"])
    sd_ref = dict(sd32)
    sd_ref[tname] = W2
    m_ref = mo_hinh_tu_sd(m32, sd_ref)
    y_ref = suy_luan(m_ref, x, torch.float32, bs)
    base = {"tensor": tname, "vi_tri": v["vi_tri"], "idx": v["idx"], "hang": v["hang"], "cot": v["cot"],
            "k": k, "log10_k": float(np.log10(k)),
            "w_goc": float(sd32[tname].view(-1)[v["idx"]]), "w_ngoai_lai": float(W2.view(-1)[v["idx"]])}
    mask = torch.zeros(W2.numel(), dtype=torch.bool)
    mask[v["idx"]] = True
    st = thong_ke_dai(W2)
    rows = []
    # FP32 cung can thiep
    r = {**base, "dinh_dang": "FP32", "vai_tro": "doi_chung_cung_can_thiep", **st,
         **chi_so(y_ref, yn, None),
         "l2_fp32_cung_so_voi_fp32_goc": float(np.linalg.norm(y_ref.astype(np.float64) - y_goc)),
         "max_chenh_fp32_cung_so_voi_goc": float(np.abs(y_ref.astype(np.float64) - y_goc).max())}
    rows.append(r)
    acc_ref = r["acc_pct"]
    # INT8: toan bo 3 tensor / chi tensor bi chen
    qs = {t: luong_tu_hoa(sd_ref[t]) for t in TENSOR_MAC_DINH}
    q, s = qs[tname]
    tt = tach_sai_so_int8(W2, q, s, bo_qua=mask)
    w_info = {**st, "scale_s": tt["scale_s"], "s_chia_s0": tt["scale_s"] / s0,
              "q_tai_ngoai_lai": int(q.view(-1)[v["idx"]]),
              "n_muc_dung": tt["n_muc_dung"], "n_cat_bien": tt["n_cat_bien"],
              "w_e_cat_bien": tt["e_cat_bien"], "w_e_lam_tron": tt["e_lam_tron"],
              "w_e_tuong_doi_phan_con_lai": tt["e_tuong_doi_phan_con_lai"],
              "w_max_sai_so_chia_s": tt["max_sai_so_chia_s"],
              "w_n_ve_0": tt["n_ve_0"], "w_ti_le_ve_0_phan_con_lai": tt["ti_le_ve_0_phan_con_lai"]}
    for ten, chon in (("INT8_toan_bo", TENSOR_MAC_DINH), ("INT8_chi_tensor", (tname,))):
        sd8 = dict(sd_ref)
        for t in chon:
            sd8[t] = giai_luong_tu(*qs[t])
        y8 = suy_luan(mo_hinh_tu_sd(m32, sd8), x, torch.float32, bs)
        d = {**base, "dinh_dang": ten, "vai_tro": "phuong_an", **w_info, **chi_so(y8, yn, y_ref)}
        d["acc_giam_pp_so_voi_fp32_cung"] = acc_ref - d["acc_pct"]
        rows.append(d)
    return rows


# ----------------------------------------------------------------- nguong tren luoi
def tim_nguong(rows: list[dict], nguong_pp: list[float]) -> list[dict]:
    out = []
    nhom = {}
    for r in rows:
        if r["dinh_dang"] in ("INT8_toan_bo", "INT8_chi_tensor"):
            nhom.setdefault((r["tensor"], r["vi_tri"], r["dinh_dang"]), []).append(r)
    for (t, vt, ten), rs in nhom.items():
        rs = sorted(rs, key=lambda r: r["k"])
        tieu_chi = [(f"giam_ge_{g:g}pp", lambda r, g=g: r["acc_giam_pp_so_voi_fp32_cung"] >= g)
                    for g in nguong_pp]
        tieu_chi.append(("acc_le_15pct", lambda r: r["acc_pct"] <= 15.0))
        for ten_tc, f in tieu_chi:
            i = next((i for i, r in enumerate(rs) if f(r)), None)
            d = {"tensor": t, "vi_tri": vt, "dinh_dang": ten, "tieu_chi": ten_tc}
            if i is None:
                d.update({"ket_luan": "khong_dat_tren_luoi", "k_max_luoi": rs[-1]["k"]})
            else:
                lo = rs[i - 1] if i > 0 else None
                hi = rs[i]
                d.update({"ket_luan": "dat" if lo else "dat_ngay_diem_dau",
                          "k_cuoi_chua_dat": lo["k"] if lo else "",
                          "k_dau_dat": hi["k"],
                          "do_phan_giai_ti_le": (hi["k"] / lo["k"]) if lo else "",
                          "ti_so_max_p99_tai_k_dau": hi["ti_so_max_p99"],
                          "scale_s_tai_k_dau": hi["scale_s"],
                          "ti_le_ve_0_tai_k_dau": hi["w_ti_le_ve_0_phan_con_lai"],
                          "acc_pct_tai_k_dau": hi["acc_pct"],
                          "acc_giam_pp_tai_k_dau": hi["acc_giam_pp_so_voi_fp32_cung"],
                          "l2_tuong_doi_tai_k_dau": hi["l2_tuong_doi"]})
                # don dieu tren luoi?
                d["don_dieu_tren_luoi"] = all(f(r) for r in rs[i:])
            out.append(d)
    return out


# ----------------------------------------------------------------- chay Buoc 4
def run_ngoai_lai(cfg: dict) -> list[dict]:
    t0 = time.perf_counter()
    C.setup(cfg)
    t2 = cfg["tv2"]
    nl = t2["ngoai_lai"]
    mssv = t2["mssv"]
    bs = cfg["eval"]["batch_size"]
    x, y, y_ref0 = B.load_reference(cfg)
    n = len(y)
    if n != N_OFFICIAL:
        raise ValueError(f"Buoc 4 can du {N_OFFICIAL} anh test (dang co {n}).")
    yn = y.numpy()
    m32 = C.load_fp32_model(cfg)
    fp32_path = C.resolve(cfg["model"]["fp32_checkpoint"])
    sha_truoc = C.sha256_file(fp32_path)
    sd32 = {k: v.clone() for k, v in m32.state_dict().items()}

    y_goc = suy_luan(m32, x, torch.float32, bs).astype(np.float64)
    chet = noron_chet(m32, x, bs)
    tensors = list(nl["tensors"])
    vts = chon_vi_tri(sd32, tensors, nl["vi_tri"], chet)
    ks = luoi_k(nl["luoi_log10_k"])
    rows = []
    for v in vts:
        tname = v["tensor"]
        max_goc = float(sd32[tname].abs().max())
        s0 = float(luong_tu_hoa(sd32[tname])[1])
        for k in ks:
            rows += danh_gia_muc(m32, sd32, tname, v, k, x, yn, y_goc, bs, max_goc, s0)
        print(f"[tv2 ngoai lai] xong {tname} / {v['vi_tri']} (idx={v['idx']})", flush=True)

    # kiem tra vi tri noron chet: FP32 cung can thiep phai trung FP32 goc
    kt_chet = {}
    for r in rows:
        if r["vi_tri"] == "noron_chet" and r["dinh_dang"] == "FP32":
            kt_chet[r["tensor"]] = max(kt_chet.get(r["tensor"], 0.0), r["max_chenh_fp32_cung_so_voi_goc"])

    if C.sha256_file(fp32_path) != sha_truoc:
        raise RuntimeError("Checkpoint FP32 bi thay doi trong luc chay!")

    nguong = tim_nguong(rows, list(nl.get("nguong_giam_pp", [1.0, 10.0])))
    out_dir = C.resolve(cfg["paths"]["results_dir"])
    _ghi_bang(out_dir / f"tv2_ngoai_lai_{mssv}.csv", rows)
    _ghi_bang(out_dir / f"tv2_nguong_ngoai_lai_{mssv}.csv", nguong)

    tom_tat = []
    for d in nguong:
        if d["dinh_dang"] != "INT8_toan_bo":
            continue
        tom_tat.append(C.make_row(
            "INT8", bs, d.get("l2_tuong_doi_tai_k_dau", ""), "", "",
            C.note(nguoi_phu_trach=mssv, thi_nghiem="chen_ngoai_lai", tensor=d["tensor"],
                   vi_tri=d["vi_tri"], tieu_chi=d["tieu_chi"], ket_luan=d["ket_luan"],
                   k_cuoi_chua_dat=d.get("k_cuoi_chua_dat", ""), k_dau_dat=d.get("k_dau_dat", ""),
                   ti_so_max_p99_tai_k_dau=d.get("ti_so_max_p99_tai_k_dau", ""),
                   acc_pct_tai_k_dau=d.get("acc_pct_tai_k_dau", ""),
                   sai_so="l2_tuong_doi_so_voi_FP32_cung_can_thiep", n_anh=n)))
    C.write_csv(out_dir / "ket_qua_int8_ngoai_lai.csv", tom_tat)

    meta = {
        "nguoi_phu_trach": mssv,
        "thoi_diem_utc": dt.datetime.now(dt.timezone.utc).isoformat(timespec="seconds"),
        "may": dieu_kien_may(),
        "cau_hinh": nl, "n_anh": n, "batch_size": bs, "seed_chung": cfg["seed"],
        "luoi_k": ks,
        "vi_tri_da_chon": [{k: v[k] for k in ("tensor", "vi_tri", "idx", "hang", "cot", "dau")} for v in vts],
        "noron_chet_tren_tap_khao_sat": {k: {"so_luong": len(v), "chi_so_dau": v[:10]} for k, v in chet.items()},
        "kiem_tra_noron_chet_max_chenh_logits_fp32": kt_chet,
        "checkpoint_fp32_sha256": sha_truoc,
        "thoi_gian_chay_s": time.perf_counter() - t0,
    }
    (out_dir / f"tv2_ngoai_lai_dieu_kien_{mssv}.json").write_text(
        json.dumps(meta, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"[tv2 ngoai lai] {len(rows)} dong, {len(vts)} vi tri x {len(ks)} muc k, "
          f"{meta['thoi_gian_chay_s']:.0f} s; noron chet kiem tra: {kt_chet}")
    return tom_tat


# =================================================================== DO DO PHUC TAP (T4)
def run_do_phuc_tap(cfg: dict) -> list[dict]:
    """Do thoi gian suy luan theo so anh N (>= 4 co) cho INT8 mo phong va INT8 kernel (kem FP32 cung may
    de doi chieu) bang C.time_scaling, roi hoi quy log-log bang C.loglog_slope (giong TV1):
    log10 t = a + p*log10 N tren MOI lan do, khoang tin cay cua p theo phan phoi t.
    N, so lan do va do tin cay lay tu khoi chung cfg["do_phuc_tap"] (dung chung voi TV1, TV3)."""
    C.setup(cfg)
    ev, t2 = cfg["eval"], cfg["tv2"]
    dc = cfg["do_phuc_tap"]
    mssv = t2["mssv"]
    ns = [int(v) for v in dc["kich_co_n"]]
    if len(ns) < 4:
        raise ValueError("Can it nhat 4 co N.")
    muc = float(dc["do_tin_cay"])
    repeats = int(dc["repeats"])
    bs = ev["batch_size"]
    x, y, _ = B.load_reference(cfg)
    m32 = C.load_fp32_model(cfg)
    fp32_path = C.resolve(cfg["model"]["fp32_checkpoint"])
    sha = C.sha256_file(fp32_path)
    flops_anh = C.matmul_flops_per_image(m32)                  # 2*sum(in*out), nhu nhau moi phuong an
    ck = tao_checkpoint(m32, tuple(cfg["model"].get("hidden", (1024, 512))), cfg["model"]["num_classes"],
                        mssv, sha, tuple(t2.get("tensors", TENSOR_MAC_DINH)))
    mo_hinh = {"FP32": m32, TEN: mo_hinh_tu_checkpoint(ck),
               "INT8_kernel_dong": mo_hinh_kernel_int8(ck, t2.get("quantized_engine"))}

    chi_tiet, tom_tat = [], []
    for ten, mdl in mo_hinh.items():
        pts = C.time_scaling(mdl, x, input_dtype=torch.float32, sizes=ns, repeats=repeats,
                             batch_size=bs, warmup_batches=ev["warmup_batches"])
        for pt in pts:
            chi_tiet.append({"phuong_an": ten, "n_anh": pt["n"], "time_median_s": pt["time_median"],
                             "time_std_ddof0": float(np.std(pt["times"])),
                             "times": "|".join(f"{v:.6f}" for v in pt["times"]),
                             "gflop_moi_giay": flops_anh * pt["n"] / pt["time_median"] / 1e9})
            print(f"[tv2 do phuc tap] {ten:17s} N={pt['n']:5d}  median={pt['time_median']:.4f}s", flush=True)
        hq = C.loglog_slope(pts, conf=muc)
        t_max = pts[-1]["time_median"] if pts[-1]["n"] == max(ns) else \
            next(pt["time_median"] for pt in pts if pt["n"] == max(ns))
        tom_tat.append(C.make_row(
            ten, bs, "", t_max, "",
            C.note(nguoi_phu_trach=mssv, thi_nghiem="do_phuc_tap_loglog", kich_co_n="|".join(map(str, ns)),
                   do_doc=hq["do_doc"], do_doc_ci=f"[{hq['ci_thap']:.4f};{hq['ci_cao']:.4f}]",
                   do_tin_cay=muc, sai_so_chuan=hq["sai_so_chuan"], so_diem=hq["so_diem"],
                   so_kich_co=hq["so_kich_co"], repeats=repeats,
                   gflop_moi_giay=flops_anh * max(ns) / t_max / 1e9,
                   ham="C.time_scaling+C.loglog_slope",
                   ghi_chu_cot_thoi_gian=f"thoi_gian_s = trung vi tai N = {max(ns)}")))
        print(f"[tv2 do phuc tap] {ten}: do doc = {hq['do_doc']:.4f}  CI{int(muc*100)}% = "
              f"[{hq['ci_thap']:.4f}, {hq['ci_cao']:.4f}]")

    if C.sha256_file(fp32_path) != sha:
        raise RuntimeError("Checkpoint FP32 bi thay doi trong luc chay!")
    out_dir = C.resolve(cfg["paths"]["results_dir"])
    _ghi_bang(out_dir / f"tv2_do_phuc_tap_{mssv}.csv", chi_tiet)
    C.write_csv(out_dir / "ket_qua_int8_do_phuc_tap.csv", tom_tat)
    (out_dir / f"tv2_do_phuc_tap_dieu_kien_{mssv}.json").write_text(json.dumps({
        "nguoi_phu_trach": mssv,
        "thoi_diem_utc": dt.datetime.now(dt.timezone.utc).isoformat(timespec="seconds"),
        "may": dieu_kien_may(), "kich_co_n": ns, "batch_size": bs, "repeats": repeats,
        "warmup_batches": ev["warmup_batches"], "do_tin_cay": muc, "flops_moi_anh": flops_anh,
        "ghi_chu": "INT8 mo phong tinh bang FP32 sau giai luong tu; INT8_kernel_dong luong tu hoa dong ca activation.",
    }, indent=2, ensure_ascii=False), encoding="utf-8")
    return tom_tat


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="config.yaml")
    ap.add_argument("--mode", choices=["basic", "outlier", "complexity"], default="basic",
                    help="basic: Buoc 3 (do 4 chi so); outlier: Buoc 4 (chen ngoai lai); "
                         "complexity: do do phuc tap thoi gian theo N (hoi quy log-log)")
    a = ap.parse_args()
    cfg = C.load_config(a.config)
    if a.mode == "basic":
        run(cfg)
    elif a.mode == "outlier":
        run_ngoai_lai(cfg)
    else:
        run_do_phuc_tap(cfg)
